"""Train and benchmark product image-text alignment on a frozen SKU split."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import json
import math
import statistics
import time

from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

from .alignment_protocol import batches, description, examples, measures, rank_queries, relevance_keys
from .io import append_row, digest, write_json, write_rows


ARMS = ("clip", "head", "hard", "lora", "fusion", "transfer")


def contrastive(scores, positive):
    """Bidirectional InfoNCE with a set of valid positives per anchor."""
    positive_logits = scores.masked_fill(~positive, -torch.inf)
    losses = [scores.logsumexp(dim) - positive_logits.logsumexp(dim) for dim in (0, 1)]
    return (losses[0].mean() + losses[1].mean()) / 2


class ResidualProjection(nn.Module):
    def __init__(self, width, hidden):
        super().__init__()
        self.down = nn.Linear(width, hidden)
        self.up = nn.Linear(hidden, width, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, values):
        return F.normalize(values + self.up(F.gelu(self.down(values))), dim=-1)


class CrossFusion(nn.Module):
    def __init__(self, vision_width, text_width, dim):
        super().__init__()
        self.vision = nn.Linear(vision_width, dim)
        self.text = nn.Linear(text_width, dim)
        self.attn = nn.MultiheadAttention(dim, 4, batch_first=True)
        self.norm = nn.LayerNorm(dim)
        self.score = nn.Linear(dim, 1)

    def prepare(self, vision, text):
        return self.vision(vision.float()), self.text(text.float())

    def pairs(self, vision, text, valid):
        context = self.attn(text, vision, vision, need_weights=False)[0]
        joint = self.norm(text + context)
        pooled = (joint * valid.unsqueeze(-1)).sum(1) / valid.sum(1, keepdim=True).clamp_min(1)
        return self.score(F.gelu(pooled)).squeeze(-1)

    def matrix(self, vision, text, valid):
        v, t = self.prepare(vision, text)
        i, j = torch.meshgrid(torch.arange(len(v), device=v.device), torch.arange(len(t), device=t.device), indexing="ij")
        return self.pairs(v[i.flatten()], t[j.flatten()], valid[j.flatten()]).reshape(len(v), len(t))

    def rerank(self, dual, vision, text, valid, top_k, weight):
        v, t = self.prepare(vision, text)
        result = []
        # Each direction gets its own shortlist from the same dual encoder.
        for transposed, matrix in ((False, dual), (True, dual.T)):
            shortlist = torch.argsort(matrix, dim=1, descending=True, stable=True)[:, :top_k]
            queries = torch.arange(len(matrix), device=matrix.device).repeat_interleave(shortlist.shape[1])
            candidates = shortlist.flatten()
            vi, ti = (candidates, queries) if transposed else (queries, candidates)
            refined = matrix[queries, candidates] + weight * self.pairs(v[vi], t[ti], valid[ti]).tanh()
            # Preserve ranks below the reranking budget, including their ordering.
            result.append(matrix.scatter(1, shortlist, 4 + refined.reshape_as(shortlist)))
        return result


def frozen_model(path):
    from transformers import CLIPImageProcessor, CLIPModel, CLIPTokenizerFast

    model = CLIPModel.from_pretrained(path, local_files_only=True).cuda().eval().requires_grad_(False)
    images = CLIPImageProcessor.from_pretrained(path, local_files_only=True, use_fast=False)
    tokenizer = CLIPTokenizerFast.from_pretrained(path, local_files_only=True)
    return model, images, tokenizer


def image_inputs(processor, rows, manifest):
    processed = []
    for row in rows:
        views = []
        for view in row["views"]:
            with Image.open(manifest.parent / view["path"]) as image:
                views.append(image.convert("RGB"))
        processed.append(processor(views, return_tensors="pt").pixel_values)
    return torch.stack(processed)


def dual_features(model, pixels, ids, mask, tokens=False):
    vision = model.vision_model(pixel_values=pixels)
    text = model.text_model(input_ids=ids, attention_mask=mask)
    result = (model.visual_projection(vision.pooler_output).float(), model.text_projection(text.pooler_output).float())
    if tokens:
        patches = vision.last_hidden_state[:, 1:]
        size = math.isqrt(patches.shape[1])
        # Select a fixed spatial grid, including the borders, for efficient fusion.
        grid = torch.linspace(0, size - 1, 4, device=patches.device).round().long()
        grid = (size * grid[:, None] + grid[None, :]).flatten()
        result += (patches[:, grid], text.last_hidden_state)
    return result


class Partition:
    def __init__(self, rows, model, image_processor, tokenizer, manifest, max_length):
        self.rows = rows
        self.pixels = image_inputs(image_processor, rows, manifest)
        text = tokenizer([description(row) for row in rows], padding="max_length", truncation=True,
                         max_length=max_length, return_tensors="pt")
        self.ids, self.mask = text.input_ids.cuda(), text.attention_mask.cuda()
        self.keys = relevance_keys(rows)
        self.labels = torch.tensor(self.keys, device="cuda")
        self.frozen = self.encode(model, tokens=True)

    @torch.no_grad()
    def encode(self, model, tokens=False):
        results = []
        for view in (0, 1):
            chunks = [dual_features(model, pixels.cuda(), ids, mask, tokens) for pixels, ids, mask in
                      zip(self.pixels[:, view].split(16), self.ids.split(16), self.mask.split(16))]
            results.append(tuple(torch.cat(part) for part in zip(*chunks)))
        image = torch.stack([r[0] for r in results], dim=1)
        if tokens:
            return image, results[0][1], torch.stack([r[2] for r in results], dim=1), results[0][3]
        return image, results[0][1]


def neighbors(part, indices):
    images, text, *_ = part.frozen
    similarities = F.normalize(images[indices].mean(1), dim=-1) @ F.normalize(text[indices], dim=-1).T
    order = torch.argsort(similarities, dim=1, descending=True).cpu().tolist()
    return [[j for j in row if part.keys[indices[j]] != part.keys[indices[i]] and
             part.rows[indices[j]]["facts"]["category"] == part.rows[indices[i]]["facts"]["category"]]
            for i, row in enumerate(order)]


class Arm(nn.Module):
    def __init__(self, name, model, config):
        super().__init__()
        self.name = name
        self.log_scale = nn.Parameter(model.logit_scale.detach().float().clone())
        if name in {"head", "hard", "transfer", "fusion"}:
            width = model.config.projection_dim
            self.image_head = ResidualProjection(width, config["projection_width"])
            self.text_head = ResidualProjection(width, config["projection_width"])
        if name == "fusion":
            self.fusion = CrossFusion(model.config.vision_config.hidden_size, model.config.text_config.hidden_size,
                                      config["fusion_width"])
        if name == "lora":
            from peft import LoraConfig, inject_adapter_in_model

            targets = []
            for tower in ("vision", "text"):
                layers = getattr(model, tower + "_model").encoder.layers
                for layer in range(len(layers) - config["adapter_blocks_per_tower"], len(layers)):
                    for key in ("q_proj", "v_proj"):
                        targets.append(f"{tower}_model.encoder.layers.{layer}.self_attn.{key}")
            rank = config["adapter_rank"]
            self.backbone = inject_adapter_in_model(LoraConfig(r=rank, lora_alpha=2 * rank, target_modules=targets), model)
        self.freeze_keys = {name for name, param in self.named_parameters() if param.requires_grad}

    def project(self, images, text):
        if hasattr(self, "image_head"):
            return self.image_head(images), self.text_head(text)
        return F.normalize(images, dim=-1), F.normalize(text, dim=-1)

    def learned_state(self):
        return {name: value.detach().cpu().contiguous().clone() for name, value in self.state_dict().items()
                if name in self.freeze_keys}

    def scale(self):
        return self.log_scale.clamp(max=math.log(100)).exp()


def trainable_run(name, model, train, val, config, output):
    from safetensors.torch import save_file

    start = time.perf_counter()
    torch.manual_seed(config["seed"])
    arm = Arm(name, model, config).cuda()
    chosen = [i for i, row in enumerate(train.rows) if name != "transfer" or
              row["facts"]["category"] != config["holdout_category"]]
    holdout = [i for i, row in enumerate(val.rows) if name != "transfer" or
               row["facts"]["category"] != config["holdout_category"]]
    hard = name in {"hard", "fusion", "transfer"}
    nearby = neighbors(train, chosen) if hard else None
    optimizer = torch.optim.AdamW([p for p in arm.parameters() if p.requires_grad],
                                  lr=config["learning_rates"][name], weight_decay=0.01)
    path = output / name
    path.mkdir(exist_ok=False)
    initial = arm.learned_state()
    best_score, best = -1, 0
    selected = None
    torch.cuda.reset_peak_memory_stats()
    for step, (rows, views) in enumerate(batches(chosen, config["batch_size"], config["updates"], config["seed"],
                                                hard, nearby), 1):
        indices = [chosen[i] for i in rows]
        optimizer.zero_grad(set_to_none=True)
        frozen_image, frozen_text, vision_tokens, text_tokens = train.frozen
        if name == "lora":
            with torch.autocast("cuda", torch.bfloat16):
                image, text = dual_features(arm.backbone, train.pixels[indices, views].cuda(),
                                            train.ids[indices], train.mask[indices])
        else:
            image, text = frozen_image[indices, views], frozen_text[indices]
        image, text = arm.project(image, text)
        scores = arm.scale() * (image @ text.T)
        if name == "fusion":
            scores = scores + arm.scale() * config["fusion_weight"] * arm.fusion.matrix(
                vision_tokens[indices, views], text_tokens[indices], train.mask[indices]).tanh()
        labels = train.labels[indices]
        positive = labels[:, None] == labels[None, :]
        loss = contrastive(scores, positive)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite alignment loss for {name} at update {step}")
        loss.backward()
        grad = nn.utils.clip_grad_norm_([p for p in arm.parameters() if p.requires_grad], 1.0)
        if not torch.isfinite(grad) or float(grad) <= 0:
            raise FloatingPointError(f"Invalid gradient for {name} at update {step}")
        optimizer.step()
        groups = Counter(train.rows[i]["facts"]["category"] for i in indices)
        record = {"step": step, "loss": float(loss.detach()), "gradient_norm": float(grad),
                  "temperature": float(arm.scale().detach().reciprocal()), "same_category_pairs": sum(
                      n * (n - 1) // 2 for n in groups.values()),
                  "batch_skus": [train.rows[i]["product_id"] for i in indices], "views": views,
                  "seconds_since_start": time.perf_counter() - start}
        if step % config["validate_every"] == 0 or step == config["updates"]:
            matrices, *_ = similarities(arm, val, config, holdout)
            index_keys = [val.keys[i] for i in holdout]
            score = statistics.mean(measures([r["rank"] for r in rank_queries(m.tolist(), index_keys)])["mrr"]
                                    for m in matrices)
            record["validation_mrr"] = score
            if score > best_score:
                best, best_score = step, score
                selected = arm.learned_state()
            print(name, step, round(record["loss"], 3), round(score, 3), flush=True)
        append_row(path / "updates.jsonl", record)
    last = arm.learned_state()
    changed = sum(int((last[key] != value).sum()) for key, value in initial.items())
    if not changed:
        raise RuntimeError("Optimizer left every trainable tensor unchanged")
    save_file(last, path / "last.safetensors")
    save_file(selected, path / "selected.safetensors")
    arm.load_state_dict(selected, strict=False)
    report = {"updates": config["updates"], "optimizer": "AdamW", "gradient_clipping": 1.0,
              "selected_step": best, "validation_mrr": best_score, "trainable_parameters": sum(
                  p.numel() for p in arm.parameters() if p.requires_grad), "changed_parameters": changed,
              "training_skus": [train.rows[i]["product_id"] for i in chosen],
              "validation_skus": [val.rows[i]["product_id"] for i in holdout],
              "selected_sha256": digest(path / "selected.safetensors"),
              "last_sha256": digest(path / "last.safetensors"), "wall_seconds": time.perf_counter() - start,
              "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
              "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20}
    write_json(path / "training.json", report)
    return arm


@torch.no_grad()
def similarities(arm, part, config, indices=None, view=1):
    indices = list(range(len(part.rows))) if indices is None else indices
    images, text, vision_latent, text_latent = part.frozen
    if arm.name == "lora":
        images, text = part.encode(arm.backbone)
    images, text = arm.project(images[indices, view], text[indices])
    scores = images @ text.T
    if arm.name == "fusion":
        matrices = arm.fusion.rerank(scores, vision_latent[indices, view], text_latent[indices], part.mask[indices],
                                    config["fusion_top_k"], config["fusion_weight"])
    else:
        matrices = (scores, scores.T)
    return [matrix.cpu() for matrix in matrices], images, text


@torch.no_grad()
def attribute_predictions(arm, base, tokenizer, train, test, config):
    base = arm.backbone if arm.name == "lora" else base
    options = {field: sorted({row["facts"][field] for row in train.rows}) for field in ("category", "color")}
    image_features = test.encode(base)[0] if arm.name == "lora" else test.frozen[0]
    predicted = {}
    for field, values in options.items():
        templates = [f"A product photo of a {value}" if field == "category" else f"A {value} product" for value in values]
        tokenized = tokenizer(templates, padding=True, truncation=True, max_length=config["max_length"], return_tensors="pt").to("cuda")
        features = base.text_model(**tokenized).pooler_output
        images, text = arm.project(image_features[:, 1], base.text_projection(features).float())
        predictions = [values[i] for i in (images @ text.T).argmax(1).tolist()]
        predicted[field] = {"vocabulary": values, "predictions": predictions, "correct": sum(
            p == row["facts"][field] for p, row in zip(predictions, test.rows)), "n": len(test.rows)}
    return predicted


def evaluate(name, model, arm, train, test, tokenizer, config, output):
    from safetensors.torch import save_file

    target = output / name
    target.mkdir(exist_ok=True)
    attributes = attribute_predictions(arm, model, tokenizer, train, test, config)
    tables, raw = {}, []
    for view_index in (0, 1):
        matrices, images, text = similarities(arm, test, config, view=view_index)
        save_file({"image": images.detach().cpu().contiguous(), "text": text.detach().cpu().contiguous(),
                   "i2t": matrices[0].contiguous(), "t2i": matrices[1].contiguous()}, target / f"view-{view_index}.safetensors")
        for direction, matrix in zip(("image_to_text", "text_to_image"), matrices):
            results = rank_queries(matrix.tolist(), test.keys)
            entry = {"all": measures([r["rank"] for r in results]), "unique_description": measures(
                [r["rank"] for r in results if r["group_size"] == 1]), "by_category": {}}
            for category in sorted({row["facts"]["category"] for row in test.rows}):
                entry["by_category"][category] = measures([r["rank"] for r in results
                    if test.rows[r["index"]]["facts"]["category"] == category])
            for item in results:
                item.update(view=view_index, direction=direction, sku=test.rows[item["index"]]["product_id"],
                            first_sku=test.rows[item["first"]]["product_id"])
            raw.extend(results)
            tables[f"view_{view_index}_{direction}"] = entry
    write_rows(target / "ranks.jsonl", raw)
    write_json(target / "evaluation.json", {"rankings": tables, "attributes": attributes})


def run(args):
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if (args.model / "revision.txt").read_text().strip() != config["model_revision"]:
        raise ValueError("Unexpected CLIP model revision")
    if digest(args.manifest) != config["manifest_sha256"]:
        raise ValueError("Manifest differs from the locked protocol")
    split = examples(args.manifest)
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "run.json", {"protocol": config, "config_sha256": digest(args.config),
               "gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "cuda": torch.version.cuda,
               "model_weight_hashes": {p.name: digest(p) for p in sorted(args.model.iterdir())
                                       if p.suffix in {".bin", ".safetensors"}},
               "split_skus": {key: [r["product_id"] for r in rows] for key, rows in split.items()}})
    model, processor, tokenizer = frozen_model(args.model)
    # Partition tensors stay independent. Only validation is passed into training.
    partitions = {key: Partition(split[key], model, processor, tokenizer, args.manifest, config["max_length"])
                  for key in ("train", "val")}
    fitted = {}
    # LoRA mutates the shared base and therefore runs last.
    for name in ("clip", "head", "hard", "fusion", "transfer", "lora"):
        if name not in args.arms:
            continue
        fitted[name] = Arm(name, model, config).cuda() if name == "clip" else trainable_run(
            name, model, partitions["train"], partitions["val"], config, args.output)
    if "lora" in fitted:
        model, _, _ = frozen_model(args.model)
    test = Partition(split["test"], model, processor, tokenizer, args.manifest, config["max_length"])
    for name, arm in fitted.items():
        evaluate(name, model, arm, partitions["train"], test, tokenizer, config, args.output)


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("manifest", "config", "model", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--arms", choices=ARMS, nargs="+", default=ARMS)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
