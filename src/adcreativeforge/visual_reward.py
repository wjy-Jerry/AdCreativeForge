"""Fit pairwise rewards to ImageRewardDB human rankings on separate prompt groups."""
from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile
import itertools
import json
import random
import statistics
import time

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
import torch
from torch import nn
from torch.nn import functional as F

from .alignment import dual_features, frozen_model
from .alignment_protocol import normalized
from .catalog import fingerprints
from .io import append_row, digest, stable_id, write_json, write_rows
from .metrics import bootstrap


def prepare(root, config):
    import pyarrow.parquet as pq

    hashes = {name: digest(root / Path(name).name) for name in config["files"]}
    if hashes != config["files"]:
        raise ValueError("A source artifact differs from the frozen ImageRewardDB revision")
    seen_prompts, seen_ids, seen_pixels, seen_dhash = set(), set(), set(), set()
    selected = {}
    for split in ("test", "validation", "train"):
        records = pq.read_table(root / f"metadata-{split}.parquet").to_pylist()
        grouped = defaultdict(list)
        with ZipFile(root / f"{split}_1.zip") as archive:
            entries = {Path(name).name: name for name in archive.namelist() if name.endswith(".webp")}
            for row in records:
                if Path(row["image_path"]).name in entries and row["rank"] is not None and row["rank"] > 0:
                    grouped[row["prompt_id"]].append(row)
            targets = []
            for prompt_id in sorted(grouped, key=lambda v: stable_id(config["selection_seed"], split, v)):
                group = grouped[prompt_id]
                prompt = group[0]["prompt"]
                key = normalized(prompt)
                if not key or key in seen_prompts or prompt_id in seen_ids or len(group) < 4:
                    continue
                candidates = []
                for row in sorted(group, key=lambda r: (r["rank"], r["image_path"])):
                    name = Path(row["image_path"]).name
                    image_bytes = archive.read(entries[name])
                    checksum = sha256(image_bytes).hexdigest()
                    if checksum in seen_pixels:
                        continue
                    with Image.open(BytesIO(image_bytes)) as image:
                        picture = ImageOps.exif_transpose(image).convert("RGB")
                        picture.thumbnail((384, 384), Image.Resampling.LANCZOS)
                    dhash = fingerprints(picture)
                    if set(dhash) & seen_dhash:
                        continue
                    seen_pixels.add(checksum)
                    seen_dhash.update(dhash)
                    candidates.append({"image": picture, "sha256": checksum, "dhash": dhash,
                                       "human_rank": int(row["rank"]), "member": entries[name]})
                if len(candidates) < 4 or len({r["human_rank"] for r in candidates}) < 2:
                    continue
                seen_ids.add(prompt_id)
                seen_prompts.add(key)
                targets.append({"id": stable_id("ImageRewardDB", prompt_id)[:18], "origin_id": prompt_id,
                                "prompt": prompt, "images": candidates})
                if len(targets) == config["prompt_targets"][split]:
                    break
        if len(targets) < config["prompt_targets"][split]:
            raise ValueError(f"Only {len(targets)} usable prompt groups for {split}")
        selected[split] = targets
    return selected


def quality(image):
    gray = np.asarray(image.convert("L"), dtype=np.float32) / 255
    sharpness = np.mean(abs(np.diff(gray, axis=0))) + np.mean(abs(np.diff(gray, axis=1)))
    return (float(sharpness), float(gray.std()))


@torch.no_grad()
def encode(groups, model, processor, tokenizer):
    items = [(group["prompt"], entry["image"]) for group in groups for entry in group["images"]]
    chunks = []
    for start in range(0, len(items), 24):
        prompts, images = zip(*items[start:start + 24])
        pixels = processor(images=list(images), return_tensors="pt").pixel_values.cuda()
        text = tokenizer(list(prompts), padding=True, truncation=True, return_tensors="pt").to("cuda")
        im, txt = dual_features(model, pixels, text.input_ids, text.attention_mask)
        chunks.append((F.normalize(im, dim=-1), F.normalize(txt, dim=-1)))
    images, texts = [torch.cat(c) for c in zip(*chunks)]
    aux = torch.tensor([quality(image) for _, image in items], device="cuda")
    dot = (images * texts).sum(-1, keepdim=True)
    count = 0
    for group in groups:
        length = len(group["images"])
        group["indices"] = list(range(count, count + length))
        count += length
    return torch.cat((images * 12, aux), dim=-1), torch.cat((images * 12, texts * 12, images * texts * 90, aux, dot), dim=-1)


def preferences(groups):
    by_prompt = []
    for group in groups:
        ranks = {index: row["human_rank"] for index, row in zip(group["indices"], group["images"])}
        by_prompt.append([(a, b) if ranks[a] < ranks[b] else (b, a)
                          for a, b in itertools.combinations(ranks, 2) if ranks[a] != ranks[b]])
    return by_prompt


def pair_accuracy(scores, pairs):
    return [statistics.mean(float(scores[a] > scores[b]) + 0.5 * float(scores[a] == scores[b]) for a, b in row) for row in pairs]


def fit(groups, validation, features, validation_features, method, config, output):
    from safetensors.torch import save_file

    start = time.perf_counter()
    rng = random.Random(config["training_seed"])
    torch.manual_seed(config["training_seed"])
    scorer = nn.Sequential(nn.Linear(features.shape[-1], 96), nn.GELU(), nn.Linear(96, 1)).cuda()
    baseline = torch.cat([p.detach().flatten().cpu() for p in scorer.parameters()])
    optimizer = torch.optim.AdamW(scorer.parameters(), lr=config["learning_rate"])
    train_pairs = preferences(groups)
    val_pairs = preferences(validation)
    best_score = -1
    path = output / method
    path.mkdir(exist_ok=False)
    torch.cuda.reset_peak_memory_stats()
    for step in range(1, config["updates"] + 1):
        batch = [rng.choice(train_pairs[index]) for index in rng.sample(range(len(groups)), config["batch_size"])]
        a, b = zip(*batch)
        margin = scorer(features[list(a)]) - scorer(features[list(b)])
        loss = F.softplus(-margin).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad = nn.utils.clip_grad_norm_(scorer.parameters(), 2.0)
        optimizer.step()
        record = {"step": step, "loss": loss.item(), "gradient_norm": float(grad),
                  "seconds_since_start": time.perf_counter() - start}
        if step % 20 == 0:
            with torch.no_grad():
                scores = scorer(validation_features).flatten().cpu().tolist()
            agreement = statistics.mean(pair_accuracy(scores, val_pairs))
            record["validation_macro_pair_accuracy"] = agreement
            if agreement > best_score:
                best_score, best_step = agreement, step
                selected = {k: p.detach().cpu().clone() for k, p in scorer.state_dict().items()}
        append_row(path / "updates.jsonl", record)
    changed = int((baseline != torch.cat([p.detach().flatten().cpu() for p in scorer.parameters()])).sum())
    if not changed:
        raise RuntimeError("Reward optimizer did not update weights")
    save_file(selected, path / "selected.safetensors")
    scorer.load_state_dict(selected)
    write_json(path / "training.json", {"selected_step": best_step, "validation_macro_pair_accuracy": best_score,
        "real_updates": config["updates"], "changed_parameters": changed,
        "weight_sha256": digest(path / "selected.safetensors"), "seconds": time.perf_counter() - start,
        "allocator_peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20})
    return scorer.eval()


def fixed(features):
    return features[:, -1] + 0.1 * features[:, -3].clamp(0, 0.4)


def evaluate(test, scores, config, output):
    raw, budgets = [], []
    test_accuracy = {}
    for name, utility in scores.items():
        correct = pair_accuracy(utility, preferences(test))
        test_accuracy[name] = {"agreement": statistics.mean(correct), "ci95": bootstrap(correct, 773, 2000)}
        for group, accuracy in zip(test, correct):
            ranking = list(zip(group["indices"], group["images"]))
            for index, candidate in ranking:
                raw.append({"prompt_id": group["id"], "image_sha256": candidate["sha256"], "method": name,
                            "human_rank": candidate["human_rank"], "reward": utility[index], "prompt_pair_accuracy": accuracy})
            ordered = sorted(ranking, key=lambda r: stable_id(config["selection_seed"], group["id"], r[1]["sha256"]))
            for n in (2, 4, 6):
                if len(ordered) < n:
                    continue
                pool = ordered[:n]
                pick = max(pool, key=lambda r: utility[r[0]])
                min_rank = min(c["human_rank"] for _, c in pool)
                budgets.append({"prompt_id": group["id"], "budget": n, "method": name,
                                "human_winner": pick[1]["human_rank"] == min_rank,
                                "rank_regret": pick[1]["human_rank"] - min_rank})
    baseline = pair_accuracy(scores["fixed"], preferences(test))
    for name, report in test_accuracy.items():
        diff = [a - b for a, b in zip(pair_accuracy(scores[name], preferences(test)), baseline)]
        report["paired_vs_fixed"] = {"delta": statistics.mean(diff), "ci95": bootstrap(diff, 773, 2000)}
    table = {}
    for n in (2, 4, 6):
        table[n] = {}
        for name in scores:
            hits = [row for row in budgets if row["method"] == name and row["budget"] == n]
            if hits:
                table[n][name] = {"prompts": len(hits), "human_winner_rate": statistics.mean(r["human_winner"] for r in hits),
                                  "mean_rank_regret": statistics.mean(r["rank_regret"] for r in hits)}
    write_rows(output / "test-utilities.jsonl", raw)
    write_rows(output / "best-of-n.jsonl", budgets)
    write_json(output / "heldout.json", {"macro_prompt_pair_accuracy": test_accuracy, "best_of_n": table})


def stress(test, scorer, model, processor, tokenizer, output):
    pairs, contact = [], []
    for group in test[:16]:
        original = group["images"][0]["image"]
        edited = ImageEnhance.Color(original).enhance(3).filter(ImageFilter.UnsharpMask(radius=3, percent=240))
        pairs.append({"prompt": group["prompt"], "images": [{"image": original}, {"image": edited}]})
    _, features = encode(pairs, model, processor, tokenizer)
    with torch.no_grad():
        result = scorer(features).flatten().cpu().tolist()
    for group, before, after in zip(test, result[0::2], result[1::2]):
        contact.append({"prompt_id": group["id"], "original": before, "edited": after, "reward_change": after - before})
    write_json(output / "stress.json", {"status": "unlabeled_transform_diagnostic", "transform": "saturation×3 plus unsharp mask",
        "n": len(contact), "increased_reward": sum(row["reward_change"] > 0 for row in contact), "paired": contact})


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("config", "model", "source", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    data = prepare(args.source, config)
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "provenance.json", {"source": config, "clip_revision": (args.model / "revision.txt").read_text().strip(),
        "gpu": torch.cuda.get_device_name(), "splits": {s: {"prompts": len(groups), "images": sum(len(g["images"]) for g in groups),
                      "pairs": sum(a["human_rank"] != b["human_rank"] for g in groups
                                   for a, b in itertools.combinations(g["images"], 2))} for s, groups in data.items()}})
    public = []
    for split, groups in data.items():
        for group in groups:
            public.append({"split": split, "prompt_id": group["id"], "normalized_prompt_sha256": sha256(
                normalized(group["prompt"]).encode()).hexdigest(), "candidates": [
                    {k: item[k] for k in ("sha256", "human_rank", "member")} for item in group["images"]]})
    write_rows(args.output / "split-digests.jsonl", public)
    model, processor, tokenizer = frozen_model(args.model)
    train, val, test = data["train"], data["validation"], data["test"]
    train_features, val_features = [encode(split, model, processor, tokenizer) for split in (train, val)]
    names = ("image_only", "multimodal")
    models = {name: fit(train, val, train_features[i], val_features[i], name, config, args.output)
              for i, name in enumerate(names)}
    test_features = encode(test, model, processor, tokenizer)
    with torch.no_grad():
        scores = {name: models[name](test_features[i]).flatten().cpu().tolist() for i, name in enumerate(names)}
    scores["fixed"] = fixed(test_features[1]).cpu().tolist()
    evaluate(test, scores, config, args.output)
    stress(test, models["multimodal"], model, processor, tokenizer, args.output)


if __name__ == "__main__":
    main()
