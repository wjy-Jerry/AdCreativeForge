"""Low-budget flow-matching LoRA experiments on Sana 600M."""
from argparse import ArgumentParser
from pathlib import Path
import json
import statistics
import time

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from .alignment_protocol import examples
from .data import letterbox
from .io import append_row, digest, read_rows, write_json
from .metrics import EmbeddingMetrics, bootstrap
from .model_probes import stats
from .study import briefing
from .video_consistency import subset


@torch.no_grad()
def features(pipe, rows, manifest, config):
    embeddings, masks = [], []
    pipe.text_encoder.cuda()
    for start in range(0, len(rows), 8):
        descriptions = [briefing(row["facts"]) for row in rows[start:start + 8]]
        prompt, mask, *_ = pipe.encode_prompt(descriptions, do_classifier_free_guidance=False,
            device=torch.device("cuda"), max_sequence_length=config["max_sequence_length"])
        embeddings.append(prompt.cpu())
        masks.append(mask.cpu())
    pipe.text_encoder.cpu()
    pipe.vae.cuda()
    latents = []
    for start in range(0, len(rows), 6):
        pixels = []
        for row in rows[start:start + 6]:
            with Image.open(manifest.parent / row["views"][0]["path"]) as image:
                pixels.append(np.asarray(letterbox(image, config["size"]), dtype=np.float32))
        values = torch.from_numpy(np.stack(pixels)).permute(0, 3, 1, 2).cuda().to(pipe.vae.dtype) / 127.5 - 1
        z = pipe.vae.encode(values).latent * pipe.vae.config.scaling_factor
        latents.append(z.cpu())
    pipe.vae.cpu()
    torch.cuda.empty_cache()
    return tuple(torch.cat(parts) for parts in (latents, embeddings, masks))


def flow_loss(transformer, data, indices, scheduler, rng):
    latents, text, mask = [value[indices].cuda() for value in data]
    sigma_indices = torch.randint(0, len(scheduler.timesteps), (len(indices),), device="cuda", generator=rng)
    t = scheduler.timesteps.cuda()[sigma_indices]
    sigma = scheduler.sigmas.cuda()[sigma_indices].view(-1, 1, 1, 1)
    noise = torch.randn(latents.shape, device="cuda", dtype=latents.dtype, generator=rng)
    zt = ((1 - sigma) * latents + sigma * noise).to(transformer.dtype)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        velocity = transformer(hidden_states=zt, encoder_hidden_states=text, encoder_attention_mask=mask,
                               timestep=t, return_dict=False)[0]
    loss = F.mse_loss(velocity.float(), noise.float() - latents.float(), reduction="none")
    return loss.flatten(1).mean(1)


@torch.no_grad()
def validate(transformer, features, scheduler, seed, batch):
    rng = torch.Generator(device="cuda").manual_seed(seed)
    return [value for start in range(0, len(features[0]), batch) for value in
            flow_loss(transformer, features, list(range(start, min(len(features[0]), start + batch))), scheduler, rng).tolist()]


def target_modules(transformer, policy):
    choices = ("attn2",) if policy == "cross" else ("attn1", "attn2")
    suffixes = tuple(f".{attention}.{projection}" for attention in choices for projection in ("to_q", "to_v"))
    return [name for name, layer in transformer.named_modules() if isinstance(layer, torch.nn.Linear)
            and name.endswith(suffixes)]


def train_config(pipe, name, settings, targets, rows, train_features, val_features, scheduler, config, output):
    from peft import LoraConfig, get_peft_model_state_dict

    path = output / name
    path.mkdir(exist_ok=False)
    start = time.perf_counter()
    model = pipe.transformer
    selected = subset(rows, settings["per_category"], config["seed"])
    lookup = {row["product_id"]: i for i, row in enumerate(rows)}
    collection = [lookup[row["product_id"]] for row in selected]
    rng = torch.Generator(device="cuda").manual_seed(config["seed"])
    torch.manual_seed(config["seed"])
    model.add_adapter(LoraConfig(r=settings["rank"], lora_alpha=2 * settings["rank"], target_modules=targets), name)
    model.set_adapters(name)
    trainables = [parameter for parameter in model.parameters() if parameter.requires_grad]
    for parameter in trainables:
        parameter.data = parameter.data.float()
    initial = torch.cat([p.detach().flatten().cpu() for p in trainables])
    optimizer = torch.optim.AdamW(trainables, lr=settings["lr"])
    torch.cuda.reset_peak_memory_stats()
    for step in range(1, settings["steps"] + 1):
        indices = [collection[i] for i in torch.randint(len(collection), (config["batch_size"],),
                   device="cuda", generator=rng).tolist()]
        optimizer.zero_grad(set_to_none=True)
        loss = flow_loss(model, train_features, indices, scheduler, rng).mean()
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(trainables, 1.0)
        if not torch.isfinite(grad) or float(grad) <= 0 or not torch.isfinite(loss):
            raise FloatingPointError(f"Invalid Sana gradient at {name} update {step}")
        optimizer.step()
        append_row(path / "updates.jsonl", {"step": step, "loss": float(loss.detach()), "gradient_norm": float(grad),
            "sku": [rows[i]["product_id"] for i in indices], "elapsed_seconds": time.perf_counter() - start})
    changed = int((torch.cat([p.detach().flatten().cpu() for p in trainables]) != initial).sum())
    if not changed:
        raise RuntimeError("Sana optimizer left weights unchanged")
    state = get_peft_model_state_dict(model, adapter_name=name)
    pipe.save_lora_weights(path, transformer_lora_layers={k: v.detach().cpu().contiguous() for k, v in state.items()})
    validation = validate(model, val_features, scheduler, config["seed"] + 100, config["batch_size"])
    record = {"settings": settings, "target_modules": targets, "updates": settings["steps"],
        "samples": [r["product_id"] for r in selected], "changed_parameters": changed,
        "trainable_parameters": sum(p.numel() for p in trainables), "validation_mse": statistics.mean(validation),
        "validation_losses": validation, "weight_sha256": digest(path / "pytorch_lora_weights.safetensors"),
        "seconds": time.perf_counter() - start, **stats()}
    write_json(path / "training.json", record)
    model.delete_adapters(name)
    print(name, settings["steps"], round(record["validation_mse"], 4), flush=True)
    return record


def restore_adapter(transformer, output, winner):
    from peft import LoraConfig, get_peft_model_state_dict, set_peft_model_state_dict
    from safetensors.torch import load_file

    path = output / winner
    record = json.loads((path / "training.json").read_text(encoding="utf-8"))
    weights = path / "pytorch_lora_weights.safetensors"
    if digest(weights) != record["weight_sha256"]:
        raise ValueError("The selected adapter file differs from its training record")
    rank = record["settings"]["rank"]
    name = "heldout"
    transformer.add_adapter(LoraConfig(r=rank, lora_alpha=2 * rank, target_modules=record["target_modules"]), name)
    transformer.set_adapters(name)
    for parameter in transformer.parameters():
        if parameter.requires_grad:
            parameter.data = parameter.data.float()
    packed = load_file(weights)
    expected = {key.removeprefix("transformer."): value for key, value in packed.items() if key.startswith("transformer.")}
    if not expected or len(expected) != len(packed):
        raise ValueError("Expected transformer-only LoRA tensors")
    status = set_peft_model_state_dict(transformer, expected, adapter_name=name)
    restored = get_peft_model_state_dict(transformer, adapter_name=name)
    if status.unexpected_keys or restored.keys() != expected.keys() or not all(
        torch.equal(value.cpu(), expected[key]) for key, value in restored.items()
    ):
        raise ValueError("The restored LoRA tensors differ from the training checkpoint")


@torch.no_grad()
def sample(pipe, args, config, test):
    engine = EmbeddingMetrics(args.models / "clip", args.models / "dino")
    pipe.set_progress_bar_config(disable=True)
    pipe.enable_model_cpu_offload()
    log = args.output / "generated.jsonl"
    rows = read_rows(log) if log.is_file() else []
    done = {(row["method"], row["sku"]): row for row in rows}
    for method in ("base", "adapted"):
        if method == "base":
            pipe.transformer.disable_adapters()
        else:
            pipe.transformer.enable_adapters()
        for data in test:
            target = args.output / "generated" / method / f"{data['product_id']}.png"
            target.parent.mkdir(parents=True, exist_ok=True)
            if (method, data["product_id"]) in done:
                if digest(target) != done[method, data["product_id"]]["sha256"]:
                    raise ValueError("Previously generated Sana sample failed hash verification")
                continue
            prompt = briefing(data["facts"])
            with Image.open(args.manifest.parent / data["views"][1]["path"]) as alt:
                reference = engine.identity(alt)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            result = pipe(prompt=prompt, width=512, height=512, guidance_scale=config["guidance"],
                num_inference_steps=config["generation_steps"], generator=torch.Generator().manual_seed(809),
                max_sequence_length=config["max_sequence_length"], complex_human_instruction=None).images[0]
            torch.cuda.synchronize()
            record = {"method": method, "sku": data["product_id"], "category": data["facts"]["category"],
                      "seconds": time.perf_counter() - start, **stats()}
            result.save(target)
            record.update(engine.compute(result, prompt, reference), sha256=digest(target),
                          constant=all(a == b for a, b in result.getextrema()))
            append_row(log, record)
            rows.append(record)
            print(method, data["product_id"], round(record["dino"], 4), flush=True)
    by_sku = {r["sku"]: r for r in rows if r["method"] == "base"}
    effects = {}
    for key in ("dino", "clip", "seconds"):
        moves = [r[key] - by_sku[r["sku"]][key] for r in rows if r["method"] == "adapted"]
        effects[key] = {"paired_delta": statistics.mean(moves), "ci95": bootstrap(moves, 21142, 2000), "n": len(moves)}
    write_json(args.output / "generated-summary.json", effects)


def main():
    from diffusers import FlowMatchEulerDiscreteScheduler, SanaPipeline

    parser = ArgumentParser(description=__doc__)
    for name in ("config", "manifest", "models", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--evaluate-existing", action="store_true", help="Evaluate the already locked adapter without fitting")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    path = args.models / "v02-models/sana"
    if ((path / "revision.txt").read_text().strip() != config["model_revision"] or
            digest(args.manifest) != config["manifest_sha256"]):
        raise ValueError("Sana model or dataset differs from the frozen study")
    groups = examples(args.manifest)
    if not args.evaluate_existing:
        args.output.mkdir(parents=True, exist_ok=False)
    pipe = SanaPipeline.from_pretrained(path, variant="fp16", torch_dtype=torch.bfloat16, local_files_only=True)
    scheduler = FlowMatchEulerDiscreteScheduler(shift=config["flow_shift"])
    pipe.transformer.requires_grad_(False).eval()
    if not args.evaluate_existing:
        training = subset(groups["train"], config["baseline_arm"]["per_category"], config["seed"])
        validation = subset(groups["val"], config["validation_examples_per_category"], config["seed"])
        train_features, val_features = [features(pipe, rows, args.manifest, config) for rows in (training, validation)]
        pipe.transformer.cuda()
        layouts = {kind: target_modules(pipe.transformer, kind) for kind in ("attention", "cross")}
        if not all(layouts.values()):
            raise ValueError("Sana attention layout did not match the configured adapter targets")
        base = validate(pipe.transformer, val_features, scheduler, config["seed"] + 100, config["batch_size"])
        studies = {}
        for name, changes in config["arms"].items():
            settings = {**config["baseline_arm"], **changes}
            studies[name] = train_config(pipe, name, settings, layouts[settings["targets"]], training, train_features,
                                         val_features, scheduler, config, args.output)
        winner = min(studies, key=lambda name: studies[name]["validation_mse"])
        write_json(args.output / "lock.json", {"config_sha256": digest(args.config), "gpu": torch.cuda.get_device_name(),
            "winner": winner, "winner_sha256": studies[winner]["weight_sha256"], "base_validation_mse": statistics.mean(base),
            "validation_skus": [row["product_id"] for row in validation], "validation_losses": base,
            "arm_validation_mse": {name: r["validation_mse"] for name, r in studies.items()}})
    lock = json.loads((args.output / "lock.json").read_text(encoding="utf-8"))
    winner = lock["winner"]
    if (lock["config_sha256"] != digest(args.config) or winner not in config["arms"] or
            lock["winner_sha256"] != digest(args.output / winner / "pytorch_lora_weights.safetensors")):
        raise ValueError("Existing checkpoint selection differs from the validation lock")
    test = subset(groups["test"], config["test_examples_per_category"], config["seed"])
    pipe.transformer.cpu()
    test_features = features(pipe, test, args.manifest, config)
    pipe.transformer.cuda()
    losses = {"base": validate(pipe.transformer, test_features, scheduler, config["seed"] + 200, config["batch_size"])}
    restore_adapter(pipe.transformer, args.output, winner)
    losses["adapted"] = validate(pipe.transformer, test_features, scheduler, config["seed"] + 200, config["batch_size"])
    pipe.transformer.cpu()
    paired = [b-a for a, b in zip(losses["base"], losses["adapted"])]
    write_json(args.output / "heldout-loss.json", {"skus": [row["product_id"] for row in test], **losses,
        "paired_delta": statistics.mean(paired), "ci95": bootstrap(paired, 21142, 2000)})
    sample(pipe, args, config, test)


if __name__ == "__main__":
    main()
