"""Paired SVD motion and conditioning ablations with explicit foreground baselines."""
from argparse import ArgumentParser
from pathlib import Path
import json
import math
import statistics
import time

import numpy as np
from PIL import Image, ImageOps

from .alignment_protocol import examples
from .foreground import protect, segment
from .io import append_row, digest, read_rows, stable_id, write_json
from .metrics import bootstrap
from .model_probes import stats, temporal_scores


def subset(rows, count, seed):
    categories = sorted({row["facts"]["category"] for row in rows})
    return [row for category in categories for row in sorted(
        (r for r in rows if r["facts"]["category"] == category),
        key=lambda r: stable_id(seed, r["product_id"]))[:count]]


def conditional_noise(pipe, setting, generator):
    import torch

    scale = pipe.vae_scale_factor
    width, height = setting["width"] // scale, setting["height"] // scale
    channels = pipe.unet.config.in_channels // 2
    independent = torch.randn((1, setting["frames"], channels, height, width), generator=generator,
                              device="cuda", dtype=torch.float16)
    correlation = setting["latent_correlation"]
    if correlation == 0:
        return independent
    common = torch.randn((1, 1, channels, height, width), generator=generator, device="cuda", dtype=torch.float16)
    return independent * math.sqrt(1 - correlation) + common * math.sqrt(correlation)


def mask_and_motion(frames, source, truth_mask):
    import cv2

    reference = np.asarray(source, dtype=np.uint8)
    fg = np.asarray(truth_mask) > 127
    arrays = [np.asarray(frame, dtype=np.uint8) for frame in frames]
    src_lab = cv2.cvtColor(reference, cv2.COLOR_RGB2LAB)
    lap = []
    for index, frame in enumerate(frames):
        mask, metadata = segment(frame)
        area = np.asarray(mask) > 127
        inter = area & fg
        union = area | fg
        frame_lab = cv2.cvtColor(arrays[index], cv2.COLOR_RGB2LAB)
        d = frame_lab.astype(np.float32) - src_lab.astype(np.float32)
        box = metadata["bbox"]
        lap.append({"mask_fallback": metadata["fallback"], "area": int(area.sum()),
                    "bbox": box, "mask_iou": float(inter.sum() / max(1, union.sum())),
                    "lab_median_at_source": float(np.median(np.linalg.norm(d[fg], axis=-1))),
                    "exact_source_mask": float(np.all(arrays[index] == reference, axis=-1)[fg].mean())})
    foreground_mae = []
    flow_magnitude = []
    for a, b in zip(arrays[:-1], arrays[1:]):
        foreground_mae.append(float(np.abs(a[fg].astype(np.float32) - b[fg]).mean() / 255))
        left, right = (cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) for image in (a, b))
        flow = cv2.calcOpticalFlowFarneback(left, right, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        flow_magnitude.append(float(np.linalg.norm(flow[fg], axis=-1).mean()))
    return {"region_frames": lap, "mean_mask_iou": statistics.mean(r["mask_iou"] for r in lap),
            "mean_lab_distance": statistics.mean(r["lab_median_at_source"] for r in lap),
            "mean_foreground_mae": statistics.mean(foreground_mae), "foreground_optical_flow_px": flow_magnitude,
            "mean_foreground_optical_flow_px": statistics.mean(flow_magnitude),
            "exact_source_mask": statistics.mean(r["exact_source_mask"] for r in lap)}


def save_clip(destination, frames, source, mask, encoder, processor, fps):
    from diffusers.utils import export_to_video

    if destination.exists():
        backup = destination.with_name(f"{destination.name}-incomplete-{time.time_ns()}")
        destination.rename(backup)
    destination.mkdir(parents=True, exist_ok=False)
    hashes = []
    for i, frame in enumerate(frames):
        path = destination / f"frame-{i:02}.png"
        frame.save(path)
        hashes.append(digest(path))
    export_to_video(frames, str(destination / "animation.mp4"), fps=fps)
    return {**temporal_scores(frames, source, encoder, processor), **mask_and_motion(frames, source, mask),
            "frame_sha256": hashes, "distinct_frames": len(set(hashes)),
            "mp4_sha256": digest(destination / "animation.mp4")}


def save_composite(destination, frames, source, mask, encoder, processor, config, raw, details):
    composite = [protect(source, frame, mask) for frame in frames]
    retained = save_clip(destination, composite, source, mask, encoder, processor, config["fps"])
    append_row(raw, {"sku": details["sku"], "category": details["category"], "arm": "static_foreground",
                     "derived_from": "selected", "status": "completed", "settings": details["settings"], **retained})


def run_stage(args, config):
    import torch
    from diffusers import StableVideoDiffusionPipeline
    from transformers import AutoImageProcessor, AutoModel

    manifest, output = args.manifest, args.output
    catalog = examples(manifest)
    config_digest = digest(args.config)
    validation = args.command == "validate"
    stage = "validation" if validation else "test"
    count = config["validation_per_category" if validation else "test_per_category"]
    selected = subset(catalog["val" if validation else "test"], count, config["sampling_seed"])
    arms = {"baseline": config["baseline"]}
    if validation:
        arms.update({name: {**config["baseline"], **overrides} for name, overrides in config["variants"].items()})
    else:
        lock = json.loads(args.lock.read_text(encoding="utf-8"))
        if lock["config_sha256"] != config_digest or lock["validation_sha256"] != digest(output / "validation/raw.jsonl"):
            raise ValueError("Validation lock does not match its evidence")
        arms["selected"] = lock["settings"]
    root = output / stage
    root.mkdir(parents=True, exist_ok=True)
    record = {"manifest_sha256": digest(manifest), "config_sha256": config_digest, "stage": stage,
              "skus": [row["product_id"] for row in selected], "arms": arms,
              "lock_sha256": digest(args.lock) if not validation else None,
              "gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "vae_decode_chunk_size": 2,
              "placement": "FP16 model CPU offload plus UNet forward chunking"}
    plan = root / "plan.json"
    if plan.exists() and json.loads(plan.read_text(encoding="utf-8")) != record:
        raise ValueError("Existing artifacts belong to a different experiment")
    write_json(plan, record)
    raw = root / "raw.jsonl"
    done = {(r["sku"], r["arm"]): r for r in read_rows(raw)} if raw.exists() else {}
    required = [(r["product_id"], name) for r in selected for name in arms]
    pending_composite = [sku for (sku, name), row in done.items() if not validation and name == "selected"
                         and row["status"] == "completed" and (sku, "static_foreground") not in done]
    if all(key in done for key in required) and not pending_composite:
        return
    path = args.models / "svd"
    if (path / "revision.txt").read_text().strip() != config["model_revision"]:
        raise ValueError("Unexpected SVD revision")
    pipe = StableVideoDiffusionPipeline.from_pretrained(path, variant="fp16", torch_dtype=torch.float16,
                                                       local_files_only=True)
    pipe.enable_model_cpu_offload()
    pipe.unet.enable_forward_chunking()
    pipe.set_progress_bar_config(disable=True)
    encoder = AutoModel.from_pretrained(args.models / "dino", local_files_only=True).to("cuda").eval()
    processor = AutoImageProcessor.from_pretrained(args.models / "dino", use_fast=False, local_files_only=True)
    for sku in pending_composite:
        prior = root / sku / "selected"
        with Image.open(prior / "source.png") as image, Image.open(prior / "mask.png") as matte:
            source, mask = image.convert("RGB"), matte.convert("L")
        frames = []
        for frame in sorted(prior.glob("frame-*.png")):
            with Image.open(frame) as image:
                frames.append(image.convert("RGB"))
        save_composite(root / sku / "static_foreground", frames, source, mask, encoder, processor, config, raw,
                       done[sku, "selected"])
    for row in selected:
        sku = row["product_id"]
        source_path = manifest.parent / row["views"][0]["path"]
        for name, params in arms.items():
            if (sku, name) in done:
                continue
            with Image.open(source_path) as image:
                source = ImageOps.pad(image.convert("RGB"), (params["width"], params["height"]),
                                      Image.Resampling.LANCZOS, color="white")
            mask, meta = segment(source)
            destination = root / sku / name
            details = {"sku": sku, "category": row["facts"]["category"], "arm": name, "settings": params,
                       "source_sha256": digest(source_path), "mask_metadata": meta}
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
            rng = torch.Generator(device="cuda").manual_seed(params["seed"])
            noise_rng = torch.Generator(device="cuda").manual_seed(params["seed"] + 1)
            try:
                with torch.inference_mode():
                    frames = pipe(image=source, width=params["width"], height=params["height"],
                                  num_frames=params["frames"], num_inference_steps=params["steps"],
                                  fps=config["fps"], motion_bucket_id=params["motion"],
                                  noise_aug_strength=params["augmentation"], max_guidance_scale=params["max_guidance"],
                                  generator=rng, latents=conditional_noise(pipe, params, noise_rng), decode_chunk_size=2).frames[0]
                torch.cuda.synchronize()
                details.update(seconds=time.perf_counter() - started, **stats())
            except (torch.cuda.OutOfMemoryError, RuntimeError) as error:
                details.update(status="failed", error=type(error).__name__, message=str(error),
                               seconds=time.perf_counter() - started, **stats())
                append_row(raw, details)
                print(stage, sku, name, details["error"], flush=True)
                torch.cuda.empty_cache()
                continue
            details.update(status="completed", **save_clip(destination, frames, source, mask, encoder, processor, config["fps"]))
            source.save(destination / "source.png")
            mask.save(destination / "mask.png")
            append_row(raw, details)
            print(stage, sku, name, round(details["seconds"], 2), round(details["mean_source_cosine"], 3), flush=True)
            if not validation and name == "selected":
                save_composite(root / sku / "static_foreground", frames, source, mask, encoder, processor, config, raw, details)


def choose(args, config):
    phase = args.output / "validation"
    rows = read_rows(phase / "raw.jsonl")
    plan = json.loads((phase / "plan.json").read_text(encoding="utf-8"))
    if plan["config_sha256"] != digest(args.config) or plan["stage"] != "validation":
        raise ValueError("Wrong validation experiment")
    aggregates = {}
    for name in plan["arms"]:
        records = [r for r in rows if r["arm"] == name]
        if len(records) != len(plan["skus"]) or {r["sku"] for r in records} != set(plan["skus"]):
            raise ValueError(f"Incomplete validation arm {name}")
        valid = [r for r in records if r["status"] == "completed" and
                 r["mean_adjacent_pixel_mae"] >= config["minimum_full_frame_mae"] and
                 r["mean_foreground_mae"] >= config["minimum_foreground_mae"] and r["distinct_frames"] == r["settings"]["frames"]]
        aggregates[name] = {"eligible": len(valid), "score": statistics.mean(
            0.65 * r["mean_source_cosine"] + 0.2 * r["minimum_source_cosine"] + 0.15 * r["mean_mask_iou"]
            for r in valid) if valid else None}
    # Alternate seed is a sensitivity check and cannot become the chosen control.
    contenders = [name for name, row in aggregates.items() if name not in {"baseline", "alternate_seed"}
                  and row["eligible"] == len(plan["skus"])]
    best = max(contenders, key=lambda name: (aggregates[name]["score"], name), default="baseline")
    write_json(args.lock, {"arm": best, "settings": plan["arms"][best], "validation": aggregates,
                           "config_sha256": digest(args.config), "validation_sha256": digest(phase / "raw.jsonl")})


def summarize(args):
    rows = [r for r in read_rows(args.output / "test/raw.jsonl") if r["status"] == "completed"]
    metrics = ("mean_source_cosine", "minimum_source_cosine", "mean_adjacent_cosine", "mean_adjacent_pixel_mae",
               "mean_foreground_mae", "mean_mask_iou", "mean_lab_distance", "mean_foreground_optical_flow_px", "exact_source_mask")
    result = {}
    for category in ("all", *sorted({r["category"] for r in rows})):
        relevant = [r for r in rows if category in ("all", r["category"])]
        base = {r["sku"]: r for r in relevant if r["arm"] == "baseline"}
        result[category] = {}
        for arm in ("baseline", "selected", "static_foreground"):
            records = [r for r in relevant if r["arm"] == arm and r["sku"] in base]
            if not records:
                continue
            table = {"n": len(records)}
            for metric in metrics:
                changes = [r[metric] - base[r["sku"]][metric] for r in records]
                table[metric] = {"mean": statistics.mean(r[metric] for r in records),
                                 "paired_delta": statistics.mean(changes), "ci95": bootstrap(changes, 1173, 2000)}
            drift = [r["source_cosines"][-1] - r["source_cosines"][0] for r in records]
            table["first_to_last_identity_change"] = statistics.mean(drift)
            result[category][arm] = table
    write_json(args.output / "test/summary.json", result)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("validate", "lock", "test", "summarize"))
    for name in ("config", "manifest", "models", "output", "lock"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if digest(args.manifest) != config["manifest_sha256"]:
        raise ValueError("Unexpected temporal dataset")
    if args.command == "lock":
        choose(args, config)
    elif args.command == "summarize":
        summarize(args)
    else:
        run_stage(args, config)


if __name__ == "__main__":
    main()
