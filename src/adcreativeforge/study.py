"""Paired v0.2 comparisons with a separate validation phase and locked test plan."""
import argparse
from collections import defaultdict
from dataclasses import asdict, dataclass
from itertools import product
import json
from pathlib import Path
import statistics
import time

from PIL import Image, ImageOps

from .catalog import verify_catalog
from .data import letterbox
from .foreground import edges, protect, segment
from .io import append_row, digest, read_rows, stable_id, write_json
from .visual import load_pipe


@dataclass(frozen=True)
class Arm:
    name: str
    cfg: float
    scale: float = 0.0
    strength: float = 0.8

    @property
    def family(self):
        return self.name.split("@")[0]


def load_config(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def val_arms(config):
    return [
        Arm(f"ip@s{scale}g{cfg}", cfg, scale)
        for scale, cfg in product(config["ip_scales"], config["ip_cfg"])
    ] + [
        Arm(f"inpaint@d{strength}", config["inpaint_cfg"], strength=strength)
        for strength in config["inpaint_strengths"]
    ]


def test_arms(config, selection):
    ip, inpaint = selection["chosen"]["ip"], selection["chosen"]["inpaint"]
    catalog = {
        "ip": Arm("ip", ip["cfg"], ip["scale"]),
        "inpaint": Arm("inpaint", inpaint["cfg"], strength=inpaint["strength"]),
        "ip_inpaint": Arm("ip_inpaint", inpaint["cfg"], ip["scale"], inpaint["strength"]),
    }
    return [catalog.get(name, Arm(name, config["base_cfg"])) for name in config["test_arms"]]


def briefing(facts):
    return (
        f"E-commerce advertising photograph of a {facts['color']} {facts['category']}, "
        "product centered in frame, warm light, clean muted stone retail studio backdrop."
    )


def background_prompt():
    return "Empty clean muted stone retail studio backdrop, warm light, subtle shadow, clear centered display area."


def negative_prompt():
    return "watermark, graphics, added text, extra products, cropped object"


def load_pipelines(model_root, adapter, arms):
    import torch
    from diffusers import ControlNetModel, StableDiffusionControlNetPipeline, StableDiffusionInpaintPipeline

    root = Path(model_root)
    base = load_pipe(str(root / "sd15"), adapter, str(root / "ip"))
    pipes = {"base": base}
    families = {arm.family for arm in arms}
    if families & {"inpaint", "ip_inpaint"}:
        pipes["inpaint"] = StableDiffusionInpaintPipeline.from_pipe(base, torch_dtype=torch.float16)
    if "canny" in families:
        condition = ControlNetModel.from_pretrained(
            str(root / "v02-models/control"), variant="fp16", torch_dtype=torch.float16, use_safetensors=True,
        ).to("cuda")
        pipes["canny"] = StableDiffusionControlNetPipeline.from_pipe(
            base, controlnet=condition, torch_dtype=torch.float16
        )
    if base.unet.dtype != torch.float16 or any(p.unet is not base.unet for p in pipes.values()):
        raise RuntimeError("Study pipelines must share the same FP16 denoiser")
    for pipe in pipes.values():
        pipe.set_progress_bar_config(disable=True)
    return pipes


def render(pipes, arm, facts, ref, mask, config, seed, adapter_loaded):
    import torch

    base = pipes["base"]
    family = arm.family
    if adapter_loaded:
        if family == "lora":
            base.enable_lora()
        else:
            base.disable_lora()
    base.set_ip_adapter_scale(arm.scale)
    prompt = background_prompt() if family == "paste" else briefing(facts)
    args = {
        "prompt": prompt, "negative_prompt": negative_prompt(),
        "height": config["size"], "width": config["size"],
        "num_inference_steps": config["steps"], "guidance_scale": arm.cfg,
        "generator": torch.Generator(device="cuda").manual_seed(seed),
        "ip_adapter_image": ref,
    }
    if family in {"inpaint", "ip_inpaint"}:
        pipe = pipes["inpaint"]
        args.update(image=ref, mask_image=ImageOps.invert(mask), strength=arm.strength)
    elif family == "canny":
        pipe = pipes["canny"]
        args.update(image=edges(ref, mask), controlnet_conditioning_scale=config["control_scale"])
    else:
        pipe = base
    with torch.inference_mode():
        result = pipe(**args)
    flagged = bool(result.nsfw_content_detected and result.nsfw_content_detected[0])
    raw = result.images[0]
    output = protect(ref, raw, mask) if family in {"inpaint", "ip_inpaint", "paste"} and not flagged else raw
    return raw, output, flagged


def validation_subset(rows, count, seed):
    buckets = defaultdict(list)
    for row in rows:
        buckets[row["facts"]["category"]].append(row)
    return [
        row for category in sorted(buckets)
        for row in sorted(buckets[category], key=lambda r: stable_id(seed, r["product_id"]))[:count]
    ]


def generate(manifest, config_file, stage, output, model_root, adapter=None, locked=None):
    import torch

    manifest, config_file, output = map(Path, (manifest, config_file, output))
    config = load_config(config_file)
    if stage not in {"val", "test"}:
        raise ValueError("Generation stage must be val or test")
    verify_catalog(manifest)
    rows = [row for row in read_rows(manifest) if row["split"] == stage]
    if stage == "val":
        arms = val_arms(config)
        seed = config["validation_seed"]
        rows = validation_subset(rows, config["validation_per_category"], seed)
    else:
        if locked is None:
            raise ValueError("Test generation requires a frozen validation selection")
        selection = load_config(locked)
        if selection["manifest_sha256"] != digest(manifest) or selection["config_sha256"] != digest(config_file):
            raise ValueError("Validation selection was frozen with different inputs")
        arms = test_arms(config, selection)
        seed = config["test_seed"]
    if any(arm.family == "lora" for arm in arms) and adapter is None:
        raise ValueError("The requested arms include a trained LoRA")
    output.mkdir(parents=True, exist_ok=True)
    for sub in ("masks", "images", "raw"):
        (output / sub).mkdir(exist_ok=True)
    spec = {
        "stage": stage, "config": config, "config_sha256": digest(config_file), "manifest_sha256": digest(manifest),
        "adapter_sha256": digest(adapter) if adapter else None,
        "selection_sha256": digest(locked) if locked else None, "seed": seed,
        "products": [row["product_id"] for row in rows], "arms": [asdict(arm) for arm in arms],
        "cuda": torch.version.cuda, "torch": torch.__version__, "gpu": torch.cuda.get_device_name(), "dtype": "float16",
    }
    spec_path = output / "config.json"
    if spec_path.exists() and load_config(spec_path) != spec:
        raise ValueError("Existing run has different generation inputs")
    write_json(spec_path, spec)
    log = output / "candidates.jsonl"
    completed = {row["id"]: row for row in read_rows(log)} if log.exists() else {}
    for existing in completed.values():
        if digest(output / existing["image"]) != existing["sha256"]:
            raise ValueError("Retained candidate failed checksum verification")
    pipes = load_pipelines(model_root, adapter, arms)
    warm = set()
    for row in rows:
        sku = row["product_id"]
        with Image.open(manifest.parent / row["views"][0]["path"]) as source:
            ref = letterbox(source, config["size"])
        mask, mask_stats = segment(ref)
        mask_name = f"masks/{sku}.png"
        mask.save(output / mask_name)
        for arm in arms:
            identifier = stable_id(stage, sku, seed, arm.name)[:16]
            if identifier in completed:
                continue
            if arm.family not in warm:
                render(pipes, arm, row["facts"], ref, mask, config, 1, bool(adapter))
                warm.add(arm.family)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
            raw, result, flagged = render(pipes, arm, row["facts"], ref, mask, config, seed, bool(adapter))
            torch.cuda.synchronize()
            seconds = time.perf_counter() - started
            image_name = f"images/{identifier}.png"
            result.save(output / image_name)
            raw_name = None
            if raw is not result:
                raw_name = f"raw/{identifier}.png"
                raw.save(output / raw_name)
            entry = {
                "id": identifier, "product_id": sku, "category": row["facts"]["category"],
                "arm": asdict(arm), "seed": seed, "metric_text": briefing(row["facts"]),
                "image": image_name, "sha256": digest(output / image_name),
                "raw_image": raw_name, "raw_sha256": digest(output / raw_name) if raw_name else None,
                "mask": mask_name, "mask_sha256": digest(output / mask_name), "mask_stats": mask_stats,
                "safety_flagged": flagged, "seconds": seconds,
                "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
                "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
            }
            append_row(log, entry)
            print(stage, sku, arm.name, f"{seconds:.2f}s", flush=True)


def lock_selection(manifest, config_file, run_dir, output):
    run_dir = Path(run_dir)
    spec = load_config(run_dir / "config.json")
    if spec["stage"] != "val" or spec["manifest_sha256"] != digest(manifest):
        raise ValueError("Only an authorized validation run can choose test parameters")
    if spec["config_sha256"] != digest(config_file):
        raise ValueError("Selection config mismatch")
    scores = read_rows(run_dir / "scores.jsonl")
    selected = {}
    means = {}
    for family in ("ip", "inpaint"):
        options = [arm for arm in spec["arms"] if arm["name"].startswith(family + "@")]
        complete_products = {
            p for p in spec["products"]
            if sum(row["product_id"] == p and row["selection_score"] is not None and
                   row["arm"]["name"].startswith(family + "@") for row in scores) == len(options)
        }
        if not complete_products:
            raise ValueError(f"No complete validation product blocks for {family}")
        for arm in options:
            means[arm["name"]] = statistics.mean(
                row["selection_score"] for row in scores if row["arm"]["name"] == arm["name"] and
                row["product_id"] in complete_products
            )
        selected[family] = max(options, key=lambda arm: (means[arm["name"]], arm["name"]))
        selected[family]["products"] = len(complete_products)
    payload = {
        "manifest_sha256": digest(manifest), "config_sha256": digest(config_file),
        "val_scores_sha256": digest(run_dir / "scores.jsonl"), "means": means, "chosen": selected,
    }
    path = Path(output)
    if path.exists() and load_config(path) != payload:
        raise ValueError("Existing validation lock differs")
    write_json(path, payload)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("command", choices=("generate", "score", "lock"))
    cli.add_argument("--manifest", required=True)
    cli.add_argument("--config", required=True)
    cli.add_argument("--run", required=True)
    cli.add_argument("--models")
    cli.add_argument("--stage", choices=("val", "test"))
    cli.add_argument("--adapter")
    cli.add_argument("--lock")
    cli.add_argument("--judge-per-category", type=int, default=0)
    args = cli.parse_args()
    if args.command == "generate":
        generate(args.manifest, args.config, args.stage, args.run, args.models, args.adapter, args.lock)
    elif args.command == "lock":
        lock_selection(args.manifest, args.config, args.run, args.lock)
    else:
        from .study_metrics import score_run
        score_run(args.manifest, args.config, args.run, args.models, args.judge_per_category)


if __name__ == "__main__":
    main()
