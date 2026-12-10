"""Paired diffusion generation with a 2×2×2 factorial design."""
from dataclasses import dataclass
from itertools import product
import json
from pathlib import Path
import time

from PIL import Image

from .data import letterbox, validate_manifest
from .io import append_row, digest, read_rows, stable_id, write_json
from .training import seed_for

SD = "stable-diffusion-v1-5/stable-diffusion-v1-5"
SD_REV = "451f4fe16113bff5a5d2269ed5ad43b0592e9a14"
IP = "h94/IP-Adapter"


@dataclass(frozen=True)
class Arm:
    engineered: bool
    lora: bool
    reference: bool

    @property
    def id(self):
        return f"p{int(self.engineered)}l{int(self.lora)}i{int(self.reference)}"


ARMS = tuple(Arm(*levels) for levels in product((False, True), repeat=3))


def prompts(facts, engineered):
    phrase = f"{facts['color']} {facts['category']}"
    base = f"Advertising photograph of a {phrase} on a stone counter."
    if not engineered:
        return base, ""
    return (
        base + " A single intact centered product, subtle warm side light, clean composition, "
        "natural contact shadow, sharp product edges, uncluttered background, blank packaging.",
        "text, watermark, logo, cropped product, duplicate product, distorted silhouette",
    )


def load_pipe(model=SD, adapter=None, ip_model=None, ip_revision=None):
    import torch
    from diffusers import DPMSolverMultistepScheduler, StableDiffusionPipeline

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the image benchmark")
    if model != SD:
        revision_file = Path(model) / "revision.txt"
        if not revision_file.is_file() or revision_file.read_text().strip() != SD_REV:
            raise ValueError("The local base snapshot must match the pinned SD 1.5 revision")
    pipe = StableDiffusionPipeline.from_pretrained(
        str(model), revision=SD_REV if model == SD else None,
        variant="fp16", torch_dtype=torch.float16, use_safetensors=True,
    ).to("cuda")
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    pipe.set_progress_bar_config(disable=True)
    if adapter:
        adapter = Path(adapter)
        pipe.load_lora_weights(str(adapter.parent), weight_name=adapter.name,
                               adapter_name="domain", use_safetensors=True)
    if ip_model:
        pipe.load_ip_adapter(str(ip_model), subfolder="models",
                             weight_name="ip-adapter_sd15.safetensors", revision=ip_revision)
    return pipe


def generate(pipe, facts, arm, seed, config, reference=None, ip_loaded=False, lora_loaded=False):
    import torch

    if lora_loaded:
        if arm.lora:
            pipe.enable_lora()
        else:
            pipe.disable_lora()
    if ip_loaded:
        pipe.set_ip_adapter_scale(config["ip_scale"] if arm.reference else 0.0)
    if arm.reference and (not ip_loaded or reference is None):
        raise ValueError("Reference-conditioned arm needs an IP-Adapter and reference image")
    if arm.lora and not lora_loaded:
        raise ValueError("LoRA arm requires trained weights")
    prompt, negative = prompts(facts, arm.engineered)
    with torch.inference_mode():
        output = pipe(
            prompt=prompt, negative_prompt=negative or None,
            ip_adapter_image=reference if ip_loaded else None,
            width=config["resolution"], height=config["resolution"],
            guidance_scale=config["guidance"], num_inference_steps=config["steps"],
            generator=torch.Generator(device="cuda").manual_seed(seed),
        )
    flagged = bool(output.nsfw_content_detected and output.nsfw_content_detected[0])
    return output.images[0], flagged


def benchmark(manifest, config_file, output, model, adapter, ip_model, ip_revision=None,
              split="test", arm_ids=None, max_products=None):
    import torch

    manifest, output = Path(manifest), Path(output)
    config = json.loads(Path(config_file).read_text(encoding="utf-8"))
    rows = read_rows(manifest)
    validate_manifest(rows)
    rows = [row for row in rows if row["split"] == split][:max_products]
    arms = [arm for arm in ARMS if arm_ids is None or arm.id in arm_ids]
    if not arms or not rows:
        raise ValueError("No arms or products selected")
    uses_ip = any(arm.reference for arm in arms)
    uses_lora = any(arm.lora for arm in arms)
    if uses_lora and not adapter:
        raise ValueError("Selected arms require trained LoRA weights")
    if uses_ip and not ip_model:
        raise ValueError("Selected arms require an IP-Adapter")
    if uses_ip and ip_model == IP and not ip_revision:
        raise ValueError("A hub IP-Adapter revision is required")
    output.mkdir(parents=True, exist_ok=True)
    images = output / "images"
    images.mkdir(exist_ok=True)
    spec = {
        "config": config, "manifest_sha256": digest(manifest), "split": split,
        "products": [row["product_id"] for row in rows], "arms": [arm.id for arm in arms],
        "base_revision": SD_REV, "adapter_sha256": digest(adapter) if uses_lora else None,
        "ip_adapter_revision": ip_revision if ip_model == IP else (
            (Path(ip_model) / "revision.txt").read_text().strip() if uses_ip else None
        ),
        "device": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "timing_scope": "warm pipeline including safety checker and IP image preprocessing",
    }
    spec_path = output / "benchmark_config.json"
    if spec_path.exists() and json.loads(spec_path.read_text(encoding="utf-8")) != spec:
        raise ValueError("Output contains a benchmark with different inputs")
    write_json(spec_path, spec)
    log = output / "candidates.jsonl"
    done = {row["candidate_id"]: row for row in read_rows(log)} if log.exists() else {}
    for candidate in done.values():
        if digest(output / candidate["image"]) != candidate["sha256"]:
            raise ValueError(f"Existing candidate checksum mismatch: {candidate['candidate_id']}")
    pipe = load_pipe(model, adapter if uses_lora else None, ip_model if uses_ip else None, ip_revision)
    for product_row in rows:
        for view in product_row["views"][:2]:
            if digest(manifest.parent / view["path"]) != view["sha256"]:
                raise ValueError(f"Manifest checksum mismatch: {view['path']}")
    first_view = rows[0]["views"][0]
    with Image.open(manifest.parent / first_view["path"]) as image:
        warm_ref = letterbox(image, config["resolution"])
    generate(pipe, rows[0]["facts"], arms[-1], 0, config, warm_ref, uses_ip, uses_lora)
    for row in rows:
        with Image.open(manifest.parent / row["views"][0]["path"]) as image:
            reference = letterbox(image, config["resolution"])
        for seed in config["seeds"]:
            for arm in arms:
                candidate_id = stable_id(row["product_id"], seed, arm.id)[:16]
                if candidate_id in done:
                    continue
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                start = time.perf_counter()
                image, flagged = generate(pipe, row["facts"], arm, seed, config, reference, uses_ip, uses_lora)
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - start
                path = images / (candidate_id + ".png")
                image.save(path)
                prompt, negative = prompts(row["facts"], arm.engineered)
                entry = {
                    "candidate_id": candidate_id, "product_id": row["product_id"], "seed": seed,
                    "method": arm.id, "prompt": prompt, "negative_prompt": negative,
                    "metric_text": prompts(row["facts"], False)[0], "image": path.relative_to(output).as_posix(),
                    "sha256": digest(path), "safety_flagged": flagged, "seconds": elapsed,
                    "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
                    "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
                }
                append_row(log, entry)
                print(json.dumps(entry), flush=True)
    return log


def refine(pipe, facts, reference, seed, config, score_image, budget=4, lora_loaded=False):
    """Explore prompt and reference strength around the best scored candidate."""
    if budget < 2:
        raise ValueError("Refinement requires at least two candidate evaluations")
    trials = []
    best_score = float("-inf")
    best_image = None
    best_arm = Arm(False, lora_loaded, True)
    best_scale = config["ip_scale"]
    for i in range(budget):
        arm = Arm(bool(i), lora_loaded, True) if i < 2 else best_arm
        direction = 1 if i % 2 == 0 else -1
        scale = config["ip_scale"] if i < 2 else min(1.0, max(0.1, best_scale + direction * 0.2))
        candidate_seed = seed_for(seed, i // 2)
        image, flagged = generate(pipe, facts, arm, candidate_seed, dict(config, ip_scale=scale),
                                  reference, True, lora_loaded)
        score = None if flagged else score_image(image)
        trials.append({"seed": candidate_seed, "method": arm.id, "ip_scale": scale, "score": score,
                       "safety_flagged": flagged, "image": image})
        if score is not None and score > best_score:
            best_score, best_image = score, image
            best_arm, best_scale = arm, scale
    return best_image, trials


def optimize(manifest, config_file, output, model, adapter, ip_model, clip, dino,
             product_id, budget, seed):
    from .metrics import EmbeddingMetrics, OCR, composite

    manifest, output = Path(manifest), Path(output)
    config = json.loads(Path(config_file).read_text(encoding="utf-8"))
    rows = read_rows(manifest)
    validate_manifest(rows)
    products = {row["product_id"]: row for row in rows}
    row = products[product_id]
    images = []
    for view in row["views"][:2]:
        path = manifest.parent / view["path"]
        if digest(path) != view["sha256"]:
            raise ValueError(f"Manifest checksum mismatch: {path}")
        with Image.open(path) as image:
            images.append(letterbox(image, config["resolution"]))
    pipe = load_pipe(model, adapter, ip_model)
    metrics, ocr = EmbeddingMetrics(clip, dino), OCR()
    target = metrics.identity(images[1])
    text = prompts(row["facts"], False)[0]

    def score(image):
        return composite(metrics.compute(image, text, target), config, ocr(image))

    winner, trials = refine(pipe, row["facts"], images[0], seed, config, score, budget, bool(adapter))
    output.mkdir(parents=True, exist_ok=True)
    for i, trial in enumerate(trials, start=1):
        image = trial.pop("image")
        name = f"trial-{i:02}.png"
        image.save(output / name)
        trial.update(image=name, sha256=digest(output / name))
    record = {"product_id": product_id, "split": row["split"], "trials": trials,
              "manifest_sha256": digest(manifest), "adapter_sha256": digest(adapter) if adapter else None}
    if winner is not None:
        winner.save(output / "winner.png")
        record["winner_sha256"] = digest(output / "winner.png")
    write_json(output / "trials.json", record)
    return output / "trials.json"
