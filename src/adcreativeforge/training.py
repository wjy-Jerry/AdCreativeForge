"""Single-GPU latent diffusion LoRA training with reproducible step sampling."""
import json
import math
from pathlib import Path
import platform
import random
import shutil
import time

from .data import letterbox, validate_manifest
from .io import append_row, digest, read_rows, stable_id, write_json

TARGETS = ["to_q", "to_k", "to_v", "to_out.0"]


def encode_split(manifest, samples, model, revision, size):
    import numpy as np
    import torch
    from diffusers import AutoencoderKL
    from PIL import Image
    from transformers import CLIPTextModel, CLIPTokenizer

    tokenizer = CLIPTokenizer.from_pretrained(model, subfolder="tokenizer", revision=revision)
    encoder = CLIPTextModel.from_pretrained(
        model, subfolder="text_encoder", revision=revision, variant="fp16", torch_dtype=torch.float16
    ).eval().to("cuda")
    vae = AutoencoderKL.from_pretrained(
        model, subfolder="vae", revision=revision, variant="fp16", torch_dtype=torch.float16
    ).eval().to("cuda")
    encoded = []
    with torch.no_grad():
        for sample, view in samples:
            image_path = manifest.parent / view["path"]
            if digest(image_path) != view["sha256"]:
                raise ValueError(f"Manifest checksum mismatch: {image_path}")
            with Image.open(image_path) as image:
                pixels = np.array(letterbox(image, size), dtype=np.float32) / 127.5 - 1.0
            tensor = torch.from_numpy(pixels).permute(2, 0, 1).unsqueeze(0)
            posterior = vae.encode(tensor.to("cuda", torch.float16)).latent_dist
            tokens = tokenizer(
                sample["caption"], padding="max_length", truncation=True,
                max_length=tokenizer.model_max_length, return_tensors="pt",
            ).input_ids.to("cuda")
            encoded.append((
                posterior.mean.cpu(), posterior.std.cpu(),
                encoder(tokens)[0].cpu(), float(vae.config.scaling_factor),
            ))
    return encoded


def seed_for(*parts):
    return int(stable_id(*parts)[:15], 16)


def train(config, manifest, output, model_path=None, resume=False, until=None):
    import torch
    import torch.nn.functional as F
    from diffusers import DDPMScheduler, StableDiffusionPipeline, UNet2DConditionModel
    from diffusers.utils import convert_state_dict_to_diffusers
    from peft import LoraConfig, get_peft_model_state_dict, set_peft_model_state_dict
    from safetensors.torch import load_file, save_file

    config = json.loads(Path(config).read_text(encoding="utf-8"))
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for diffusion training")
    for key in ("resolution", "rank", "accumulation", "steps", "checkpoint_every", "validation_images"):
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if config["resolution"] % 8 or not math.isfinite(config["learning_rate"]) or config["learning_rate"] <= 0:
        raise ValueError("Invalid resolution or learning rate")
    end = config["steps"] if until is None else until
    if not (1 <= end <= config["steps"]):
        raise ValueError("until must be within the training schedule")
    manifest = Path(manifest).resolve()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    spec = {"config": config, "manifest_sha256": digest(manifest)}
    spec_path = output / "run_config.json"
    if spec_path.exists():
        if not resume or json.loads(spec_path.read_text(encoding="utf-8")) != spec:
            raise ValueError("Output already exists or resume inputs differ")
    elif resume:
        raise ValueError("No run configuration to resume")
    else:
        write_json(spec_path, spec)

    model = str(model_path or config["model"])
    revision = None if model_path else config["revision"]
    if model_path:
        marker = Path(model_path) / "revision.txt"
        if not marker.is_file() or marker.read_text().strip() != config["revision"]:
            raise ValueError("Local model must have a matching revision.txt")
    rows = read_rows(manifest)
    validate_manifest(rows)
    samples = [(row, view) for row in rows if row["split"] == "train" for view in row["views"]]
    val_samples = [(row, row["views"][0]) for row in rows if row["split"] == "val"]
    val_samples = val_samples[:config["validation_images"]]
    torch.manual_seed(config["seed"])
    torch.set_num_threads(2)
    torch.cuda.reset_peak_memory_stats()
    start_time = time.perf_counter()
    encoded = encode_split(manifest, samples + val_samples, model, revision, config["resolution"])
    train_set, val_set = encoded[:len(samples)], encoded[len(samples):]
    torch.cuda.empty_cache()
    scheduler = DDPMScheduler.from_pretrained(model, subfolder="scheduler", revision=revision)
    unet = UNet2DConditionModel.from_pretrained(
        model, subfolder="unet", revision=revision, variant="fp16", torch_dtype=torch.float16,
    ).requires_grad_(False).to("cuda")
    unet.add_adapter(LoraConfig(r=config["rank"], lora_alpha=config["rank"], target_modules=TARGETS))
    if config["gradient_checkpointing"]:
        unet.enable_gradient_checkpointing()
    params = [p for p in unet.parameters() if p.requires_grad]
    for param in params:
        param.data = param.data.float()
    optimizer = torch.optim.AdamW(params, lr=config["learning_rate"])
    scaler = (
        torch.amp.GradScaler("cuda", init_scale=1024)
        if hasattr(torch.amp, "GradScaler") else torch.cuda.amp.GradScaler(init_scale=1024)
    )
    checkpoints = sorted(output.glob("checkpoint-[0-9]*"))
    start_step = 0
    if resume and checkpoints:
        checkpoint = checkpoints[-1]
        state = torch.load(checkpoint / "state.pt", map_location="cpu", weights_only=True)
        set_peft_model_state_dict(unet, load_file(checkpoint / "peft.safetensors"))
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        start_step = state["step"]
    if end <= start_step:
        raise ValueError(f"Requested endpoint {end} already reached")
    log = output / "steps.jsonl"
    if log.exists():
        from .io import write_rows
        write_rows(log, [row for row in read_rows(log) if row["step"] <= start_step])
    write_json(output / f"environment-from-{start_step:06}.json", {
        "python": platform.python_version(), "platform": platform.platform(),
        "torch": torch.__version__, "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(), "vram_bytes": torch.cuda.get_device_properties(0).total_memory,
        "preprocess_and_load_seconds": time.perf_counter() - start_time,
        "trainable_parameters": sum(p.numel() for p in params),
        "training_images": len(samples), "validation_images": len(val_samples),
    })

    def loss_for(sample, seed):
        mean, std, conditioning, scaling = sample
        rng = torch.Generator(device="cuda").manual_seed(seed)
        rand = lambda: torch.randn(mean.shape, generator=rng, device="cuda", dtype=torch.float16)
        latent = (mean.to("cuda") + std.to("cuda") * rand()) * scaling
        noise = rand()
        timestep = torch.randint(0, scheduler.config.num_train_timesteps, (1,), device="cuda", generator=rng)
        noisy = scheduler.add_noise(latent, noise, timestep)
        target = noise if scheduler.config.prediction_type == "epsilon" else scheduler.get_velocity(latent, noise, timestep)
        with torch.autocast("cuda", dtype=torch.float16):
            prediction = unet(noisy, timestep, conditioning.to("cuda")).sample
        return F.mse_loss(prediction.float(), target.float())

    def evaluate():
        unet.eval()
        with torch.no_grad():
            values = [loss_for(sample, seed_for(config["seed"], "val", i)).item()
                      for i, sample in enumerate(val_set)]
        unet.train()
        return sum(values) / len(values)

    if start_step == 0:
        append_row(log, {"step": 0, "validation_loss": evaluate(), "seconds": 0.0})
    elapsed = sum(row["seconds"] for row in read_rows(log) if row["step"] > 0)
    for step in range(start_step + 1, end + 1):
        step_start = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        running = 0.0
        for micro in range(config["accumulation"]):
            seed = seed_for(config["seed"], step, micro)
            sample = train_set[random.Random(seed).randrange(len(train_set))]
            loss = loss_for(sample, seed)
            running += loss.detach().item()
            scaler.scale(loss / config["accumulation"]).backward()
        if not math.isfinite(running):
            raise RuntimeError(f"Non-finite training loss at step {step}")
        scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        seconds = time.perf_counter() - step_start
        elapsed += seconds
        row = {
            "step": step, "loss": running / config["accumulation"], "seconds": seconds,
            "optimizer_updated": scaler.get_scale() >= scale,
            "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
            "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
        }
        save = step % config["checkpoint_every"] == 0 or step == end
        if save:
            row["validation_loss"] = evaluate()
        append_row(log, row)
        print(json.dumps(row), flush=True)
        if save:
            checkpoint = output / f"checkpoint-{step:06}"
            temp = output / f".checkpoint-{step:06}.tmp"
            if temp.exists():
                shutil.rmtree(temp)
            temp.mkdir()
            weights = {k: v.detach().cpu().contiguous() for k, v in get_peft_model_state_dict(unet).items()}
            save_file(weights, temp / "peft.safetensors")
            torch.save({"step": step, "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict()},
                       temp / "state.pt")
            StableDiffusionPipeline.save_lora_weights(
                str(temp), unet_lora_layers=convert_state_dict_to_diffusers(weights)
            )
            temp.rename(checkpoint)
    summary = {
        "completed_step": end, "training_step_seconds": elapsed,
        "wall_seconds_this_invocation": time.perf_counter() - start_time,
        "checkpoint": f"checkpoint-{end:06}/pytorch_lora_weights.safetensors",
    }
    write_json(output / "summary.json", summary)
    write_curve(log, output / "loss.svg")
    return summary


def write_curve(log, output):
    rows = read_rows(log)
    train_points = [(r["step"], r["loss"]) for r in rows if "loss" in r]
    val_points = [(r["step"], r["validation_loss"]) for r in rows if "validation_loss" in r]
    values = [v for _, v in train_points + val_points]
    upper = max(values) * 1.05 or 1.0
    steps = max(r["step"] for r in rows) or 1

    def line(points):
        return " ".join(f"{60 + x / steps * 630:.1f},{290 - y / upper * 230:.1f}" for x, y in points)

    Path(output).write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 740 350">'
        '<rect width="740" height="350" fill="white"/>'
        '<g font-family="sans-serif" font-size="14">'
        '<text x="60" y="28">Diffusion noise prediction MSE</text>'
        '<text x="470" y="28" fill="#2563eb">Train</text>'
        '<text x="550" y="28" fill="#b91c1c">Fixed validation</text>'
        f'<text x="8" y="65">{upper:.3f}</text><text x="35" y="293">0</text>'
        f'<text x="62" y="318">0</text><text x="665" y="318">{steps}</text>'
        '<text x="295" y="337">Optimizer step attempts</text></g>'
        '<path d="M60 60V290H690" fill="none" stroke="#777"/>'
        f'<polyline points="{line(train_points)}" fill="none" stroke="#2563eb"/>'
        f'<polyline points="{line(val_points)}" fill="none" stroke="#b91c1c" stroke-width="2"/></svg>',
        encoding="utf-8",
    )
