"""Reference-conditioned alternative video probes on the frozen v0.3 products."""
from argparse import ArgumentParser
from pathlib import Path
import json
import time

from PIL import Image, ImageOps

from .alignment_protocol import examples
from .foreground import segment
from .io import append_row, digest, write_json
from .model_probes import stats
from .study import briefing
from .video_consistency import save_clip, subset


def animated(models):
    import torch
    from diffusers import (AnimateDiffSparseControlNetPipeline, DDIMScheduler, MotionAdapter,
                           SparseControlNetModel)

    root = models / "v02-models"
    motion = MotionAdapter.from_pretrained(root / "motion", variant="fp16", torch_dtype=torch.float16)
    sparse = SparseControlNetModel.from_pretrained(root / "sparse", variant="fp16", torch_dtype=torch.float16)
    pipe = AnimateDiffSparseControlNetPipeline.from_pretrained(models / "sd15", motion_adapter=motion,
        controlnet=sparse, variant="fp16", torch_dtype=torch.float16)
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config, beta_schedule="linear", clip_sample=False)
    pipe.enable_vae_slicing()
    pipe.enable_model_cpu_offload()
    return pipe


def sana(models, precision):
    import torch
    from diffusers import BitsAndBytesConfig, FlowMatchEulerDiscreteScheduler, SanaImageToVideoPipeline, SanaVideoTransformer3DModel

    root = models / "sana-video"
    if (root / "revision.txt").read_text().strip() != "db5f398b13ca086d09a50ce156c20527773841b1":
        raise ValueError("Unpinned SANA-Video snapshot")
    extra = {}
    if precision == "nf4":
        extra["transformer"] = SanaVideoTransformer3DModel.from_pretrained(root, subfolder="transformer",
            torch_dtype=torch.bfloat16, local_files_only=True, device_map="cuda",
            quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                  bnb_4bit_compute_dtype=torch.bfloat16))
    pipe = SanaImageToVideoPipeline.from_pretrained(root, torch_dtype=torch.bfloat16, local_files_only=True, **extra)
    pipe.vae.to(torch.float32)
    pipe.vae.enable_tiling()
    pipe.scheduler = FlowMatchEulerDiscreteScheduler.from_config(pipe.scheduler.config, shift=8.0)
    pipe.enable_model_cpu_offload()
    return pipe


def run(args):
    import torch
    from transformers import AutoImageProcessor, AutoModel

    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if digest(args.manifest) != config["manifest_sha256"]:
        raise ValueError("Unexpected video catalog")
    configs = {"animate": {"steps": 8, "width": 256, "height": 160, "frames": 9, "fps": 7},
               "sana": {"steps": 8, "width": 256, "height": 160, "frames": 9, "fps": 7}}
    setting = configs[args.model]
    plan = {"method": args.model, "precision": args.precision, "settings": setting, "torch": torch.__version__,
            "gpu": torch.cuda.get_device_name(), "manifest_sha256": digest(args.manifest), "seed": 502}
    started = time.perf_counter()
    try:
        pipe = animated(args.models) if args.model == "animate" else sana(args.models, args.precision)
        plan["load_seconds"] = time.perf_counter() - started
        pipe.set_progress_bar_config(disable=True)
    except Exception as error:
        write_json(output / "plan.json", {**plan, "status": "load_failed", "type": type(error).__name__, "error": str(error), **stats()})
        print(args.model, args.precision, type(error).__name__, str(error), flush=True)
        return
    data = subset(examples(args.manifest)["test"], 1, config["sampling_seed"])
    plan["skus"] = [row["product_id"] for row in data]
    write_json(output / "plan.json", plan)
    encoder = AutoModel.from_pretrained(args.models / "dino", local_files_only=True).cuda().eval()
    processor = AutoImageProcessor.from_pretrained(args.models / "dino", use_fast=False, local_files_only=True)
    controls = ("start", "both") if args.model == "animate" else ("start",)
    for product in data:
        sku = product["product_id"]
        with Image.open(args.manifest.parent / product["views"][0]["path"]) as original:
            source = ImageOps.pad(original.convert("RGB"), (setting["width"], setting["height"]), color="white")
        mask = segment(source)[0]
        for control in controls:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            rng = torch.Generator(device="cuda").manual_seed(plan["seed"])
            options = {"height": setting["height"], "width": setting["width"], "generator": rng,
                       "num_inference_steps": setting["steps"]}
            row = {"sku": sku, "category": product["facts"]["category"], "conditioning": control}
            try:
                with torch.inference_mode():
                    if args.model == "animate":
                        indices = [0, setting["frames"] - 1] if control == "both" else [0]
                        prediction = pipe(prompt=briefing(product["facts"]), num_frames=setting["frames"],
                            conditioning_frames=[source] * len(indices), controlnet_frame_indices=indices,
                            controlnet_conditioning_scale=1.0, **options)
                    else:
                        prediction = pipe(image=source, prompt=briefing(product["facts"]) + " Slow advertising camera motion. Motion score: 30.",
                            negative_prompt="jerky movement, jump cuts, disappearances, flicker", frames=setting["frames"],
                            guidance_scale=6, use_resolution_binning=False, max_sequence_length=96, **options)
                torch.cuda.synchronize()
                row.update(seconds=time.perf_counter() - start, **stats())
                row.update(save_clip(output / sku / control, prediction.frames[0], source, mask, encoder, processor, setting["fps"]))
                row["status"] = "completed"
            except Exception as error:
                row.update(status="failed", type=type(error).__name__, error=str(error),
                           seconds=time.perf_counter() - start, **stats())
                torch.cuda.empty_cache()
            append_row(output / "results.jsonl", row)
            print(args.model, args.precision, sku, control, row["status"], row.get("error", ""), flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("animate", "sana"), required=True)
    parser.add_argument("--precision", choices=("fp16", "bf16", "nf4"), required=True)
    for key in ("manifest", "config", "models", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
