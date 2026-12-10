"""Controlled small inference probes for diffusion backbones and genuine temporal models."""
import argparse
from collections import defaultdict
import gc
from pathlib import Path
import statistics
import time

from PIL import Image, ImageOps

from .io import append_row, digest, read_rows, stable_id, write_json
from .study import briefing


def examples(manifest, split, count=1):
    categories = defaultdict(list)
    for row in read_rows(manifest):
        if row["split"] == split:
            categories[row["facts"]["category"]].append(row)
    return [
        row for category in sorted(categories)
        for row in sorted(categories[category], key=lambda r: stable_id(8951, r["product_id"]))[:count]
    ]


def snapshot(root, label):
    path = root / "v02-models" / label
    mark = path / "revision.txt"
    if not mark.is_file():
        raise FileNotFoundError(f"Pinned {label} snapshot is incomplete: revision file absent")
    return path, mark.read_text().strip()


def stats():
    import torch
    return {
        "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
        "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
    }


def image_probe(manifest, model_root, output, label, setting, samples=4, steps=None):
    import torch

    root, output, manifest = map(Path, (model_root, output, manifest))
    output.mkdir(parents=True, exist_ok=True)
    report = {"model": label, "setting": setting, "torch": torch.__version__,
              "gpu": torch.cuda.get_device_name(), "manifest_sha256": digest(manifest)}
    beginning = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    try:
        key = "flux_alt" if label == "flux" else label
        path, revision = snapshot(root, key)
        report["revision"] = revision
        if label == "sdxl":
            from diffusers import StableDiffusionXLPipeline

            pipe = StableDiffusionXLPipeline.from_pretrained(path, variant="fp16", torch_dtype=torch.float16)
            kwargs = {"guidance_scale": 0.0, "num_inference_steps": 4}
        elif label == "sana":
            from diffusers import SanaPipeline

            if setting == "int8":
                from diffusers import BitsAndBytesConfig, SanaTransformer2DModel
                model = SanaTransformer2DModel.from_pretrained(
                    path, subfolder="transformer", variant="fp16", torch_dtype=torch.float16,
                    quantization_config=BitsAndBytesConfig(load_in_8bit=True),
                )
                pipe = SanaPipeline.from_pretrained(path, variant="fp16", torch_dtype=torch.float16, transformer=model)
            else:
                dtype = torch.bfloat16 if setting == "bf16" else torch.float16
                pipe = SanaPipeline.from_pretrained(path, variant="fp16", torch_dtype=dtype)
            pipe.text_encoder.to(torch.bfloat16)
            pipe.vae.to(torch.bfloat16)
            kwargs = {"guidance_scale": 4.5, "num_inference_steps": 12}
        elif label == "klein":
            from diffusers import BitsAndBytesConfig as DiffusersBNB, Flux2KleinPipeline, PipelineQuantizationConfig
            from transformers import BitsAndBytesConfig as TransformersBNB

            options = {"load_in_4bit": True, "bnb_4bit_quant_type": "nf4",
                       "bnb_4bit_compute_dtype": torch.bfloat16}
            quant = PipelineQuantizationConfig(quant_mapping={
                "transformer": DiffusersBNB(**options), "text_encoder": TransformersBNB(**options),
            })
            pipe = Flux2KleinPipeline.from_pretrained(
                path, torch_dtype=torch.bfloat16, quantization_config=quant, device_map="cuda",
            )
            report["setting"] = "NF4 transformer and text encoder on CUDA"
            kwargs = {"guidance_scale": 1.0, "num_inference_steps": 4, "max_sequence_length": 128}
        else:
            from diffusers import FluxPipeline

            pipe = FluxPipeline.from_pretrained(path, torch_dtype=torch.bfloat16)
            kwargs = {"guidance_scale": 0.0, "num_inference_steps": 4, "max_sequence_length": 128}
        if steps is not None:
            kwargs["num_inference_steps"] = steps
        if label != "klein":
            if setting == "resident":
                pipe.to("cuda")
            else:
                pipe.enable_model_cpu_offload()
        if setting == "sliced":
            pipe.enable_attention_slicing()
        pipe.set_progress_bar_config(disable=True)
        report["load_seconds"] = time.perf_counter() - beginning
        rows = []
        report.update(rows=rows, steps=kwargs["num_inference_steps"], seed=809, height=512, width=512)
        for row in examples(manifest, "val")[:samples]:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            with torch.inference_mode():
                image = pipe(
                    prompt=briefing(row["facts"]), width=512, height=512,
                    generator=torch.Generator().manual_seed(809), **kwargs,
                ).images[0]
            torch.cuda.synchronize()
            filename = output / f"{row['product_id']}.png"
            image.save(filename)
            constant = all(lo == hi for lo, hi in image.convert("RGB").getextrema())
            rows.append({"sku": row["product_id"], "category": row["facts"]["category"],
                         "seconds": time.perf_counter() - start, "sha256": digest(filename),
                         "constant_image": constant, **stats()})
        report["status"] = "degenerate_outputs" if any(row["constant_image"] for row in rows) else "completed"
    except Exception as error:
        report.update(status="failed", error_type=type(error).__name__, error=str(error), **stats())
    report["wall_seconds"] = time.perf_counter() - beginning
    write_json(output / "measurement.json", report)
    print(label, setting, report["status"], report.get("error", ""), flush=True)


def temporal_scores(frames, reference, encoder, processor):
    import numpy as np
    import torch
    from torch.nn.functional import normalize

    with torch.inference_mode():
        inputs = processor(images=[reference, *frames], return_tensors="pt").to("cuda")
        f = normalize(encoder(**inputs).last_hidden_state[:, 0, :].float(), dim=-1)
        to_source = (f[1:] * f[0]).sum(-1).cpu().tolist()
        adjacent = (f[1:-1] * f[2:]).sum(-1).cpu().tolist()
    changes = [
        float(np.abs(np.asarray(a, dtype=np.float32) - np.asarray(b, dtype=np.float32)).mean() / 255)
        for a, b in zip(frames[:-1], frames[1:])
    ]
    return {
        "source_cosines": to_source, "adjacent_cosines": adjacent, "adjacent_pixel_mae": changes,
        "mean_source_cosine": statistics.mean(to_source), "minimum_source_cosine": min(to_source),
        "mean_adjacent_cosine": statistics.mean(adjacent), "mean_adjacent_pixel_mae": statistics.mean(changes),
    }


def video_probe(manifest, model_root, output, label):
    import torch
    from diffusers import (AnimateDiffSparseControlNetPipeline, DDIMScheduler, MotionAdapter,
                           SparseControlNetModel, StableVideoDiffusionPipeline)
    from diffusers.utils import export_to_video
    from transformers import AutoImageProcessor, AutoModel

    manifest, root, output = map(Path, (manifest, model_root, output))
    output.mkdir(parents=True, exist_ok=True)
    report = {"model": label, "torch": torch.__version__, "gpu": torch.cuda.get_device_name(),
              "frames": 9, "steps": 8, "seed": 503, "width": 384, "height": 224, "fps": 7,
              "manifest_sha256": digest(manifest)}
    beginning = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    try:
        if label == "svd":
            path = root / "svd"
            report["revision"] = (path / "revision.txt").read_text().strip()
            pipe = StableVideoDiffusionPipeline.from_pretrained(path, variant="fp16", torch_dtype=torch.float16)
            pipe.unet.enable_forward_chunking()
        else:
            motion, motion_rev = snapshot(root, "motion")
            sparse, sparse_rev = snapshot(root, "sparse")
            report["revisions"] = {"motion": motion_rev, "sparse": sparse_rev}
            adapter = MotionAdapter.from_pretrained(motion, variant="fp16", torch_dtype=torch.float16)
            controller = SparseControlNetModel.from_pretrained(sparse, variant="fp16", torch_dtype=torch.float16)
            pipe = AnimateDiffSparseControlNetPipeline.from_pretrained(
                root / "sd15", motion_adapter=adapter, controlnet=controller,
                variant="fp16", torch_dtype=torch.float16,
            )
            pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config, beta_schedule="linear", clip_sample=False)
            pipe.enable_vae_slicing()
        pipe.enable_model_cpu_offload()
        pipe.set_progress_bar_config(disable=True)
        report["load_seconds"] = time.perf_counter()-beginning
        generated = []
        report["rows"] = []
        subset = examples(manifest, "test")[:1 if label == "animatediff" else 4]
        for row in subset:
            vid = output / row["product_id"]
            vid.mkdir(exist_ok=True)
            source = manifest.parent / row["views"][0]["path"]
            with Image.open(source) as image:
                reference = ImageOps.pad(image.convert("RGB"), (report["width"], report["height"]),
                                         Image.Resampling.LANCZOS, color="white")
            args = {"width": report["width"], "height": report["height"], "num_frames": report["frames"],
                    "num_inference_steps": report["steps"], "generator": torch.Generator().manual_seed(503)}
            if label == "svd":
                args.update(image=reference, decode_chunk_size=2, fps=report["fps"])
            else:
                args.update(prompt=briefing(row["facts"]), conditioning_frames=[reference],
                            controlnet_frame_indices=[0], controlnet_conditioning_scale=1.0)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            with torch.inference_mode():
                frames = pipe(**args).frames[0]
            torch.cuda.synchronize()
            entry = {"product_id": row["product_id"], "category": row["facts"]["category"],
                     "source": row["views"][0]["path"], "source_sha256": digest(source),
                     "seconds": time.perf_counter()-start, **stats()}
            export_to_video(frames, str(vid / "sample.mp4"), fps=report["fps"])
            entry["video_sha256"] = digest(vid / "sample.mp4")
            for i, frame in enumerate(frames):
                frame.save(vid / f"frame-{i:02}.png")
            entry["distinct_frames"] = len({digest(file) for file in vid.glob("frame-*.png")})
            report["rows"].append(entry)
            generated.append((entry, frames, reference))
            print("Generated", label, row["facts"]["category"], entry["seconds"], flush=True)
        del pipe
        gc.collect()
        torch.cuda.empty_cache()
        processor = AutoImageProcessor.from_pretrained(root / "dino", use_fast=False)
        encoder = AutoModel.from_pretrained(root / "dino").to("cuda").eval()
        for entry, frames, reference in generated:
            entry.update(temporal_scores(frames, reference, encoder, processor))
        report["status"] = "completed" if all(row["distinct_frames"] > 1 for row in report["rows"]) else "degenerate_outputs"
    except Exception as error:
        report.update(status="failed", error_type=type(error).__name__, error=str(error), **stats())
    report["wall_seconds"] = time.perf_counter() - beginning
    write_json(output / "measurement.json", report)
    print(label, report["status"], report.get("error", ""), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("sdxl", "sana", "flux", "klein", "svd", "animatediff"))
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--models", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--setting", choices=("resident", "offload", "sliced", "int8", "bf16"), default="offload")
    parser.add_argument("--samples", type=int, default=4)
    parser.add_argument("--steps", type=int)
    args = parser.parse_args()
    if args.model in {"svd", "animatediff"}:
        video_probe(args.manifest, args.models, args.output, args.model)
    else:
        image_probe(args.manifest, args.models, args.output, args.model, args.setting, args.samples, args.steps)
