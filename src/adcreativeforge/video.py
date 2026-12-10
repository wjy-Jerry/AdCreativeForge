"""Measure actual image-conditioned temporal diffusion with CPU offloading."""
from pathlib import Path
import statistics
import time

from PIL import Image, ImageOps

from .io import digest, write_json


def image_to_video(source, output, model, revision, dino, seed):
    import torch
    from diffusers import StableVideoDiffusionPipeline
    from diffusers.utils import export_to_video

    source, output = Path(source), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    spec = {
        "source_sha256": digest(source), "model": str(model), "revision": revision,
        "seed": seed, "width": 512, "height": 288, "frames": 14, "steps": 15, "fps": 7,
        "torch": torch.__version__,
    }
    mark = Path(model) / "revision.txt"
    if mark.is_file():
        spec["revision"] = mark.read_text().strip()
    started = time.perf_counter()
    try:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for this video experiment")
        spec["gpu"] = torch.cuda.get_device_name()
        with Image.open(source) as image:
            reference = ImageOps.pad(image.convert("RGB"), (spec["width"], spec["height"]),
                                     Image.Resampling.LANCZOS, color="white")
        pipe = StableVideoDiffusionPipeline.from_pretrained(
            model, revision=revision, torch_dtype=torch.float16, variant="fp16",
        )
        pipe.enable_model_cpu_offload()
        pipe.unet.enable_forward_chunking()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        generation_start = time.perf_counter()
        frames = pipe(
            reference, width=spec["width"], height=spec["height"], num_frames=spec["frames"],
            num_inference_steps=spec["steps"], fps=spec["fps"], decode_chunk_size=2,
            generator=torch.Generator().manual_seed(seed),
        ).frames[0]
        torch.cuda.synchronize()
        spec["seconds"] = time.perf_counter() - generation_start
        spec["peak_allocated_mib"] = torch.cuda.max_memory_allocated() / 2**20
        spec["peak_reserved_mib"] = torch.cuda.max_memory_reserved() / 2**20
        video = output / "sample.mp4"
        export_to_video(frames, str(video), fps=spec["fps"])
        for i, frame in enumerate(frames):
            frame.save(output / f"frame-{i:02}.png")
        spec["sha256"] = digest(video)
        del pipe
        torch.cuda.empty_cache()
        if dino:
            from transformers import AutoImageProcessor, AutoModel
            from torch.nn.functional import normalize

            processor = AutoImageProcessor.from_pretrained(dino, use_fast=False)
            encoder = AutoModel.from_pretrained(dino).eval().to("cuda")
            with torch.inference_mode():
                inputs = processor(images=[reference, *frames], return_tensors="pt").to("cuda")
                vectors = normalize(encoder(**inputs).last_hidden_state[:, 0, :], dim=-1)
                to_source = (vectors[1:] * vectors[0]).sum(-1).cpu().tolist()
                adjacent = (vectors[1:-1] * vectors[2:]).sum(-1).cpu().tolist()
            spec.update(reference_cosines=to_source, mean_reference_cosine=statistics.mean(to_source),
                        adjacent_cosines=adjacent, mean_adjacent_cosine=statistics.mean(adjacent))
        spec["status"] = "completed"
    except Exception as error:
        spec.update(status="failed", failure_type=type(error).__name__, failure=str(error),
                    wall_seconds=time.perf_counter() - started)
        if torch.cuda.is_available():
            spec.update(peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                        peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20)
        write_json(output / "measurement.json", spec)
        raise
    spec["wall_seconds"] = time.perf_counter() - started
    write_json(output / "measurement.json", spec)
    return output / "sample.mp4"
