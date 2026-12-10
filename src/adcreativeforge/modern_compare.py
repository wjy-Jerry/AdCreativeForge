"""Compare matched small inference probes without implying equal FLOPs across backbones."""
from argparse import ArgumentParser
from pathlib import Path
import gc
import json
import statistics

from PIL import Image

from .io import digest, write_json
from .metrics import EmbeddingMetrics
from .model_probes import examples, image_probe
from .study import briefing


def main():
    import torch

    parser = ArgumentParser(description=__doc__)
    for name in ("manifest", "models", "v02-probes", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    probes = {"sdxl_fp16": args.v02_probes / "sdxl", "flux2_nf4": args.v02_probes / "klein"}
    for key, setting in (("sana_fp16", "offload"), ("sana_bf16", "bf16"), ("sana_int8", "int8")):
        path = args.output / key
        image_probe(args.manifest, args.models, path, "sana", setting, samples=2, steps=4)
        probes[key] = path
        gc.collect()
        torch.cuda.empty_cache()
    products = {row["product_id"]: row for row in examples(args.manifest, "val")[:2]}
    metric = EmbeddingMetrics(args.models / "clip", args.models / "dino")
    results = {}
    for name, directory in probes.items():
        path = directory / "measurement.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        report = {"measurement_sha256": digest(path), "status": data["status"]}
        if data["status"] == "completed":
            assert data["manifest_sha256"] == digest(args.manifest) and data["steps"] == 4 and data["seed"] == 809
            assert (data["height"], data["width"]) == (512, 512)
            rows = []
            for candidate in data["rows"]:
                sku = candidate["sku"]
                if sku not in products:
                    continue
                row = products[sku]
                with Image.open(args.manifest.parent / row["views"][1]["path"]) as source:
                    reference = metric.identity(source)
                with Image.open(directory / f"{sku}.png") as image:
                    scores = metric.compute(image.convert("RGB"), briefing(row["facts"]), reference)
                rows.append({**candidate, **scores})
            if {r["sku"] for r in rows} != set(products):
                raise ValueError("Expected both matching validation cases")
            report.update(rows=rows, median_seconds=statistics.median(r["seconds"] for r in rows),
                          peak_reserved_mib=max(r["peak_reserved_mib"] for r in rows))
        results[name] = report
    write_json(args.output / "matched.json", {"scope": "two validation prompts, 512x512, four sampler steps, seed 809",
                                               "models": results})


if __name__ == "__main__":
    main()
