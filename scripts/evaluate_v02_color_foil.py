"""Evaluate catalog-color attribution using same-category, swapped-order VLM choices."""
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from statistics import mean

from PIL import Image

from adcreativeforge.io import digest, read_rows, write_json, write_rows
from adcreativeforge.study import validation_subset
from adcreativeforge.study_metrics import ForcedChoice


def descriptions(facts):
    color, category = facts["color"], facts["category"]
    # Use one familiar wrong color. Preserve all category cues and both prompt orders.
    alternative = "yellow" if color in {"blue", "black", "red", "gray", "purple"} else "blue"
    return f"{color} {category}", f"{alternative} {category}"


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("manifest", "run", "model", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    candidates_path = args.run / "candidates.jsonl"
    candidates = read_rows(candidates_path)
    test_ids = {row["product_id"] for row in candidates}
    products = validation_subset([row for row in read_rows(args.manifest)
                                  if row["product_id"] in test_ids], 2, 919)
    judge = ForcedChoice(args.model)
    rows = []
    groups = defaultdict(list)
    for product in products:
        sku = product["product_id"]
        correct, foil = descriptions(product["facts"])
        source = args.manifest.parent / product["views"][0]["path"]
        examples = [("source", sku, source)]
        examples.extend((row["arm"]["name"], row["id"], args.run / row["image"])
                        for row in candidates if row["product_id"] == sku and not row["safety_flagged"])
        for arm, image_id, path in examples:
            with Image.open(path) as image:
                outcome = judge.preference(image.convert("RGB"), correct, foil)
            rows.append({"product_id": sku, "image_id": image_id, "arm": arm,
                         "category": product["facts"]["category"], "description": correct,
                         "foil": foil, "image_sha256": digest(path), **outcome})
            groups[arm].append(outcome)
    summary = {
        arm: {"n": len(values), "positive": sum(v["true_vs_foil_margin"] > 0 for v in values),
              "positive_both_orders": sum(v["positive_both_orders"] for v in values),
              "mean_margin": mean(v["true_vs_foil_margin"] for v in values)}
        for arm, values in sorted(groups.items())
    }
    write_rows(args.output / "scores.jsonl", rows)
    write_json(args.output / "summary.json", {
        "manifest_sha256": digest(args.manifest), "candidates_sha256": digest(candidates_path),
        "model_revision": (args.model / "revision.txt").read_text().strip(),
        "device": judge.device, "dtype": str(judge.dtype),
        "groups": summary,
    })


if __name__ == "__main__":
    main()
