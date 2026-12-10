"""Recompute the released v0.1 evidence invariants and a perceptual-duplicate audit."""
from collections import Counter
import json
from pathlib import Path

from PIL import Image

from adcreativeforge.catalog import fingerprints, near_duplicate
from adcreativeforge.data import validate_manifest
from adcreativeforge.io import digest, read_rows, write_json

root = Path(__file__).resolve().parents[1]
data = root / "data/processed"
old = root / "sessions/pilot"
rows = read_rows(data / "manifest.jsonl")
validate_manifest(rows)
hashes = []
potential = []
for row in rows:
    for view in row["views"]:
        file = data / view["path"]
        if digest(file) != view["sha256"]:
            raise ValueError(f"Historical data digest differs: {file}")
        with Image.open(file) as image:
            bits = fingerprints(image)
        for other, split, sku, path in hashes:
            if split != row["split"] and near_duplicate(bits, other):
                potential.append({"sku_a": sku, "sku_b": row["product_id"], "split_a": split,
                                  "split_b": row["split"], "view_a": path, "view_b": view["path"]})
        hashes.append((bits, row["split"], row["product_id"], view["path"]))
generation = read_rows(old / "benchmark/candidates.jsonl")
scored = read_rows(old / "metrics/scores.jsonl")
assert len(generation) == len(scored) == 192
assert {r["candidate_id"] for r in generation} == {r["candidate_id"] for r in scored}
for row in generation:
    if digest(old / "benchmark" / row["image"]) != row["sha256"]:
        raise ValueError(f"Historical candidate digest differs: {row['candidate_id']}")
aggregate = json.loads((old / "metrics/aggregate.json").read_text(encoding="utf-8"))
losses = read_rows(old / "train/steps.jsonl")
video = json.loads((old / "video/measurement.json").read_text(encoding="utf-8"))
assert digest(old / "video/sample.mp4") == video["sha256"]
copy = read_rows(old / "copy-localized/copy.jsonl")
report = {
    "tag": "v0.1.0-rc.1", "commit": "92c41b6687d02c7904ebb871006ae803d7e7a43d",
    "products": dict(Counter(r["split"] for r in rows)),
    "categories": sorted({r["facts"]["category"] for r in rows}),
    "verified_catalog_images": len(hashes), "verified_image_candidates": len(generation),
    "cross_split_perceptual_suspects": potential,
    "optimizer_updates": sum(r.get("optimizer_updated", False) for r in losses),
    "safety_flags": sum(r["safety_flagged"] for r in scored),
    "composition_yes": sum(bool(r["vlm"] and r["vlm"].get("creative_pass")) for r in scored),
    "factorial_reference_effect": aggregate["factorial_effects"]["i"],
    "localized_chinese_script_pass": sum(r["language"] == "zh" and r["language_script_match"] for r in copy),
    "video_frames": video["frames"], "video_checksum_verified": True,
}
out = root / "sessions/v02/audit-v01.json"
write_json(out, report)
print(out)
