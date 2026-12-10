"""Verify the frozen v0.2 catalog, paired image evidence and model-weight digests."""
from itertools import product
import json
from pathlib import Path

from adcreativeforge.catalog import verify_catalog
from adcreativeforge.io import digest, read_rows
from adcreativeforge.study import load_config

ROOT = Path(__file__).resolve().parents[1]


def verify_run(run, manifest, split):
    spec = load_config(run / "config.json")
    catalog = {r["product_id"]: r for r in read_rows(manifest)}
    assert spec["manifest_sha256"] == digest(manifest) and spec["stage"] == split
    candidates = read_rows(run / "candidates.jsonl")
    measured = read_rows(run / "scores.jsonl")
    cells = {(r["product_id"], r["arm"]["name"]) for r in candidates}
    assert cells == set(product(spec["products"], [a["name"] for a in spec["arms"]]))
    assert len(cells) == len(candidates) == len(measured)
    ids = {r["id"] for r in candidates}
    assert len(ids) == len(cells) and ids == {r["id"] for r in measured}
    scores = {r["id"]: r for r in measured}
    for row in candidates:
        sku = row["product_id"]
        assert catalog[sku]["split"] == split and row["seed"] == spec["seed"]
        result = scores[row["id"]]
        assert row["sha256"] == result["sha256"] == digest(run / row["image"])
        assert digest(run / row["mask"]) == row["mask_sha256"]
        if row["raw_image"]:
            assert digest(run / row["raw_image"]) == row["raw_sha256"]
            assert result["exact_mask_pixels"] == 1
    return set(spec["products"]), len(cells)


def main():
    root = ROOT
    manifest = root / "data/catalog-v02/manifest.jsonl"
    run = root / "sessions/v02"
    catalog_size = verify_catalog(manifest, root / "data/processed/manifest.jsonl")
    assert catalog_size == (240, 480)
    val, val_cells = verify_run(run / "validation", manifest, "val")
    test, test_cells = verify_run(run / "test", manifest, "test")
    assert len(val) == 8 and len(test) == 64 and val_cells == 72 and test_cells == 448 and not (val & test)
    lock = load_config(run / "lock.json")
    assert lock["val_scores_sha256"] == digest(run / "validation/scores.jsonl")
    test_config = load_config(run / "test/config.json")
    assert test_config["selection_sha256"] == digest(run / "lock.json")
    assert test_config["config_sha256"] == digest(root / "configs/v02-study.json")
    adapter = run / "train/checkpoint-000096/pytorch_lora_weights.safetensors"
    assert test_config["adapter_sha256"] == digest(adapter)
    assert sum(row.get("optimizer_updated", False) for row in read_rows(run / "train/steps.jsonl")) == 96
    print(json.dumps({"verified_products": catalog_size[0], "verified_views": catalog_size[1],
                      "validation_cells": val_cells, "test_cells": test_cells,
                      "frozen_selection": True, "training_updates": 96}))


if __name__ == "__main__":
    main()
