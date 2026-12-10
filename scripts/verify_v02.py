"""Verify the frozen v0.2 catalog, paired image evidence and model-weight digests."""
import argparse
from itertools import product
import json
from pathlib import Path

from PIL import Image, ImageChops

from adcreativeforge.catalog import verify_catalog
from adcreativeforge.data import letterbox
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
    refs = {}
    for row in candidates:
        sku = row["product_id"]
        assert catalog[sku]["split"] == split and row["seed"] == spec["seed"]
        result = scores[row["id"]]
        assert row["sha256"] == result["sha256"] == digest(run / row["image"])
        assert digest(run / row["mask"]) == row["mask_sha256"]
        if row["raw_image"]:
            assert digest(run / row["raw_image"]) == row["raw_sha256"]
            assert result["exact_mask_pixels"] == 1
            if sku not in refs:
                source_path = manifest.parent / catalog[sku]["views"][0]["path"]
                with Image.open(source_path) as source:
                    refs[sku] = letterbox(source, spec["config"]["size"])
            with Image.open(run / row["image"]) as generated, Image.open(run / row["mask"]) as mask:
                diff = ImageChops.difference(refs[sku], generated.convert("RGB"))
                assert not Image.composite(diff, Image.new("RGB", diff.size), mask.convert("L")).getbbox()
    return set(spec["products"]), len(cells)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extended", action="store_true")
    extended = parser.parse_args().extended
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
    if extended:
        copy = read_rows(run / "copy/copy.jsonl")
        cells = {(r["product_id"], r["language"], r["mode"]) for r in copy}
        assert cells == set(product(test, ("en", "zh"), ("base", "grounded_prompt", "finite_facts")))
        assert len(cells) == len(copy) == 384
        catalog = manifest.parent
        optional_models = load_config(root / "configs/v02-models.json")
        for label, model, count in (("sdxl", "sdxl", 4), ("sdxl-resident", "sdxl", 1),
                                    ("sdxl-sliced", "sdxl", 1), ("sana", "sana", 4),
                                    ("sana-int8", "sana", 4), ("flux-alt", "flux_alt", None),
                                    ("klein", "klein", None)):
            probe = run / "probes" / label
            measurement = load_config(probe / "measurement.json")
            assert measurement["manifest_sha256"] == digest(manifest)
            assert measurement["revision"] == optional_models[model]["revision"]
            if count is not None:
                assert measurement["status"] == "completed" and len(measurement["rows"]) == count
            for row in measurement.get("rows", []):
                assert row["sku"] not in test
                assert row["sha256"] == digest(probe / f"{row['sku']}.png")
        for label, count in (("svd", 4), ("animatediff", 1)):
            probe = run / "probes" / label
            measurement = load_config(probe / "measurement.json")
            assert measurement["status"] == "completed" and len(measurement["rows"]) == count
            for row in measurement["rows"]:
                directory = probe / row["product_id"]
                assert row["source_sha256"] == digest(catalog / row["source"])
                assert row["video_sha256"] == digest(directory / "sample.mp4")
                frames = list(directory.glob("frame-*.png"))
                assert len(frames) == len({digest(frame) for frame in frames}) == measurement["frames"]
        scored = {row["id"]: row for row in read_rows(run / "test/scores.jsonl") if "forced_choice" in row}
        source_hashes = {row["product_id"]: digest(catalog / row["views"][0]["path"])
                         for row in read_rows(manifest) if row["product_id"] in test}
        candidates_hash = digest(run / "test/candidates.jsonl")
        for label in ("vlm-color-foil", "vlm-color-foil-cuda"):
            probe = run / label
            assert load_config(probe / "summary.json")["candidates_sha256"] == candidates_hash
            rows = read_rows(probe / "scores.jsonl")
            generated = {row["image_id"]: row for row in rows if row["arm"] != "source"}
            assert generated.keys() == scored.keys()
            assert len(rows) == len(generated) + 8
            for row in rows:
                expected = source_hashes[row["product_id"]] if row["arm"] == "source" else scored[row["image_id"]]["sha256"]
                assert expected == row["image_sha256"]
        japanese = run / "adparaphrase"
        training = load_config(japanese / "training.json")["experiments"]
        assert set(training) == {"sft", "qlora", "dpo"}
        for result in training.values():
            assert result["status"] == "completed" and result["trainer"]["completed_steps"] == 32
            assert result["trainer"]["cuda_peak_reserved_bytes"] > 0
            assert len(result["adapter_sha256"]) == 64
        preferences = read_rows(japanese / "scores.jsonl")
        pairs = {row["pair_id"] for row in preferences}
        summary = load_config(japanese / "scores-summary.json")
        assert len(pairs) == 96 and len(preferences) == 480
        assert {(row["mode"], row["pair_id"]) for row in preferences} == set(product(summary, pairs))
        for mode, data in summary.items():
            correct = sum(row["margin"] > 0 for row in preferences if row["mode"] == mode)
            assert data["agreements"] == correct
    print(json.dumps({"verified_products": catalog_size[0], "verified_views": catalog_size[1],
                      "validation_cells": val_cells, "test_cells": test_cells,
                      "frozen_selection": True, "training_updates": 96, "extended": extended}))


if __name__ == "__main__":
    main()
