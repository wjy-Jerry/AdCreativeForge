"""Regression checks for v0.2 split locks and review semantics."""
import json
from pathlib import Path

from PIL import Image
import pytest

from adcreativeforge.catalog import fingerprints, near_duplicate
from adcreativeforge.copy_research import finite_options, audit
from adcreativeforge.foreground import protect
from adcreativeforge.io import digest, write_json, write_rows
from adcreativeforge.preference import import_votes, kappa
from adcreativeforge.study import lock_selection


def test_perceptual_hash_matches_mirror():
    img = Image.new("RGB", (60, 60), "white")
    img.paste("black", (8, 7, 29, 51))
    from PIL import ImageOps
    assert near_duplicate(fingerprints(img), fingerprints(ImageOps.mirror(img)))


def test_foreground_exact_on_mask():
    source = Image.new("RGB", (6, 6), "red")
    mask = Image.new("L", source.size, 0)
    mask.paste(255, (2, 2, 4, 4))
    generated = Image.new("RGB", source.size, "blue")
    final = protect(source, generated, mask)
    assert final.getpixel((2, 2)) == (255, 0, 0)
    assert final.getpixel((0, 0)) == (0, 0, 255)


def test_lock_refuses_test_run(tmp_path):
    manifest = tmp_path / "m"
    manifest.write_text("dataset")
    config = tmp_path / "c"
    config.write_text("{}")
    write_json(tmp_path / "config.json", {"stage": "test", "manifest_sha256": digest(manifest)})
    with pytest.raises(ValueError, match="validation"):
        lock_selection(manifest, config, tmp_path, tmp_path / "new-lock")


def test_lock_selects_matched_validation_cells(tmp_path):
    manifest = tmp_path / "m"
    manifest.write_text("dataset")
    config = tmp_path / "c"
    config.write_text("{}")
    names = ["ip@s0.35g4.5", "ip@s0.65g4.5", "inpaint@d0.8"]
    write_json(tmp_path / "config.json", {"stage": "val", "manifest_sha256": digest(manifest),
               "config_sha256": digest(config), "products": ["a", "b"],
               "arms": [{"name": name} for name in names]})
    write_rows(tmp_path / "scores.jsonl", [
        {"product_id": sku, "arm": {"name": name}, "selection_score": score}
        for sku, values in (("a", [0.3, 0.6, 0.4]), ("b", [0.99, None, 0.5]))
        for name, score in zip(names, values)
    ])
    lock = tmp_path / "lock"
    lock_selection(manifest, config, tmp_path, lock)
    payload = json.loads(lock.read_text())
    assert payload["chosen"]["ip"]["name"] == names[1]
    assert payload["chosen"]["ip"]["products"] == 1


def test_review_requires_two_assessors(tmp_path):
    key = tmp_path / "key.jsonl"
    write_rows(key, [{"pair_id": "pair", "product_id": "p", "left": "l", "right": "r"}])
    ratings = tmp_path / "ratings.csv"
    ratings.write_text("pair_id,reviewer,identity,creative,overall\npair,a,left,left,left\n")
    with pytest.raises(ValueError, match="two independent"):
        import_votes(key, ratings, tmp_path / "result")
    assert kappa(["left", "right"], ["left", "right"]) == 1


def test_finite_copy_uses_known_category():
    facts = {"category": "chair", "color": "blue"}
    options = finite_options(facts, "zh", "minimal")
    assert all(audit(option, facts, "zh")["category_mentioned"] for option in options)
    assert "material" in audit("Blue chair made of leather", facts, "en")["flags"]
