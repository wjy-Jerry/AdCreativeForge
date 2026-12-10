"""Check that v0.3 claims are backed by frozen, disjoint and hashed artifacts."""
from argparse import ArgumentParser
from itertools import product
from pathlib import Path
import json

from adcreativeforge.alignment_protocol import examples
from adcreativeforge.io import digest, read_rows

ROOT = Path(__file__).resolve().parents[1]


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def alignment(root, splits):
    model = root / "alignment"
    plan = load(model / "run.json")
    assert plan["split_skus"] == {key: [row["product_id"] for row in rows] for key, rows in splits.items()}
    for method in ("clip", "head", "hard", "lora", "fusion", "transfer"):
        path = model / method
        ranks = read_rows(path / "ranks.jsonl")
        assert len(ranks) == 4 * len(splits["test"])
        assert {(r["direction"], r["view"], r["sku"]) for r in ranks} == set(product(
            ("image_to_text", "text_to_image"), (0, 1), plan["split_skus"]["test"]))
        if method == "clip":
            continue
        training = load(path / "training.json")
        steps = read_rows(path / "updates.jsonl")
        assert len(steps) == training["updates"] == 80
        assert all(row["gradient_norm"] > 0 and set(row["batch_skus"]) <= set(training["training_skus"]) for row in steps)
        assert training["changed_parameters"] > 0
        assert training["selected_sha256"] == digest(path / "selected.safetensors")
        assert training["last_sha256"] == digest(path / "last.safetensors")
        if method == "transfer":
            categories = {row["product_id"]: row["facts"]["category"] for split in splits.values() for row in split}
            assert len(training["training_skus"]) == 108
            assert all(categories[sku] != "chair" for sku in training["training_skus"] + training["validation_skus"])
    return 400


def temporal(root, splits):
    path = root / "video"
    lock = load(path / "lock.json")
    assert lock["validation_sha256"] == digest(path / "validation/raw.jsonl")
    counted = {}
    for phase, permitted in (("validation", "val"), ("test", "test")):
        directory = path / phase
        spec = load(directory / "plan.json")
        assert set(spec["skus"]) <= {r["product_id"] for r in splits[permitted]}
        if phase == "test":
            assert spec["lock_sha256"] == digest(path / "lock.json")
            assert len(spec["skus"]) == 12
        rows = read_rows(directory / "raw.jsonl")
        generated = { (r["sku"], r["arm"]) for r in rows if not r.get("derived_from") }
        assert generated == set(product(spec["skus"], spec["arms"]))
        for row in rows:
            if row["status"] != "completed":
                continue
            dest = directory / row["sku"] / row["arm"]
            assert [digest(f) for f in sorted(dest.glob("frame-*.png"))] == row["frame_sha256"]
            assert digest(dest / "animation.mp4") == row["mp4_sha256"]
            if row.get("derived_from"):
                assert row["exact_source_mask"] == 1.0 and row["mean_foreground_mae"] == 0.0
        counted[phase] = len(rows)
    return counted


def reward(root):
    directory = root / "reward"
    pools, photos, prompts = set(), set(), set()
    rows = read_rows(directory / "split-digests.jsonl")
    for row in rows:
        assert row["prompt_id"] not in pools and row["normalized_prompt_sha256"] not in prompts
        pools.add(row["prompt_id"])
        prompts.add(row["normalized_prompt_sha256"])
        for candidate in row["candidates"]:
            assert candidate["sha256"] not in photos
            photos.add(candidate["sha256"])
    assert len(pools) == 300
    for arm in ("image_only", "multimodal"):
        record = load(directory / arm / "training.json")
        assert len(read_rows(directory / arm / "updates.jsonl")) == record["real_updates"] == 160
        assert record["weight_sha256"] == digest(directory / arm / "selected.safetensors")
    return len(pools)


def sana(root, splits):
    directory = root / "sana"
    config = load(ROOT / "configs/v03-sana.json")
    lock = load(directory / "lock.json")
    train_skus = {r["product_id"] for r in splits["train"]}
    for name in config["arms"]:
        path = directory / name
        record = load(path / "training.json")
        assert record["updates"] == len(read_rows(path / "updates.jsonl")) and record["changed_parameters"] > 0
        assert set(record["samples"]) <= train_skus
        assert digest(path / "pytorch_lora_weights.safetensors") == record["weight_sha256"]
    assert lock["winner_sha256"] == digest(directory / lock["winner"] / "pytorch_lora_weights.safetensors")
    rows = read_rows(directory / "generated.jsonl")
    assert len(rows) == 24
    for r in rows:
        assert digest(directory / "generated" / r["method"] / f"{r['sku']}.png") == r["sha256"]
    return len(rows)


def feedback(root):
    path = root / "feedback"
    plan = load(path / "plan.json")
    rows = read_rows(path / "generations.jsonl")
    for sku in plan["skus"]:
        same_sku = [row for row in rows if row["sku"] == sku]
        assert len(same_sku) == 2 * len(plan["seed_budget"]) - 1
        for pool in ("best_of_n", "feedback"):
            used = [r["seed"] for r in same_sku if r["pool"] in {"shared", pool}]
            assert sorted(used) == sorted(plan["seed_budget"])
    for row in rows:
        assert digest(path / row["image"]) == row["sha256"]
        if row.get("raw_image"):
            assert digest(path / row["raw_image"]) == row["raw_sha256"]
    return len(rows)


def video_probes(root):
    total = 0
    for label, count in (("animate-fp16", 8), ("sana-bf16", 4), ("sana-nf4", 4)):
        path = root / "video-alt" / label
        plan = load(path / "plan.json")
        rows = read_rows(path / "results.jsonl")
        assert len(rows) == count and {r["sku"] for r in rows} == set(plan["skus"])
        for row in rows:
            assert row["status"] == "completed"
            directory = path / row["sku"] / row["conditioning"]
            assert [digest(f) for f in sorted(directory.glob("frame-*.png"))] == row["frame_sha256"]
            assert digest(directory / "animation.mp4") == row["mp4_sha256"]
        total += len(rows)
    return total


def modern_probes(root):
    path = root / "modern-matched"
    matched = load(path / "matched.json")["models"]
    sources = {"sdxl_fp16": ROOT / "sessions/v02/probes/sdxl", "flux2_nf4": ROOT / "sessions/v02/probes/klein",
               **{name: path / name for name in ("sana_fp16", "sana_bf16", "sana_int8")}}
    assert matched.keys() == sources.keys()
    cohort = {r["sku"] for r in matched["sdxl_fp16"]["rows"]}
    for name, folder in sources.items():
        entry = matched[name]
        assert entry["measurement_sha256"] == digest(folder / "measurement.json")
        assert entry["status"] == "completed" and {r["sku"] for r in entry["rows"]} == cohort
        for row in entry["rows"]:
            assert digest(folder / f"{row['sku']}.png") == row["sha256"]
    return len(cohort) * len(sources)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--extended", action="store_true")
    args = parser.parse_args()
    manifest = ROOT / "data/catalog-v02/manifest.jsonl"
    root = ROOT / "sessions/v03"
    splits = examples(manifest)
    result = {"alignment_updates": alignment(root, splits)}
    if args.extended:
        result.update(video_rows=temporal(root, splits), preference_prompt_groups=reward(root),
                      sana_outputs=sana(root, splits), feedback_outputs=feedback(root),
                      alternative_clips=video_probes(root), matched_inference_outputs=modern_probes(root))
    print(json.dumps(result))


if __name__ == "__main__":
    main()
