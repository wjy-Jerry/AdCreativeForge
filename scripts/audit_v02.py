"""Audit the source release and retain measurable v0.2 provenance."""
from argparse import ArgumentParser
from pathlib import Path
import json
import subprocess
from zipfile import ZipFile

from adcreativeforge.io import digest, read_rows, write_json


def main():
    from safetensors import safe_open

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--optimizer-archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    original = "130179a24a44bfc058945da9bd41717d253f93e6"
    old = root / "sessions/v02"
    ref = subprocess.check_output(["git", "rev-list", "-n", "1", "v0.2.0-rc.1"], cwd=root, text=True).strip()
    if ref != original:
        raise ValueError("Unexpected v0.2 release commit")
    subprocess.run(["git", "diff", "--exit-code", original, "--", "sessions/v02", "data/catalog-v02", "data/processed"],
                   cwd=root, check=True)
    summary = subprocess.check_output(["python", "scripts/verify_v02.py", "--extended"], cwd=root, text=True)
    weights = {}
    for p in sorted((old / "train").glob("checkpoint-*/pytorch_lora_weights.safetensors")):
        with safe_open(p, framework="np") as tensors:
            names = list(tensors.keys())
            n = sum(tensors.get_tensor(key).size for key in names)
        weights[p.parent.name] = {"sha256": digest(p), "tensors": len(names), "elements": n}
    with ZipFile(args.optimizer_archive) as archive:
        if archive.testzip():
            raise ValueError("Corrupt optimizer archive")
        state_members = sorted(name for name in archive.namelist() if name.endswith("/state.pt"))
    archive_sha = digest(args.optimizer_archive)
    if archive_sha != "a3e0c3ac1f81c496e3c1d79929830b10b587a5af6d33dcca8b33dd9cec310d60":
        raise ValueError("Optimizer attachment does not match the historical release")
    videos = {}
    for name in ("svd", "animatediff"):
        measure = json.loads((old / "probes" / name / "measurement.json").read_text(encoding="utf-8"))
        videos[name] = [{k: row[k] for k in ("category", "mean_source_cosine", "mean_adjacent_cosine", "seconds")} for row in measure["rows"]]
    failures = {"safety_filtered_candidates": [r["id"] for r in read_rows(old / "test/candidates.jsonl") if r["safety_flagged"]],
                "attempt_dirs": sorted(path.name for path in (old / "attempts").iterdir()),
                "svd_and_animatediff": videos}
    write_json(args.output, {"release_commit": ref, "byte_preserved_v02_evidence": True, "checks": json.loads(summary),
        "weights": weights, "optimizer_archive_sha256": archive_sha, "optimizer_states": state_members,
        "failures": failures, "reports": {name: digest(root / "docs" / name) for name in ("V02_EXPERIMENTS.md", "V02_ACCEPTANCE.md")}})


if __name__ == "__main__":
    main()
