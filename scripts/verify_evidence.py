"""Verify link integrity of dataset files, outputs and paired experiment cells."""
from argparse import ArgumentParser
from itertools import product
import json
from pathlib import Path

from adcreativeforge.data import validate_manifest
from adcreativeforge.io import digest, read_rows


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--candidates", type=Path)
    parser.add_argument("--scores", type=Path)
    args = parser.parse_args()
    rows = read_rows(args.manifest)
    validate_manifest(rows)
    for row in rows:
        for view in row["views"]:
            if digest(args.manifest.parent / view["path"]) != view["sha256"]:
                raise ValueError(f"Data hash mismatch: {view['path']}")
    print(f"Verified {len(rows)} products and {sum(len(row['views']) for row in rows)} images")
    if args.candidates:
        candidates = read_rows(args.candidates)
        cells = {}
        eligible = {r["product_id"] for r in rows}
        for row in candidates:
            if row["product_id"] not in eligible or row["candidate_id"] in cells:
                raise ValueError(f"Invalid candidate identity: {row}")
            if digest(args.candidates.parent / row["image"]) != row["sha256"]:
                raise ValueError(f"Candidate hash mismatch: {row['image']}")
            cells[row["candidate_id"]] = row
        config = json.loads((args.candidates.parent / "benchmark_config.json").read_text(encoding="utf-8"))
        observed = {(r["product_id"], r["seed"], r["method"]) for r in candidates}
        expected = set(product(config["products"], config["config"]["seeds"], config["arms"]))
        if len(observed) != len(candidates) or observed != expected:
            raise ValueError("Missing or duplicate factorial cells")
        if args.scores:
            scores = read_rows(args.scores)
            if len(scores) != len(cells) or {r["candidate_id"] for r in scores} != set(cells):
                raise ValueError("Score set and candidate set differ")
            for row in scores:
                candidate = cells[row["candidate_id"]]
                if any(row[key] != candidate[key] for key in ("product_id", "seed", "method", "sha256")):
                    raise ValueError(f"Candidate and score metadata differ for {row['candidate_id']}")
        print(f"Verified {len(cells)} candidates")


if __name__ == "__main__":
    main()
