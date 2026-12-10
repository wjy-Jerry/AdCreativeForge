"""Fetch the pinned official SANA-Video probe snapshot and verify every weight."""
from argparse import ArgumentParser
from pathlib import Path
import json

from huggingface_hub import snapshot_download

from adcreativeforge.io import digest


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    model = json.loads(args.lock.read_text(encoding="utf-8-sig"))
    files = model["files"]
    snapshot_download(repo_id=model["id"], revision=model["revision"], local_dir=args.output,
                      allow_patterns=[item["path"] for item in files])
    for item in files:
        path = args.output / item["path"]
        if path.stat().st_size != item["size"] or (item["sha256"] and digest(path) != item["sha256"]):
            raise ValueError(f"Unexpected checkpoint file: {item['path']}")
    (args.output / "revision.txt").write_text(model["revision"] + "\n", encoding="ascii")


if __name__ == "__main__":
    main()
