"""Download pinned upstream weights without retrieving duplicate checkpoint variants."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--only", nargs="+")
    parser.add_argument("--lock", type=Path)
    args = parser.parse_args()
    from huggingface_hub import snapshot_download

    config = args.lock or Path(__file__).resolve().parents[1] / "configs" / "models.json"
    models = json.loads(config.read_text(encoding="utf-8"))

    def fetch(name):
        item = models[name]
        dest = args.destination / item.get("directory", name)
        snapshot_download(item["id"], revision=item["revision"], allow_patterns=item["files"],
                          local_dir=dest, max_workers=4, repo_type=item.get("repo_type"))
        missing = [file for file in item["files"] if not (dest / file).is_file()]
        if missing:
            raise RuntimeError(f"Files absent from pinned snapshot {name}: {missing}")
        (dest / "revision.txt").write_text(item["revision"] + "\n", encoding="ascii")

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(fetch, args.only or [
            name for name, item in models.items() if item.get("default", name != "svd")
        ]))


if __name__ == "__main__":
    main()
