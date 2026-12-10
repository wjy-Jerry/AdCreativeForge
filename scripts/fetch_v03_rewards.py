"""Verify and stage the pinned ImageRewardDB annotations and three image shards."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from shutil import copyfileobj
from urllib.request import Request, urlopen
import json

from adcreativeforge.io import digest


def fetch(root, config, name, sha):
    destination = root / Path(name).name
    if destination.exists() and digest(destination) == sha:
        return destination
    url = f"https://huggingface.co/datasets/{config['dataset']}/resolve/{config['revision']}/{name}"
    temp = destination.with_suffix(destination.suffix + ".part")
    for attempt in range(3):
        try:
            with urlopen(Request(url, headers={"User-Agent": "AdCreativeForge research reproducer"}), timeout=45) as response:
                with temp.open("wb") as stream:
                    copyfileobj(response, stream, 1024 * 1024)
            if digest(temp) != sha:
                raise ValueError(f"Source checksum differs for {name}")
            temp.replace(destination)
            print(name, destination.stat().st_size, flush=True)
            return destination
        except (OSError, ValueError):
            if attempt == 2:
                raise


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    args.output.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(3) as pool:
        jobs = [pool.submit(fetch, args.output, config, name, sha) for name, sha in config["files"].items()]
        for job in jobs:
            job.result()


if __name__ == "__main__":
    main()
