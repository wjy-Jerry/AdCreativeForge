"""Build a deterministic archive of the verified trained adapters and score heads."""
from argparse import ArgumentParser
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo
import json

from adcreativeforge.io import digest


def zip_write(archive, name, payload):
    info = ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0))
    info.compress_type = ZIP_DEFLATED
    archive.writestr(info, payload)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    names = (
        *[f"alignment/{arm}/{state}.safetensors" for arm in ("head", "hard", "lora", "fusion", "transfer")
          for state in ("selected", "last")],
        *[f"reward/{arm}/selected.safetensors" for arm in ("image_only", "multimodal")],
        *[f"sana/{arm}/pytorch_lora_weights.safetensors" for arm in ("r4", "r8", "high_lr", "short", "less_data", "cross_only")],
    )
    paths = [(name, args.run / name) for name in names]
    index = {name: digest(path) for name, path in paths}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(args.output, "x") as archive:
        for name, path in paths:
            zip_write(archive, f"sessions/v03/{name}", path.read_bytes())
        zip_write(archive, "weights-sha256.json", (json.dumps(index, indent=2) + "\n").encode("utf-8"))
    with ZipFile(args.output) as verifier:
        if verifier.testzip():
            raise ValueError("Archive CRC verification failed")
    print(f"{digest(args.output)}  {args.output.name}")


if __name__ == "__main__":
    main()
