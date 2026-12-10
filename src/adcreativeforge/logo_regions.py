"""Measure marked graphic and wordmark region fidelity where annotations exist."""
from argparse import ArgumentParser
from pathlib import Path

from PIL import Image, ImageChops, ImageStat

from .io import digest, read_rows, write_rows


def compare(source, candidate, bounds):
    if source.size != candidate.size:
        raise ValueError("Images must share the annotated coordinate system")
    if len(bounds) != 4:
        raise ValueError("Expected normalized left, top, right, bottom")
    x1, y1, x2, y2 = bounds
    if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
        raise ValueError("Invalid normalized logo region")
    w, h = source.size
    box = (round(x1*w), round(y1*h), round(x2*w), round(y2*h))
    diff = ImageChops.difference(source.crop(box).convert("RGB"), candidate.crop(box).convert("RGB"))
    if not diff.width or not diff.height:
        raise ValueError("Logo region collapsed to zero pixels")
    total = diff.width * diff.height
    exact = sum(r == g == b == 0 for r, g, b in diff.getdata()) / total
    return {"pixel_count": total, "exact_rgb_fraction": exact,
            "normalized_rgb_mae": sum(ImageStat.Stat(diff).mean) / (3 * 255)}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    by_sku = {row["sku"]: row for row in read_rows(args.annotations)}
    report = []
    for row in read_rows(args.candidates):
        annotation = by_sku.get(row["sku"])
        if not annotation or row.get("flagged"):
            continue
        source = args.annotations.parent / annotation["source"]
        target = args.candidates.parent / row["image"]
        if digest(source) != annotation["source_sha256"]:
            raise ValueError("Region was defined against different source bytes")
        with Image.open(source) as src, Image.open(target) as generated:
            for region in annotation["regions"]:
                if region["kind"] not in {"graphic", "wordmark"}:
                    raise ValueError("Expected graphic or wordmark tag")
                report.append({"sku": row["sku"], "candidate": row["id"], "region": region["label"],
                               "kind": region["kind"], **compare(src, generated, region["box"])})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_rows(args.output, report)


if __name__ == "__main__":
    main()
