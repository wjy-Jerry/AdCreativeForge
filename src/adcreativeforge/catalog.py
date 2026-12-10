"""Stratified ABO catalog split with cross-release contamination checks."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import gzip
from pathlib import Path
import re
import tarfile
from urllib.parse import quote

from PIL import Image, ImageOps

from .data import BASE, COLORS, IMAGES, LICENSE, LISTINGS, fetch, field, group_products, load_listings, validate_manifest
from .io import digest, read_rows, stable_id, write_json, write_rows

TYPES = {
    "SHOES": "shoe",
    "CELLULAR_PHONE_CASE": "phone case",
    "HANDBAG": "handbag",
    "CHAIR": "chair",
}
COUNTS = {"train": 36, "val": 8, "test": 16}
DISTANCE = 4


def pixel_hash(image):
    pixels = image.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
    values = list(pixels.getdata())
    bits = 0
    for row in range(8):
        for col in range(8):
            i = row * 9 + col
            bits = (bits << 1) | (values[i] > values[i + 1])
    return bits


def fingerprints(image):
    return pixel_hash(image), pixel_hash(ImageOps.mirror(image))


def near_duplicate(bits, prior, threshold=DISTANCE):
    return any((value ^ existing).bit_count() <= threshold for value in bits for existing in prior)


def verify_catalog(manifest, historical=None, strict_pixels=False):
    manifest = Path(manifest)
    rows = read_rows(manifest)
    validate_manifest(rows)
    prior = []
    historical_groups = set()
    if historical:
        for item in read_rows(historical):
            historical_groups.add(item["product_group"])
            for view in item["views"]:
                with Image.open(Path(historical).parent / view["path"]) as image:
                    prior.extend(fingerprints(image))
    seen = set()
    products = set()
    counts = Counter()
    for row in rows:
        if row["product_group"] in products or row["product_group"] in historical_groups:
            raise ValueError(f"Repeated product group: {row['product_group']}")
        counts[(row["split"], row["facts"]["category"])] += 1
        products.add(row["product_group"])
        product_hashes = []
        for view in row["views"]:
            path = manifest.parent / view["path"]
            if digest(path) != view["sha256"] or view["sha256"] in seen:
                raise ValueError(f"Invalid or duplicate image: {path}")
            bits = tuple(int(value, 16) for value in view["dhash"])
            if len(bits) != 2 or any(not 0 <= part < 2**64 for part in bits):
                raise ValueError(f"Invalid frozen fingerprint: {path}")
            if strict_pixels:
                with Image.open(path) as image:
                    if bits != fingerprints(image):
                        raise ValueError(f"Fingerprint mismatch: {path}")
            if near_duplicate(bits, prior) or near_duplicate(bits, product_hashes):
                raise ValueError(f"Near duplicate: {path}")
            seen.add(view["sha256"])
            product_hashes.extend(bits)
        prior.extend(product_hashes)
    expected = {(split, category): total for split, total in COUNTS.items() for category in TYPES.values()}
    if dict(counts) != expected:
        raise ValueError(f"Unexpected split counts: {counts}")
    return len(rows), len(seen)


def build(output, cache, historical, seed=2718):
    output, cache, historical = map(Path, (output, cache, historical))
    if (output / "manifest.jsonl").exists():
        raise FileExistsError("Catalog manifest is already frozen")
    (output / "images").mkdir(parents=True, exist_ok=True)
    index, listings = cache / "images.csv.gz", cache / "abo-listings.tar"
    fetch(IMAGES, index)
    fetch(LISTINGS, listings)
    with gzip.open(index, "rt", encoding="utf-8", newline="") as stream:
        paths = {r["image_id"]: r["path"].removeprefix("images/small/") for r in csv.DictReader(stream)}
    listing_rows = list(load_listings(listings))
    group_by_item = group_products(listing_rows)
    history = read_rows(historical)
    blocked = {group_by_item[r["product_id"]] for r in history}
    old_bits = []
    for row in history:
        for view in row["views"]:
            with Image.open(historical.parent / view["path"]) as image:
                old_bits.extend(fingerprints(image))
    categories = {category: {} for category in TYPES}
    for row in listing_rows:
        category = field(row, "product_type")
        title = field(row, "item_name", english=True)
        color = field(row, "color", english=True).casefold()
        main = row.get("main_image_id")
        group = group_by_item[row["item_id"]]
        if category not in TYPES or group in blocked or not title or color not in COLORS or main not in paths:
            continue
        views = sorted({i for i in row.get("other_image_id", []) if i in paths and i != main})
        if not views:
            continue
        display = TYPES[category]
        candidate = {
            "product_id": row["item_id"], "product_group": group, "title": title,
            "facts": {"category": display, "color": color},
            "caption": f"Catalog photograph of a {color} {display} on a white background.",
            "attribution": "Amazon.com (Amazon Berkeley Objects)", "license": LICENSE,
            "category_code": category, "sources": [main, *views[:4]],
        }
        previous = categories[category].get(group)
        if previous is None or candidate["product_id"] < previous["product_id"]:
            categories[category][group] = candidate

    def retrieve(image_id):
        if not re.fullmatch(r"[\w+\-]+", image_id, re.ASCII):
            raise ValueError(f"Unexpected image identifier: {image_id}")
        url = BASE + "images/small/" + quote(paths[image_id], safe="/")
        source = cache / "images" / (image_id + ".jpg")
        fetch(url, source)
        with Image.open(source) as image:
            rgb = ImageOps.exif_transpose(image).convert("RGB")
        return image_id, rgb, url, digest(source)

    def views_for(row):
        return [(retrieve(image_id)) for image_id in row["sources"]]

    accepted = []
    rejected = Counter()
    known = old_bits[:]
    for category, options in categories.items():
        ordered = sorted(options.values(), key=lambda r: stable_id(seed, "candidate", r["product_group"]))
        selected = []
        with ThreadPoolExecutor(max_workers=16) as pool:
            for offset in range(0, len(ordered), 24):
                portion = ordered[offset:offset + 24]
                for row, views in zip(portion, pool.map(views_for, portion)):
                    if row["product_group"] in blocked:
                        continue
                    main = views[0]
                    first = fingerprints(main[1])
                    if near_duplicate(first, known):
                        rejected[category, "primary duplicate"] += 1
                        continue
                    alternate = next((v for v in views[1:] if not near_duplicate(fingerprints(v[1]), known + list(first))), None)
                    if alternate is None:
                        rejected[category, "alternate duplicate"] += 1
                        continue
                    row = {k: v for k, v in row.items() if k != "sources"}
                    row["views"] = []
                    for image_id, image, url, original_sha256 in (main, alternate):
                        bits = fingerprints(image)
                        known.extend(bits)
                        target = Path("images") / (image_id + ".png")
                        image.save(output / target)
                        row["views"].append({
                            "path": target.as_posix(), "url": url, "original_sha256": original_sha256,
                            "sha256": digest(output / target), "dhash": [f"{bits[0]:016x}", f"{bits[1]:016x}"],
                        })
                    selected.append(row)
                    blocked.add(row["product_group"])
                    if len(selected) == sum(COUNTS.values()):
                        break
                print(category, len(selected), "accepted", flush=True)
                if len(selected) == sum(COUNTS.values()):
                    break
        if len(selected) < sum(COUNTS.values()):
            raise ValueError(f"Only {len(selected)} cleaned products in {category}")
        ordered = sorted(selected, key=lambda r: stable_id(seed, "split", r["product_group"]))
        start = 0
        for split, size in COUNTS.items():
            accepted.extend(dict(row, split=split) for row in ordered[start:start + size])
            start += size

    accepted.sort(key=lambda row: stable_id(seed, "manifest", row["product_id"]))
    temporary = output / "manifest.staged.jsonl"
    write_rows(temporary, accepted)
    verify_catalog(temporary, historical, strict_pixels=True)
    temporary.replace(output / "manifest.jsonl")
    write_json(output / "provenance.json", {
        "seed": seed, "per_category": COUNTS, "categories": TYPES,
        "license": LICENSE, "historical_manifest_sha256": digest(historical),
        "listings": {"url": LISTINGS, "sha256": digest(listings)},
        "images_metadata": {"url": IMAGES, "sha256": digest(index)},
        "dhash_hamming_threshold": DISTANCE,
        "rejections": {f"{category}/{reason}": n for (category, reason), n in sorted(rejected.items())},
    })
    with tarfile.open(listings) as archive:
        (output / "LICENSE-CC-BY-4.0.txt").write_bytes(archive.extractfile("LICENSE-CC-BY-4.0.txt").read())
    return accepted


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--historical", required=True, type=Path)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--strict-pixels", action="store_true")
    options = parser.parse_args()
    if options.verify:
        print(verify_catalog(options.output / "manifest.jsonl", options.historical, options.strict_pixels))
    else:
        if options.cache is None:
            parser.error("--cache is required when building the catalog")
        rows = build(options.output, options.cache, options.historical)
        print(f"Froze {len(rows)} products")


if __name__ == "__main__":
    main()
