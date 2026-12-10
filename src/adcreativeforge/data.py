"""Prepare an attributed subset of ABO with group-disjoint partitions."""
import csv
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
from pathlib import Path
import shutil
import tarfile
from urllib.parse import quote
from urllib.request import Request, urlopen

from PIL import Image, ImageOps

from .io import digest, stable_id, write_json, write_rows

BASE = "https://amazon-berkeley-objects.s3.amazonaws.com/"
LISTINGS = BASE + "archives/abo-listings.tar"
IMAGES = BASE + "images/metadata/images.csv.gz"
LICENSE = "https://creativecommons.org/licenses/by/4.0/"
CATEGORIES = {
    "WATER_BOTTLE": "water bottle",
    "MUG": "mug",
    "DRINKING_CUP": "drinking cup",
    "THERMOS": "insulated flask",
}
COLORS = {
    "black", "white", "blue", "green", "red", "pink", "purple",
    "gray", "grey", "orange", "yellow", "silver", "clear", "brown", "beige",
}


def fetch(url, path):
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".download")
    for attempt in range(3):
        try:
            with urlopen(Request(url, headers={"User-Agent": "AdCreativeForge/0.1"}), timeout=60) as r:
                with temp.open("wb") as stream:
                    shutil.copyfileobj(r, stream, 1024 * 1024)
            temp.replace(path)
            return
        except (OSError, TimeoutError):
            if attempt == 2:
                raise


def field(row, key, english=False):
    for entry in row.get(key, []):
        if not english or entry.get("language_tag", "").startswith("en"):
            value = entry.get("value", "")
            if isinstance(value, str) and value.strip():
                return value.strip()
    return ""


def load_listings(path):
    with tarfile.open(path) as archive:
        for name in sorted(archive.getnames()):
            if name.startswith("listings/metadata/") and name.endswith(".json.gz"):
                with gzip.GzipFile(fileobj=archive.extractfile(name)) as stream:
                    yield from (json.loads(line) for line in stream)


def group_products(listings):
    parent = {}

    def root(key):
        parent.setdefault(key, key)
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    for row in listings:
        item = root("sku:" + row["item_id"])
        image_ids = [row.get("main_image_id"), *row.get("other_image_id", [])]
        aliases = ["img:" + value for value in image_ids if value]
        brand = field(row, "brand").casefold()
        model = field(row, "model_number").casefold()
        if brand and model:
            aliases.append("model:" + brand + "|" + model)
        for alias in aliases:
            other = root(alias)
            item = root(item)
            parent[max(item, other)] = min(item, other)
    return {row["item_id"]: root("sku:" + row["item_id"]) for row in listings}


def letterbox(image, size, color="white"):
    image = ImageOps.exif_transpose(image).convert("RGB")
    return ImageOps.pad(image, (size, size), method=Image.Resampling.LANCZOS, color=color)


def select_products(listings, image_paths, counts, seed):
    groups = group_products(listings)
    eligible = {}
    for listing in listings:
        category = CATEGORIES.get(field(listing, "product_type"))
        title = field(listing, "item_name", english=True)
        color = field(listing, "color", english=True).casefold()
        main = listing.get("main_image_id")
        if not (category and title and color in COLORS and main in image_paths):
            continue
        item = listing["item_id"]
        group = groups[item]
        views = sorted({i for i in listing.get("other_image_id", []) if i in image_paths and i != main})
        if not views:
            continue
        row = {
            "product_id": item, "product_group": group,
            "title": title, "facts": {"category": category, "color": color},
            "caption": f"Studio product photograph of a {color} {category}, isolated on a white background.",
            "source_ids": [main, views[0]],
        }
        if group not in eligible or item < eligible[group]["product_id"]:
            eligible[group] = row
    ordered = sorted(eligible.values(), key=lambda row: stable_id(seed, row["product_group"]))
    if len(ordered) < sum(counts.values()):
        raise ValueError(f"Only {len(ordered)} eligible independent groups")
    offset = 0
    for split, count in counts.items():
        for row in ordered[offset:offset + count]:
            yield dict(row, split=split)
        offset += count


def prepare(out, cache, train, val, test, seed):
    out, cache = Path(out), Path(cache)
    if min(train, val, test) < 1:
        raise ValueError("Every split requires at least one product")
    out.mkdir(parents=True, exist_ok=True)
    (out / "images").mkdir(exist_ok=True)
    listings_path = cache / "abo-listings.tar"
    image_index = cache / "images.csv.gz"
    fetch(LISTINGS, listings_path)
    fetch(IMAGES, image_index)
    with gzip.open(image_index, "rt", encoding="utf-8", newline="") as stream:
        image_paths = {row["image_id"]: row["path"] for row in csv.DictReader(stream)}
    counts = {"train": train, "val": val, "test": test}
    rows = list(select_products(list(load_listings(listings_path)), image_paths, counts, seed))

    def materialize(row):
        row["license"] = LICENSE
        row["attribution"] = "Amazon.com (Amazon Berkeley Objects)"
        row["views"] = []
        for image_id in row.pop("source_ids"):
            relative_path = image_paths[image_id].removeprefix("images/small/")
            url = BASE + "images/small/" + quote(relative_path, safe="/")
            source = cache / "images" / (image_id + ".jpg")
            fetch(url, source)
            image_path = Path("images") / (image_id + ".png")
            with Image.open(source) as image:
                ImageOps.exif_transpose(image).convert("RGB").save(out / image_path)
            row["views"].append({
                "path": image_path.as_posix(), "sha256": digest(out / image_path),
                "original_sha256": digest(source), "url": url,
            })
        return row

    with ThreadPoolExecutor(max_workers=10) as pool:
        rows = list(pool.map(materialize, rows))
    validate_manifest(rows)
    write_rows(out / "manifest.jsonl", rows)
    write_json(out / "provenance.json", {
        "seed": seed, "products": counts, "license": LICENSE,
        "listings": {"url": LISTINGS, "sha256": digest(listings_path)},
        "image_index": {"url": IMAGES, "sha256": digest(image_index)},
    })
    with tarfile.open(listings_path) as archive:
        license_text = archive.extractfile("LICENSE-CC-BY-4.0.txt").read()
    (out / "LICENSE-CC-BY-4.0.txt").write_bytes(license_text)
    return rows


def validate_manifest(rows):
    membership = {}
    for row in rows:
        if row["split"] not in {"train", "val", "test"} or len(row["views"]) < 2:
            raise ValueError(f"Invalid split or missing distinct views for {row['product_id']}")
        hashes = [view["sha256"] for view in row["views"]]
        if len(set(hashes)) != len(hashes):
            raise ValueError(f"Duplicate image views for {row['product_id']}")
        keys = [("sku", row["product_id"]), ("group", row["product_group"])]
        keys.extend(("image", sha) for sha in hashes)
        for key in keys:
            previous = membership.setdefault(key, row["split"])
            if previous != row["split"]:
                raise ValueError(f"Split leakage: {key}")
    if set(membership.values()) != {"train", "val", "test"}:
        raise ValueError("Expected nonempty train, validation and test splits")
