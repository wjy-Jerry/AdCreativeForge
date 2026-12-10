"""Prepare blinded batches and quantify agreement on external human ratings."""
import csv
import html
from pathlib import Path
import random
import shutil
import statistics

from .io import read_rows, stable_id, write_json, write_rows

DIMENSIONS = ("product_identity", "brief_alignment", "visual_quality", "text_integrity")
AUTO = {"product_identity": "dino", "brief_alignment": "clip", "text_integrity": "ocr_clean"}


def prepare_review(manifest, scores, output, total_products, seed, candidates_root=None):
    if total_products < 1:
        raise ValueError("Choose at least one product")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    products = {row["product_id"]: row for row in read_rows(manifest) if row["split"] == "test"}
    rows = [row for row in read_rows(scores) if row["score"] is not None and row["product_id"] in products]
    candidates = sorted({row["product_id"] for row in rows})
    rng = random.Random(seed)
    subset = set(rng.sample(candidates, min(total_products, len(candidates))))
    if not subset:
        raise ValueError("No eligible scored test images")
    first_seed = {p: min(row["seed"] for row in rows if row["product_id"] == p) for p in subset}
    selected = [row for row in rows if row["product_id"] in subset and row["seed"] == first_seed[row["product_id"]]]
    rng.shuffle(selected)
    mapping = []
    public_dir = output / "rater-packet"
    public_dir.mkdir(exist_ok=True)
    cards = []
    with (public_dir / "ratings-template.csv").open("w", newline="", encoding="utf-8") as stream:
        table = csv.writer(stream)
        table.writerow(["review_id", "rater", *DIMENSIONS, "notes"])
        for row in selected:
            blind = stable_id(seed, row["candidate_id"])[:12]
            product = products[row["product_id"]]
            mapping.append({
                "review_id": blind, "candidate_id": row["candidate_id"], "product_id": row["product_id"],
                "brief": row["metric_text"], "generated_image": row["image"],
                "alternate_product_view": product["views"][1]["path"],
            })
            table.writerow([blind, "", "", "", "", "", ""])
            if candidates_root:
                reference = product["views"][1]["path"]
                shutil.copyfile(Path(manifest).parent / reference, public_dir / (blind + "-reference.png"))
                shutil.copyfile(Path(candidates_root) / row["image"], public_dir / (blind + "-candidate.png"))
                cards.append(
                    f'<article><h2>{blind}</h2><p>{html.escape(row["metric_text"])}</p>'
                    f'<figure><img src="{blind}-reference.png" alt="Alternate catalog view">'
                    f'<figcaption>Alternate catalog view</figcaption></figure>'
                    f'<figure><img src="{blind}-candidate.png" alt="Generated candidate">'
                    f'<figcaption>Generated candidate</figcaption></figure></article>'
                )
    write_rows(output / "review-key.jsonl", mapping)
    if cards:
        (public_dir / "index.html").write_text(
            '<!doctype html><html lang="en"><meta charset="utf-8"><title>AdCreativeForge review</title>'
            '<style>body{font:16px system-ui;max-width:900px;margin:24px auto;padding:16px}'
            'article{border-top:1px solid #ccc;padding:12px 0}figure{display:inline-block;margin:8px 16px 8px 0}'
            'img{width:min(38vw,360px);height:auto}figcaption{padding:6px 0}</style>'
            '<h1>Product creative review</h1><p>Rate each review ID in the accompanying CSV. '
            'Use the four dimensions and scores from 1 to 5 in the review protocol.</p>'
            '<a href="ratings-template.csv">Ratings CSV</a>' + "".join(cards) +
            '<footer>Alternate catalog photos © Amazon.com, Amazon Berkeley Objects. '
            '<a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>. '
            'Orientation and format normalized.</footer></html>', encoding="utf-8",
        )
    return public_dir / "ratings-template.csv"


def ranks(values):
    order = sorted(range(len(values)), key=values.__getitem__)
    result = [0.0] * len(order)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        for index in order[start:end]:
            result[index] = (start + end - 1) / 2
        start = end
    return result


def rank_correlation(a, b):
    if len(a) < 3 or len(set(a)) < 2 or len(set(b)) < 2:
        return None
    return statistics.correlation(ranks(a), ranks(b))


def score_review(output, scores, ratings):
    output = Path(output)
    key = {r["review_id"]: r for r in read_rows(output / "review-key.jsonl")}
    auto = {r["candidate_id"]: r for r in read_rows(scores)}
    by_item = {}
    raters = set()
    seen = set()
    with Path(ratings).open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if not row.get("rater", "").strip():
                continue
            rater, blind = row["rater"].strip(), row["review_id"]
            if (rater, blind) in seen or blind not in key:
                raise ValueError(f"Unknown or duplicate rating: {rater}, {blind}")
            seen.add((rater, blind))
            ratings = {dim: int(row[dim]) for dim in DIMENSIONS}
            if any(not 1 <= value <= 5 for value in ratings.values()):
                raise ValueError("Ratings must be integers from 1 through 5")
            by_item.setdefault(blind, []).append(ratings)
            raters.add(rater)
    if len(raters) < 2:
        raise ValueError("Collect at least two independent raters")
    summary = {"raters": len(raters), "items_with_multiple_ratings": sum(len(r) >= 2 for r in by_item.values())}
    for dim, metric in AUTO.items():
        human, automatic = [], []
        for blind, votes in by_item.items():
            if len(votes) < 2:
                continue
            row = auto[key[blind]["candidate_id"]]
            value = (float(not row["ocr"]) if row["ocr"] is not None else None) if metric == "ocr_clean" else row[metric]
            if value is not None:
                human.append(statistics.mean(vote[dim] for vote in votes))
                automatic.append(value)
        summary[dim] = {"metric": metric, "n": len(human), "spearman": rank_correlation(human, automatic)}
    write_json(output / "human-validation.json", summary)
    return output / "human-validation.json"
