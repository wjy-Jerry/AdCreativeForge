"""Blinded preference collection, inter-rater agreement and grouped pairwise ranking."""
import argparse
from collections import Counter, defaultdict
import csv
import html
from itertools import combinations
from pathlib import Path
import random
import shutil
import statistics

from .io import read_rows, stable_id, write_json, write_rows
from .metrics import bootstrap

FEATURES = ("clip", "background", "local_texture", "shape_patch_iou", "lab_median_distance")
LABELS = {"left", "right", "tie"}


def pack(score_file, image_root, manifest, output, seed=931):
    image_root, manifest, output = map(Path, (image_root, manifest, output))
    manifest_rows = {r["product_id"]: r for r in read_rows(manifest)}
    scored = [r for r in read_rows(score_file) if not r["safety_flagged"]]
    grouped = defaultdict(list)
    for row in scored:
        grouped[row["product_id"]].append(row)
    products = defaultdict(list)
    for sku, rows in grouped.items():
        products[manifest_rows[sku]["facts"]["category"]].append(sku)
    selected = [
        sku for category in sorted(products)
        for sku in sorted(products[category], key=lambda sku: stable_id(seed, "packet", sku))[:2]
    ]
    rng = random.Random(seed)
    pairs = []
    for sku in selected:
        options = sorted(grouped[sku], key=lambda r: r["arm"]["name"])
        base = next((r for r in options if r["arm"]["name"] == "base"), None)
        comparisons = [(base, row) for row in options if row is not base] if base else list(combinations(options, 2))[:6]
        for left, right in comparisons:
            if rng.random() < 0.5:
                left, right = right, left
            pairs.append((sku, left, right))
    rng.shuffle(pairs)
    packet = output / "packet"
    packet.mkdir(parents=True, exist_ok=True)
    index = []
    cards = []
    with (packet / "ratings-template.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["pair_id", "reviewer", "identity", "creative", "overall", "reason"])
        for sku, left, right in pairs:
            token = stable_id(seed, "review", sku, left["id"], right["id"])[:12]
            ref_file = manifest.parent / manifest_rows[sku]["views"][1]["path"]
            for label, source in [("ref", ref_file), ("left", image_root / left["image"]), ("right", image_root / right["image"])]:
                shutil.copyfile(source, packet / f"{token}-{label}.png")
            index.append({"pair_id": token, "product_id": sku, "left": left["id"], "right": right["id"]})
            facts = " ".join(manifest_rows[sku]["facts"][key] for key in ("color", "category"))
            figures = "".join(
                f'<figure><img src="{token}-{suffix}.png" alt="{label}"><figcaption>{label}</figcaption></figure>'
                for suffix, label in (("ref", "Reference"), ("left", "Left"), ("right", "Right"))
            )
            cards.append(f"<section><h2>{token}</h2><p>{html.escape(facts)} on a warm stone retail backdrop.</p>{figures}</section>")
            writer.writerow([token, "", "", "", "", ""])
    write_rows(output / "private-key.jsonl", index)
    (packet / "index.html").write_text(
        '<!DOCTYPE html><html lang="en"><meta charset="utf-8"><title>Creative preference review</title>'
        '<style>body{font:16px system-ui;max-width:1040px;margin:24px auto;padding:16px}'
        'section{border-top:1px solid #bbb}figure{display:inline-block;width:29%;margin:8px}img{width:100%;height:auto}</style>'
        '<h1>Creative preference review</h1><p>Use left, right or tie for product identity, creative quality '
        'and overall preference. Judge identity against the reference and creative quality against the brief. '
        'Record the strongest defect independently before sharing ratings.</p><a href="ratings-template.csv">Ratings CSV</a>'
        + "".join(cards) + '<p>Reference images by Amazon.com, Amazon Berkeley Objects, CC BY 4.0. '
        'Display derivatives use normalized orientation and format.</p></html>', encoding="utf-8",
    )
    return len(index)


def kappa(left, right):
    if not left:
        return None
    observed = sum(a == b for a, b in zip(left, right)) / len(left)
    la, lb = Counter(left), Counter(right)
    expected = sum(la[key] * lb[key] for key in LABELS) / len(left)**2
    return (observed - expected) / (1 - expected) if expected < 1 else None


def import_votes(key_file, ratings_file, output):
    key = {r["pair_id"]: r for r in read_rows(key_file)}
    votes = defaultdict(dict)
    with Path(ratings_file).open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            pair, reviewer = row["pair_id"], row["reviewer"].strip()
            if not reviewer and not any(row.get(dimension) for dimension in ("identity", "creative", "overall")):
                continue
            if pair not in key or not reviewer or reviewer in votes[pair]:
                raise ValueError(f"Unknown or duplicated review: {pair}")
            votes[pair][reviewer] = {key: row[key].strip().lower() for key in ("identity", "creative", "overall")}
            if set(votes[pair][reviewer].values()) - LABELS:
                raise ValueError(f"Invalid preference labels for {pair}")
    reviewers = sorted({reviewer for pair in votes.values() for reviewer in pair})
    if len(reviewers) < 2:
        raise ValueError("At least two independent assessors are required")
    agreement = []
    for a, b in combinations(reviewers, 2):
        shared = [r for r in votes.values() if a in r and b in r]
        for dimension in ("identity", "creative", "overall"):
            left = [r[a][dimension] for r in shared]
            right = [r[b][dimension] for r in shared]
            agreement.append({"reviewer_pair": [a, b], "dimension": dimension, "n": len(shared),
                              "kappa": kappa(left, right)})
    preferences = []
    for pair, people in sorted(votes.items()):
        counts = Counter(r["overall"] for r in people.values())
        top, n = counts.most_common(1)[0]
        if top == "tie" or n < 2 or n <= len(people) / 2:
            continue
        row = key[pair]
        preferences.append({"product_id": row["product_id"], "winner": row[top],
                            "loser": row["left" if top == "right" else "right"],
                            "provenance": "human", "agreement_votes": n, "reviewers": len(people)})
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    write_rows(output / "preferences.jsonl", preferences)
    write_json(output / "agreement.json", {"reviewers": len(reviewers), "pairs": len(votes),
                                           "consensus_pairs": len(preferences), "agreement": agreement})
    return preferences


def feature_vector(row):
    values = [row[k] for k in FEATURES]
    values[-1] = -values[-1] / 100
    return values


def fit(rows, preferences):
    import numpy as np

    lookup = {row["id"]: row for row in rows if not row["safety_flagged"]}
    if len(preferences) < 2:
        raise ValueError("At least two usable preference pairs are needed")
    if len({pair["provenance"] for pair in preferences}) != 1:
        raise ValueError("Keep human and proxy training separate")
    features = np.asarray([feature_vector(r) for r in lookup.values()], dtype=float)
    mean = features.mean(axis=0)
    std = np.maximum(features.std(axis=0), 1e-6)
    deltas = []
    for pair in preferences:
        a, b = lookup[pair["winner"]], lookup[pair["loser"]]
        if a["product_id"] != pair["product_id"] or b["product_id"] != pair["product_id"] or a["id"] == b["id"]:
            raise ValueError("Preference pair crosses product groups")
        deltas.append((np.asarray(feature_vector(a)) - np.asarray(feature_vector(b))) / std)
    deltas = np.stack(deltas)
    weights = np.zeros(len(FEATURES))
    for _ in range(400):
        logits = np.clip(deltas @ weights, -60, 60)
        gradient = -(deltas / (1 + np.exp(logits))[:, None]).mean(axis=0) + 0.1 * weights
        weights -= 0.05 * gradient
    return {
        "features": FEATURES, "mean": mean.tolist(), "std": std.tolist(), "weights": weights.tolist(),
        "provenance": preferences[0]["provenance"], "pairs": len(preferences),
        "products": sorted({pair["product_id"] for pair in preferences}),
    }


def predict(model, row):
    return sum(w * (value - mean) / scale for w, value, mean, scale in
               zip(model["weights"], feature_vector(row), model["mean"], model["std"]))


def feasible(rows):
    grouped = defaultdict(list)
    for row in rows:
        if not row["safety_flagged"]:
            grouped[row["product_id"]].append(row)
    return grouped


def proxy_pairs(rows):
    pairs = []
    for sku, options in feasible(rows).items():
        for a, b in combinations(options, 2):
            if abs(a["dino"] - b["dino"]) < 0.03:
                continue
            if a["dino"] < b["dino"]:
                a, b = b, a
            pairs.append({"product_id": sku, "winner": a["id"], "loser": b["id"],
                          "provenance": "exploratory_dino_proxy"})
    return pairs


def fixed_features(row):
    clip, background, texture, shape, color = feature_vector(row)
    return 0.3 * clip + 0.15 * background + 0.35 * texture + 0.15 * shape + 0.05 * color


def proxy_study(validation, test, output):
    val, test = read_rows(validation), read_rows(test)
    if {r["product_id"] for r in val} & {r["product_id"] for r in test}:
        raise ValueError("Validation ranker inputs overlap its test products")
    proxy = fit(val, proxy_pairs(val))
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "proxy-model.json", proxy)
    rows = []
    for sku, options in sorted(feasible(test).items()):
        ordered = sorted(options, key=lambda r: (r["arm"]["name"] != "base", stable_id(2377, sku, r["id"])))
        if len(ordered) != 7:
            continue
        for budget in (1, 2, 4, 7):
            pool = ordered[:budget]
            methods = {
                "first": pool[0], "fixed_features": max(pool, key=fixed_features),
                "proxy_learned": max(pool, key=lambda r: predict(proxy, r)),
                "dino_oracle": max(pool, key=lambda r: r["dino"]),
            }
            for method, winner in methods.items():
                rows.append({"product_id": sku, "budget": budget, "method": method,
                             "id": winner["id"], "dino": winner["dino"], "clip": winner["clip"],
                             "background": winner["background"], "preregistered_proxy_target": "dino"})
    results = {}
    for budget in (1, 2, 4, 7):
        subset = [r for r in rows if r["budget"] == budget]
        baseline = {r["product_id"]: r["dino"] for r in subset if r["method"] == "first"}
        fixed = {r["product_id"]: r["dino"] for r in subset if r["method"] == "fixed_features"}
        results[budget] = {}
        for method in ("first", "fixed_features", "proxy_learned", "dino_oracle"):
            methods = [r for r in subset if r["method"] == method]
            changes = [r["dino"] - baseline[r["product_id"]] for r in methods]
            if changes:
                results[budget][method] = {
                    "n": len(changes), "dino": statistics.mean(r["dino"] for r in methods),
                    "clip": statistics.mean(r["clip"] for r in methods),
                    "dino_delta": statistics.mean(changes), "ci95": bootstrap(changes, 691, 2000),
                }
                if method == "proxy_learned":
                    paired = [r["dino"] - fixed[r["product_id"]] for r in methods]
                    results[budget][method]["paired_vs_fixed"] = {
                        "dino_delta": statistics.mean(paired), "ci95": bootstrap(paired, 691, 2000),
                    }
    write_rows(out / "selections.jsonl", rows)
    write_json(out / "summary.json", {"status": "exploratory_proxy_only", "best_of_n": results})


def human_study(validation, test, training_pairs, test_pairs, output):
    val, test = read_rows(validation), read_rows(test)
    if {r["product_id"] for r in val} & {r["product_id"] for r in test}:
        raise ValueError("Human ranker evaluation needs separate product groups")
    labels = read_rows(training_pairs)
    holdout = read_rows(test_pairs)
    if not holdout or any(pair["provenance"] != "human" for pair in labels + holdout):
        raise ValueError("Human analysis requires independent human preference pairs")
    model = fit(val, labels)
    lookup = {r["id"]: r for r in test if not r["safety_flagged"]}
    by_sku = defaultdict(list)
    for pair in holdout:
        a, b = lookup[pair["winner"]], lookup[pair["loser"]]
        if a["product_id"] != pair["product_id"] or b["product_id"] != pair["product_id"]:
            raise ValueError("Invalid held-out preference pair")
        by_sku[pair["product_id"]].append((
            float(predict(model, a) > predict(model, b)), float(fixed_features(a) > fixed_features(b)),
        ))
    products = [[statistics.mean(x[i] for x in pairs) for i in (0, 1)] for pairs in by_sku.values()]
    deltas = [a - b for a, b in products]
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "human-model.json", model)
    write_json(output / "holdout.json", {"products": len(products), "pairs": len(holdout),
                                         "learned_accuracy": statistics.mean(a for a, _ in products),
                                         "fixed_accuracy": statistics.mean(b for _, b in products),
                                         "delta_ci95": bootstrap(deltas, 691, 2000)})


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    p = cli.add_subparsers(dest="command", required=True)
    for cmd, fields in {
        "pack": ("scores", "images", "manifest", "output"),
        "import": ("key", "ratings", "output"),
        "proxy": ("validation", "test", "output"),
        "human": ("validation", "test", "training-pairs", "test-pairs", "output"),
    }.items():
        parser = p.add_parser(cmd)
        for field in fields:
            parser.add_argument("--" + field, required=True)
    opt = cli.parse_args()
    if opt.command == "pack":
        print(pack(opt.scores, opt.images, opt.manifest, opt.output))
    elif opt.command == "import":
        print(len(import_votes(opt.key, opt.ratings, opt.output)))
    elif opt.command == "proxy":
        proxy_study(opt.validation, opt.test, opt.output)
    else:
        human_study(opt.validation, opt.test, opt.training_pairs, opt.test_pairs, opt.output)


if __name__ == "__main__":
    main()
