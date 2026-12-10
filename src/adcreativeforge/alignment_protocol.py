"""Data and ranking rules for the catalog alignment experiment."""
from collections import defaultdict
from pathlib import Path
import random
import statistics
import unicodedata

from .io import digest, read_rows


def examples(manifest):
    groups = defaultdict(list)
    sku_keys, photos = set(), set()
    for row in read_rows(manifest):
        sku = row["product_id"]
        group = row["product_group"]
        if sku in sku_keys or group in sku_keys:
            raise ValueError("Repeated product or identity group")
        sku_keys.update((sku, group))
        for view in row["views"]:
            path = Path(manifest).parent / view["path"]
            if view["sha256"] in photos or digest(path) != view["sha256"]:
                raise ValueError("Repeated image or incorrect digest")
            photos.add(view["sha256"])
        groups[row["split"]].append(row)
    if set(groups) != {"train", "val", "test"}:
        raise ValueError("Incomplete split manifest")
    return groups


def normalized(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def description(row):
    facts = row["facts"]
    return f"Product photo of {facts['color']} {facts['category']}. {row['title'].strip()}"


def relevance_keys(rows):
    """Catalog descriptions that resolve to the same text are jointly relevant."""
    identities = {}
    return [identities.setdefault(normalized(description(row)), len(identities)) for row in rows]


def batches(rows, size, updates, seed, hard=False, neighbors=None):
    rng = random.Random(seed)
    if not 1 < size <= len(rows):
        raise ValueError("Batch size must fit the partition")
    if hard and neighbors is None:
        raise ValueError("Hard batches require detached neighbor lists")
    for _ in range(updates):
        if hard:
            anchors = rng.sample(range(len(rows)), size // 2)
            selected = dict.fromkeys(anchors)
            for anchor in anchors:
                pool = [i for i in neighbors[anchor][:8] if i not in selected]
                if pool:
                    selected[rng.choice(pool)] = None
            remainder = [i for i in range(len(rows)) if i not in selected]
            indices = [*selected, *rng.sample(remainder, size - len(selected))]
            rng.shuffle(indices)
        else:
            indices = rng.sample(range(len(rows)), size)
        yield indices, [rng.randrange(2) for _ in indices]


def measures(ranks):
    if not ranks:
        raise ValueError("No ranked queries")
    return {"n": len(ranks), "recall@1": statistics.mean(rank <= 1 for rank in ranks),
            "recall@5": statistics.mean(rank <= 5 for rank in ranks),
            "recall@10": statistics.mean(rank <= 10 for rank in ranks),
            "mrr": statistics.mean(1 / rank for rank in ranks)}


def rank_queries(scores, keys):
    """Expect scores in query-by-gallery order and one gallery per query."""
    results = []
    for index, values in enumerate(scores):
        order = sorted(range(len(values)), key=lambda j: (-values[j], j))
        rank = next(pos for pos, j in enumerate(order, 1) if keys[j] == keys[index])
        results.append({"index": index, "rank": rank, "first": order[0],
                        "group_size": keys.count(keys[index]), "top": order[:10]})
    return results
