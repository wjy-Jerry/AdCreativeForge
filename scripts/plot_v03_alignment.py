"""Render reproducible paired alignment statistics, losses and embedding diagnostics."""
from argparse import ArgumentParser
from pathlib import Path
import json
import statistics

from PIL import Image, ImageDraw, ImageFont, ImageOps
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from safetensors.numpy import load_file

from adcreativeforge.alignment_protocol import description, normalized
from adcreativeforge.io import read_rows, write_json
from adcreativeforge.metrics import bootstrap


METHODS = ("clip", "head", "hard", "lora", "fusion", "transfer")
COLORS = ("#2663a5", "#ad4c35", "#3a8667", "#8451a5")


def summarize(run, catalog, skus):
    effects = {}
    base = read_rows(run / "clip/ranks.jsonl")
    directions = ("image_to_text", "text_to_image")
    base = {(r["sku"], r["direction"]): r for r in base if r["view"] == 1}
    categories = sorted({catalog[s]["facts"]["category"] for s in skus})
    for arm in METHODS:
        current = {(r["sku"], r["direction"]): r for r in read_rows(run / arm / "ranks.jsonl") if r["view"] == 1}
        effects[arm] = {}
        for category in ("all", *categories):
            selected = [s for s in skus if category in ("all", catalog[s]["facts"]["category"])]
            changes = [statistics.mean(1/current[sku, direction]["rank"] - 1/base[sku, direction]["rank"]
                                       for direction in directions) for sku in selected]
            effects[arm][category] = {"n": len(changes), "paired_bidir_mrr_delta": statistics.mean(changes),
                                      "ci95": bootstrap(changes, 4692, 3000)}
    descriptions = {split: {normalized(description(r)) for r in catalog.values() if r["split"] == split}
                    for split in ("train", "val", "test")}
    return {"effects": effects, "exact_description_overlap": {
        "train_test": len(descriptions["train"] & descriptions["test"]),
        "train_val": len(descriptions["train"] & descriptions["val"]),
        "val_test": len(descriptions["val"] & descriptions["test"])}}


def draw_loss(run):
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.6), layout="constrained")
    for name in METHODS[1:]:
        values = read_rows(run / name / "updates.jsonl")
        x = [r["step"] for r in values]
        raw = np.asarray([r["loss"] for r in values])
        window = 8
        smooth = np.convolve(raw, np.ones(window) / window, mode="valid")
        axes[0].plot(x[window-1:], smooth, label=name)
        val = [(r["step"], r["validation_mrr"]) for r in values if "validation_mrr" in r]
        axes[1].plot(*zip(*val), label=name, marker="o", markersize=4)
    axes[0].set(xlabel="CUDA optimizer update", ylabel="Bidirectional InfoNCE", title="Training loss · 8-update moving average")
    axes[1].set(xlabel="CUDA optimizer update", ylabel="Validation bidirectional MRR", title="Validation checkpoint selection")
    for ax in axes:
        ax.grid(alpha=0.25)
    axes[1].legend(ncol=2, frameon=False)
    fig.savefig(run / "training.png", dpi=170)
    plt.close(fig)


def draw_embedding(run, labels):
    points = []
    for method in ("clip", "fusion"):
        latent = load_file(run / method / "view-1.safetensors")
        points.extend((latent["image"], latent["text"]))
    joined = np.concatenate(points)
    z = joined - joined.mean(0)
    u, singular, _ = np.linalg.svd(z, full_matrices=False)
    locations = (u[:, :2] * singular[:2]).reshape(2, 2, len(labels), 2)
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.1), sharex=True, sharey=True, layout="constrained")
    for ax, modes, title in zip(axes, locations, ("Frozen CLIP", "Fusion arm · dual embeddings before reranking")):
        for category, color in zip(sorted(set(labels)), COLORS):
            mask = np.array([value == category for value in labels])
            ax.scatter(*modes[0, mask].T, s=22, c=color, marker="o", alpha=0.75, label=category)
            ax.scatter(*modes[1, mask].T, s=24, c=color, marker="x", alpha=0.75)
        ax.set(title=title, xlabel="Joint PC 1", ylabel="Joint PC 2")
        ax.grid(alpha=0.19)
    fig.suptitle("Held-out catalog alignment · image ○, description ×", fontsize=13)
    axes[1].legend(ncol=2, frameon=False, loc="best")
    fig.savefig(run / "embedding.png", dpi=170)
    plt.close(fig)


def draw_failures(run, catalog, manifest):
    errors = [r for r in read_rows(run / "fusion/ranks.jsonl") if r["view"] == 1 and
              r["direction"] == "image_to_text" and r["group_size"] == 1 and r["rank"] > 1]
    selected = []
    for category in sorted({r["facts"]["category"] for r in catalog.values()}):
        matches = [r for r in errors if catalog[r["sku"]]["facts"]["category"] == category]
        if matches:
            selected.append(max(matches, key=lambda v: v["rank"]))
    canvas = Image.new("RGB", (460 * len(selected), 255), "#f4f6fa")
    draw = ImageDraw.Draw(canvas)
    title_font = ImageFont.load_default(size=18)
    body = ImageFont.load_default(size=13)
    for j, row in enumerate(selected):
        x = 460 * j
        for k, sku in enumerate((row["sku"], row["first_sku"])):
            data = catalog[sku]
            with Image.open(manifest.parent / data["views"][1 if k == 0 else 0]["path"]) as image:
                picture = ImageOps.pad(image.convert("RGB"), (203, 164), color="white")
            canvas.paste(picture, (x+20+215*k, 47))
            draw.text((x+20+215*k, 217), f"{('Query' if k == 0 else 'Top retrieved SKU')}: {sku}", fill="#202b40", font=body)
        draw.text((x+20, 15), f"{catalog[row['sku']]['facts']['category'].title()} · correct rank {row['rank']}",
                  fill="#202b40", font=title_font)
    if selected:
        canvas.save(run / "retrieval-failures.png")
    write_json(run / "retrieval-failures.json", selected)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    catalog = {r["product_id"]: r for r in read_rows(args.manifest)}
    ids = json.loads((args.run / "run.json").read_text(encoding="utf-8"))["split_skus"]["test"]
    write_json(args.run / "paired-summary.json", summarize(args.run, catalog, ids))
    draw_loss(args.run)
    draw_embedding(args.run, [catalog[sku]["facts"]["category"] for sku in ids])
    draw_failures(args.run, catalog, args.manifest)


if __name__ == "__main__":
    main()
