"""Create figures from recorded temporal, reward, adapter and feedback experiments."""
from argparse import ArgumentParser
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from adcreativeforge.io import read_rows


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def card(path, title, rows, columns, tile):
    width, height = tile
    canvas = Image.new("RGB", (columns * (width + 14) + 22, len(rows) * (height + 41) + 55), "#f5f7fa")
    draw = ImageDraw.Draw(canvas)
    headline, label = ImageFont.load_default(size=21), ImageFont.load_default(size=13)
    draw.text((17, 14), title, fill="#17213b", font=headline)
    for i, row in enumerate(rows):
        for j, (file, text) in enumerate(row):
            x, y = 12 + j * (width + 14), 51 + i * (height + 41)
            with Image.open(file) as picture:
                canvas.paste(ImageOps.pad(picture.convert("RGB"), tile, color="white"), (x, y))
            draw.text((x, y + height + 4), text, fill="#25334b", font=label)
    canvas.save(path)


def temporal(root):
    path = root / "video/test"
    rows = [r for r in read_rows(path / "raw.jsonl") if r["status"] == "completed"]
    labels = {"baseline": "SVD baseline", "selected": "Validation-selected SVD", "static_foreground": "Static foreground composite"}
    colors = {"baseline": "#3567ae", "selected": "#2c8a7d", "static_foreground": "#b96145"}
    sample_sets, images = {}, []
    fig, axes = plt.subplots(2, 2, figsize=(9.6, 6.5), sharex=True, sharey=True, layout="constrained")
    for ax, category in zip(axes.flat, sorted({r["category"] for r in rows})):
        sku = min(r["sku"] for r in rows if r["category"] == category)
        group = [r for r in rows if r["sku"] == sku]
        strip = []
        for study in group:
            name = study["arm"]
            vector = study["source_cosines"]
            ax.plot(np.linspace(0, 1, len(vector)), vector, marker="o", lw=1.6, ms=3, label=labels[name], c=colors[name])
            file = path / sku / name / f"frame-{len(vector)-1:02}.png"
            strip.append((file, f"{category.title()} · {name}"))
        if len(strip) == 3:
            images.append(strip)
        sample_sets[category] = sku
        ax.set(title=f"{category.title()} · {sku}", xlabel="Normalized clip time", ylabel="DINOv2 cosine to source")
        ax.grid(alpha=.22)
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.savefig(root / "video/identity-curves.png", dpi=160)
    plt.close(fig)
    if images:
        card(root / "video/last-frame-comparison.png", "Product video · final frames", images, 3, (254, 158))


def reward(root):
    path = root / "reward"
    data = read_json(path / "heldout.json")
    methods = list(data["macro_prompt_pair_accuracy"])
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.8), layout="constrained")
    scores = [data["macro_prompt_pair_accuracy"][m]["agreement"] for m in methods]
    intervals = np.array([data["macro_prompt_pair_accuracy"][m]["ci95"] for m in methods])
    axes[0].errorbar(range(len(methods)), scores, yerr=[scores-intervals[:, 0], intervals[:, 1]-scores],
                     marker="o", color="#2665a4", capsize=4, ls="none")
    axes[0].set_xticks(range(len(methods)), [method.replace("_", " ") for method in methods])
    axes[0].set_ylabel("Macro pairwise agreement")
    axes[0].set_title("Held-out human rankings · 95% bootstrap")
    x = sorted(int(k) for k in data["best_of_n"])
    for method in methods:
        valid = [n for n in x if method in data["best_of_n"][str(n)]]
        axes[1].plot(valid, [data["best_of_n"][str(n)][method]["human_winner_rate"] for n in valid],
                     marker="o", label=method.replace("_", " "))
    axes[1].set(xlabel="Candidate budget", ylabel="Selected human winner", title="Paired candidate prefixes")
    axes[1].legend(frameon=False)
    for ax in axes:
        ax.grid(alpha=.25)
    fig.savefig(path / "preference.png", dpi=170)
    plt.close(fig)


def sana(root):
    path = root / "sana"
    rows = read_rows(path / "generated.jsonl")
    titles = sorted({r["category"] for r in rows})
    panels = []
    for category in titles:
        sku = min(r["sku"] for r in rows if r["category"] == category)
        panels.append([(path / "generated" / arm / f"{sku}.png", f"{category.title()} · {arm}") for arm in ("base", "adapted")])
    card(path / "paired-images.png", "Sana 600M · frozen base and adapted DiT", panels, 2, (234, 198))
    fig, ax = plt.subplots(figsize=(7.6, 3.9), layout="constrained")
    for record in sorted(path.glob("*/updates.jsonl")):
        logs = read_rows(record)
        raw = np.array([row["loss"] for row in logs])
        smoothed = np.convolve(raw, np.ones(6) / 6, mode="valid")
        ax.plot(range(6, len(logs)+1), smoothed, label=record.parent.name)
    ax.set(xlabel="CUDA optimizer update", ylabel="Velocity MSE", title="Sana LoRA · six-update moving average")
    ax.legend(ncol=2, frameon=False)
    ax.grid(alpha=.25)
    fig.savefig(path / "training.png", dpi=160)
    plt.close(fig)


def feedback(root):
    path = root / "feedback"
    rows = [row for row in read_rows(path / "generations.jsonl") if not row["flagged"]]
    fig, ax = plt.subplots(figsize=(7.4, 4.4), layout="constrained")
    for pool in ("shared", "best_of_n", "feedback"):
        group = [row for row in rows if row["pool"] == pool]
        ax.scatter([r["dino"] for r in group], [r["background"] for r in group], alpha=.67, label=pool.replace("_", " "))
    ax.set(xlabel="Held-out alternate-view DINOv2 similarity", ylabel="Background CLIP similarity",
           title="Feedback candidates · identity and background trade-off")
    ax.grid(alpha=.25)
    ax.legend(frameon=False)
    fig.savefig(path / "tradeoff.png", dpi=170)
    plt.close(fig)
    choices = read_rows(path / "selections.jsonl")
    reports = {r["id"]: r for r in rows}
    panels = []
    for category in sorted({r["category"] for r in rows}):
        sku = min(row["sku"] for row in rows if row["category"] == category)
        picks = {r["method"]: r for r in choices if r["sku"] == sku}
        if not {"single", "best_of_n_fixed", "feedback_fixed"} <= picks.keys():
            continue
        panels.append([(path / reports[picks[method]["id"]]["image"], f"{category.title()} · {method}")
                       for method in ("single", "best_of_n_fixed", "feedback_fixed")])
    if panels:
        card(path / "policy-comparison.png", "Equal request budgets · image policy outputs", panels, 3, (220, 172))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    for method, evidence in ((temporal, "video/test/summary.json"), (reward, "reward/heldout.json"),
                             (sana, "sana/generated-summary.json"), (feedback, "feedback/summary.json")):
        if (args.run / evidence).is_file():
            method(args.run)


if __name__ == "__main__":
    main()
