"""Compose a deterministic qualitative panel from the real paired test images."""
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

from adcreativeforge.io import read_rows, stable_id


def main():
    root = Path(__file__).resolve().parents[1]
    run = root / "sessions/v02/test"
    manifest = root / "data/catalog-v02/manifest.jsonl"
    catalog = {r["product_id"]: r for r in read_rows(manifest)}
    candidates = read_rows(run / "scores.jsonl")
    by_cell = {(r["product_id"], r["arm"]["name"]): r for r in candidates}
    ids = sorted({r["product_id"] for r in candidates})
    arms = ("base", "lora", "ip", "canny", "paste", "inpaint", "ip_inpaint")
    categories = sorted({r["category"] for r in candidates})
    selected = [
        min((sku for sku in ids if catalog[sku]["facts"]["category"] == category),
            key=lambda sku: stable_id(1450, "panel", sku))
        for category in categories
    ]
    heads = ("Input", "Alternate", "Base", "LoRA", "IP-Adapter", "ControlNet", "Paste", "Inpaint", "IP + inpaint")
    width = 148
    sheet = Image.new("RGB", (len(heads) * width + 18, 80 + 184 * len(selected)), "#f8f7f3")
    draw = ImageDraw.Draw(sheet)
    heading = ImageFont.load_default(size=25)
    body = ImageFont.load_default(size=15)
    draw.text((12, 8), "AdCreativeForge v0.2 | Paired test candidates", fill="#102333", font=heading)
    draw.text((12, 42), "One product per category, selected by a fixed SKU hash. Safety-filtered images stay blank.",
              fill="#425467", font=body)
    for j, title in enumerate(heads):
        draw.text((12 + j*width, 64), title, fill="#102333", font=body)
    for i, sku in enumerate(selected):
        row = catalog[sku]
        y = 84 + i*184
        files = [manifest.parent / v["path"] for v in row["views"]]
        candidates = [by_cell[sku, arm] for arm in arms]
        files.extend(run / c["image"] for c in candidates)
        for j, path in enumerate(files):
            x = 12 + j*width
            with Image.open(path) as image:
                sheet.paste(ImageOps.pad(image.convert("RGB"), (138, 138), color="white"), (x, y))
            if j >= 2:
                candidate = candidates[j-2]
                subtitle = "Safety filtered" if candidate["safety_flagged"] else f"DINO {candidate['dino']:.3f}"
                draw.text((x, y+141), subtitle, fill="#425467", font=body)
        draw.text((12, y+157), row["facts"]["category"] + "  " + sku, fill="#102333", font=body)
    sheet.save(root / "sessions/v02/paired-samples.png")
    print(selected)


if __name__ == "__main__":
    main()
