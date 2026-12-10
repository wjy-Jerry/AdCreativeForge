"""Local browse-only Gradio interface over retained experiment artifacts."""
from pathlib import Path

from .io import read_rows


def create_demo(benchmark, metrics, manifest, copy_path=None):
    import gradio as gr
    from PIL import Image

    benchmark, metrics, manifest = map(Path, (benchmark, metrics, manifest))
    scores = read_rows(metrics / "scores.jsonl")
    v02 = bool(scores and "arm" in scores[0])
    score_field = "selection_score" if v02 else "score"
    products = {r["product_id"]: r for r in read_rows(manifest)}
    copies = read_rows(copy_path) if copy_path else []
    ids = sorted({r["product_id"] for r in scores})
    if not ids:
        raise ValueError("The selected experiment has no scored candidates")

    def show(product_id):
        product = products[product_id]
        rows = sorted(
            (r for r in scores if r["product_id"] == product_id and r[score_field] is not None),
            key=lambda row: -row[score_field],
        )
        gallery = []
        for row in rows:
            with Image.open(benchmark / row["image"]) as image:
                method = row["arm"]["name"] if v02 else row["method"]
                gallery.append((image.convert("RGB"), f"{method}  {row[score_field]:.3f}"))
        with Image.open(manifest.parent / product["views"][0]["path"]) as image:
            source = image.convert("RGB")
        copy = "\n\n".join(
            f"{r['language']} · {r.get('mode') or ('grounded' if r.get('grounded') else 'baseline')}\n{r['copy']}"
            for r in copies if r["product_id"] == product_id
        )
        return source, gallery, copy

    with gr.Blocks(title="AdCreativeForge", analytics_enabled=False) as app:
        gr.Markdown("# AdCreativeForge")
        dropdown = gr.Dropdown(ids, value=ids[0], label="Test product")
        with gr.Row():
            source = gr.Image(label="Conditioning image", interactive=False)
            gallery = gr.Gallery(label="Ranked candidates", columns=4)
        copy = gr.Textbox(label="Generated copy", interactive=False, lines=8)
        outputs = [source, gallery, copy]
        dropdown.change(show, dropdown, outputs, api_name="show")
        app.load(show, dropdown, outputs)
    return app


def launch(benchmark, metrics, manifest, copy_path=None):
    create_demo(benchmark, metrics, manifest, copy_path).launch(server_name="127.0.0.1", show_error=True)
