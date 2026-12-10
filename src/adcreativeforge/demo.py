"""Local browse-only Gradio interface over retained experiment artifacts."""
from pathlib import Path

from .io import read_rows


def create_demo(benchmark, metrics, manifest, copy_path=None, research_path=None):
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
        with gr.Tab("Creatives"):
            dropdown = gr.Dropdown(ids, value=ids[0], label="Test product")
            with gr.Row():
                source = gr.Image(label="Conditioning image", interactive=False)
                gallery = gr.Gallery(label="Ranked candidates", columns=4)
            copy = gr.Textbox(label="Generated copy", interactive=False, lines=8)
            outputs = [source, gallery, copy]
            dropdown.change(show, dropdown, outputs, api_name="show")
            app.load(show, dropdown, outputs)
        if research_path:
            research_tabs(gr, app, Path(research_path), manifest, products)
    return app


def research_tabs(gr, app, root, manifest, products):
    from PIL import Image

    alignment = root / "alignment"
    data = {method: {r["sku"]: r for r in read_rows(alignment / method / "ranks.jsonl")
                     if r["view"] == 1 and r["direction"] == "image_to_text"}
            for method in ("clip", "head", "hard", "lora", "fusion", "transfer")}

    def retrieval(sku, method):
        row = data[method][sku]
        with Image.open(manifest.parent / products[sku]["views"][1]["path"]) as image:
            query = image.convert("RGB")
        lines = [f"Relevant rank: {row['rank']}", f"Query: {products[sku]['title']}",
                 f"First result: {products[row['first_sku']]['title']}"]
        return query, "\n".join(lines)

    with gr.Tab("Alignment"):
        catalog = sorted(data["clip"])
        query = gr.Dropdown(catalog, value=catalog[0], label="Held-out SKU")
        method = gr.Dropdown(list(data), value="fusion", label="Retrieval method")
        with gr.Row():
            alternate = gr.Image(label="Alternate query view", interactive=False)
            ranks = gr.Textbox(label="Retrieval outcome", interactive=False, lines=5)
        query.change(retrieval, [query, method], [alternate, ranks], api_name="retrieval")
        method.change(retrieval, [query, method], [alternate, ranks], api_name=False)
        app.load(retrieval, [query, method], [alternate, ranks])
    video = root / "video/test"
    if (video / "raw.jsonl").exists():
        records = {(r["sku"], r["arm"]): r for r in read_rows(video / "raw.jsonl") if r["status"] == "completed"}
        video_ids = sorted({sku for sku, _ in records})

        def show_clip(sku, kind):
            result = records.get((sku, kind))
            if result is None:
                return None, "No completed clip for this combination."
            details = f"Source DINOv2 {result['mean_source_cosine']:.3f} · Foreground MAE {result['mean_foreground_mae']:.3f}"
            return str((video / sku / kind / "animation.mp4").resolve()), details

        if video_ids:
            with gr.Tab("Video"):
                vid_sku = gr.Dropdown(video_ids, value=video_ids[0], label="Held-out SKU")
                vid_method = gr.Dropdown(["baseline", "selected", "static_foreground"], value="selected", label="Conditioning")
                player = gr.Video(label="Saved diffusion clip", interactive=False)
                readings = gr.Textbox(label="Identity and motion", interactive=False)
                vid_sku.change(show_clip, [vid_sku, vid_method], [player, readings], api_name="video")
                vid_method.change(show_clip, [vid_sku, vid_method], [player, readings], api_name=False)
                app.load(show_clip, [vid_sku, vid_method], [player, readings])


def launch(benchmark, metrics, manifest, copy_path=None, research_path=None):
    allowed = [str((Path(research_path) / "video/test").resolve())] if research_path else []
    create_demo(benchmark, metrics, manifest, copy_path, research_path).launch(
        server_name="127.0.0.1", show_error=True, allowed_paths=allowed)
