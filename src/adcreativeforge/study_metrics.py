"""Measure alternate-view identity, region fidelity and prompt alignment separately."""
from collections import defaultdict
from itertools import product
from pathlib import Path
import statistics

from PIL import Image

from .data import letterbox
from .foreground import segment
from .io import digest, read_rows, stable_id, write_json, write_rows
from .metrics import EmbeddingMetrics, OCR, VisualJudge, bootstrap
from .study import background_prompt, load_config, validation_subset


def normalize_wordmarks(detections):
    return {"".join(c for c in item["text"].casefold() if c.isalnum())
            for item in detections if sum(c.isalnum() for c in item["text"]) >= 2}


def wordmark_recall(reference, result):
    return len(reference & result) / len(reference) if reference else None


class RegionScorer:
    def __init__(self, metrics):
        self.metrics = metrics

    def patches(self, image):
        import torch
        from torch.nn.functional import normalize

        processor, model = self.metrics.dino_processor, self.metrics.dino
        with torch.inference_mode():
            data = processor(images=letterbox(image, 224), return_tensors="pt").to(self.metrics.device)
            return normalize(model(**data).last_hidden_state[0, 1:].float(), dim=-1)

    def text(self, image, prompt):
        import torch
        from torch.nn.functional import normalize

        metric = self.metrics
        with torch.inference_mode():
            batch = metric.clip_processor(images=image, return_tensors="pt").to(metric.device)
            vector = normalize(metric.clip.get_image_features(**batch).float(), dim=-1)
            if prompt not in metric.text_cache:
                tokens = metric.clip_processor(text=[prompt], truncation=True, return_tensors="pt").to(metric.device)
                metric.text_cache[prompt] = normalize(metric.clip.get_text_features(**tokens).float(), dim=-1)
            return (metric.text_cache[prompt] * vector).sum().item()

    def compare(self, source, mask, source_tokens, candidate):
        import cv2
        import numpy as np
        import torch

        patch_side = round(source_tokens.shape[0] ** 0.5)
        coverage = np.asarray(mask.resize((patch_side, patch_side), Image.Resampling.BOX))
        coarse = coverage > 127
        if not coarse.any():
            coarse.flat[int(coverage.argmax())] = True
        if coarse.all():
            coarse.flat[int(coverage.argmin())] = False
        membership = torch.as_tensor(coarse.reshape(-1), device=source_tokens.device)
        target = self.patches(candidate)
        match = target @ source_tokens.T
        fg = match[:, membership]
        bg = match[:, ~membership]
        proposal = (fg.amax(dim=1) - bg.amax(dim=1)).topk(int(membership.sum())).indices
        found = torch.zeros_like(membership)
        found[proposal] = True
        overlap = (found & membership).sum().item() / (found | membership).sum().item()
        matched = fg[found]
        texture = (matched.amax(0).mean() + matched.amax(1).mean()).item() / 2
        found_upsampled = Image.fromarray(found.cpu().numpy().reshape(coarse.shape).astype("uint8") * 255).resize(
            candidate.size, Image.Resampling.NEAREST
        )
        true_region = np.asarray(mask) > 0
        pred_region = np.asarray(found_upsampled) > 0
        source_rgb = np.asarray(source.convert("RGB"))
        generated = np.asarray(candidate.convert("RGB"))
        rgb_lock = (source_rgb[true_region] == generated[true_region]).all(-1).mean()
        source_lab = cv2.cvtColor(source_rgb, cv2.COLOR_RGB2LAB).astype("float64")
        generated_lab = cv2.cvtColor(generated, cv2.COLOR_RGB2LAB).astype("float64")
        difference = float(np.linalg.norm(np.median(source_lab[true_region], axis=0) -
                                          np.median(generated_lab[pred_region], axis=0)))
        matte = np.asarray(mask)
        kernel = np.ones((3, 3), dtype="uint8")
        rim = cv2.dilate(matte, kernel) != cv2.erode(matte, kernel)
        gray = cv2.cvtColor(generated, cv2.COLOR_RGB2GRAY)
        gradient = np.abs(cv2.Laplacian(gray, cv2.CV_32F))
        if rim.any():
            seam = float(gradient[rim].mean())
        else:
            seam = None
        background = Image.composite(Image.new("RGB", candidate.size, "gray"), candidate, mask)
        return {
            "local_texture": texture, "shape_patch_iou": overlap, "lab_median_distance": difference,
            "exact_mask_pixels": float(rgb_lock), "boundary_laplacian": seam,
            "background": self.text(background, background_prompt()),
        }


class ForcedChoice(VisualJudge):
    """Use counterbalanced continuation likelihoods rather than a free yes/no threshold."""
    def preference(self, image, correct, foil):
        import torch

        results = []
        tokenizer = self.processor.tokenizer
        letters = []
        for options in (("A", " A"), ("B", " B")):
            letters.append(sorted({tokenizer.encode(token, add_special_tokens=False)[0] for token in options}))
        for order in ((correct, foil), (foil, correct)):
            prompt = (
                f"Which description best identifies the central product? A: {order[0]}. "
                f"B: {order[1]}. Answer with only A or B."
            )
            message = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
            chat = self.processor.apply_chat_template(message, add_generation_prompt=True)
            batch = self.processor(text=chat, images=[image], return_tensors="pt").to(self.device, self.dtype)
            with torch.inference_mode():
                prediction = self.model(**batch, use_cache=False).logits[0, -1].float()
                results.append((prediction[letters[0]].logsumexp(0) - prediction[letters[1]].logsumexp(0)).item())
        return {"forward_log_odds_a": results[0], "reverse_log_odds_a": results[1],
                "true_vs_foil_margin": (results[0] - results[1]) / 2,
                "positive_both_orders": results[0] > 0 and results[1] < 0}


def score_run(manifest, config_path, run, model_root, judge_per_category=0):
    manifest, run, model_root = map(Path, (manifest, run, model_root))
    config = load_config(config_path)
    spec = load_config(run / "config.json")
    if spec["manifest_sha256"] != digest(manifest) or spec["config_sha256"] != digest(config_path):
        raise ValueError("Scoring inputs differ from the generation record")
    rows = read_rows(run / "candidates.jsonl")
    cells = {(row["product_id"], row["arm"]["name"]) for row in rows}
    expected = set(product(spec["products"], [r["name"] for r in spec["arms"]]))
    if cells != expected or len(rows) != len(cells):
        raise ValueError("Incomplete or duplicate candidate cells")
    catalog = {r["product_id"]: r for r in read_rows(manifest)}
    metrics = EmbeddingMetrics(model_root / "clip", model_root / "dino")
    region = RegionScorer(metrics)
    ocr = OCR() if spec["stage"] == "test" else None
    judge = ForcedChoice(model_root / "vlm") if judge_per_category else None
    judge_products = {r["product_id"] for r in validation_subset(
        [catalog[p] for p in spec["products"]], judge_per_category, 919
    )}
    references = {}
    scored = []
    sanity = []
    for index, row in enumerate(rows, start=1):
        sku = row["product_id"]
        product_row = catalog[sku]
        result_path, mask_path = run / row["image"], run / row["mask"]
        if digest(result_path) != row["sha256"] or digest(mask_path) != row["mask_sha256"]:
            raise ValueError(f"Candidate or mask checksum mismatch: {row['id']}")
        if row["raw_image"] and digest(run / row["raw_image"]) != row["raw_sha256"]:
            raise ValueError(f"Raw candidate checksum mismatch: {row['id']}")
        if sku not in references:
            paths = [manifest.parent / v["path"] for v in product_row["views"]]
            with Image.open(paths[0]) as image:
                source = letterbox(image, config["size"])
            with Image.open(paths[1]) as image:
                alt = image.convert("RGB")
            with Image.open(mask_path) as image:
                mask = image.convert("L")
            embedded = metrics.identity(alt)
            source_words = normalize_wordmarks(ocr(source)) if ocr else set()
            facts = product_row["facts"]
            correct = f"{facts['color']} {facts['category']}"
            foil_category = next(c for c in ("shoe", "chair", "handbag", "phone case") if c != facts["category"])
            foil = f"{'white' if facts['color'] == 'black' else 'black'} {foil_category}"
            if judge and sku in judge_products:
                sanity.append({"product_id": sku, **judge.preference(source, correct, foil)})
            references[sku] = (source, mask, embedded, region.patches(source), source_words, correct, foil)
        source, mask, identity, tokens, words, correct, foil = references[sku]
        entry = {**row, "selection_score": None}
        if not row["safety_flagged"]:
            with Image.open(result_path) as image:
                candidate = image.convert("RGB")
            entry.update(metrics.compute(candidate, row["metric_text"], identity))
            entry.update(region.compare(source, mask, tokens, candidate))
            entry["selection_score"] = sum(config["selection_weights"][key] * entry[key]
                                           for key in config["selection_weights"])
            if ocr:
                detections = ocr(candidate)
                entry.update(ocr=detections, wordmark_recall=wordmark_recall(words, normalize_wordmarks(detections)),
                             source_wordmarks=sorted(words))
            if judge and sku in judge_products:
                entry["forced_choice"] = judge.preference(candidate, correct, foil)
            if row["raw_image"]:
                with Image.open(run / row["raw_image"]) as image:
                    import numpy as np
                    pixels = np.asarray(source)
                    active = np.asarray(mask) > 0
                    entry["raw_exact_mask_pixels"] = float(
                        (pixels[active] == np.asarray(image.convert("RGB"))[active]).all(-1).mean()
                    )
        scored.append(entry)
        if index % 16 == 0:
            print("Scored", index, "/", len(rows), flush=True)
    write_rows(run / "scores.jsonl", scored)
    write_json(run / "summary.json", summarize(scored, config))
    if sanity:
        write_rows(run / "vlm-source-sanity.jsonl", sanity)


METRICS = ("clip", "dino", "background", "local_texture", "shape_patch_iou", "lab_median_distance",
           "exact_mask_pixels", "raw_exact_mask_pixels", "boundary_laplacian", "wordmark_recall",
           "selection_score", "seconds", "peak_reserved_mib")


def summarize(scores, config):
    table = {}
    paired = {}
    for category in ["all", *sorted({r["category"] for r in scores})]:
        subsets = defaultdict(list)
        for row in scores:
            if category == "all" or row["category"] == category:
                subsets[row["arm"]["name"]].append(row)
        table[category] = {}
        for name, rows in sorted(subsets.items()):
            summary = {"n": len(rows), "safety_flags": sum(r["safety_flagged"] for r in rows)}
            for metric in METRICS:
                values = [r[metric] for r in rows if r.get(metric) is not None]
                if values:
                    summary[metric] = {"mean": statistics.mean(values), "n": len(values)}
            vlm = [r["forced_choice"] for r in rows if "forced_choice" in r]
            if vlm:
                summary["vlm"] = {"n": len(vlm), "positive": sum(x["true_vs_foil_margin"] > 0 for x in vlm),
                                  "mean_margin": statistics.mean(x["true_vs_foil_margin"] for x in vlm)}
            table[category][name] = summary
        if "base" not in subsets:
            continue
        controls = {r["product_id"]: r for r in subsets["base"]}
        paired[category] = {}
        for name, rows in sorted(subsets.items()):
            if name == "base":
                continue
            by_metric = {}
            for metric in ("clip", "dino", "background", "local_texture", "shape_patch_iou", "lab_median_distance",
                           "selection_score"):
                deltas = [r[metric] - controls[r["product_id"]][metric] for r in rows
                          if r.get(metric) is not None and controls[r["product_id"]].get(metric) is not None]
                if deltas:
                    by_metric[metric] = {"mean": statistics.mean(deltas), "n": len(deltas),
                                         "bootstrap95": bootstrap(deltas, config["bootstrap_seed"], config["bootstrap_trials"])}
            paired[category][name] = by_metric
    return {"by_category": table, "paired_vs_base": paired}
