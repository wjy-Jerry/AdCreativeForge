"""Independent image alignment, identity, text and attribute proxies."""
from collections import defaultdict
import itertools
import json
from pathlib import Path
import random
import statistics

from PIL import Image

from .data import letterbox
from .io import digest, read_rows, write_json, write_rows


class EmbeddingMetrics:
    def __init__(self, clip, dino):
        import torch
        from transformers import AutoImageProcessor, AutoModel, CLIPModel, CLIPProcessor

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.clip_processor = CLIPProcessor.from_pretrained(clip)
        self.clip = CLIPModel.from_pretrained(clip).eval().to(self.device)
        self.dino_processor = AutoImageProcessor.from_pretrained(dino, use_fast=False)
        self.dino = AutoModel.from_pretrained(dino).eval().to(self.device)
        self.text_cache = {}

    def identity(self, image):
        import torch
        from torch.nn.functional import normalize

        with torch.inference_mode():
            data = self.dino_processor(images=letterbox(image, 224), return_tensors="pt").to(self.device)
            return normalize(self.dino(**data).last_hidden_state[:, 0, :].float(), dim=-1)

    def compute(self, image, text, reference_embedding):
        import torch
        from torch.nn.functional import normalize

        with torch.inference_mode():
            image_data = self.clip_processor(images=image, return_tensors="pt").to(self.device)
            image_features = normalize(self.clip.get_image_features(**image_data).float(), dim=-1)
            if text not in self.text_cache:
                text_data = self.clip_processor(text=[text], truncation=True, return_tensors="pt").to(self.device)
                self.text_cache[text] = normalize(self.clip.get_text_features(**text_data).float(), dim=-1)
            return {
                "clip": (image_features * self.text_cache[text]).sum().item(),
                "dino": (self.identity(image) * reference_embedding).sum().item(),
            }


class OCR:
    def __init__(self):
        from rapidocr_onnxruntime import RapidOCR
        self.engine = RapidOCR(intra_op_num_threads=2, inter_op_num_threads=1)

    def __call__(self, image):
        import numpy as np
        result, _ = self.engine(np.array(image.convert("RGB"))[:, :, ::-1].copy())
        return [{"text": text, "confidence": float(confidence)}
                for _, text, confidence in (result or []) if confidence >= 0.5 and text.strip()]


class VisualJudge:
    def __init__(self, model):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.processor = AutoProcessor.from_pretrained(model)
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.model = AutoModelForImageTextToText.from_pretrained(model, torch_dtype=self.dtype).to(self.device).eval()

    def ask(self, image, question):
        import re
        import torch

        content = [{"type": "image"}, {"type": "text",
                   "text": question + " Answer Yes or No, then provide a short visual reason."}]
        message = [{"role": "user", "content": content}]
        prompt = self.processor.apply_chat_template(message, add_generation_prompt=True)
        data = self.processor(text=prompt, images=[image], return_tensors="pt").to(self.device, self.dtype)
        with torch.inference_mode():
            tokens = self.model.generate(**data, do_sample=False, max_new_tokens=32)
        answer = self.processor.batch_decode(tokens[:, data.input_ids.shape[1]:], skip_special_tokens=True)[0]
        match = re.match(r"\s*(yes|no)\b", answer, flags=re.IGNORECASE)
        return answer, match.group(1).lower() == "yes" if match else None

    def __call__(self, image, facts):
        answer, attribute_pass = self.ask(
            image, f"Is the main product a {facts['color']} {facts['category']} and is it clearly visible?"
        )
        creative_answer, creative_pass = self.ask(
            image, "Is this an advertising photograph with a single clearly framed product on an uncluttered stone counter?"
        )
        return {"answer": answer, "attribute_pass": attribute_pass,
                "creative_answer": creative_answer, "creative_pass": creative_pass}


def composite(metrics, config, has_ocr):
    score = sum(config["weights"][key] * (metrics[key] + 1) / 2 for key in ("clip", "dino"))
    return score - config["ocr_penalty"] * bool(has_ocr)


def model_identity(path):
    revision = Path(path) / "revision.txt"
    return {"source": Path(path).name if Path(path).is_dir() else str(path),
            "revision": revision.read_text().strip() if revision.is_file() else None}


def evaluate(manifest, candidates, output, config_file, clip, dino, ocr=True, vlm=None):
    manifest, candidates, output = map(Path, (manifest, candidates, output))
    config = json.loads(Path(config_file).read_text(encoding="utf-8"))
    products = {row["product_id"]: row for row in read_rows(manifest)}
    metrics = EmbeddingMetrics(clip, dino)
    reader = OCR() if ocr else None
    judge = VisualJudge(vlm) if vlm else None
    references = {}
    scored = []
    for row in read_rows(candidates):
        product = products[row["product_id"]]
        scored_row = dict(row, clip=None, dino=None, ocr=None, vlm=None, score=None)
        if not row["safety_flagged"]:
            if row["product_id"] not in references:
                ref = product["views"][1]
                if digest(manifest.parent / ref["path"]) != ref["sha256"]:
                    raise ValueError(f"Reference checksum mismatch: {ref['path']}")
                with Image.open(manifest.parent / ref["path"]) as image:
                    references[row["product_id"]] = metrics.identity(image)
            path = candidates.parent / row["image"]
            if digest(path) != row["sha256"]:
                raise ValueError(f"Candidate checksum mismatch: {path}")
            with Image.open(path) as image:
                image = image.convert("RGB")
                scores = metrics.compute(image, row["metric_text"], references[row["product_id"]])
                words = reader(image) if reader else None
                scored_row.update(scores, ocr=words,
                                  vlm=judge(image, product["facts"]) if judge else None,
                                  score=composite(scores, config, words))
        scored.append(scored_row)
        if len(scored) % 16 == 0:
            print(f"Scored {len(scored)} candidates", flush=True)
    output.mkdir(parents=True, exist_ok=True)
    write_rows(output / "scores.jsonl", scored)
    write_json(output / "metric_config.json", {
        "clip": model_identity(clip), "dino": model_identity(dino), "ocr": ocr,
        "vlm": model_identity(vlm) if vlm else None, "rank_config": config,
        "candidates_sha256": digest(candidates), "manifest_sha256": digest(manifest),
    })
    write_json(output / "aggregate.json", summarize(scored, config))
    by_product = defaultdict(list)
    for row in scored:
        if row["score"] is not None:
            by_product[row["product_id"]].append(row)
    ranking = [
        {"product_id": key, "ranked": [
            {"candidate_id": r["candidate_id"], "method": r["method"], "score": r["score"]}
            for r in sorted(items, key=lambda r: (-r["score"], r["candidate_id"]))
        ]}
        for key, items in sorted(by_product.items())
    ]
    write_rows(output / "ranking.jsonl", ranking)
    return output / "aggregate.json"


def bootstrap(values, seed, trials):
    rng = random.Random(seed)
    samples = sorted(statistics.mean(rng.choices(values, k=len(values))) for _ in range(trials))
    return [samples[int(0.025 * (trials - 1))], samples[int(0.975 * (trials - 1))]]


def summarize(rows, config):
    by_arm = defaultdict(list)
    by_pair = {}
    for row in rows:
        by_arm[row["method"]].append(row)
        key = (row["product_id"], row["seed"], row["method"])
        if key in by_pair:
            raise ValueError(f"Duplicate benchmark cell: {key}")
        by_pair[key] = row

    def average(items, key):
        valid = [row[key] for row in items if row.get(key) is not None]
        return statistics.mean(valid) if valid else None

    arm_stats = {}
    for arm, group in sorted(by_arm.items()):
        arm_stats[arm] = {key: average(group, key) for key in (
            "clip", "dino", "score", "seconds", "safety_flagged",
        )}
        arm_stats[arm]["candidates"] = len(group)
        arm_stats[arm]["peak_reserved_mib"] = max(row["peak_reserved_mib"] for row in group)
        ocr = [bool(row["ocr"]) for row in group if row["ocr"] is not None]
        vlm = [row["vlm"]["attribute_pass"] for row in group
               if row["vlm"] and row["vlm"]["attribute_pass"] is not None]
        creative = [row["vlm"]["creative_pass"] for row in group
                    if row["vlm"] and row["vlm"].get("creative_pass") is not None]
        arm_stats[arm]["ocr_text_rate"] = statistics.mean(ocr) if ocr else None
        arm_stats[arm]["vlm_attribute_rate"] = statistics.mean(vlm) if vlm else None
        arm_stats[arm]["vlm_valid_n"] = len(vlm)
        arm_stats[arm]["vlm_creative_rate"] = statistics.mean(creative) if creative else None
        arm_stats[arm]["vlm_creative_valid_n"] = len(creative)

    pairs = sorted({(p, s) for p, s, _ in by_pair})
    effects = {}
    for arm in sorted(by_arm):
        if arm == "p0l0i0" or "p0l0i0" not in by_arm:
            continue
        for metric in ("clip", "dino", "score"):
            products = defaultdict(list)
            for p, seed in pairs:
                control = by_pair.get((p, seed, "p0l0i0"), {}).get(metric)
                treatment = by_pair.get((p, seed, arm), {}).get(metric)
                if control is not None and treatment is not None:
                    products[p].append(treatment - control)
            deltas = [statistics.mean(values) for values in products.values()]
            if deltas:
                effects.setdefault(arm, {})[metric] = {
                    "delta": statistics.mean(deltas), "products": len(deltas),
                    "paired_product_bootstrap_95": bootstrap(
                        deltas, config["bootstrap_seed"], config["bootstrap_trials"]
                    ),
                }
    factorial = {}
    expected = {f"p{p}l{l}i{i}" for p, l, i in itertools.product((0, 1), repeat=3)}
    if set(by_arm) == expected:
        for factors in ("p", "l", "i", "pl", "pi", "li", "pli"):
            for metric in ("clip", "dino", "score"):
                products = defaultdict(list)
                for p, seed in pairs:
                    values = {arm: by_pair.get((p, seed, arm), {}).get(metric) for arm in sorted(expected)}
                    if any(value is None for value in values.values()):
                        continue
                    signed = [
                        value * (-1) ** sum(arm[arm.index(factor) + 1] == "0" for factor in factors)
                        for arm, value in values.items()
                    ]
                    products[p].append(sum(signed) / 4)
                deltas = [statistics.mean(values) for values in products.values()]
                if deltas:
                    factorial.setdefault(factors, {})[metric] = {
                        "delta": statistics.mean(deltas), "products": len(deltas),
                        "paired_product_bootstrap_95": bootstrap(
                            deltas, config["bootstrap_seed"], config["bootstrap_trials"]
                        ),
                    }
    return {"arms": arm_stats, "paired_vs_baseline": effects, "factorial_effects": factorial}
