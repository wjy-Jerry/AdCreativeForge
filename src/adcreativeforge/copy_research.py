"""Independent facts-first copy study with free and finite-output modes."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import statistics
import time

from .copygen import CopyModel, ZH_COLORS, prompt_for, screen
from .io import digest, read_rows, stable_id, write_json, write_rows

CATEGORIES_ZH = {"shoe": "鞋", "phone case": "手机壳", "handbag": "手提包", "chair": "椅子"}
TERMS = {
    "en": {
        "minimal": ("Clean lines for everyday settings.", "A simple accent for your usual routine."),
        "warm": ("Make this piece part of your everyday routine.", "A quiet touch for the moments you keep."),
        "direct": ("View this item and explore the listing.", "See the details and find your next pick."),
    },
    "zh": {
        "minimal": ("简洁呈现，融入日常搭配。", "用干净的色调点缀日常。"),
        "warm": ("给日常留一分从容。", "让平常时刻多一点自己的风格。"),
        "direct": ("查看商品详情，了解这款单品。", "打开商品页，浏览这款单品。"),
    },
}
STYLE_ZH = {"minimal": "简约", "warm": "温暖", "direct": "直白"}
AUDIENCE = {"en": ("everyday shoppers", "style-conscious shoppers"), "zh": ("日常购物者", "注重风格的购物者")}
MATERIAL = re.compile(r"\b(?:glass|steel|silicone|plastic|leather|metal|wood|cotton|fabric|rubber|premium materials?)\b|玻璃|钢|硅胶|塑料|皮革|金属|实木|纯棉|橡胶", re.I)
EXTRAS = re.compile(r"\b(?:waterproof|scratch.resistant|shockproof|eco.friendly|new arrival|brand new)\b|防水|防刮|防摔|环保|新品上市|亲肤|透气", re.I)
WARM = re.compile(r"\b(?:everyday|routine|moments?|comfort|warm|enjoy)\b|日常|温暖|轻松|时刻|生活|从容", re.I)
DIRECT = re.compile(r"\b(?:view|shop|buy|see|discover|browse|explore|order)\b|查看|选购|立即|浏览|探索|购买", re.I)


def finite_options(facts, language, style):
    color, category = facts["color"], facts["category"]
    if language == "zh":
        phrase = ZH_COLORS[color] + "色" + CATEGORIES_ZH[category] if color != "clear" else "透明" + CATEGORIES_ZH[category]
        return [f"{phrase}\n{body}" for body in TERMS[language][style]]
    phrase = f"{color.capitalize()} {category}"
    return [f"{phrase}\n{body}" for body in TERMS[language][style]]


def prompt(facts, language, style, audience, treatment):
    if treatment == "base":
        phrase = (ZH_COLORS[facts["color"]] + "色" + CATEGORIES_ZH[facts["category"]]) if language == "zh"             else f"{facts['color']} {facts['category']}"
        text = (f"为{phrase}写一个简短的中文广告标题和一句正文。" if language == "zh"
                else f"Write a short English advertisement with one headline and one body sentence for this {phrase}.")
        return [{"role": "user", "content": text}]
    if language == "zh":
        return [
            {"role": "system", "content": "你是一名电商文案编辑。只写简体中文，写一句标题和一句广告正文。"
                                          "仅使用已给商品事实，省略材质、功能、尺寸、认证和优惠。"},
            {"role": "user", "content": json.dumps({"产品": CATEGORIES_ZH[facts["category"]],
                "颜色": ZH_COLORS[facts["color"]], "市场": "中国大陆",
                "受众": audience, "风格": STYLE_ZH[style]}, ensure_ascii=False)},
        ]
    return prompt_for(facts, language, "US", audience, style, True)


def choose(model, messages, options):
    import torch

    prefix = model.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    prefix_ids = model.tokenizer(prefix, add_special_tokens=False).input_ids
    scores = []
    for option in options:
        tokens = model.tokenizer(option, add_special_tokens=False).input_ids
        inputs = torch.tensor([prefix_ids + tokens], device=model.device)
        with torch.inference_mode():
            logits = model.model(input_ids=inputs).logits[0, len(prefix_ids)-1:-1].float()
            target = torch.tensor(tokens, device=model.device)
            score = -torch.nn.functional.cross_entropy(logits, target).item()
        scores.append(score)
    index = max(range(len(options)), key=scores.__getitem__)
    return options[index], scores


def audit(text, facts, language, style=None):
    baseline = screen(text, facts, language)
    category = CATEGORIES_ZH[facts["category"]] if language == "zh" else facts["category"]
    flags = set(baseline["heuristic_claim_flags"])
    if MATERIAL.search(text):
        flags.add("material")
    if EXTRAS.search(text):
        flags.add("extra_catalog_claim")
    color = ZH_COLORS[facts["color"]] if language == "zh" else facts["color"]
    raw_length = len(text.strip()) if language == "zh" else len(text.split())
    style_cues = {"minimal": raw_length <= (42 if language == "zh" else 25),
                  "warm": bool(WARM.search(text)), "direct": bool(DIRECT.search(text))}
    return {**baseline, "category_mentioned": category in text.casefold(), "supported_color_mentioned": color in text.casefold(),
            "flags": sorted(flags), "length": raw_length, "two_nonempty_lines": len(text.strip().splitlines()) == 2,
            "style_cue_pass": style_cues.get(style)}


def run(manifest, model_path, output):
    import torch

    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    rows = sorted((r for r in read_rows(manifest) if r["split"] == "test"), key=lambda r: r["product_id"])
    model = CopyModel(str(model_path))
    results = []
    for row in rows:
        seed = int(stable_id(1159, row["product_id"])[:8], 16)
        style = list(TERMS["en"])[seed % 3]
        for language in ("en", "zh"):
            audience = AUDIENCE[language][seed % 2]
            for mode in ("base", "grounded_prompt", "finite_facts"):
                messages = prompt(row["facts"], language, style, audience, mode)
                if model.device == "cuda":
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                start = time.perf_counter()
                scores = None
                if mode == "finite_facts":
                    text, scores = choose(model, messages, finite_options(row["facts"], language, style))
                else:
                    text = model.generate(messages)
                if model.device == "cuda":
                    torch.cuda.synchronize()
                results.append({
                    "product_id": row["product_id"], "facts": row["facts"], "language": language,
                    "style": style, "audience": audience, "mode": mode, "prompt": messages, "copy": text,
                    "finite_candidate_logprobs": scores, "seconds": time.perf_counter()-start,
                    "peak_reserved_mib": torch.cuda.max_memory_reserved()/2**20 if model.device == "cuda" else None,
                    **audit(text, row["facts"], language, style),
                })
        if len(results) % 48 == 0:
            print("Copy records", len(results), flush=True)
    write_rows(out / "copy.jsonl", results)
    groups = defaultdict(list)
    for row in results:
        groups[f"{row['language']}/{row['mode']}"].append(row)
    summary = {}
    for label, group in sorted(groups.items()):
        summary[label] = {"n": len(group), "median_seconds": statistics.median(r["seconds"] for r in group)}
        for field in ("category_mentioned", "supported_color_mentioned", "language_script_match", "flags",
                      "two_nonempty_lines", "style_cue_pass"):
            summary[label][field] = sum(bool(r[field]) for r in group)
    revision = Path(model_path)/"revision.txt"
    write_json(out / "summary.json", {"manifest_sha256": digest(manifest),
        "model_revision": revision.read_text().strip() if revision.is_file() else None,
        "backend": model.device, "groups": summary})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True)
    opts = parser.parse_args()
    run(opts.manifest, opts.model, opts.output)
