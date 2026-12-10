"""Generate product briefs and screen bilingual advertising copy for unsupported claims."""
import json
from pathlib import Path
import re
import time

from .io import digest, read_rows, write_json, write_rows

QWEN = "Qwen/Qwen2.5-0.5B-Instruct"
PATTERNS = {
    "absolute": r"\b(?:best|guaranteed|perfect|always|never)\b|最佳|保证|完美|绝对|第一",
    "medical": r"\b(?:cure|treats?|antibacterial|clinically proven)\b|治疗|治愈|抗菌|临床验证",
    "certification": r"\b(?:certified|FDA|approved|BPA.free)\b|认证|无双酚|获批",
    "numeric": r"\d+(?:\.\d+)?\s*(?:%|ml\b|oz\b|hours?\b|days?\b|毫升|小时|天)",
    "pricing": r"\b(?:discount|free shipping|save today)\b|折扣|包邮|优惠",
    "performance": r"\b(?:leakproof|leak.proof|insulated|dishwasher.safe|stainless steel|unbreakable|durab(?:le|ility)|heat.resistant)\b|防漏|不漏|保温|不锈钢|耐摔|耐用|耐热|洗碗机",
}
ZH_COLORS = {
    "black": "黑", "white": "白", "blue": "蓝", "green": "绿", "red": "红", "pink": "粉", "purple": "紫",
    "gray": "灰", "grey": "灰", "orange": "橙", "yellow": "黄", "silver": "银", "clear": "透明",
    "brown": "棕", "beige": "米",
}
ZH_CATEGORY = {"water bottle": "水瓶", "mug": "马克杯", "drinking cup": "杯", "insulated flask": "保温瓶"}


def prompt_for(facts, language, market, audience, style, grounded=True):
    if language == "zh":
        brief = {
            "语言": "简体中文", "市场": market, "受众": audience, "风格": style,
            "商品事实": {"品类": ZH_CATEGORY.get(facts["category"], facts["category"]),
                      "颜色": ZH_COLORS.get(facts["color"], facts["color"])},
        }
        rules = "写一条广告标题和一句正文。请只使用简体中文。"
        if grounded:
            rules += "仅根据商品事实写作，明确说明品类和颜色。缺失的材质、容量、性能、价格、认证或保证一律省略。"
        return [
            {"role": "system", "content": "你是一名广告文案编辑。" + rules},
            {"role": "user", "content": "请为以下商品写广告。\n" + json.dumps(brief, ensure_ascii=False)},
        ]
    brief = {"language": language, "market": market, "audience": audience, "style": style, "facts": facts}
    rules = (
        "Only the supplied facts may be asserted. Omit capacities, materials, performance, guarantees, "
        "prices, and certifications unless supplied. Mention the category and color in the requested language. "
        "Write one headline and one short body sentence."
    ) if grounded else "Write one headline and one short body sentence."
    return [
        {"role": "system", "content": "You write advertising copy. " + rules + " Write the headline and body in English."},
        {"role": "user", "content": json.dumps(brief, ensure_ascii=False)},
    ]


def screen(text, facts, language):
    violations = [name for name, pattern in PATTERNS.items() if re.search(pattern, text, re.IGNORECASE)]
    zh = language == "zh"
    color = ZH_COLORS.get(facts["color"], facts["color"]) if zh else facts["color"]
    category = ZH_CATEGORY.get(facts["category"], facts["category"]) if zh else facts["category"]
    fact_terms = " ".join(facts.values())
    violations = [v for v in violations if not (
        v == "performance" and "insulated" in fact_terms and
        not re.search(r"防漏|不漏|不锈钢|耐摔|耐用|耐热|洗碗机|leak|stainless|unbreakable|dishwasher|durab|heat.resistant", text, re.I)
    )]
    has_color = color.casefold() in text.casefold() if zh else bool(re.search(rf"\b{re.escape(color)}\b", text, re.I))
    has_cjk = bool(re.search(r"[\u3400-\u9fff]", text))
    return {
        "color_mentioned": has_color, "category_mentioned": category.casefold() in text.casefold(),
        "language_script_match": has_cjk == zh,
        "heuristic_claim_flags": violations,
    }


class CopyModel:
    def __init__(self, model, revision=None, adapter=None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(model, revision=revision)
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(model, revision=revision, torch_dtype=dtype)
        if adapter:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter)
        self.model = self.model.eval().to(self.device)

    def generate(self, messages):
        import torch
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        batch = self.tokenizer(text, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            tokens = self.model.generate(**batch, do_sample=False, max_new_tokens=96,
                                         temperature=None, top_p=None, top_k=None,
                                         pad_token_id=self.tokenizer.eos_token_id)
        return self.tokenizer.decode(tokens[0, batch.input_ids.shape[1]:], skip_special_tokens=True).strip()


def benchmark_copy(manifest, output, model, revision=None, adapter=None, max_products=None):
    import torch
    manifest, output = map(Path, (manifest, output))
    products = [row for row in read_rows(manifest) if row["split"] == "test"][:max_products]
    generator = CopyModel(model, revision, adapter)
    rows = []
    for product in products:
        for language in ("en", "zh"):
            for grounded in (False, True):
                market, audience, style = ("US", "everyday shoppers", "minimal") if language == "en" else (
                    "中国大陆", "日常购物者", "简洁",
                )
                messages = prompt_for(product["facts"], language, market, audience, style, grounded)
                if generator.device == "cuda":
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                start = time.perf_counter()
                text = generator.generate(messages)
                rows.append({
                    "product_id": product["product_id"], "language": language, "grounded": grounded,
                    "messages": messages, "copy": text, "seconds": time.perf_counter() - start,
                    "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20 if generator.device == "cuda" else None,
                    **screen(text, product["facts"], language),
                })
    if not rows:
        raise ValueError("No test products")
    output.mkdir(parents=True, exist_ok=True)
    log = output / "copy.jsonl"
    write_rows(log, rows)
    marker = Path(model) / "revision.txt"
    write_json(output / "copy_config.json", {
        "model": Path(model).name if Path(model).is_dir() else model,
        "revision": marker.read_text().strip() if marker.is_file() else revision,
        "manifest_sha256": digest(manifest), "device": generator.device,
    })
    summary = {}
    for language in ("en", "zh"):
        for grounded in (False, True):
            group = [row for row in rows if row["language"] == language and row["grounded"] == grounded]
            summary[f"{language}-{grounded}"] = {
                "n": len(group),
                **{key: sum(bool(r[key]) for r in group) / len(group) for key in (
                    "color_mentioned", "category_mentioned", "language_script_match", "heuristic_claim_flags",
                )},
            }
    write_json(output / "copy_aggregate.json", summary)
    return log
