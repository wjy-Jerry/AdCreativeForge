"""Equal-request-budget closed-loop image refinement and independent offline evaluation."""
from argparse import ArgumentParser
from pathlib import Path
import json
import statistics
import time

from PIL import Image

from .alignment_protocol import examples
from .data import letterbox
from .foreground import segment
from .io import append_row, digest, read_rows, write_json, write_rows
from .metrics import EmbeddingMetrics, OCR, bootstrap
from .model_probes import stats
from .study import Arm, briefing, load_pipelines, render
from .study_metrics import RegionScorer, normalize_wordmarks, wordmark_recall
from .video_consistency import subset


def dominance(a, b, metrics):
    return all(a[key] >= b[key] for key in metrics) and any(a[key] > b[key] for key in metrics)


def frontier(rows, metrics):
    return [row for row in rows if not any(dominance(other, row, metrics) for other in rows)]


def fixed(row, config):
    return sum(row[metric] * weight for metric, weight in config["rank_weights"].items())


def action(best, step, config):
    if best is None:
        return "inpaint", "first candidate failed safety filtering"
    if best["reference_dino"] < config["identity_threshold"]:
        return ("ip" if step == 1 else "ip_inpaint"), "weak source identity"
    if best["shape_patch_iou"] < config["shape_threshold"] or best["lab_median_distance"] > config["color_threshold"]:
        return "inpaint", "foreground geometry or color above error tolerance"
    if best["wordmark_recall"] is not None and best["wordmark_recall"] < 1.0:
        return "ip_inpaint", "identified source wordmark missing"
    if best["background"] < config["background_threshold"]:
        return "paste", "target background under threshold"
    return "base", "remaining request used for scene diversity"


def reward_model(weight):
    import torch
    from safetensors.torch import load_file
    from torch import nn

    state = load_file(weight)
    scorer = nn.Sequential(nn.Linear(state["0.weight"].shape[1], 96), nn.GELU(), nn.Linear(96, 1)).cuda()
    scorer.load_state_dict(state)
    return scorer.eval()


def reward_score(encoder, scorer, image, prompt):
    import torch
    from torch.nn.functional import normalize
    from .alignment import dual_features
    from .visual_reward import quality

    with torch.no_grad():
        data = encoder.clip_processor(images=image, text=[prompt], padding=True, truncation=True, return_tensors="pt").to("cuda")
        im, text = dual_features(encoder.clip, data.pixel_values, data.input_ids, data.attention_mask)
        im, text = normalize(im, dim=-1), normalize(text, dim=-1)
        aux = torch.tensor([quality(image)], device="cuda")
        features = torch.cat((im * 12, text * 12, im * text * 90, aux, (im * text).sum(-1, keepdim=True)), dim=-1)
        return scorer(features).item()


def record_copy(rows, selected, output):
    all_rows = {(item["product_id"], item["language"], item["mode"]): item for item in rows}
    result = []
    for row in selected:
        for language in ("en", "zh"):
            start = all_rows[row["product_id"], language, "base"]
            if start["flags"] or not start["language_script_match"] or not start["style_cue_pass"]:
                final = all_rows[row["product_id"], language, "finite_facts"]
            else:
                final = start
            result.append({"sku": row["product_id"], "language": language, "initial_flags": start["flags"],
                           "selected_flags": final["flags"], "selected_mode": final["mode"],
                           "selected_copy": final["copy"], "selected_style_cue_pass": final["style_cue_pass"]})
    write_rows(output, result)


def report(entries, config, output):
    choices = []
    key_metrics = ("dino", "clip", "background", "local_texture", "shape_patch_iou", "lab_median_distance")
    objectives = ("reference_dino", "clip", "background", "local_texture", "shape_patch_iou")
    products = sorted({record["sku"] for record in entries})
    for sku in products:
        for pool in ("best_of_n", "feedback"):
            ordered = [r for r in entries if r["sku"] == sku and (r["pool"] == pool or r["pool"] == "shared")]
            if len(ordered) != len(config["seeds"]):
                raise ValueError(f"Unequal generation request count for {sku}")
            usable = [r for r in ordered if not r["flagged"]]
            if not usable:
                continue
            methods = {"fixed": max(usable, key=lambda r: fixed(r, config)),
                       "reward": max(usable, key=lambda r: r["general_human_reward"])}
            for method, row in methods.items():
                choices.append({"sku": sku, "method": f"{pool}_{method}", "id": row["id"],
                                **{key: row[key] for key in key_metrics}})
            write_json(output / "pareto" / f"{sku}-{pool}.json", {
                "generations": len(ordered), "objectives": objectives, "frontier": [r["id"] for r in frontier(usable, objectives)]})
        single = next(r for r in entries if r["sku"] == sku and r["pool"] == "shared")
        if not single["flagged"]:
            choices.append({"sku": sku, "method": "single", "id": single["id"], **{key: single[key] for key in key_metrics}})
    write_rows(output / "selections.jsonl", choices)
    base = {r["sku"]: r for r in choices if r["method"] == "single"}
    control = {r["sku"]: r for r in choices if r["method"] == "best_of_n_fixed"}
    result = {}
    for method in sorted({r["method"] for r in choices}):
        selected = [r for r in choices if r["method"] == method]
        result[method] = {key: {"n": len(selected), "mean": statistics.mean(r[key] for r in selected)} for key in key_metrics}
        for comparator, mapping in (("single", base), ("best_of_n_fixed", control)):
            for metric in key_metrics:
                move = [r[metric] - mapping[r["sku"]][metric] for r in selected if r["sku"] in mapping]
                if move:
                    result[method][metric][f"paired_vs_{comparator}"] = {"n": len(move), "delta": statistics.mean(move),
                                                                       "ci95": bootstrap(move, 6801, 2000)}
    write_json(output / "summary.json", result)


def run(args, config):
    import torch

    groups = examples(args.manifest)
    selected = subset(groups["test"], config["products_per_category"], config["sampling_seed"])
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    arms = {"base": Arm("base", config["base_cfg"]), "ip": Arm("ip", 7, config["ip_scale"]),
            "inpaint": Arm("inpaint", config["inpaint_cfg"], strength=config["inpaint_strength"]),
            "ip_inpaint": Arm("ip_inpaint", config["inpaint_cfg"], config["ip_scale"], config["inpaint_strength"]),
            "paste": Arm("paste", config["base_cfg"])}
    models = load_pipelines(args.models, None, list(arms.values()))
    metric = EmbeddingMetrics(args.models / "clip", args.models / "dino")
    region, ocr = RegionScorer(metric), OCR()
    learned = reward_model(args.reward)
    write_json(output / "plan.json", {"manifest_sha256": digest(args.manifest), "config_sha256": digest(args.config),
        "reward_sha256": digest(args.reward), "copy_evidence_sha256": digest(args.copy),
        "skus": [row["product_id"] for row in selected], "seed_budget": config["seeds"],
        "deployment_scores": "primary reference only", "evaluation_identity": "alternate view"})
    record_copy(read_rows(args.copy), selected, output / "copy-decisions.jsonl")
    records = []
    for row in selected:
        sku = row["product_id"]
        with Image.open(args.manifest.parent / row["views"][0]["path"]) as im:
            source = letterbox(im, config["size"])
        with Image.open(args.manifest.parent / row["views"][1]["path"]) as im:
            alternate = metric.identity(im)
        mask, _ = segment(source)
        source_identity, source_tokens = metric.identity(source), region.patches(source)
        words = normalize_wordmarks(ocr(source))
        prompt = briefing(row["facts"])
        sources = output / "inputs" / sku
        sources.mkdir(parents=True)
        source.save(sources / "source.png")
        mask.save(sources / "mask.png")
        used = []
        remaining = range(1, len(config["seeds"]))
        for pool, steps in (("shared", range(1)), ("best_of_n", remaining), ("feedback", remaining)):
            for step in steps:
                previous = [r for r in used if r["pool"] in {"shared", "feedback"} and not r["flagged"]]
                best = max(previous, key=lambda r: fixed(r, config)) if previous else None
                kind, reason = action(best, step, config) if pool == "feedback" else ("base", "frozen seed schedule")
                name = f"{sku}-{pool}-{step}"
                target = output / "images" / f"{name}.png"
                target.parent.mkdir(exist_ok=True)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                started = time.perf_counter()
                raw, candidate, flagged = render(models, arms[kind], row["facts"], source, mask, config, config["seeds"][step], False)
                torch.cuda.synchronize()
                entry = {"id": name, "sku": sku, "category": row["facts"]["category"], "pool": pool, "step": step,
                         "seed": config["seeds"][step], "method": kind, "reason": reason, "flagged": flagged,
                         "seconds": time.perf_counter() - started, **stats()}
                candidate.save(target)
                entry.update(image=str(target.relative_to(output).as_posix()), sha256=digest(target))
                if raw is not candidate:
                    ancestor = output / "raw" / f"{name}.png"
                    ancestor.parent.mkdir(exist_ok=True)
                    raw.save(ancestor)
                    entry.update(raw_image=str(ancestor.relative_to(output).as_posix()), raw_sha256=digest(ancestor))
                if not flagged:
                    entry.update(metric.compute(candidate, prompt, alternate))
                    entry.update(region.compare(source, mask, source_tokens, candidate))
                    entry.update(reference_dino=(metric.identity(candidate) * source_identity).sum().item(),
                                 general_human_reward=reward_score(metric, learned, candidate, prompt),
                                 wordmark_recall=wordmark_recall(words, normalize_wordmarks(ocr(candidate))))
                used.append(entry)
                records.append(entry)
                append_row(output / "generations.jsonl", entry)
        print(sku, len(used), flush=True)
    report(records, config, output)


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("config", "manifest", "models", "output", "copy", "reward"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if digest(args.manifest) != config["manifest_sha256"]:
        raise ValueError("Unexpected feedback dataset")
    if not args.reward.is_file():
        raise FileNotFoundError("Feedback requires the verified human-data reward checkpoint")
    run(args, config)


if __name__ == "__main__":
    main()
