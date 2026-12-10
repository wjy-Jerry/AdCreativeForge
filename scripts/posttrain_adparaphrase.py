"""Research-only Japanese paraphrase adapter for the pinned PostTrainLab runner.

This bridge keeps the upstream trainer, masking, NF4 and DPO logic. It replaces
the tool-use data formatter with human-judged ad paraphrase pairs.
"""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
import json
import statistics
import sys
import time
import unicodedata

from adcreativeforge.io import digest, read_rows, stable_id, write_json, write_rows
from adcreativeforge.metrics import bootstrap

REVISION = "354efd4ee212a1a6a48661338bda13dfe4e0bf84"
UPSTREAM_COMMIT = "1f9be1be697fca05872b5834f0a3f4e541eff040"
SIZES = {"train": 384, "validation": 96, "test": 96}


def normalize(text):
    return "".join(unicodedata.normalize("NFKC", str(text)).casefold().split())


def build(source, scratch):
    import pyarrow.parquet as pq

    source, scratch = map(Path, (source, scratch))
    if (source / "revision.txt").read_text().strip() != REVISION:
        raise ValueError("Unexpected AdParaphrase dataset revision")
    scratch.mkdir(parents=True, exist_ok=True)
    names = {"test": "test", "validation": "valid", "train": "train"}
    seen = set()
    counts = {}
    input_hashes = {}
    for split, origin in names.items():
        path = source / "pt" / f"{origin}-00000-of-00001.parquet"
        input_hashes[split] = digest(path)
        rows = pq.read_table(path).to_pylist()
        rows.sort(key=lambda r: stable_id(624, split, r["id"]))
        result = []
        own = set()
        for row in rows:
            codes = [normalize(row[key]) for key in ("input_ad", "generated_ad1", "generated_ad2")]
            if not all(codes) or any(v in seen for v in codes) or codes[0] in own or codes[1] == codes[2]:
                continue
            first, second = (row[f"count.preference_ad{i}"] for i in (1, 2))
            if max(first, second) < 6 or abs(first - second) < 3:
                continue
            winner, loser = (1, 2) if first > second else (2, 1)
            result.append({"pair_id": stable_id(624, split, row["id"])[:16], "source": row["input_ad"],
                           "chosen": row[f"generated_ad{winner}"], "rejected": row[f"generated_ad{loser}"],
                           "votes": [max(first, second), min(first, second)],
                           "fingerprints": [sha256(code.encode()).hexdigest() for code in codes]})
            own.add(codes[0])
            if len(result) >= SIZES[split]:
                break
        for row in result:
            seen.update(normalize(row[key]) for key in ("source", "chosen", "rejected"))
        if len(result) < SIZES[split]:
            raise ValueError(f"Only {len(result)} clean human-preference products for {split}")
        counts[split] = len(result)
        write_rows(scratch / f"{split}.jsonl", result)
    report = {"repository": "cyberagent/AdParaphrase-v2.0", "revision": REVISION,
              "license": "CC BY-NC-SA 4.0", "configuration": "pt",
              "minimum_winner_votes": 6, "minimum_vote_margin": 3, "counts": counts,
              "parquet_sha256": input_hashes,
              "sha256": {split: digest(scratch / f"{split}.jsonl") for split in names}}
    write_json(scratch / "manifest.json", report)
    return report


def messages(row, detail=True):
    task = ("元の広告文の意味や事実を変更せず、魅力的で短い自然な日本語に言い換えてください。"
            "新しい固有名詞、割引、保証は追加しないでください。") if detail else "日本語の広告文を言い換えてください。"
    return [{"role": "system", "content": task}, {"role": "user", "content": row["source"]}]


def connect_upstream(path):
    git = path / ".git"
    head = (git / "HEAD").read_text().strip()
    if head.startswith("ref: "):
        ref_name = head.removeprefix("ref: ")
        ref = git / ref_name
        if ref.is_file():
            commit = ref.read_text().strip()
        else:
            commit = next(line.split()[0] for line in (git / "packed-refs").read_text().splitlines()
                          if line.endswith(" " + ref_name))
    else:
        commit = head
    if commit != UPSTREAM_COMMIT:
        raise ValueError("PostTrainLab revision differs from the locked commit")
    sys.path.insert(0, str(path))
    from posttrainlab import train as upstream
    upstream.conversation = lambda row: messages(row) + [{"role": "assistant", "content": row["chosen"]}]
    upstream.preference_rows = lambda rows: (
        {"prompt": messages(row), "chosen": [{"role": "assistant", "content": row["chosen"]}],
         "rejected": [{"role": "assistant", "content": row["rejected"]}]}
        for row in rows
    )
    return upstream


def train_all(args, manifest):
    upstream = connect_upstream(args.upstream)
    protocol_path = args.scratch / "protocol.json"
    write_json(protocol_path, {"revision": (args.model/"revision.txt").read_text().strip(),
                               "weight_sha256": digest(args.model/"model.safetensors")})
    logs = {}
    for method in ("sft", "qlora", "dpo"):
        config = {"method": method, "seed": 1983, "rank": 4, "steps": 32,
                  "max_steps": 32, "batch_size": 2, "accumulation": 2, "max_length": 192,
                  "learning_rate": 0.00005 if method == "dpo" else 0.00012,
                  "save_steps": 16, "beta": 0.1}
        location = args.scratch / method
        cfg = args.scratch / (method + ".json")
        write_json(cfg, config)
        adapter = args.scratch / "sft" / "adapter"
        try:
            if method == "dpo" and not adapter.exists():
                raise FileNotFoundError("Missing successful SFT adapter")
            if not (location / "metrics-step-32.json").exists():
                upstream.train(SimpleNamespace(
                    config=cfg, protocol=protocol_path, model=str(args.model), output=location,
                    data=args.scratch, adapter=str(adapter) if method == "dpo" else None,
                    stop_after=None, resume=None,
                ))
            record = json.loads((location/"metrics-step-32.json").read_text())
            logs[method] = {"status": "completed", "adapter_sha256": digest(location/"adapter/adapter_model.safetensors"),
                            "trainer": record}
        except Exception as error:
            logs[method] = {"status": "failed", "error_type": type(error).__name__, "error": str(error)}
            print(method, "failed", repr(error), flush=True)
        import gc
        import torch
        gc.collect()
        torch.cuda.empty_cache()
        write_json(args.output / "training.json", {"upstream": UPSTREAM_COMMIT, "data": manifest, "experiments": logs})
    return logs


def evaluate(args, logs):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    rows = read_rows(args.scratch/"test.jsonl")
    reported = []
    table = {}
    agreements = {}
    for mode in ("base", "prompt", "sft", "qlora", "dpo"):
        if mode in logs and logs[mode]["status"] != "completed":
            continue
        model = AutoModelForCausalLM.from_pretrained(
            args.model, torch_dtype=torch.bfloat16, device_map={"": 0}, local_files_only=True
        )
        if mode in logs:
            model = PeftModel.from_pretrained(model, args.scratch/mode/"adapter")
        model.eval()
        start = time.perf_counter()
        margins = []
        for row in rows:
            prefix = tokenizer.apply_chat_template(messages(row, mode != "base"),
                                                   tokenize=True, add_generation_prompt=True, return_dict=False)
            scores = []
            for text in [row["chosen"], row["rejected"]]:
                target = tokenizer(text, add_special_tokens=False).input_ids
                indexes = torch.tensor([prefix + target], device="cuda")
                with torch.inference_mode():
                    distribution = model(indexes).logits[0, len(prefix)-1:-1, :].float()
                    score = -torch.nn.functional.cross_entropy(distribution, torch.tensor(target, device="cuda")).item()
                scores.append(score)
            margin = scores[0] - scores[1]
            margins.append(margin)
            reported.append({"pair_id": row["pair_id"], "mode": mode, "margin": margin,
                             "human_vote_counts": row["votes"]})
        agreements[mode] = [int(margin > 0) for margin in margins]
        record = {"n": len(margins), "agreements": sum(agreements[mode]),
                  "mean_margin": statistics.mean(margins), "seconds": time.perf_counter()-start}
        baselines = ("base", "sft") if mode == "dpo" else ("base",)
        for baseline in baselines:
            if mode == baseline or baseline not in agreements:
                continue
            change = [current - previous for current, previous in zip(agreements[mode], agreements[baseline])]
            record[f"paired_agreement_vs_{baseline}"] = {"mean": statistics.mean(change),
                                                          "bootstrap_95": bootstrap(change, 624, 2000)}
        table[mode] = record
        del model
        import gc
        gc.collect()
        torch.cuda.empty_cache()
        print("Japanese held-out", mode, table[mode], flush=True)
    write_rows(args.output / "scores.jsonl", reported)
    write_json(args.output / "scores-summary.json", table)


def main():
    cli = ArgumentParser(description=__doc__)
    for name in ("source", "scratch", "output", "upstream", "model"):
        cli.add_argument("--" + name, required=True, type=Path)
    cli.add_argument("--prepare-only", action="store_true")
    args = cli.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = build(args.source, args.scratch)
    write_json(args.output / "dataset.json", manifest)
    if not args.prepare_only:
        logs = train_all(args, manifest)
        evaluate(args, logs)


if __name__ == "__main__":
    main()
