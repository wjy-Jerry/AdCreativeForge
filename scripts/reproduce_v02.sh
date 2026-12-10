#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
model_root="${ACF_MODELS:?Set ACF_MODELS to the absolute local model directory}"
train_python="${ACF_TRAIN_PYTHON:-python}"
study_python="${ACF_STUDY_PYTHON:-python}"
out="${ACF_RUNS:-runs/reproduction-v02}"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
manifest=data/catalog-v02/manifest.jsonl
config=configs/v02-study.json
adapter="$out/train/checkpoint-000096/pytorch_lora_weights.safetensors"
if [[ ! -s "$adapter" ]]; then
  "$train_python" -m adcreativeforge.cli train --config configs/v02-train.json \
    --manifest data/catalog-v02/transfer-manifest.jsonl --output "$out/train" --model-path "$model_root/sd15"
fi
study() {
  "$study_python" -m adcreativeforge.study "$@" --manifest "$manifest" --config "$config" --models "$model_root"
}
study generate --stage val --run "$out/validation"
study score --run "$out/validation"
study lock --run "$out/validation" --lock "$out/lock.json"
study generate --stage test --run "$out/test" --adapter "$adapter" --lock "$out/lock.json"
study score --run "$out/test" --judge-per-category 2
"$study_python" -m adcreativeforge.preference proxy --validation "$out/validation/scores.jsonl" \
  --test "$out/test/scores.jsonl" --output "$out/proxy-rank"
"$study_python" -m adcreativeforge.copy_research --manifest "$manifest" \
  --model "$model_root/qwen" --output "$out/copy"
