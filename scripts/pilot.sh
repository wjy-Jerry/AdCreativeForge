#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src"
export TOKENIZERS_PARALLELISM=false
export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
py="${ACF_PYTHON:-python}"
models="${ACF_MODELS:?Set ACF_MODELS to the directory containing experiment checkpoints}"
manifest="${ACF_MANIFEST:-data/processed/manifest.jsonl}"
out="${ACF_RUNS:-runs/pilot}"
mkdir -p "$out"
run() {
  "$py" -m adcreativeforge.cli "$@"
}
if [[ ! -f "$out/train/summary.json" ]]; then
  run train --config configs/sd15-pilot.json --manifest "$manifest" --output "$out/train" --model-path "$models/sd15" --until 4
fi
current="$("$py" -c 'import json,sys; print(json.load(open(sys.argv[1]))["completed_step"])' "$out/train/summary.json")"
if [[ "$current" -lt 120 ]]; then
  run train --config configs/sd15-pilot.json --manifest "$manifest" --output "$out/train" --model-path "$models/sd15" --resume
fi
run benchmark --config configs/benchmark.json --manifest "$manifest" --output "$out/benchmark" \
  --model "$models/sd15" --adapter "$out/train/checkpoint-000120/pytorch_lora_weights.safetensors" --ip-model "$models/ip"
run evaluate --config configs/benchmark.json --manifest "$manifest" --candidates "$out/benchmark/candidates.jsonl" \
  --output "$out/metrics" --clip "$models/clip" --dino "$models/dino" --vlm "$models/vlm"
run copy --manifest "$manifest" --output "$out/copy" --model "$models/qwen"
run human --manifest "$manifest" --scores "$out/metrics/scores.jsonl" --output "$out/review" --candidates-root "$out/benchmark"
