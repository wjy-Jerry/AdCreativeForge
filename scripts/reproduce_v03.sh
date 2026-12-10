#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
models="${ACF_MODELS:?Set ACF_MODELS to the local pinned model cache}"
rewards="${ACF_REWARD_SOURCE:?Set ACF_REWARD_SOURCE to the verified ImageRewardDB shards}"
out="${ACF_RUNS:-runs/reproduction-v03}"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
manifest=data/catalog-v02/manifest.jsonl
python -m adcreativeforge.alignment --manifest "$manifest" --config configs/v03-alignment.json \
    --model "$models/clip" --output "$out/alignment"
for stage in validate lock test summarize; do
    python -m adcreativeforge.video_consistency "$stage" --manifest "$manifest" --config configs/v03-video.json \
        --models "$models" --output "$out/video" --lock "$out/video/lock.json"
done
python -m adcreativeforge.visual_reward --source "$rewards" --model "$models/clip" \
    --config configs/v03-reward-source.json --output "$out/reward"
python -m adcreativeforge.sana_tuning --manifest "$manifest" --config configs/v03-sana.json \
    --models "$models" --output "$out/sana"
python -m adcreativeforge.feedback --manifest "$manifest" --config configs/v03-feedback.json --models "$models" \
    --output "$out/feedback" --copy sessions/v02/copy/copy.jsonl --reward "$out/reward/multimodal/selected.safetensors"
python scripts/plot_v03_alignment.py --run "$out/alignment" --manifest "$manifest"
python scripts/plot_v03_studies.py --run "$out"
