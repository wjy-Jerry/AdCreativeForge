# AdCreativeForge

**A reproducible research platform for product-preserving e-commerce creative generation.**

AdCreativeForge is a local CUDA research platform for product-level image–text alignment, preference learning, conditioned diffusion, and quality feedback. Experiments use a grouped and perceptually screened four-category ABO catalog. All prior release evidence remains available at its tag.

[v0.3 experiments](docs/V03_EXPERIMENTS.md) · [Acceptance](docs/V03_ACCEPTANCE.md) · [Research and audit](docs/V03_RESEARCH.md) · [Data card](docs/V03_DATA_CARD.md) · [Model card](docs/V03_MODEL_CARD.md) · [Shopee résumé](docs/V03_RESUME.md) · [68 new interview questions](docs/V03_INTERVIEW.md)

## v0.3 study design

- Fit CLIP-compatible projections, same-category hard-mined alignment, two-tower LoRA, and top-ten cross-attention with real CUDA gradients. The fusion arm improved paired bidirectional MRR by 0.0683 across 64 independent catalog products (95% SKU bootstrap interval 0.0230–0.1157).
- Isolate video validation and test SKUs. Select reference conditions with identity and motion thresholds, evaluate source-to-frame drift, and keep explicit foreground compositing as a separate arm.
- Fit visual pairwise utility with a pinned, publicly licensed generic human-ranking corpus. Use anonymous offline packets for independent merchant review.
- Compare a frozen generator, validated Sana DiT adapters, and equal-budget creative feedback with fixed and learned selection. Store candidate-level evidence and Pareto frontiers. Offline measures describe the creative and the task.

![Held-out catalog image and text embeddings](sessions/v03/alignment/embedding.png)

```mermaid
flowchart LR
    A[Attributed catalog manifest] --> B[SKU-disjoint partitions]
    B --> C[Dual encoder and hard negatives]
    C --> D[Token-to-patch reranker]
    B --> E[Video motion and reference controls]
    B --> F[Flow-matching Sana LoRA]
    G[Licensed human image ranks] --> H[Pairwise visual utility]
    B --> I[Controlled product generation]
    I --> J[Evaluate and refine at fixed budget]
    H --> J
    J --> K[Paired independent metrics and Pareto fronts]
    D --> L[Local evidence browser]
    E --> L
    K --> L
```

## Reproduce v0.3 on WSL2

Use Python 3.12 and a CUDA-capable GPU. Keep downloaded model weights and training scratch on the Linux filesystem if using WSL2. The alignment run uses PyTorch 2.7.1 CUDA 12.8, Transformers 4.56.2 and PEFT 0.17.1. The main Diffusers stack is 0.35.2. [Modern video runtime pins](requirements/v03-modern-video.txt)

```bash
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e '.[models,study,analysis,ocr,video,test]'
python scripts/fetch_models.py "$PWD/.cache/models"
python scripts/fetch_models.py "$PWD/.cache/models" --lock configs/v02-models.json --only sana motion sparse
python scripts/fetch_v03_rewards.py --config configs/v03-reward-source.json --output .cache/image-reward
ACF_MODELS="$PWD/.cache/models" ACF_REWARD_SOURCE="$PWD/.cache/image-reward" bash scripts/reproduce_v03.sh
python scripts/verify_v03.py --extended
```

The reproduction script writes a fresh directory under `runs/`. The optional modern I2V checkpoint needs additional disk and its dedicated environment. [Weights and model terms](docs/V03_MODEL_CARD.md)

```bash
python -m pip install -e '.[demo]'
acf demo --benchmark sessions/v02/test --metrics sessions/v02/test \
  --manifest data/catalog-v02/manifest.jsonl --copy sessions/v02/copy/copy.jsonl --research sessions/v03
```

## Historical v0.2 baseline

[v0.2 experiment report](docs/V02_EXPERIMENTS.md) · [v0.2 acceptance](docs/V02_ACCEPTANCE.md) · [v0.1.0-rc.1](https://github.com/wjy-Jerry/AdCreativeForge/releases/tag/v0.1.0-rc.1) · [v0.2.0-rc.1](https://github.com/wjy-Jerry/AdCreativeForge/releases/tag/v0.2.0-rc.1)

### Measurements on RTX 4060 Laptop

| Result | Observation |
| --- | --- |
| Transfer LoRA | 96 CUDA optimizer updates, 1,998 MiB peak allocator reservation. |
| Independent image benchmark | 448 test candidates, 1.114 s warm median and 5,126 MiB peak reservation for the shared pipeline stack. |
| Mask-guided Inpaint | +0.291 alternate-view DINOv2 versus base, with product-bootstrap CI [0.242, 0.340]. |
| Exact pixel ablation | 0.27% exact foreground pixels before compositing and 100% inside the inferred mask after compositing. |
| Cross-category LoRA | Phone-case DINOv2 delta +0.144. Held-out chair delta +0.026 with an interval spanning zero. |
| Best-of-7 | Fixed-feature DINOv2 0.543, learned proxy 0.528, oracle 0.577 across 61 complete SKUs. |

![Paired candidate outputs from all four test categories](sessions/v02/paired-samples.png)

### Study design

- **240 products across four categories.** The fixed partition contains 144 training, 32 validation and 64 held-out products. The transfer LoRA excludes chair training SKUs.
- **Controlled image comparison.** Tune IP-Adapter scale/CFG and inpainting strength on validation. Freeze the selected configurations before evaluating base, LoRA, IP-Adapter, Canny ControlNet, foreground paste, mask-guided inpainting and IP-Adapter plus inpainting.
- **Separate measurements.** Record CLIP, alternate-view DINOv2, local patch correspondence, color, shape, exact-mask pixels, OCR, order-balanced SmolVLM choices, latency and allocator memory. Use product-level resampling for paired intervals.
- **Study ranking and copy.** Compare fixed and learned ranking at matched candidate budgets. DINO-based preferences remain exploratory. Collect independent visual judgments using the blinded packet and preference importer. Compare local free generation with a finite facts-only copy renderer.

### Architecture

```mermaid
flowchart LR
    A[ABO catalog and source digests] --> B[Grouped split and perceptual dedupe]
    B --> C[Three-class GPU LoRA]
    B --> D[Validation refs and masks]
    D --> E[Scale / CFG / denoising grid]
    E --> F[Frozen validation selection]
    B --> G[64 unseen SKU briefs]
    C --> H[Seven paired generation arms]
    F --> H
    G --> H
    G --> I[Bilingual Qwen copy]
    H --> J[Global and local image scoring]
    J --> K[Per-category estimates and Best-of-N]
    J --> L[Blinded external review]
    H --> M[Open model and temporal probes]
    K --> N[Local Gradio results explorer]
    I --> N
```

### Reproduce the v0.2 comparison

Use WSL2 with a CUDA-capable GPU. The measured training uses the CUDA 12.1 environment in [requirements/train-cu121.txt](requirements/train-cu121.txt). Benchmark inference and scoring use PyTorch 2.7.1 CUDA 12.8, Diffusers 0.35.2 and Transformers 4.56.2.

```bash
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e '.[models,study,ocr,test]'
python scripts/fetch_models.py "$PWD/.cache/models"
python scripts/fetch_models.py "$PWD/.cache/models" --lock configs/v02-models.json --only control
python -m pytest -q
ACF_MODELS="$PWD/.cache/models" bash scripts/reproduce_v02.sh
```

Set `ACF_TRAIN_PYTHON` to the Python executable in the CUDA 12.1 training environment to match the recorded LoRA run. The modern Python environment handles the image comparison and evaluators.

Use the retained catalog for exact input bytes. Build a new copy from the same source archives with the build command. The original detector fingerprints were computed in WSL with Pillow 13.0. Use `--strict-pixels` in that environment to recompute them, or use hash verification of the retained manifest and images on another platform.

```bash
python -m adcreativeforge.catalog --verify --output data/catalog-v02 \
  --historical data/processed/manifest.jsonl
python -m adcreativeforge.catalog --output runs/rebuilt-v02 --cache data/raw \
  --historical data/processed/manifest.jsonl
```

The reproduction script writes to `runs/reproduction-v02` by default. See the [model card](docs/V02_MODEL_CARD.md) for optional backbone and video probes, their runtime environments and checkpoint terms.

Reproduce the harder VLM color control against retained candidates with the pinned SmolVLM snapshot. Use `CUDA_VISIBLE_DEVICES=''` for the CPU FP32 comparison.

```bash
python scripts/evaluate_v02_color_foil.py --manifest data/catalog-v02/manifest.jsonl \
  --run sessions/v02/test --model .cache/models/vlm --output runs/vlm-color-foil
```

For the Japanese license-limited research study, install [requirements/v02-posttrain.txt](requirements/v02-posttrain.txt) in a separate CUDA environment. Check out [PostTrainLab at the frozen revision](https://github.com/wjy-Jerry/PostTrainLab/tree/1f9be1be697fca05872b5834f0a3f4e541eff040), then use the pinned `ads` snapshot and `scripts/posttrain_adparaphrase.py`. Keep `--scratch` outside shared evidence so it can contain the language data and local adapters.

```bash
python scripts/fetch_models.py "$PWD/.cache/models" --lock configs/v02-models.json --only ads
python scripts/posttrain_adparaphrase.py --source .cache/models/v02-models/ads \
  --model .cache/models/qwen --upstream /path/to/pinned/PostTrainLab \
  --scratch .cache/adparaphrase-research --output runs/adparaphrase
```

### Browse v0.2 results

```bash
python -m pip install -e '.[demo]'
acf demo --benchmark sessions/v02/test --metrics sessions/v02/test \
  --manifest data/catalog-v02/manifest.jsonl --copy sessions/v02/copy/copy.jsonl
```

The explorer serves local retained candidates on loopback. See the experiment report for quantitative results, exceptions and exact evidence paths.

## Rights and scope

Project code uses MIT. Catalog data uses ABO's CC BY 4.0 terms. Weights follow the source model terms. Japanese preference post-training is a research-only experiment on the CC BY-NC-SA AdParaphrase-v2.0 partition. The code and evidence omit its raw text and derived weights. Offline proxies describe image and copy properties. Business performance requires a separately randomized online study.

