# AdCreativeForge

**A reproducible research platform for product-preserving e-commerce creative generation.**

AdCreativeForge uses a four-category ABO catalog, a grouped and perceptually deduplicated holdout, real CUDA LoRA training and a matched comparison of product conditioning methods. It exposes the trade-off between preserving the SKU and changing the background with separately recorded proxies. The original drinkware release remains available with its historical evidence.

[Experiment report](docs/V02_EXPERIMENTS.md) · [Data card](docs/V02_DATA_CARD.md) · [Model card](docs/V02_MODEL_CARD.md) · [Acceptance](docs/V02_ACCEPTANCE.md) · [Shopee-focused résumé](docs/V02_RESUME.md) · [Interview questions](docs/V02_INTERVIEW.md) · [v0.1.0-rc.1](https://github.com/wjy-Jerry/AdCreativeForge/releases/tag/v0.1.0-rc.1)

## Measured on RTX 4060 Laptop

| Result | Observation |
| --- | --- |
| Transfer LoRA | 96 CUDA optimizer updates, 1,998 MiB peak allocator reservation. |
| Independent image benchmark | 448 test candidates, 1.114 s warm median and 5,126 MiB peak reservation for the shared pipeline stack. |
| Mask-guided Inpaint | +0.291 alternate-view DINOv2 versus base, with product-bootstrap CI [0.242, 0.340]. |
| Exact pixel ablation | 0.27% exact foreground pixels before compositing and 100% inside the inferred mask after compositing. |
| Cross-category LoRA | Phone-case DINOv2 delta +0.144. Held-out chair delta +0.026 with an interval spanning zero. |
| Best-of-7 | Fixed-feature DINOv2 0.543, learned proxy 0.528, oracle 0.577 across 61 complete SKUs. |

![Paired candidate outputs from all four test categories](sessions/v02/paired-samples.png)

## Study design

- **240 products across four categories.** The fixed partition contains 144 training, 32 validation and 64 held-out products. The transfer LoRA excludes chair training SKUs.
- **Controlled image comparison.** Tune IP-Adapter scale/CFG and inpainting strength on validation. Freeze the selected configurations before evaluating base, LoRA, IP-Adapter, Canny ControlNet, foreground paste, mask-guided inpainting and IP-Adapter plus inpainting.
- **Separate measurements.** Record CLIP, alternate-view DINOv2, local patch correspondence, color, shape, exact-mask pixels, OCR, order-balanced SmolVLM choices, latency and allocator memory. Use product-level resampling for paired intervals.
- **Study ranking and copy.** Compare fixed and learned ranking at matched candidate budgets. DINO-based preferences remain exploratory. Collect independent visual judgments using the blinded packet and preference importer. Compare local free generation with a finite facts-only copy renderer.

## Architecture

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

## Reproduce the main experiment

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

## Browse retained results

```bash
python -m pip install -e '.[demo]'
acf demo --benchmark sessions/v02/test --metrics sessions/v02/test \
  --manifest data/catalog-v02/manifest.jsonl --copy sessions/v02/copy/copy.jsonl
```

The explorer serves local retained candidates on loopback. See the experiment report for quantitative results, exceptions and exact evidence paths.

## Rights and scope

Project code uses MIT. Catalog data uses ABO's CC BY 4.0 terms. Weights follow the source model terms. Japanese preference post-training is a research-only experiment on the CC BY-NC-SA AdParaphrase-v2.0 partition. The code and evidence omit its raw text and derived weights. Offline proxies describe image and copy properties. Business performance requires a separately randomized online study.

