# AdCreativeForge

**Product-conditioned image generation, bilingual advertising copy, and offline creative evaluation on one laptop GPU.**

AdCreativeForge studies how prompt design, diffusion LoRA and reference-image conditioning change creative quality for unseen e-commerce products. Its pilot uses Amazon Berkeley Objects drinkware, a frozen SKU-group split and matched seeds across eight image-generation arms. The evaluation tracks alignment, product similarity, text artifacts, model judgments, GPU memory and latency. These are offline quality measures. Click-through rates and conversions require a separate online experiment.

[Experiments](docs/EXPERIMENTS.md) · [Technical choices](docs/TECHNICAL_CHOICES.md) · [Data card](docs/DATA_CARD.md) · [Model card](docs/MODEL_CARD.md) · [Independent review](docs/REVIEW_PROTOCOL.md) · [Interview questions](docs/INTERVIEW.md) · [Résumé](docs/RESUME.md)

## Measured pilot

| Result | Observation |
| --- | --- |
| SD 1.5 LoRA | 120 optimizer updates with checkpoint recovery on RTX 4060 Laptop. Peak PyTorch reservation was 2,128 MiB. |
| Paired independent image test | 192 candidates across 12 held-out SKUs. Warm median generation time was 2.68 s. |
| Reference conditioning | +0.234 DINOv2 and −0.018 CLIP in matched factorial contrasts. |
| LoRA identity effect | +0.006 DINOv2 with a 95% product-bootstrap interval spanning zero. |
| Localized Qwen copy | Chinese script in 24/24 Chinese requests. Claim flags in 8/12 baseline texts and 2/12 grounded texts. |
| SVD XT probe | 14 real image-conditioned frames. Generation took 238.50 s at 4,604 MiB peak PyTorch reservation. |

IP-Adapter alone led the predeclared mean ranking score. The independent human review remains pending and the image-stage metrics describe offline proxies. [Raw and paired results](sessions/pilot/metrics/aggregate.json)

![Paired SD 1.5, LoRA and IP-Adapter results on test SKUs](sessions/pilot/paired-samples.png)

## Architecture

```mermaid
flowchart LR
    A[ABO catalog metadata and views] --> B[Group split and SHA-256 manifest]
    B --> C[Train images and weak captions]
    C --> D[Frozen VAE and CLIP encoder]
    D --> E[CUDA UNet LoRA]
    E --> F[Diffusers factorial inference]
    B --> G[Test SKU brief and conditioning view]
    G --> F
    G --> Q[Local bilingual Qwen]
    F --> H[CLIP, DINOv2, OCR and SmolVLM]
    B --> I[Held-out alternate views]
    I --> H
    H --> J[Paired estimates and candidate ranking]
    H --> K[Blinded review packet]
    Q --> L[Claim screens and raw copy]
    J --> M[Local Gradio explorer]
    L --> M
```

## Reproduce locally

Use WSL2 on a CUDA-capable system. The reference path targets Ubuntu, Python 3.12 and an NVIDIA laptop GPU. Download upstream snapshots on a connection with sufficient disk space and bandwidth. Model revisions and required files are locked in [configs/models.json](configs/models.json).

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e '.[models,ocr,test]'
python -c 'import torch; print(torch.__version__, torch.cuda.get_device_name()); assert torch.cuda.is_available()'
python scripts/fetch_models.py "$PWD/.cache/models"
python -m pytest -q
```

The attributed processed pilot is under `data/processed`. Rebuild from the two official source archives with the release recipe below. Data provenance includes both input SHA-256 digests.

```bash
acf prepare --cache data/raw --output runs/rebuilt-data --train 36 --val 8 --test 12 --seed 173
ACF_MODELS="$PWD/.cache/models" bash scripts/pilot.sh
```

The pilot writes separate directories for training, image candidates, metrics, copy and review. It saves a step-four checkpoint, resumes to step 120 and uses that fixed endpoint for image evaluation. The factorial labels are `p` for engineered prompt, `l` for LoRA and `i` for reference conditioning. A zero disables the respective factor. Compare `p0l0i0` to the other arms and inspect each metric. The inference path uses the same resolution, steps, seed and safety checker across arms.

To match the retained training stack, install `torch==2.1.2` and `torchvision==0.16.2` from the CUDA 12.1 PyTorch index in a separate Python 3.10 environment, then install [requirements/train-cu121.txt](requirements/train-cu121.txt) and the local package using `python -m pip install -e . --no-deps`. Use the same manifest and configuration with `acf train --until 2`, followed by `--until 4 --resume` and `--resume`. The modern environment handles benchmark generation and evaluators.

To generate a smaller benchmark, call `acf benchmark --help` for split, arm and product limits. `acf evaluate` checks candidate digests, records scores and ranks, and produces paired bootstrap intervals using the product as the resampling unit.

Use the `p0l0i1` arm for the pilot's identity-first setting. `acf optimize` selects among a bounded set of candidates using CLIP, alternate-view DINOv2 and an OCR penalty. It accepts a LoRA adapter as an experimental option. `acf copy-one` accepts a custom product category, color, market, audience, style and output language.

## Explore results

```bash
python -m pip install -e '.[demo]'
acf demo --benchmark runs/pilot/benchmark --metrics runs/pilot/metrics \
  --manifest data/processed/manifest.jsonl --copy runs/pilot/copy/copy.jsonl
```

The Gradio explorer runs on loopback and displays the retained candidates and copy. Use the CLI for actual model execution. The implementation has no API-key dependency for public local artifacts.

To open the recorded candidate, pass `sessions/pilot/benchmark`, `sessions/pilot/metrics` and `sessions/pilot/copy-localized/copy.jsonl` to the same command.

## Reproduce the video probe

```bash
python -m pip install -e '.[video]'
python scripts/fetch_models.py "$PWD/.cache/models" --only svd
acf video --source data/processed/images/61izEZdhlaL.png \
  --output runs/pilot/video --model "$PWD/.cache/models/svd" \
  --dino "$PWD/.cache/models/dino" --seed 503
```

[Recorded clip](sessions/pilot/video/sample.mp4) · [Measurements](sessions/pilot/video/measurement.json)

## Licenses

The implementation uses MIT. Catalog data and images carry ABO's CC BY 4.0 terms with credits to Amazon.com. Upstream models and the derived diffusion LoRA follow their respective model licenses. See the [data card](docs/DATA_CARD.md) and [model card](docs/MODEL_CARD.md).
