# v0.2 Model Card

The SD 1.5 adapter trains rank-four attention LoRA on 216 images across three ABO categories. Conditioning compares text-only generation, the adapter, IP-Adapter, Canny ControlNet, masked background compositing, 4-channel inpainting and its IP-Adapter combination. The 4-channel inpainting path uses the same pretrained UNet with a mask-conditioned denoising procedure. A final binary composite preserves source pixels under the inferred foreground. Pixel invariance is guaranteed only inside that mask.

| Role | Source |
| --- | --- |
| SD 1.5 and LoRA | [Pinned SD 1.5](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5) and its CreativeML OpenRAIL-M terms |
| Image conditioning | [IP-Adapter](https://huggingface.co/h94/IP-Adapter) |
| Edge conditioning | [ControlNet v1.1 Canny](https://huggingface.co/lllyasviel/control_v11p_sd15_canny) |
| Modern image probes | [SDXL Turbo and its pinned Stability AI Community License](https://huggingface.co/stabilityai/sdxl-turbo/blob/71153311d3dbb46851df1931d3ca6e939de83304/LICENSE.md), [Sana 600M, Apache 2.0](https://huggingface.co/Efficient-Large-Model/Sana_600M_512px_diffusers), [FLUX.2 klein 4B, Apache 2.0](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) |
| Temporal probes | [SVD XT](https://huggingface.co/stabilityai/stable-video-diffusion-img2vid-xt), [AnimateDiff SparseCtrl RGB](https://huggingface.co/guoyww/animatediff-sparsectrl-rgb) |
| Copy and evaluation | [Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct), [OpenAI CLIP](https://huggingface.co/openai/clip-vit-base-patch32), [DINOv2-small](https://huggingface.co/facebook/dinov2-small), [SmolVLM-256M](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct) |

Review the individual checkpoint terms before using a probe in an advertising system. The neutral-background mask can keep shadows, remove translucent material or misinterpret competing product views. The boundary and shape metrics use engineering proxies. OCR evaluates legible wordmarks. Decorative logos need annotated regions and independent evaluation. The trained proxy ranker is selected with alternate-view DINOv2 labels and cannot establish human preference. [Experiments](V02_EXPERIMENTS.md)

## Probe reproduction

Use the main benchmark CUDA environment and install the `video` extra for MP4 encoding. Fetch the baseline cache and the optional revisions used by each probe. Each invocation writes candidate or frame files and a JSON measurement. The CUDA memory columns use PyTorch allocator peaks.

```bash
python -m pip install -e '.[video]'
python scripts/fetch_models.py "$PWD/.cache/models" --lock configs/v02-models.json \
  --only sdxl sana flux_alt klein motion sparse
export HF_HUB_OFFLINE=1
manifest=data/catalog-v02/manifest.jsonl
python -m adcreativeforge.model_probes sdxl --manifest "$manifest" \
  --models .cache/models --output runs/sdxl
python -m adcreativeforge.model_probes svd --manifest "$manifest" \
  --models .cache/models --output runs/svd
```

Select `--setting resident --samples 1` or `--setting sliced --samples 1` for the matched SDXL memory check. Select `animatediff` for the SparseCtrl clip. Use a separate CUDA environment with Transformers 4.57.6 and bitsandbytes 0.48.2 for quantized probes. FLUX.2 additionally uses Diffusers 0.37.1. Triton compiles a small CUDA extension on first use and needs the host C compiler and Python development headers. Select `sana --setting int8` or `klein --samples 2` with the same manifest and cache switches. [Optional checkpoint hashes](../sessions/v02/upstream-checksums.json) [Quantization setup failure](../sessions/v02/attempts/quantization-preflight.txt)
