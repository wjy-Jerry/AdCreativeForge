# v0.3 model card

| Model | Use in the experiment | Weight source |
| --- | --- | --- |
| OpenAI CLIP ViT-B/32 | Frozen reference, residual projections, two-tower LoRA, and visual/text feature encoding for an independent reward | [OpenAI CLIP](https://huggingface.co/openai/clip-vit-base-patch32) |
| Cross-attention reranker | Text token queries over a fixed 4×4 image patch grid. Applies a bounded residual to the top ten dual candidates per direction. | [Alignment source](../src/adcreativeforge/alignment.py) |
| SVD XT and AnimateDiff | Temporal diffusion and motion/frame-conditioning probes | [SVD XT](https://huggingface.co/stabilityai/stable-video-diffusion-img2vid-xt) [AnimateDiff SparseCtrl](https://huggingface.co/guoyww/animatediff-sparsectrl-rgb) |
| SANA-Video 2B | Experimental native I2V with offload and optional NF4 transformer storage | [SANA-Video 480p](https://huggingface.co/Efficient-Large-Model/SANA-Video_2B_480p_diffusers) |
| Sana 600M | Frozen VAE and text conditions with parameter-efficient velocity regression on the DiT | [Sana 600M](https://huggingface.co/Efficient-Large-Model/Sana_600M_512px_diffusers) |
| SDXL Turbo and FLUX.2 klein 4B | Historical configurations retained for matched small inference cases | [SDXL Turbo](https://huggingface.co/stabilityai/sdxl-turbo) [FLUX.2 klein 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) |
| SD 1.5 with IP-Adapter | Fixed request budget and metric-triggered image control | [SD 1.5](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5) [IP-Adapter](https://huggingface.co/h94/IP-Adapter) |

Each derived model follows its input checkpoint and data terms. Review the pinned upstream terms before reuse. The released trainable tensors are compact adapters or small heads. They require pinned base weights and their recorded architecture and config. The visual pairwise reward learns from general generated-image preferences. Evaluate its transfer before using it to select marketplace assets.

Exact-mask retention is an explicit image operation. It can retain shadows, freeze product motion or preserve an incorrect matte. Region motion, local texture, shape, exposed wordmarks and semantic scores have distinct failure modes. Use the paired raw evidence and review tools when interpreting them. [Experiment results](V03_EXPERIMENTS.md)

## Optional modern I2V reproduction

Install the modern video requirements in a separate CUDA environment. Start with the stock baseline cache for DINOv2, then fetch and verify the 480p model into the named directory. Its published model archive is much larger than the GPU. The local probe uses component offload, a small input rectangle, and a short clip. The legacy AnimateDiff probe uses the same CLI with `--model animate --precision fp16` and the v0.2 `motion` and `sparse` snapshots.

```bash
python -m pip install -r requirements/v03-modern-video.txt
python scripts/fetch_v03_video_model.py --lock configs/v03-video-model.json --output .cache/models/sana-video
HF_HUB_OFFLINE=1 python -m adcreativeforge.video_extended --model sana --precision bf16 \
  --models .cache/models --manifest data/catalog-v02/manifest.jsonl --config configs/v03-video.json \
  --output runs/sana-video-bf16
```

For the quantized run, select `--precision nf4` and a new destination. Triton on Linux may need the Python development headers and a C compiler. Interpret this as a placement and execution probe. Equal prompts and sampler step counts do not equalize model compute or architecture.
