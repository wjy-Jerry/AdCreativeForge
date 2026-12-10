# Experiment report

AdCreativeForge evaluates a narrow product-image generation task using a fixed Amazon Berkeley Objects subset, 36 training groups, 8 validation groups, and 12 test groups. Every product contributes two catalog views. Verify the released digest manifest before running an experiment. See the [data card](DATA_CARD.md).

## Protocol

- Train a rank-four LoRA on SD 1.5 UNet attention, batch size one with two accumulated microbatches, at 256 pixels.
- Save the fourth step and resume toward the fixed 120-step endpoint. Use fixed-noise validation loss for diagnostics.
- On the independent test split, pair each SKU and seed across all eight combinations of prompt engineering, LoRA and image conditioning. Use a 384-pixel output and 16 denoising steps.
- Evaluate CLIP with a shared brief. Evaluate DINOv2 against the alternate view. Record SmolVLM attribute decisions and OCR detections alongside the composite ranking.
- Report matched effects and 95% product-level bootstrap intervals. Interpret the intervals as descriptive for a very small pilot and avoid multiple-comparison significance claims.
- Compare Qwen baseline and facts-constrained prompts in both Chinese and English. Save generated strings, timing and deterministic screening results.
- For human review, sample complete arm sets per product and present blinded pairs. Keep external ratings independent from the proxy outputs.

## Observations and limits

### CUDA smoke and checkpoint recovery

The WSL2 RTX 4060 Laptop run used the actual SD 1.5 base and the 72 training images from the release manifest. The first invocation wrote step 2. The second invocation resumed from that state and wrote step 4. All four attempted FP16-scaled optimizer steps updated weights. The adapter has 797,184 trainable parameters.

| Result | Measured value |
| --- | ---: |
| Peak PyTorch allocation | 2,092.86 MiB |
| Peak PyTorch reservation | 2,128 MiB |
| Cumulative optimizer-step time | 2.86 s |
| First invocation wall time | 112.71 s |
| Resume invocation wall time | 106.83 s |
| Fixed validation MSE at step 0 | 0.076172 |
| Fixed validation MSE at step 4 | 0.075569 |

Model loading over the WSL-mounted Windows filesystem dominates this short run. The fixed six-image validation probe demonstrates a working evaluation path. The sample size and four updates provide little evidence about creative quality. [Raw losses, environments and checkpoints](../sessions/cuda-smoke/train/)

### Diffusion LoRA pilot

The verified CUDA checkpoint continued from step 4 to step 120 in the same PyTorch 2.1.2 and CUDA 12.1 training environment. All 120 FP16-scaled optimizer steps updated weights. The final run retained a fixed training schedule and selected the final checkpoint before the independent test.

| Training result | Measured value |
| --- | ---: |
| Total optimizer-step time | 63.29 s |
| Step 4 to step 120 invocation wall time | 178.68 s |
| Peak PyTorch allocation and reservation | 2,092.86 MiB / 2,128 MiB |
| Fixed validation MSE at steps 0 / 40 / 80 / 120 | 0.076172 / 0.067314 / 0.061365 / 0.059571 |

The wall time includes encoding, model loading, validation and checkpoint writes. The validation decline measures the denoising objective on six images and a fixed random draw per image. [Loss curve](../sessions/pilot/train/loss.svg) [Raw steps](../sessions/pilot/train/steps.jsonl) [Final safetensors](../sessions/pilot/train/checkpoint-000120/pytorch_lora_weights.safetensors)

The project records actual run outcomes under [sessions](../sessions/). The ABO split construction and host CUDA audit have separate evidence. A public-data holdout and image quality proxies cannot establish commercial lift. The pretraining overlap, narrow category, simple prompts and small test sample constrain generalization.

Domain-specific copy training is gated on obtaining high-quality advertising instruction examples and independent preference pairs with attributable licenses. The current benchmark uses catalog facts and zero-shot prompting.
