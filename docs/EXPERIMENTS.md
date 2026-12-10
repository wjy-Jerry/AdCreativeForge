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

### Paired image generation

All 192 planned cells completed across 12 test products, two seeds and eight arms. All candidate SHA-256 checks passed. The pipeline retained the three safety-flagged outputs in its audit trail and excluded them from quality scores and ranking.

The synchronized warm median was 2.68 s per generated image, with 508.00 s total timed generation. Peak PyTorch allocation was 4,240.60 MiB and peak reservation was 4,674 MiB. This timing includes the safety checker and reference preprocessing in the shared loaded pipeline. PNG serialization, dataset file reads and cold model loading sit outside the timer. [Benchmark configuration](../sessions/pilot/benchmark/benchmark_config.json) [Raw candidates](../sessions/pilot/benchmark/candidates.jsonl)

In the paired example for B07MMY5K4F at seed 2027, reference conditioning carries over the translucent blue body and cup-cover cues. It still changes the spout, body contour and marks. The base and prompt-only arms depict a generic blue beverage cup. In B0896LJNLH, an alternate view includes a hand silhouette and a scale guide. DINOv2 comparison therefore measures more than the shape of the glass and can respond to reference framing. [Paired samples](../sessions/pilot/paired-samples.png) [B0896LJNLH alternate view](../data/processed/images/21xD1NzxObL.png)

### Independent image quality results

| Treatment | CLIP mean | DINOv2 mean | Ranking mean | OCR text | VLM attributes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base | 0.326 | 0.213 | 0.626 | 0/24 | 15/24 |
| IP-Adapter | 0.309 | 0.447 | 0.699 | 0/23 | 20/23 |
| LoRA | 0.327 | 0.218 | 0.628 | 0/24 | 21/24 |
| LoRA + IP-Adapter | 0.312 | 0.430 | 0.686 | 2/24 | 21/24 |
| Engineered prompt | 0.326 | 0.191 | 0.615 | 1/24 | 23/24 |
| Engineered prompt + IP-Adapter | 0.312 | 0.427 | 0.685 | 2/23 | 19/23 |
| Engineered prompt + LoRA | 0.337 | 0.190 | 0.621 | 0/24 | 23/24 |
| Engineered prompt + LoRA + IP-Adapter | 0.308 | 0.450 | 0.691 | 2/23 | 21/23 |

The reference-conditioning main effect was **+0.2344 DINOv2 cosine** (95% product bootstrap 0.1602 to 0.3052) and **−0.0184 CLIP cosine** (−0.0262 to −0.0101). The LoRA main effect was +0.0060 DINOv2 with an interval spanning zero (−0.0118 to 0.0256). LoRA's lower validation MSE did not translate into a clear identity gain on this test.

The predeclared ranker uses rescaled cosine values with weights 0.35 CLIP and 0.65 DINOv2 and subtracts 0.10 for detected unexpected text. IP-Adapter alone had the highest mean ranking score in this pilot. An IP-conditioned arm won on every SKU. Use IP-Adapter alone as the simple identity-first setting for this slice. Treat the LoRA checkpoint as an experimental option. The chosen setting needs independent confirmation on wider product categories.

SmolVLM answered Yes for the full composition rubric on just 2 of 189 scored images, offering little separation on that rubric. RapidOCR flagged seven images and emitted short strings such as `Meos` and `IccO5`. These checks mark candidates for inspection. Independent human validation is pending. The blinded packet has 48 pairs across six held-out SKUs. [Aggregate](../sessions/pilot/metrics/aggregate.json) [Raw scores](../sessions/pilot/metrics/scores.jsonl) [Review packet](../sessions/pilot/review/rater-packet/index.html)

The first offline attempt stopped before generation because the local LoRA call omitted Diffusers' explicit weight filename. The successful retry uses the parent directory, safetensors filename and adapter name. The initial Qwen smoke also produced English text for the Chinese language tag. The formal comparison uses explicit language instructions in both arms. [Initial copy outputs](../sessions/cuda-smoke/copy/copy.jsonl)

### Bounded candidate refinement

On validation SKU B086K7FZTG, LoRA and IP-Adapter were held on for a four-candidate trial. Changing only the prompt at the initial seed moved the same ranking proxy from 0.6746 to 0.7673. The two follow-up scales, both evaluated with a new matched seed, scored 0.7565 and 0.7514. They did not displace the earlier winner. This single example validates the generate, score and select path. A general optimization gain would need a matched-budget study on multiple products and external quality judgments. [Trials and images](../sessions/pilot/refinement/)

### Bilingual copy run with mixed-language prompts

Qwen2.5-0.5B generated 48 samples on the same 12 test groups. The median timed generation was 0.374 s and peak allocator reservation was 1,018 MiB. In English, the lexicon found the category in 4 of 12 baseline outputs and 12 of 12 grounded outputs. The heuristic flagged 12 of 12 baseline texts and 11 of 12 grounded texts. B0896LJNLH introduces unsupported claims about material quality and durability despite the grounded prompt. The explicit language instruction embedded in an otherwise English prompt yielded 0 of 12 Chinese-script outputs in either arm. That failure prompted a second run localizing the entire brief and instruction. [Raw mixed-language outputs](../sessions/pilot/copy/copy.jsonl)

### Localized copy rerun

Using the same model and test products, fully localized instructions and facts produced Chinese-script output on **24 of 24** Chinese requests. The Chinese claim screen flagged 8 of 12 baseline outputs and 2 of 12 grounded outputs. The category lexicon matched all Chinese outputs. Color matches fell from 12 of 12 to 11 of 12 with grounding. The English results stayed the same under the unchanged English prompts. The rules miss some unsupported claims. One grounded Chinese output calls the product a glass cup even though material was withheld. Human copy review remains necessary for attribution, fluency, audience fit and subjective quality. [Localized outputs](../sessions/pilot/copy-localized/copy.jsonl) [Copy aggregate](../sessions/pilot/copy-localized/copy_aggregate.json)

### Image-to-video probe

Stable Video Diffusion XT generated 14 frames at 512×288 and 7 fps from the first test product's catalog image. It used 15 temporal denoising steps with model CPU offload and a VAE decode chunk size of two.

| Measurement | Result |
| --- | ---: |
| Generation including model transfers and frame decoding | 238.50 s |
| End-to-end local run including startup and DINOv2 scoring | 259.51 s |
| Peak PyTorch allocation and reservation | 3,787.23 MiB / 4,604 MiB |
| Mean source-to-frame DINOv2 cosine | 0.8090 |
| Mean adjacent-frame DINOv2 cosine | 0.9211 |

Source similarity fell from 0.960 on the first frame to a minimum of 0.712 during the clip. High adjacent-frame similarity can coexist with gradual product drift. The single reduced-resolution, cold-offload probe establishes local feasibility. It gives no estimate of throughput or consistency across products. [Input](../data/processed/images/61izEZdhlaL.png) [Actual clip](../sessions/pilot/video/sample.mp4) [Frame-level scores and SHA-256](../sessions/pilot/video/measurement.json)

The project records actual run outcomes under [sessions](../sessions/). The ABO split construction and host CUDA audit have separate evidence. A public-data holdout and image quality proxies cannot establish commercial lift. The pretraining overlap, narrow category, simple prompts and small test sample constrain generalization.

Domain-specific copy training is gated on obtaining high-quality advertising instruction examples and independent preference pairs with attributable licenses. The current benchmark uses catalog facts and zero-shot prompting.
