# AdCreativeForge v0.2 experiment report

## Historical audit

The repository retains v0.1.0-rc.1 at commit `92c41b6687d02c7904ebb871006ae803d7e7a43d`. The audit recomputes the hashes of 112 catalog views, 192 candidate PNGs and the retained video. It also checks all 192 candidate IDs against the scores and reads 120 successful optimizer updates. The historical benchmark used one drinkware category and 12 held-out SKUs. Controlled variants shared one loaded inference stack. Its training validation MSE measured denoising on six views. High reference-conditioned cosine and lower CLIP alignment were separate results. The raw comparison contains three safety flags and seven OCR detections. The SmolVLM composition question accepted two of 189 scored candidates.

The old split grouped SKU, source photo IDs, and brand/model aliases and checked exact SHA-256 collisions. The new mirror-aware dHash audit found 17 cross-split pairs requiring manual identity confirmation, including eight train/test pairs. The old mixed-language copy run produced English for every in-scope Chinese request. Full localization corrected script coverage but retained unsupported material claims. The single prior video probe demonstrated feasibility with a 238.50 s cold-offload generation and visible DINOv2 reference drift. These results remain historical. [Audit JSON](../sessions/v02/audit-v01.json) [Historical report](EXPERIMENTS.md)

| v0.1 source path | Audited behavior | Change in this version |
| --- | --- | --- |
| `data.py` | Split by connected SKU, image and brand/model groups. Two views can have similar framing. | Balance four categories and apply mirror-aware perceptual screening across the retained images. |
| `training.py` | Frozen base modules and trained attention LoRA, with full optimizer and scaler checkpoints. | Reuse the training path on three categories and reserve a fourth for transfer analysis. |
| `visual.py` | Eight arms and matched seeds shared one warmed inference stack. Logged safety flags and per-image CUDA peaks. | Lock validation choices, add structure and masking, and retain raw pre-composite images. |
| `metrics.py` and `review.py` | Whole-image CLIP/DINOv2, OCR and yes/no VLM, followed by a fixed score. Blank review templates were present. | Separate foreground and background evidence and add swapped-order VLM, actual agreement import and equal-budget ranking. |
| `copygen.py` | Localized Qwen generated both scripts. Claims and relevance checks were lexical. | Add finite-output fact constraints and evaluate prompt and finite modes on independent catalog SKUs. |
| `video.py` | Real temporal diffusion evidence for one drinkware source. DINOv2 compared frame-to-source and adjacent frames. | Evaluate several categories and collect motion-sensitive adjacent-pixel measurements. |

## Split and training

A fixed 240-product catalog covers four categories with 144 training, 32 validation and 64 test SKUs. All v0.1 groups are excluded. The accepted catalog pairs use source-byte hashes, normalized PNG hashes and mirrored perceptual fingerprints. The test set has sixteen products per category. The paired design samples at the SKU level and predefines validation and test seeds. [Catalog data card](V02_DATA_CARD.md)

The new LoRA trained on 108 products and 216 real views. Chair training rows were removed before fitting. The run retained 96 optimizer updates, rank four, accumulation two and 256-pixel training images. Optimizer steps consumed 50.98 s, wall time was 168.74 s and peak allocator reservation was 1,998 MiB. The release preserves real adapter tensors and raw training traces. [Training summary](../sessions/v02/train/summary.json) [Loss](../sessions/v02/train/loss.svg)

## Foreground control and model comparison

The candidate brief uses the catalog category and color, a centered object and a warm muted stone retail backdrop. The validation grid uses two fixed products per category. It separately selects IP scale/CFG and inpainting strength by a prespecified weighted mean of CLIP content alignment, alternate-view DINOv2 and masked-background CLIP. The configuration lock cites the validation scores and data/config hashes. The test experiment applies the frozen choices to the seven planned arms using one common seed per SKU.

The 72-image FP16 sweep selected IP scale 0.85 with CFG 7.0 over seven complete SKU blocks. Masked inpainting selected strength 0.80 with CFG 4.5 over eight complete blocks. The FP16 sweep median was 1.12 s with a 4,390 MiB peak allocator reservation. The independent test retained all 448 image cells. Its warm median was 1.114 s and shared-stack peak reservation was 5,126 MiB. Three outputs were safety filtered and retained as flagged audit rows. [Frozen choices](../sessions/v02/lock.json) [Test generation records](../sessions/v02/test/candidates.jsonl)

The neutral-background Lab-distance detector and GrabCut refine the catalog foreground. Canny edges are computed inside the foreground on normalized white. The paste control composites source foreground onto a text-generated empty scene. Inpainting uses the same four-channel SD 1.5 UNet and an inverse background mask. Both use a binary source-pixel overwrite for the final foreground. We retain pre-composite outputs to separate denoiser behavior from guaranteed source-pixel preservation. An out-of-mask halo, lost transparent detail, inaccurate segmentation and geometry changes in unprotected methods remain possible.

Diffusers' initial pipeline conversion silently upcast the shared inference weights to FP32. The aborted validation reached 8,650 MiB of PyTorch reservation and approximately 20.65 s on the repeated IP arms. The repaired path pins FP16 at pipeline construction and verifies that every arm shares the original denoiser. Validation was restarted with a new output directory and no FP32 rows enter the FP16 choice. [Retained attempt](../sessions/v02/attempts/validation-fp32/)

## Independent image results

| Arm | CLIP ↑ | Alternate DINOv2 ↑ | Background CLIP ↑ | Patch shape IoU ↑ | Lab distance ↓ | Exact mask pixels ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | 0.303 | 0.277 | 0.224 | 0.464 | 59.37 | 0.0% |
| LoRA | 0.310 | 0.318 | 0.228 | 0.480 | 60.61 | 0.0% |
| IP-Adapter | 0.286 | 0.452 | 0.187 | 0.491 | 44.32 | 0.06% |
| Canny ControlNet | 0.306 | 0.480 | 0.234 | 0.849 | 43.23 | 0.01% |
| Foreground paste | 0.316 | 0.522 | 0.281 | 0.932 | 2.71 | 100% |
| Masked inpaint + composite | 0.289 | 0.568 | 0.212 | 0.967 | 2.88 | 100% |
| IP + masked inpaint + composite | 0.284 | 0.572 | 0.211 | 0.967 | 2.66 | 100% |

All means use 64 usable test examples per arm except IP-Adapter, which uses 61. Compared with base, Canny increased alternate-view DINOv2 by **0.203** (95% bootstrap 0.158 to 0.247) and masked inpaint by **0.291** (0.242 to 0.340). The corresponding background-CLIP changes were +0.010 and −0.012. Paste had the highest average background score and a much higher mean boundary Laplacian than inpaint (121.53 versus 75.48). The boundary statistic also reacts to true object edges. It needs visual interpretation.

Retained pre-composite inpaint pixels matched the inferred foreground at only 0.27% on average. The hard composite accounts for the exact-pixel guarantee. Use it where the input product and matte have been approved. Canny is a useful option when a fresh rendition of the product is acceptable and its outline matters more than exact color. For the fixed panel's red chair, Canny follows the frame but changes the seat color. Plain foreground paste repeats the same stone background across the fixed-seed panel because it receives the same empty-scene prompt for every SKU. This exposes a scene diversity limitation as well as a useful control.

### Category results

Values below are alternate-view DINOv2 means. The final column compares LoRA with base within SKU.

| Category | Base | LoRA | IP | Canny | Paste | Inpaint | IP + inpaint | LoRA paired Δ and 95% CI |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Chair (held-out category) | 0.311 | 0.338 | 0.470 | 0.612 | 0.665 | 0.722 | 0.734 | +0.026 [−0.018, 0.069] |
| Handbag | 0.219 | 0.225 | 0.321 | 0.328 | 0.366 | 0.390 | 0.392 | +0.007 [−0.006, 0.019] |
| Phone case | 0.188 | 0.332 | 0.458 | 0.438 | 0.480 | 0.511 | 0.512 | +0.144 [0.094, 0.190] |
| Shoe | 0.389 | 0.378 | 0.562 | 0.540 | 0.576 | 0.649 | 0.650 | −0.011 [−0.046, 0.020] |

The overall LoRA gain was +0.041 DINOv2 (0.018 to 0.066). The phone-case gain is much larger than the chair and handbag estimates. The chair and shoe intervals are compatible with gains or drops. For the fixed panel's bag, the alternate view contains a person holding the product. Even a sharp copied cutout earns a low whole-image DINOv2 score in that comparison. Within-category product weighting and per-view artifacts matter when interpreting the aggregate. [Paired panel](../sessions/v02/paired-samples.png) [Complete measures and intervals](../sessions/v02/test/summary.json)

### Evaluation and ranking

OCR detected source wordmarks on ten test products. Mean per-product recall was 0.90 for paste, 0.80 for either inpainting arm and zero for base, LoRA, IP and Canny under exact normalized recognition. A low count and OCR errors limit this observation. The VLM's counterbalanced margins varied by arm, with means 1.47 for base and 2.52 for IP plus inpaint. All 55 usable VLM candidates favored the correct description over the joint foil by mean margin. The foil is too easy to serve as a binary discriminator. Human annotations are still needed before using the margin as a quality signal.

An exploratory follow-up kept the category fixed and changed only the foil color on the same eight products. With CUDA FP16, mean margin was positive on 54/55 generated candidates, and only 8/55 were correct in both answer orders. The base, inpaint and IP-plus-inpaint mean margins were 0.884, 1.841 and 1.897. On the eight original catalog photos the mean margin was 1.923, with three correct in both orders. The CPU FP32 check kept 52/55 positive generated margins and zero correct in both orders. The margin remains informative for diagnosing this judge, while absolute confidence and answer-order robustness are unreliable. The two runs differ in precision and device. [CUDA raw comparisons](../sessions/v02/vlm-color-foil-cuda/) [CPU raw comparisons](../sessions/v02/vlm-color-foil/)

The exploratory proxy ranker trained on validation DINO orderings. On the 61 complete test products, averaged identity cosine was 0.267 for the base-only budget. At budget seven the fixed-feature ranker reached 0.543, the learned proxy reached 0.528 and the DINO oracle reached 0.577. At budget four the fixed and learned rankers both reached approximately 0.536. The learned-minus-fixed estimate at budget seven was −0.0144 with a paired 95% bootstrap interval of −0.0271 to −0.0017. These comparisons measure DINO label transfer. Independent visual judgments are required to assess human preference. [Ranker results](../sessions/v02/proxy-rank/summary.json) [Blinded test packet](../sessions/v02/review-test/packet/index.html)

## Chinese and English copy

The four-category test generated 384 records with local Qwen2.5-0.5B. Each language and mode evaluated all 64 SKUs. Audience and style tags are assigned deterministically before decoding.

| Language | Mode | Category mention | Supported color mention | Unsupported-claim lexical flags | Style cue | Median inference |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| English | Base | 64/64 | 64/64 | 61/64 | 20/64 | 1.195 s |
| English | Grounded prompt | 60/64 | 64/64 | 55/64 | 44/64 | 0.828 s |
| English | Finite facts | 64/64 | 64/64 | 0/64 | 64/64 | 0.047 s |
| Chinese | Base | 64/64 | 64/64 | 57/64 | 21/64 | 1.862 s |
| Chinese | Grounded prompt | 59/64 | 61/64 | 50/64 | 24/64 | 1.838 s |
| Chinese | Finite facts | 64/64 | 64/64 | 0/64 | 64/64 | 0.046 s |

All records met the script heuristic. The finite mode restricts outputs to two hand-authored alternatives per requested locale and style and ranks them by mean conditional likelihood. Its lexical coverage and short format reflect that design. It offers less creative variety than unconstrained decoding. Claim flags are weak signals rather than confirmed factual contradictions, and the style cue is a lexical/length rule. Independent raters would still need to evaluate fluency, persuasiveness, market fit and style fidelity. [Raw copy](../sessions/v02/copy/copy.jsonl) [Copy aggregate](../sessions/v02/copy/summary.json)

### Japanese paraphrase preference study

AdParaphrase-v2.0 contributes real comparative annotations under CC BY-NC-SA 4.0. We keep 384 training, 96 validation and 96 held-out records after exact normalized text screening and minimum vote thresholds. The bridge reuses PostTrainLab's completion-masked BF16 SFT, NF4 QLoRA, and DPO trainer with a frozen SFT reference. Evaluation scores each pair with average completion token log-likelihood and counts agreement with the human winner. All scored policies are loaded in BF16 for this comparison. This setup measures Japanese paraphrase preference on existing alternatives. Chinese and English product claim accuracy, generation fluency and market fit need separate training data and evaluation. [Dataset provenance](../sessions/v02/adparaphrase/dataset.json)

| Policy | Human winner agreements | Paired change vs. base and 95% interval | CUDA updates | Trainer seconds | Peak reservation MiB |
| --- | ---: | --- | ---: | ---: | ---: |
| Base | 58/96 | Reference | — | — | — |
| Prompt | 56/96 | −2.1 pp [−8.3, 4.2] | — | — | — |
| SFT | 57/96 | −1.0 pp [−8.3, 6.3] | 32 | 40.76 | 2,766 |
| QLoRA | 56/96 | −2.1 pp [−9.4, 5.2] | 32 | 44.72 | 1,052 |
| DPO | 66/96 | +8.3 pp [1.0, 15.6] | 32 | 51.28 | 4,328 |

DPO increased agreement by 9.4 percentage points versus its starting SFT policy (paired 95% bootstrap interval 3.1 to 16.7). The estimate covers a single seed, a small held-out set and the subset with clearer human preferences. QLoRA lowered observed peak reservation versus SFT while its agreement interval crossed zero. The report retains the initial pretraining import failure, adapter hashes, trainer histories and pair-level margins. The license-limited corpus text and derived tensors remain local. [Training evidence](../sessions/v02/adparaphrase/training.json) [Paired scores](../sessions/v02/adparaphrase/scores-summary.json)

## Modern backbone and memory probes

All image probes use validation SKUs, 512×512 images and a locked seed of 809. Latencies below are per image after pipeline loading. The first sample in each process includes CUDA warmup. Allocator reservation is PyTorch's reported peak. It can exceed the card's physical capacity under WSL and Windows memory management. These probes assess feasibility with different checkpoints and sampling recipes. The paired SD 1.5 benchmark remains the source of product-preservation estimates.

| Checkpoint and execution | Images | Steps | Per-image seconds | Peak reservation MiB |
| --- | ---: | ---: | --- | ---: |
| SDXL Turbo FP16 with model CPU offload | 4 | 4 | 17.21, 5.66, 6.58, 6.12 | 5,310 |
| SDXL Turbo FP16 resident | 1 | 4 | 11.34 | 9,056 |
| SDXL Turbo FP16 offload with sliced attention | 1 | 4 | 14.43 | 5,316 |
| Sana 600M with model CPU offload | 4 | 12 | 12.67, 6.99, 5.95, 5.84 | 5,302 |
| Sana 600M int8 transformer with other modules offloaded | 4 | 12 | 20.91, 8.59, 8.06, 8.45 | 6,154 |
| FLUX.2 klein 4B with NF4 transformer and text encoder on CUDA | 2 | 4 | 10.48, 3.47 | 5,934 |

On the matched first SDXL SKU, resident placement and default offload produced byte-identical PNGs. Slicing did not reduce peak reservation for that sample and produced a different digest. One cold probe per setting provides feasibility measurements with limited timing comparability. Sana uses FP16 transformer weights and BF16 text encoder and VAE with model offload. [Raw probes](../sessions/v02/probes/) [Pinned checkpoint hashes](../sessions/v02/upstream-checksums.json)

For Sana int8, bitsandbytes kept the quantized transformer on CUDA because that module could not move to CPU. All four images decoded. Relative to the FP16 model-offload path, this particular placement increased peak reservation by 852 MiB and increased elapsed time on every SKU. This is an end-to-end placement and quantization comparison. [Sana int8 raw run](../sessions/v02/probes/sana-int8/measurement.json)

The community FLUX.1 4-bit artifact exposed weights without the `model_index.json` required by the loader. The run reached model discovery and stopped before allocating CUDA tensors. Sana int8 and FLUX.2 NF4 initially failed in Triton's extension build because the WSL environment lacked `Python.h`. Later FLUX.2 attempts reached CUDA model loading before hitting a positional prompt mismatch and a missing tokenizer chat template. The retry passes the prompt by name and includes the tokenizer template from the same pinned upstream revision. [FLUX.1 loader failure](../sessions/v02/probes/flux-alt/measurement.json) [Quantization setup failure](../sessions/v02/attempts/quantization-preflight.txt) [FLUX.2 prompt failure](../sessions/v02/attempts/klein-positional-prompt/measurement.json) [FLUX.2 tokenizer failure](../sessions/v02/attempts/klein-missing-chat-template/measurement.json)

The repaired FLUX.2 run decoded nonconstant images for a chair and a handbag. Its 731 s setup includes reading large weights on a fresh WSL session from the Windows-mounted cache and converting two modules to NF4. The per-image timings exclude setup. This proves local execution for two text-to-image prompts with the selected settings. It provides no paired product identity estimate or comparison with BF16 FLUX.2. [FLUX.2 CUDA record and output](../sessions/v02/probes/klein/)

## Temporal quality

Stable Video Diffusion XT generated four genuine nine-frame clips at 384×224 and 7 fps, with eight denoising steps, CPU offload and chunked decoding. All frames passed distinct-byte checks.

| SKU category | Seconds | Peak reservation MiB | Source DINOv2 | Adjacent DINOv2 |
| --- | ---: | ---: | ---: | ---: |
| Chair | 67.86 | 3,768 | 0.321 | 0.662 |
| Handbag | 56.31 | 3,766 | 0.080 | 0.631 |
| Phone case | 55.46 | 3,766 | 0.726 | 0.885 |
| Shoe | 55.06 | 3,766 | 0.210 | 0.649 |

The chair, handbag and shoe clips show strong saturation and lost geometry after their initial frame. The phone case preserves more of the original outline but alters its details. In the handbag failure, adjacent similarity remains 0.631 even as source similarity drops to 0.080. Under the reduced-resolution and reduced-step settings, the model runs on the target GPU but quality is inconsistent. The older v0.1 sample used different resolution, steps, frame count and product category. [Actual frames and clips](../sessions/v02/probes/svd/) [Failure panel](../sessions/v02/probes/svd/contact-sheet.png)

AnimateDiff plus RGB SparseCtrl generated a second nine-frame clip for the same chair in 19.81 s at 4,360 MiB peak reservation. The mean identity cosine was 0.094 despite frame zero scoring 0.939. The next eight frames lost the product and reached source cosines from −0.038 to 0.026. Different conditioning architectures and samplers make this a feasibility comparison. These results support keeping product video behind quality review on this hardware and setting. [AnimateDiff clip and record](../sessions/v02/probes/animatediff/)

## Measurement boundaries

- Alternate-view DINOv2 measures catalog-image similarity. Dense patch matching measures correspondence inside the inferred object and provides a proposal-based shape overlap.
- The median Lab distance uses OpenCV's encoded Lab channels. Interpret it as an internal color-distance proxy with lower values preferred.
- Binary-mask equality counts exact RGB retention. The boundary Laplacian is an edge-energy diagnostic. Texture, pose, lighting shifts and seams can all produce large values.
- OCR evaluates visible wordmarks where the source detector finds tokens. It provides no standalone metric for graphical logotypes.
- The forced-choice VLM compares one target description and one category/color foil twice with swapped letters. We report the order-cancelled logit margin and the rate of choosing the target in both orders. Source-image checks give a weak catalog sanity control.
- Human visual judgments remain external. The blinded packet and importer produce no labels in their absence. The exploratory ranker regresses pairwise DINOv2 ordering from validation features that exclude the target DINOv2 cosine. It compares against an equal-budget fixed-feature ranker and a DINOv2 oracle.
- Bootstrap intervals are descriptive for the observed products and seed. None of the measured outcomes represent clicks, conversions or revenue.

## Advertising workflow implications

For a catalog refresh that requires the same product, the measured output supports a background-only editing path with a checked foreground mask. Review the matte, seams, visible markings and geometry before exporting. For concept exploration where a redraw is permitted, Canny can preserve outlines while still changing SKU details. The demo displays the source and paired outcomes so a reviewer can see this trade-off.

The finite facts copy mode is appropriate for drafts with a restricted product claim vocabulary. Free generation needs claim and language review. The four SVD clips and the additional SparseCtrl failure justify treating short temporal samples as research assets until product drift and frame stability meet independent review criteria. A later marketplace experiment would need verified creatives, comparable traffic allocation and a preregistered outcome to estimate business impact.
