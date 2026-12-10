# AdCreativeForge v0.2 experiment report

## Historical audit

The repository retains v0.1.0-rc.1 at commit `92c41b6687d02c7904ebb871006ae803d7e7a43d`. The audit recomputes the hashes of 112 catalog views, 192 candidate PNGs and the retained video. It also checks all 192 candidate IDs against the scores and reads 120 successful optimizer updates. The historical benchmark used one drinkware category and 12 held-out SKUs. Controlled variants shared one loaded inference stack. Its training validation MSE measured denoising on six views. High reference-conditioned cosine and lower CLIP alignment were separate results. The raw comparison contains three safety flags and seven OCR detections. The SmolVLM composition question accepted two of 189 scored candidates.

The old split grouped SKU, source photo IDs, and brand/model aliases and checked exact SHA-256 collisions. The new mirror-aware dHash audit found 17 cross-split pairs requiring manual identity confirmation, including eight train/test pairs. The old mixed-language copy run produced English for every in-scope Chinese request. Full localization corrected script coverage but retained unsupported material claims. The single prior video probe demonstrated feasibility with a 238.50 s cold-offload generation and visible DINOv2 reference drift. These results remain historical. [Audit JSON](../sessions/v02/audit-v01.json) [Historical report](EXPERIMENTS.md)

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

The exploratory proxy ranker trained on validation DINO orderings. On the 61 complete test products, averaged identity cosine was 0.267 for the base-only budget. At budget seven the fixed-feature ranker reached 0.543, the learned proxy reached 0.528 and the DINO oracle reached 0.577. At budget four the fixed and learned rankers both reached approximately 0.536. The learned proxy did not outperform the fixed ranker at full budget. The thresholds and comparisons measure DINO label transfer rather than human preference. [Ranker results](../sessions/v02/proxy-rank/summary.json) [Blinded test packet](../sessions/v02/review-test/packet/index.html)

## Measurement boundaries

- Alternate-view DINOv2 measures catalog-image similarity. Dense patch matching measures correspondence inside the inferred object and provides a proposal-based shape overlap.
- The median Lab distance uses OpenCV's encoded Lab channels. Interpret it as an internal color-distance proxy with lower values preferred.
- Binary-mask equality counts exact RGB retention. The boundary Laplacian is an edge-energy diagnostic. Texture, pose, lighting shifts and seams can all produce large values.
- OCR evaluates visible wordmarks where the source detector finds tokens. It provides no standalone metric for graphical logotypes.
- The forced-choice VLM compares one target description and one category/color foil twice with swapped letters. We report the order-cancelled logit margin and the rate of choosing the target in both orders. Source-image checks give a weak catalog sanity control.
- Human visual judgments remain external. The blinded packet and importer produce no labels in their absence. The exploratory ranker regresses pairwise DINOv2 ordering from validation features that exclude the target DINOv2 cosine. It compares against an equal-budget fixed-feature ranker and a DINOv2 oracle.
- Bootstrap intervals are descriptive for the observed products and seed. None of the measured outcomes represent clicks, conversions or revenue.
