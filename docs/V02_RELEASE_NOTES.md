# AdCreativeForge v0.2.0-rc.1

This research candidate expands the evidence base to 240 attributed products, four categories and 64 independent test SKUs. v0.1.0-rc.1 and its experiment directories remain available unchanged.

- 96 actual CUDA LoRA optimizer updates on three categories, with a fourth category held back from the adapter's training set.
- 72 validation images and 448 frozen test images with seven arms. Data, scores, masks and pre-composite output digests are included.
- Masked inpainting increases alternate-view DINOv2 by 0.291 versus base, with a 95% product bootstrap interval of 0.242 to 0.340. The exact masked pixels come from the explicit foreground composite.
- Matched-budget rankers, bilingual copy tests, real model probes and visual preference tools. The learned visual ranker uses exploratory DINO-derived labels. Independent visual ratings and graphic-logo annotations remain external dependencies.
- On a separate licensed Japanese paraphrase task, 32 CUDA updates per PostTrainLab method compare SFT, QLoRA and DPO. DPO agrees with independent human preferences on 66/96 pairs versus 58/96 for the base policy.
- SDXL Turbo, Sana 600M and FLUX.2 klein 4B produced real 512px outputs on the laptop GPU. Temporal probes retain four SVD clips and an AnimateDiff SparseCtrl example, including product drift and failure measurements.

The [experiment report](https://github.com/wjy-Jerry/AdCreativeForge/blob/v0.2.0-rc.1/docs/V02_EXPERIMENTS.md) records measured outcomes and failures. The [acceptance report](https://github.com/wjy-Jerry/AdCreativeForge/blob/v0.2.0-rc.1/docs/V02_ACCEPTANCE.md) links the retained evidence.

The optimizer archive contains state for all four diffusion LoRA checkpoints. Its SHA-256 is `a3e0c3ac1f81c496e3c1d79929830b10b587a5af6d33dcca8b33dd9cec310d60`.
