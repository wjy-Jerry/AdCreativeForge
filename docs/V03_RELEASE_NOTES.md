# AdCreativeForge v0.3.0-rc.1

This research candidate adds learned multimodal alignment and evaluates reference-constrained creative generation on SKU-held-out products. The repository keeps v0.2.0-rc.1 and its experiment assets byte-preserved.

- 400 actual CUDA optimizer updates across five alignment controls on CLIP ViT-B/32. Cross-attention increased paired bidirectional MRR by 0.0683 across 64 test SKUs (95% bootstrap 0.0230–0.1157).
- Paired SVD comparisons on 12 held-out products, with a separate static foreground control. AnimateDiff endpoint conditioning and native SANA-Video BF16/NF4 probes publish their real frames and resource observations.
- 320 CUDA updates for generic visual preferences on ImageRewardDB. The fixed scorer's held-out pair agreement exceeded the trained multimodal arm's point estimate. The controlled feedback study records 84 unique generations with equal per-policy request budgets.
- 264 flow-matching CUDA updates across six Sana 600M LoRA configurations. The validation lock, trained tensors, paired generation outputs and matched four-step modern inference probes are included.
- Independent visual review UI with anonymous study IDs, a seeded comparison order and CSV export. Graphic logo annotations and merchant visual judgments remain independent dependencies.
- v0.3 technical audit, pinned configs, an English experiment report, bilingual Shopee résumé lines, 68 source-based interview questions and a local evidence browser.

[Experiment report](https://github.com/wjy-Jerry/AdCreativeForge/blob/v0.3.0-rc.1/docs/V03_EXPERIMENTS.md) · [Acceptance and evidence](https://github.com/wjy-Jerry/AdCreativeForge/blob/v0.3.0-rc.1/docs/V03_ACCEPTANCE.md)

The release ZIP bundles the trained alignment heads, CLIP LoRA tensors, visual rewards and six Sana adapters. Its SHA-256 is `7185dc80c64ff3e7e88873a7c80b33fe27a2e99b5d35e2ae5ef456b39f4d53a9`.
