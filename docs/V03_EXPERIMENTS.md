# AdCreativeForge v0.3 experiments

## Hardware and frozen lineage

All CUDA jobs in the retained observations ran on a Windows/WSL2 RTX 4060 Laptop GPU with 8,188 MiB physical VRAM, driver 572.83 and a pinned CPU/CUDA Python environment. Model execution records report PyTorch allocator peaks rather than card-wide use. Latencies on this shared laptop are descriptive. The v0.2 source release was audited before fitting and its original training and test assets are byte-preserved. [Audit JSON](../sessions/v03/audit-v02.json) [Methods survey](V03_RESEARCH.md)

## Image-text representation and alignment

The CLIP ViT-B/32 baseline and the trained arms share the same image transform, dimension, text vocabulary, relevance sets and catalog gallery. The contrastive objective averages image-to-text and text-to-image InfoNCE with softmax temperature learned in log space. Its positive numerator includes any identical normalized description in the batch. The head starts from an identity residual. The mining arm deliberately places nearby, same-category, nonpositive descriptions in batches. The LoRA control uses Q/V projections in the last two attention blocks of both towers. The fusion arm adds a token-to-patch attention reranker on each dual encoder's top ten. Checkpoints use validation bidirectional MRR. The held-out test is loaded for final evaluation after fitting all arms.

| Arm | Image→text R@1/5/10 | Text→image R@1/5/10 | Image→text / text→image MRR | Category / color correct |
| --- | --- | --- | --- | --- |
| Frozen CLIP | .312 / .750 / .953 | .375 / .719 / .938 | .521 / .527 | 58/64 · 22/64 |
| Residual head | .375 / .797 / .953 | .312 / .781 / .953 | .557 / .523 | 59/64 · 24/64 |
| Head with hard mining | .344 / .812 / .953 | .375 / .859 / .953 | .540 / .553 | 60/64 · 26/64 |
| Two-tower LoRA | .328 / .781 / .969 | .406 / .750 / .938 | .534 / .552 | 59/64 · 22/64 |
| Cross-attention reranking | .422 / .828 / .922 | .422 / .844 / .953 | .588 / .598 | 60/64 · 29/64 |
| Chair-held-out head | .375 / .812 / .953 | .422 / .812 / .969 | .551 / .579 | 58/64 · 23/64 |

Each trained arm completed 80 CUDA updates and changed its trainable tensors. The LoRA arm trained 40,961 parameters including the learned temperature, reached 804 MiB peak reserved memory, and selected step 60. Fusion gained +0.0683 bidirectional MRR versus frozen CLIP (SKU-paired 95% interval +0.0230 to +0.1157). Its image-to-text R@10 decreased. Reordering the first ten candidates by itself preserves that shortlist. The reduced R@10 arises from the changed dual candidate generator, which trains jointly with fusion. Attribute classification for the fusion row uses its dual tower with category and color prompts. The visual token reranker is applied only to the retrieval task. [Raw ranks, tensors and update records](../sessions/v03/alignment/) [Paired estimates and exact text overlap](../sessions/v03/alignment/paired-summary.json)

The LoRA gain was +0.0186 [+0.0064, +0.0338], while the head-only and hard-mining intervals span zero. For the chair category excluded from the transfer arm's fitting and checkpoint selection, the +0.0239 estimate spans −0.0307 to +0.0864. Small per-category counts and broad catalog priors limit transfer claims. The display panels show four high-ranked retrieval failures and the shared PCA projection. The validation loss curves use different hard-negative batch distributions and should be read alongside checkpoint MRR. [Losses](../sessions/v03/alignment/training.png) [Embeddings](../sessions/v03/alignment/embedding.png) [Retrieval failures](../sessions/v03/alignment/retrieval-failures.png)
