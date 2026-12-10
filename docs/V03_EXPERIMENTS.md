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

The shared PCA continues to show a direction that strongly separates the image and text modalities. The useful alignment is observed in pairwise ordering across the full feature space. The bins also explain why a comparison of only a few embeddings would miss the ambiguity in chairs, shoes and handbags.

## Product video

The prior SVD clips showed that adjacent frame similarity could stay high even after the object drifted. SparseCtrl strongly matched the first chair frame and lost identity afterward. The historical runs combined short clips, small spatial dimensions and single-frame reference conditioning. They cannot isolate noise, time resolution, guidance and input conditioning as causal factors. [Historical SVD evidence](../sessions/v02/probes/svd/) [Historical SparseCtrl evidence](../sessions/v02/probes/animatediff/)

The new SVD validation varies sampler steps, resolution, number of frames, motion bucket, image augmentation/guidance, latent-noise correlation and seed. A joint arm changes several controls. Direct contrasts use the same SKU and seed except for the named seed sensitivity arm. The validation criterion combines mean source cosine, worst-frame cosine and mean shape overlap after applying fixed full-frame and foreground movement floors. The seed sensitivity arm cannot win the validation lock. Forward chunking, FP16 model offload and VAE chunk size two are shared. Test comparisons use three independently selected SKUs per category.

The motion floor avoids promoting frozen pixels as a temporal generation result. Foreground MAE and Farnebäck flow are diagnostic and can respond to flicker. The postprocessed arm overwrites the same binary foreground in every frame and records the resulting loss of product motion separately from the generated video. Source and adjacent DINOv2, per-frame shape overlap, color delta and motion are recorded as distinct proxies. [Frozen video protocol](../configs/v03-video.json) [Raw runtime interruption record](../sessions/v03/attempts/runtime-recovery.txt)

All 36 validation cells completed after resuming the interrupted process. The 14-step setting had the highest eligible validation score (.412 versus .308 for seven steps). The joint setting passed the movement and validity criteria on zero of four validation products. The seed sweep stayed outside checkpoint selection. [Validation lock](../sessions/v03/video/lock.json)

| Four-category test arm | Source DINOv2 | Worst-frame DINOv2 | Adjacent DINOv2 | Foreground MAE | Shape IoU | Lab distance | Median generation |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Seven-step SVD | .245 | .065 | .667 | .258 | .502 | 98.96 | 24.30 s |
| Fourteen-step SVD | .257 | .056 | .664 | .260 | .482 | 102.88 | 45.22 s |
| Fourteen-step output with static foreground | .869 | .768 | .929 | .000 | .681 | 0.00 | Derived output |

On the 12 independent SKUs the fourteen-step source DINOv2 delta was +.0118 [−.0261, +.0436]. Mean identity increased for chairs (.291 to .325), handbags (.166 to .202) and phone cases (.347 to .379) and decreased for shoes (.176 to .122). Each category has three SKUs. First-to-last source similarity change improved from −.158 to +.017, while worst-frame identity and inferred shape overlap dropped. Both raw SVD arms met the movement floors on all 12 test products. Static compositing reached exact foreground RGB equality and zero foreground MAE for all 12 while the surrounding scene still moved. Farnebäck still measured flow near the mask boundary, so its reading alone would obscure that freeze. Lab distances use OpenCV's encoded Lab scale. [Paired test aggregate](../sessions/v03/video/test/summary.json) [Identity curves](../sessions/v03/video/identity-curves.png) [Final-frame comparisons](../sessions/v03/video/last-frame-comparison.png)

| Additional four-SKU probe | Mean source DINOv2 | Adjacent DINOv2 | Foreground MAE | Peak reservation | Median generation |
| --- | ---: | ---: | ---: | ---: | ---: |
| AnimateDiff with start reference | .103 | .633 | .229 | 4,202 MiB | 7.60 s |
| AnimateDiff with start and end references | .218 | .527 | .303 | 4,200 MiB | 7.41 s |
| SANA-Video 2B BF16 | .088 | .773 | .110 | 6,026 MiB | 11.67 s |
| SANA-Video 2B NF4 transformer | .132 | .756 | .121 | 6,026 MiB | 10.10 s |

The endpoint reference increased source similarity on the four paired AnimateDiff cases while adjacent similarity dropped. SANA-Video produced nine distinct frames per clip in both precisions, with limited SKU retention. NF4 reached the same measured peak allocator reservation as BF16 at this input size. These are small, matched-input feasibility probes. The pipelines have different conditioning and compute. [AnimateDiff clips](../sessions/v03/video-alt/animate-fp16/) [SANA-Video BF16](../sessions/v03/video-alt/sana-bf16/) [SANA-Video NF4](../sessions/v03/video-alt/sana-nf4/)

## Preference learning

The external study learns scalar scores with the Bradley–Terry log-sigmoid loss on strictly ordered human pairs. The visual-only arm takes frozen CLIP image features plus image statistics. The joint arm also consumes text features, image–text interactions and cosine alignment. Prompts are sampled uniformly when building training pairs. Evaluation bootstraps prompt-level accuracy and compares identical candidate subsets at each Best-of-N budget. The saturation-and-sharpening check has no new human labels and serves as a reward-hacking diagnostic. [Licensed source lock](../configs/v03-reward-source.json)

The visual-only and multimodal arms each completed 160 CUDA updates. The 180/48/72 train, validation and test prompt groups supplied 2,836/749/840 strictly ordered pairs. Multimodal agreement was .569, visual-only agreement was .566 and fixed CLIP-plus-sharpness agreement was .597. The paired multimodal-minus-fixed effect was −.0282 [−.0971, +.0348]. Best-of-4 human winner rates were .306, .319 and .361 respectively. Best-of-6 covers 32 prompts and favors a different order, so the changing pool size limits comparisons across budgets. The unlabeled saturation/sharpening stress check increased multimodal reward on one of 16 images. [Human-label agreement and budget curves](../sessions/v03/reward/heldout.json) [Preference plot](../sessions/v03/reward/preference.png) [Unlabeled stress cases](../sessions/v03/reward/stress.json)

## Modern diffusion experiment

The SD 1.5 and SDXL paths use UNets with multiscale convolutional features and skip connections, while Sana and FLUX use latent transformer blocks. Sana's DC autoencoder reduces its spatial token count and its linear attention changes scaling with resolution. In the flow objective, a simple straight conditional path supplies the velocity target. Flow matching permits broader paths, and rectified flow can also use successive learned couplings to straighten trajectories. This run uses a straight path and a single adaptation stage. [Sana design](https://arxiv.org/abs/2410.10629) [Rectified Flow](https://arxiv.org/abs/2209.03003)

The Sana tuning objective uses a clean frozen VAE latent `z0`, noise `ε` and checkpoint-consistent flow schedule `σ`. The model predicts `ε − z0` from `(1 − σ) z0 + σε` and the fixed text representation. The VAE, text tower and sample resolution stay fixed. The preset varies rank, learning rate, step count, attention target family or training SKUs one at a time. Separate compute probes match inputs and sampler counts across architectures. [Flow-matching reference](https://arxiv.org/abs/2210.02747) [Sana experiment lock](../configs/v03-sana.json)

| Sana LoRA validation arm | Rank | Train SKU | CUDA updates | Velocity MSE |
| --- | ---: | ---: | ---: | ---: |
| Frozen base | — | — | — | .9108 |
| Full attention, base LR | 4 | 72 | 48 | .9069 |
| Rank eight | 8 | 72 | 48 | .9010 |
| LR .0003 | 4 | 72 | 48 | .8677 |
| Short schedule | 4 | 72 | 24 | .9104 |
| Fewer examples | 4 | 32 | 48 | .9066 |
| Cross-attention only | 4 | 72 | 48 | .9103 |

The learning-rate arm selected by validation reduced held-out velocity MSE from .7747 to .7409. The mean paired change was −.0337 [−.0485, −.0201] on 12 independent products. In the 24 matched generated images, mean alternate-view DINOv2 changed by +.0016 [−.0129, +.0226] and CLIP by −.0019 [−.0067, +.0027]. The improved velocity regression did not establish a gain in these generation metrics. The evaluation restored the locked tensors and their training-time LoRA scaling after an offline-loader error, without refitting or choosing a new checkpoint. [Held-out loss](../sessions/v03/sana/heldout-loss.json) [Paired generation outcomes](../sessions/v03/sana/generated-summary.json) [Training curves](../sessions/v03/sana/training.png) [Output comparison](../sessions/v03/sana/paired-images.png)

The separate hardware comparison used two identical validation prompts, 512×512 outputs, four sampler steps and one seed. Peak allocator reservations for SDXL Turbo FP16, FLUX.2 NF4, Sana FP16, Sana BF16 and Sana int8 were 5,310, 5,934, 5,302, 5,300 and 6,166 MiB respectively. The int8 transformer stayed resident in CUDA when its movement to CPU was unavailable, changing end-to-end placement. Its two-sample median generation was 5.23 s, versus 9.73 s for FP16. The probes mix different runtimes, configurations and warmup effects. Two prompts provide too little evidence for a quality ranking. [Matched raw image probes](../sessions/v03/modern-matched/matched.json)

## Equal-budget creative feedback

Twelve held-out products each receive a shared initial SD 1.5 candidate. Two policies each receive four requests using the same seed schedule. Text-only Best-of-N has four base variants. The feedback policy uses the primary reference to route up to three refinements through image conditioning, masking or foreground paste. Alternate-view DINOv2 evaluates the finished selection. Inpainting and text-only variants can spend different numbers of denoising updates within the same request budget. The 84 unique requests produced zero safety-filtered cells.

| Policy | Alternate-view DINOv2 | Prompt CLIP | Background CLIP | Shape IoU | Local texture |
| --- | ---: | ---: | ---: | ---: | ---: |
| Single request | .285 | .308 | .218 | .427 | .534 |
| Best-of-4, fixed | .337 | .299 | .211 | .483 | .576 |
| Best-of-4, generic reward | .263 | .307 | .221 | .367 | .508 |
| Feedback, fixed | .579 | .287 | .214 | .983 | .979 |
| Feedback, generic reward | .535 | .297 | .228 | .861 | .912 |

Against fixed Best-of-4, fixed feedback gained +.242 DINOv2 [.127, .365] while prompt CLIP decreased by .012. The feedback pipeline includes explicit foreground compositing, so the gain describes the full controlled editing workflow. The generic learned reward lowered identity when substituted into the text-only candidate pool (−.074 [−.143, −.007] versus fixed). The score needs independent merchant validation. The release records per-SKU Pareto frontiers, raw pre-composite outputs and texture/color/shape evidence. Only three selected catalog SKUs carried OCR-detected wordmarks. The bilingual copy policy detected lexical flags in all 24 base drafts and chose recorded facts-only options. The restricted vocabulary yielded zero lexical flags on those selected outputs. Independent linguistic review remains necessary. [Feedback pairs](../sessions/v03/feedback/summary.json) [Candidate trade-offs](../sessions/v03/feedback/tradeoff.png) [Policy comparison](../sessions/v03/feedback/policy-comparison.png)

The four policy-panel examples make the trade-off visible. The feedback columns preserve the reclining chair, handset case and shoe shapes more closely, while several backgrounds stay close to white catalog framing. The panel supports the separate review of product identity and campaign composition. [Policy panel](../sessions/v03/feedback/policy-comparison.png)
