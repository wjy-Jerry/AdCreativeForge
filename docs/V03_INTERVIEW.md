# Shopee AIGC algorithm interview notes

The questions follow the v0.3 source and experimental protocol. Earlier releases cover additional diffusion and product-creative fundamentals. [v0.2 questions](V02_INTERVIEW.md)

## Contrastive alignment

1. **What does the dual encoder gain over pair-by-pair scoring?** It encodes each item once and computes pair similarities with a matrix product. The text gallery can be indexed independently. See `alignment.dual_features` and `alignment.similarities`.
2. **Why use normalized vectors for retrieval?** Taking a dot product after L2 normalization yields cosine similarity, removing vector norm from the score. See `Arm.project`.
3. **How is the image CLS representation produced?** The CLIP vision encoder pools its class-token representation, then applies the checkpoint's visual projection.
4. **Why retain the pretrained text projection?** It places pooled text features in the original CLIP embedding space and establishes a matched frozen baseline.
5. **How does symmetric InfoNCE change the training signal?** Its row and column terms require images to find descriptions and descriptions to find images. An encoder that performs well in only one direction still pays the other loss.
6. **How does the objective handle several valid descriptions?** The numerator is a log-sum-exp over all positive entries. Each ambiguous description is eligible rather than becoming an in-batch false negative.
7. **Why use log-sum-exp?** Computing softmax through log-sum-exp stabilizes normalization when logits have a large magnitude.
8. **What is the effect of reducing temperature?** Lower temperature scales up logits and concentrates gradient on competitive candidates. It can amplify errors in noisy or ambiguous pairs.
9. **How is temperature constrained in this implementation?** The model learns a scalar log inverse temperature and clamps the scale to 100 before exponentiation. The raw value is tracked by update.
10. **Why does a SKU split still contain overlapping descriptions?** Distinct SKUs sometimes share a display title and color. Catalog entity identity and textual identity are different relations.
11. **Why report a unique-description subset?** It exposes whether a top result can be credited to an ambiguous text class. It complements the full relevance sets.
12. **What does alternate-view retrieval measure?** It tests SKU description retrieval when a second catalog photo differs from the primary conditioning image. Some alternate views show detail crops or different backgrounds.
13. **Why use a residual projection head?** The head starts as the pretrained mapping because its residual output weights start at zero. Training learns a domain-specific correction.
14. **Which parts update in the LoRA arm?** The experiment adapts Q and V in the last two transformer blocks of each tower and updates log inverse temperature. Original weights stay frozen.
15. **Why initialize the LoRA up projection at zero?** The initial low-rank residual is zero, so inserting the adapter initially preserves the base mapping.
16. **How do you prove that fitting performed real updates?** Verify nonzero finite gradient norms, optimizer-step records, and that trained tensors differ from their initial values. See `training.json` and `updates.jsonl`.
17. **What makes the selected negative samples hard?** The frozen encoder ranks same-category descriptions with high similarity. Exact text positives are excluded from that neighbor pool.
18. **Is a high-similarity negative always reliable?** No. Shared geometry or underspecified titles can make a different SKU semantically suitable. Multi-positive handling addresses exact ambiguity only.
19. **What is the hard-mining ablation's controlled variable?** Projection architecture, batch size and update count stay fixed. The training sampling distribution shifts toward same-category neighbors.
20. **How are validation checkpoints chosen?** The maximum mean bidirectional validation MRR determines the retained checkpoint. Held-out test scores do not select it.
21. **What does a chair-only holdout tell you?** The transfer adapter trains and selects checkpoints without chair records. Its chair test estimates transfer to that category under this split and shared pretrained priors.
22. **Why use MRR alongside Recall@K?** Recall@K measures threshold hit rate and MRR reflects the first relevant position. A rank jump from four to two affects MRR and can leave Recall@5 unchanged.
23. **Why resample effects at SKU level?** Image-to-text and text-to-image outcomes for the same product are correlated. Averaging them within a SKU before bootstrapping preserves paired dependence.
24. **How does cross-attention fuse image and text?** Projected text tokens query a spatial grid of visual patches; a residual, normalization and masked pooling yield a pair score. See `CrossFusion`.
25. **Why limit fusion to a shortlist at test time?** Cross-attention is pair-dependent. Reranking at most ten candidates controls cost and preserves the dual encoder's indexing strategy.
26. **What limits a cross-attention reranker?** A true match absent from the shortlist cannot reach the top. The ranking positions beyond the shortlist stay available for Recall@10 and MRR.
27. **Why are the two directional shortlists different?** An image selects its closest descriptions and a description selects its closest images. Cross-arm comparisons retain both candidate selection paths.
28. **How should you interpret the PCA plots?** They share a basis fitted to the displayed embeddings. They are a qualitative projection of geometry, while the held-out retrieval metrics quantify success.

## Temporal diffusion and product fidelity

29. **What is the SVD conditioning input?** SVD consumes a reference image represented through image embeddings and encoded image latents, together with motion and frame conditions.
30. **What does Motion Bucket alter?** It changes the motion conditioning supplied to SVD. This can trade movement amplitude against reference similarity.
31. **Why vary image augmentation and guidance?** The augmentation perturbs the VAE image condition, while guidance adjusts the effect of conditioning during denoising. The guidance arm bundles both changes.
32. **Why investigate a shared per-frame latent component?** The mixture creates controllable framewise correlation while preserving unit marginal variance. The joint noise distribution differs from independent noise.
33. **How is the shared noise parameter applied?** Multiply independent noise by the square root of one minus the correlation and common noise by the square root of the correlation. See `conditional_noise`.
34. **Why keep the seed ablation out of selection?** Choosing the most favorable seed would conceal seed sensitivity. The alternate seed is a separate validation diagnostic.
35. **Why record source and adjacent DINOv2 separately?** Frames can look similar to one another after they have all drifted away from the source.
36. **How does first-to-last similarity quantify drift?** It records a directional change relative to the first frame and complements the mean and minimum source similarities.
37. **Why use a foreground motion floor?** A static subject can inflate identity and temporal similarity. The validation rule rejects clips below a preset foreground change threshold.
38. **Why record optical flow and foreground MAE together?** Flow estimates spatial motion, while MAE also reacts to flicker and appearance changes. Agreement between both signals needs visual review.
39. **Why is source-mask shape IoU an approximation?** GrabCut masks can fail on saturated video backgrounds. The output includes fallback flags and inferred areas.
40. **How does framewise mask compositing differ from model improvement?** Compositing overwrites foreground pixels directly. Its motion and identity observations are reported in a separate derived arm.
41. **How does first-and-last SparseCtrl conditioning work?** Two reference copies are passed as conditioning frames with explicit temporal indices. The diffusion pipeline generates the intervening frames.
42. **How do offload and chunked VAE decoding reduce VRAM?** Offload changes module residency over time. Chunking reduces simultaneous decoder activations by decoding fewer frames together.
43. **Why keep video hashes for frames as well as MP4 files?** Frame hashes detect duplicate generated frames and content changes. MP4 encoding can differ even for the same underlying pixels.

## Human preference and closed-loop feedback

44. **What is a Bradley–Terry pairwise reward?** The chance that a judge prefers A over B is modeled as a sigmoid of their utility difference. The training loss is the softplus of the negative signed margin.
45. **Why learn one scalar per candidate?** A shared scalar utility makes within-prompt comparisons consistent and supports scoring an arbitrary candidate pool.
46. **How does a visual-only control differ from the multimodal scorer?** The control sees image embeddings and spatial image statistics. The multimodal arm also uses text embeddings, elementwise image–text interaction and cosine similarity.
47. **How is ImageRewardDB separated from merchant creative evaluation?** The reward model is trained on licensed generic human rankings. The local advertising benchmark keeps its own product split and blind-review protocol.
48. **How are preference groups split?** The pipeline keeps the supplied train, validation and test archives and removes repeated prompt IDs, normalized prompts, image byte digests and exact mirror-aware fingerprints across the retained groups.
49. **Why aggregate accuracy per prompt?** A catalog prompt with many image pairs should have similar weight to one with fewer. The group-based score also allows matched bootstrap resampling.
50. **How do ties affect pairwise training?** Equal human ranks produce no ordered preference. The training pair generator excludes them.
51. **How does Best-of-N stay fair?** Each compared selector sees the same candidate prefix, seeded ordering and budget. Coverage changes when some prompts contain fewer than N candidates.
52. **What does rank regret measure?** It is the difference between the human rank of the selected image and that of the highest-ranked available candidate in that same pool.
53. **How does the reward stress test probe hacking?** It checks how score changes when saturation and sharpness are artificially increased. The transformations have no new human labels and the results are diagnostic.
54. **How does blind review avoid presenting method labels?** The reviewer receives a packet with anonymous pair IDs and A/B images. The method key stays with the study operator.
55. **When is Cohen's kappa undefined?** If expected agreement is one, its denominator vanishes. The importer reports that case without substituting an arbitrary score.
56. **Which image does feedback use during optimization?** It uses reachable features from the uploaded primary image. The alternate catalog view is reserved for analysis.
57. **Why share the first candidate across all policies?** It anchors single generation, static Best-of-N and iterative refinement to the same input and first noise draw.
58. **What does Pareto dominance mean in the feedback study?** A candidate dominates when it matches or exceeds another on every included objective and is better on at least one.
59. **Can the generic human reward become a merchant objective immediately?** It measures generic human judgments. Applying it to product campaigns requires independent annotations and business validation.
60. **Which business outcomes do the experiment scores measure?** The pipeline measures content proxies under controlled generation budgets. CTR and conversions require a separate randomized exposure study.

## Flow matching and reproducibility

61. **What interpolation does the Sana experiment use?** It interpolates from a clean VAE latent to Gaussian noise and regresses the difference between the noise and clean latent.
62. **How does flow matching differ from epsilon prediction?** Flow matching learns an instantaneous vector field along a probability path. Epsilon prediction estimates the noise in a parameterized corruption process.
63. **Which modules are cached and frozen during Sana adaptation?** The VAE and text encoder produce fixed image latents and prompt hidden states. The transformer adapter receives the gradient.
64. **Why select on a fixed validation noise schedule?** Sampling the same noise and timesteps across arms reduces variance of paired velocity-loss comparisons.
65. **How should you interpret a lower velocity loss?** It measures denoising regression under the specified held-out noise schedule. Image-text fit, SKU fidelity and generation quality require separate output evaluation.
66. **Why enumerate LoRA targets before adding adapters?** The first injection wraps linear modules. Removing an adapter can leave wrappers, so rediscovering targets by plain `Linear` type inspection can miss them.
67. **Which conditions make a cross-backbone timing comparison interpretable?** Specify prompts, resolution, requests, step counts, precision, offload and cold setup. Matching requests alone does not match FLOPs or quality.
68. **Why hash the protocol and validation outputs?** A digest chain binds the final contender to the inputs and validation results that selected it, while allowing the historic experiments to remain unchanged.
