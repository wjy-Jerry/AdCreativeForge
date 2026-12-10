# Algorithm interview questions

Questions reference the implementation and the pilot protocol. Evidence of measured results belongs in the experiment report.

## Data and methodology

1. **What makes the unit of split a product group?** Multiple photos or aliases can represent the same physical SKU. Grouping gives them one partition. See `data.group_products`.
2. **How can two SKUs be joined without a shared item ID?** A shared image ID or matching normalized brand and model links their components. See `data.group_products`.
3. **Why use transitive grouping?** SKU A can share a photo with B while B shares a model alias with C. All three must stay together. See `data.group_products`.
4. **How does the code find exact cross-split leakage?** It tracks ownership of item IDs, group IDs and normalized image hashes and rejects a second split. See `data.validate_manifest`.
5. **What duplicate modes does SHA-256 miss?** Crops, scale changes and alternate encodings can encode a similar image with a different digest. See `data.validate_manifest`.
6. **What is the role of the product color whitelist?** It narrows captions to a consistent, explicit attribute domain while introducing selection bias. See `data.select_products`.
7. **What guarantees regeneration of the same partition?** Recorded source archive hashes, deterministic component grouping and ranking by a seed-derived hash. See `data.prepare`.
8. **Why store both original and normalized digests?** They identify both source bytes and the pixel-preprocessing artifact consumed by experiments. See `data.prepare`.
9. **What distinguishes ABO metadata from human ground truth?** Category and color fields are catalog claims. A visible color or geometry can differ from the listing. See `data.select_products`.
10. **Why score on the alternate view?** Direct comparison with the conditioning photo can reward copying and background matching. See `metrics.evaluate`.
11. **What does held out mean for an FMs-based pipeline?** The study controls its own LoRA training exposure. Pretraining overlap would require a separate audit. See `data.prepare`.
12. **Why letterbox instead of center cropping?** Product context and elongated silhouettes can be cut by center crops. White padding keeps the full object with a known background bias. See `data.letterbox`.

## Diffusion and training

13. **Where does the training target come from?** The scheduler adds sampled Gaussian noise at a sampled timestep, then the UNet predicts epsilon or velocity based on the checkpoint scheduler. See `training.train`.
14. **Which modules are frozen?** The VAE, text encoder and pretrained UNet weights. The UNet attention LoRA projections receive gradients. See `training.encode_split` and `training.train`.
15. **How does the VAE latent remain stochastic after precomputation?** The cache stores posterior mean and standard deviation, then resamples as mean plus standard deviation times Gaussian noise. See `training.encode_split`.
16. **Why multiply by the VAE scaling factor?** It places latent magnitudes in the range expected by the pretrained denoiser and scheduler. See `training.train`.
17. **Which matrices receive LoRA?** Query, key, value and first output projections in the attention blocks. See `training.TARGETS`.
18. **What are the effects of increasing rank?** Higher rank raises trainable parameter count and adaptation capacity. With a small dataset it can increase overfitting risk. See `configs/sd15-pilot.json`.
19. **Why train with FP32 LoRA parameters and FP16 compute?** FP32 parameters preserve small updates while FP16 model activations and operations reduce memory consumption. See `training.train`.
20. **Why divide the loss before backward?** Accumulated gradients should represent the mean over microbatches. See `training.train`.
21. **What does gradient checkpointing save?** It reduces stored activations by recomputing parts of the forward pass during backward. See `training.train`.
22. **How is a skipped FP16 update detected?** Dynamic gradient scaling normally lowers the scale after an overflow, which is recorded as a failed optimizer update. See `training.train`.
23. **Why fix validation noise and timesteps across checkpoints?** It reduces variance when comparing the same validation examples over the course of training. See `training.train`.
24. **Why can training loss and image quality disagree?** Noise MSE averages a latent prediction objective and ignores downstream similarity, layout and perceptual fidelity. See `training.write_curve` and `metrics.evaluate`.
25. **What state is restored on resume?** The PEFT adapter, AdamW state, GradScaler state and completed step. Sample seeds derive from the step and microbatch. See `training.train`.
26. **How does a partial checkpoint stay out of the resume list?** State and weights are written to a hidden staging directory and renamed only after the writes complete. See `training.train`.
27. **Why are adapter files and optimizer states separate?** Inference uses safetensors with LoRA matrices. Exact schedule continuation also needs mutable training state. See `training.train`.
28. **What VRAM quantities are measured?** PyTorch peak live allocation and allocator reservation. Both omit memory held outside the allocator. See `training.train` and `visual.benchmark`.

## Image control and inference

29. **What does IP-Adapter contribute?** It projects reference image features into additional conditioning tokens that influence attention. See `visual.load_pipe`.
30. **What changes when IP scale is reduced?** The image-conditioned contribution is attenuated and the text path can exert more influence. See `visual.generate`.
31. **How does the study preserve the same latent initialization across arms?** Each arm constructs a new seeded CUDA generator using the exact matched seed. See `visual.generate`.
32. **Why use all eight factorial arms?** They allow separate prompt, LoRA and reference effect estimates along with two- and three-factor interactions. See `visual.ARMS`.
33. **What is an interaction in this experiment?** A treatment's contribution depends on another factor, such as LoRA changing the benefit of image conditioning. See `metrics.summarize`.
34. **Why hold prompts fixed in CLIP evaluation?** Using the treatment prompt as its own scoring text confounds wording with image quality. See `visual.benchmark`.
35. **What does the negative prompt do?** It gives classifier-free guidance a condition to steer away from, such as watermark or duplicate subject. See `visual.prompts`.
36. **Where does the latency timer start and stop?** It measures warm synchronized generation and safety processing, with PNG serialization outside the interval. See `visual.benchmark`.
37. **How is a blocked image represented?** Generation records the safety flag. Scoring and ranking skip flagged images. See `visual.generate` and `metrics.evaluate`.
38. **How does iterative optimization bound cost?** `visual.refine` limits the number of trials and explores prompt and scale settings using a fixed candidate budget.

## Scoring, statistics and copy

39. **What does CLIP cosine measure?** Alignment in a joint image-text embedding space. It can be insensitive to fine print and SKU details. See `metrics.EmbeddingMetrics.compute`.
40. **What does DINOv2 cosine capture?** Similarity of normalized visual embeddings, with possible sensitivity to backgrounds or category. See `metrics.EmbeddingMetrics.identity`.
41. **How does the VLM handle an unparseable answer?** It keeps the raw answer and records the binary decision as missing. See `metrics.VisualJudge`.
42. **What can OCR establish in this brief?** It detects unexpected readable text because no text was requested. It can miss distorted marks and does not verify visual spelling quality by itself. See `metrics.OCR`.
43. **Why report individual metrics along with ranking?** A scalar merge can hide tradeoffs between subject identity, prompt adherence and unwanted text. See `metrics.summarize`.
44. **Why bootstrap products rather than images?** Candidates across seeds and arms share a SKU and should stay together when resampling. See `metrics.bootstrap` and `metrics.summarize`.
45. **How are incomplete factorial cells handled?** Each metric's factorial estimate uses complete eight-arm blocks. Baseline contrasts use the matched cells available for that metric. See `metrics.summarize`.
46. **How is human review blinded?** The packet assigns shuffled review IDs and keeps the candidate key with a coordinator. See `review.prepare_review`.
47. **How are tied ranks and constant ratings handled?** Ties receive average ranks. A constant vector yields no correlation estimate. See `review.ranks` and `review.rank_correlation`.
48. **What market controls are passed to Qwen?** Language, target market, audience, style and an explicit facts object. See `copygen.prompt_for`.
49. **What can the copy checker miss?** Paraphrases, implicit claims, subtle contradictions and style problems remain possible after keyword and token checks. See `copygen.screen`.
50. **Why postpone SFT, QLoRA and DPO for this slice?** The weak photo captions do not provide advertising instruction answers or independent preference pairs. See the data card and `copygen.benchmark_copy`.
51. **When would a ranking gain imply higher CTR?** A production outcome requires randomized online exposure or another causal design that measures clicks. See `metrics.composite`.
52. **What is genuine temporal generation in the extension?** The video pipeline uses an image-conditioned temporal diffusion model that generates a sequence of frames. See `video.image_to_video`.
53. **Can a high adjacent-frame cosine indicate poor video?** A static clip can score high. Review motion, camera variation and subject drift jointly. See `video.image_to_video`.
54. **How do you keep proxy and release artifacts auditable?** Configs, manifests, raw output records, fingerprints and evaluator versions provide links between inputs and claimed results. See `visual.benchmark`, `metrics.evaluate` and `scripts/fetch_models.py`.
