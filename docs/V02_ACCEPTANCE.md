# v0.2 acceptance report

| Requirement | Status | Evidence |
| --- | --- | --- |
| Existing release and source audit | Verified | [v0.1 release](https://github.com/wjy-Jerry/AdCreativeForge/releases/tag/v0.1.0-rc.1) and [byte-level audit](../sessions/v02/audit-v01.json) |
| Licensed data, group holdout, perceptual screening | Verified | [240-product card](V02_DATA_CARD.md) and [frozen manifest](../data/catalog-v02/manifest.jsonl) |
| 96 local CUDA optimizer updates | Verified | [Training directory](../sessions/v02/train/) |
| Validation lock and 448 test cells | Verified | [Lock](../sessions/v02/lock.json), [scores](../sessions/v02/test/summary.json) and [evidence validator](../scripts/verify_v02.py) |
| Texture, shape, color, OCR and VLM | Verified with offline proxies | [Raw scores](../sessions/v02/test/scores.jsonl) and [source-image VLM sanity cases](../sessions/v02/test/vlm-source-sanity.jsonl) |
| Harder VLM attribute discrimination | Measured with answer-order sensitivity | [Same-category color foil on CUDA](../sessions/v02/vlm-color-foil-cuda/) and [CPU repeat](../sessions/v02/vlm-color-foil/) |
| Graphic logo fidelity | Annotation dependency | OCR observes legible wordmarks. Graphic logo regions need external annotations. |
| Independent human image preference | Ratings dependency | [Validation packet](../sessions/v02/review-val/packet/index.html), [test packet](../sessions/v02/review-test/packet/index.html) and [agreement importer](../src/adcreativeforge/preference.py) |
| Equal-budget ranking | Exploratory | [DINO-proxy Best-of-N](../sessions/v02/proxy-rank/summary.json) |
| Chinese/English factual and style controls | Verified with lexical proxies | [384 outputs](../sessions/v02/copy/copy.jsonl) and [separate style/claim counts](../sessions/v02/copy/summary.json) |
| Local Demo | Verified | [Loopback smoke record](../sessions/v02/demo-verification.json), with actual candidates and bilingual copy returned by the Gradio endpoint |
| Modern backbone runtime | Measured feasibility | [Probe settings, measurements and raw images](../sessions/v02/probes/) |
| Multi-category temporal generation | Verified with quality failures | [Four SVD clips and frame metrics](../sessions/v02/probes/svd/) |
| Additional image-to-video control | Verified with quality failure | [AnimateDiff SparseCtrl clip and measurements](../sessions/v02/probes/animatediff/) |
| Japanese advertisement preference post-training | Verified on the license-limited research task | [SFT, QLoRA and DPO CUDA logs](../sessions/v02/adparaphrase/training.json) and [96-pair held-out results](../sessions/v02/adparaphrase/scores-summary.json) |
| Licensed Chinese/English domain post-training | Data dependency | The independent bilingual test measures prompt and facts-only controls. The licensed Japanese paraphrase experiment is separate. |
| Online lift | External experiment dependency | A randomized marketplace exposure study is required for CTR, conversion or business lift. |

## Reproducibility check

`python scripts/verify_v02.py --extended` verifies 480 catalog views, 72 validation cells, 448 test cells, the lock chain, the final LoRA weight digest, 384 bilingual copy records and the retained probe outputs. The CPU suite includes leakage, validation-lock, masking, review and copy regressions.

This candidate retains the FP32 runtime regression and the three safety-filtered test candidates as failures. It freezes the model, paired seed and contender list before final image evaluation. The qualitative panel uses one deterministically sampled product per category. Each visual review packet contains 48 blinded comparisons. [Panel](../sessions/v02/paired-samples.png)

## Independent review dependency

For future human scoring, send only each `packet/` directory to reviewers and keep method mappings and score files with the study operator. Collect each reviewer's independent judgments on identity, creative quality and overall preference. `acf-preference import` exports consensus pairs and reports pairwise Cohen's kappa on the shared comparisons. `acf-preference human` fits on validation pairs and compares with fixed weights on independently labeled test products. The published packets contain no review votes. Graphic-logo fidelity needs separate logo-region labels. Chinese and English post-training needs licensed briefs, product facts, copy and quality judgments aligned to those facts.

```bash
acf-preference import --key sessions/v02/review-val/private-key.jsonl \
  --ratings ratings-validation.csv --output runs/review-val
acf-preference import --key sessions/v02/review-test/private-key.jsonl \
  --ratings ratings-test.csv --output runs/review-test
acf-preference human --validation sessions/v02/validation/scores.jsonl \
  --test sessions/v02/test/scores.jsonl --training-pairs runs/review-val/preferences.jsonl \
  --test-pairs runs/review-test/preferences.jsonl --output runs/human-ranker
```
