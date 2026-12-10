# v0.2 acceptance report

| Requirement | Status | Evidence |
| --- | --- | --- |
| Existing release and source audit | Verified | [v0.1 release](https://github.com/wjy-Jerry/AdCreativeForge/releases/tag/v0.1.0-rc.1) and [byte-level audit](../sessions/v02/audit-v01.json) |
| Licensed data, group holdout, perceptual screening | Verified | [240-product card](V02_DATA_CARD.md) and [frozen manifest](../data/catalog-v02/manifest.jsonl) |
| 96 local CUDA optimizer updates | Verified | [Training directory](../sessions/v02/train/) |
| Validation lock and 448 test cells | Verified | [Lock](../sessions/v02/lock.json), [scores](../sessions/v02/test/summary.json) and [evidence validator](../scripts/verify_v02.py) |
| Texture, shape, color, OCR and VLM | Verified with offline proxies | [Raw scores](../sessions/v02/test/scores.jsonl) and [source-image VLM sanity cases](../sessions/v02/test/vlm-source-sanity.jsonl) |
| Graphic logo fidelity | Annotation dependency | OCR observes legible wordmarks. Graphic logo regions need external annotations. |
| Independent human image preference | Ratings dependency | [Validation packet](../sessions/v02/review-val/packet/index.html), [test packet](../sessions/v02/review-test/packet/index.html) and [agreement importer](../src/adcreativeforge/preference.py) |
| Equal-budget ranking | Exploratory | [DINO-proxy Best-of-N](../sessions/v02/proxy-rank/summary.json) |
| Licensed Chinese/English domain post-training | Data dependency | The independent bilingual test measures prompt and facts-only controls. The licensed Japanese paraphrase experiment is separate. |
| Online lift | External experiment dependency | A randomized marketplace exposure study is required for CTR, conversion or business lift. |

## Reproducibility check

`python scripts/verify_v02.py` verifies 480 catalog views, 72 validation cells, 448 test cells, the lock chain, the final LoRA weight digest, and exact-mask pixels for retained composites. The CPU suite includes leakage, validation-lock, masking, review and copy regressions.

This candidate retains the FP32 runtime regression and the three safety-filtered test candidates as failures. It freezes the model, paired seed and contender list before final image evaluation. The qualitative panel uses one deterministically sampled product per category. [Panel](../sessions/v02/paired-samples.png)
