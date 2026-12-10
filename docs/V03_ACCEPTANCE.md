# v0.3 acceptance report

| Requirement | Evidence |
| --- | --- |
| Audit and historic-release preservation | [Pinned source, archived adapter tensors, video failures and digests](../sessions/v03/audit-v02.json) |
| Strict SKU isolation and balanced catalog | [Data card](V03_DATA_CARD.md) and [frozen manifest](../data/catalog-v02/manifest.jsonl) |
| Real multimodal CUDA training | [400 optimizer updates across five arms, paired outcomes, embeddings and failures](../sessions/v03/alignment/) |
| Validation-locked temporal experiment | [36 validation cells, 24 held-out model clips, 12 labeled composites and paired statistics](../sessions/v03/video/) |
| Alternative video controls | [16 genuine AnimateDiff and SANA-Video clips](../sessions/v03/video-alt/) with frame-level evidence and observed NF4/BF16 peaks |
| External human visual judgments | [ImageRewardDB provenance, 320 CUDA updates and 72 independent test prompts](../sessions/v03/reward/) |
| Independent merchant review | [Validation review UI](../sessions/v03/review/validation/index.html) and [test UI](../sessions/v03/review/test/index.html). The labels remain external dependencies. |
| Graphic logo and text fidelity | [Annotated-region evaluator](../src/adcreativeforge/logo_regions.py) and OCR wordmark measures. Graphic logo annotations remain an external dependency. |
| Modern DiT training | [Six Sana LoRA arms, 264 CUDA updates and validation lock](../sessions/v03/sana/) |
| Equal-budget feedback | [84 real candidates with primary-view scoring, alternate-view evaluation and Pareto fronts](../sessions/v03/feedback/) |
| Matched modern inference and precision | [SDXL Turbo, FLUX.2 and Sana two-prompt feasibility sweep](../sessions/v03/modern-matched/matched.json) |
| Local demo | [Loopback proof for retrieval, image candidates, bilingual copy and retained video](../sessions/v03/demo-verification.json) |
| Employer materials | [English and Chinese résumé lines](V03_RESUME.md) and [68 source-linked interview questions](V03_INTERVIEW.md) |

## Reproducibility and review

`python scripts/verify_v03.py` checks the 400 alignment updates and SKU separation, weight hashes, test-query coverage and the held-out-category policy. `--extended` verifies model-specific weights, raw-frame digests, preference group isolation and equality of generation request budgets. The test suite exercises retrieval relevance sets, hard sampler invariants, blind packet export inputs and bounded logo regions.

Each reviewer opens a local packet, enters an assigned anonymous ID and exports completed ratings as CSV. The study operator merges the CSV files, keeps the lookup keys private and uses the inherited `acf-preference import` analyzer. Reviewers do not need training metrics or method metadata. Cohen's kappa is computed per assessor pair and dimension for shared items. The separate generic reward corpus supplies human training labels for its own task. Advertiser preference, graphic-logo annotations, and online CTR or conversion measurement require independent evidence. [Human review commands](V02_ACCEPTANCE.md)

The logo audit expects a JSONL file with one line per SKU, the source-image path relative to the annotations file, its SHA-256, and `regions`. Each region contains `label`, `kind` (`graphic` or `wordmark`) and a normalized `[left, top, right, bottom]` box. It reports exact RGB and mean absolute error in the registered crop. Registration and human semantic logo recognition remain separate evaluation concerns.
