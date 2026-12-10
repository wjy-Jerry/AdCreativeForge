# Independent review protocol

Run `acf human` to sample six test SKUs with one seed and all available arms. Randomize presentation once with the recorded review seed. Give each rater the same brief, a generated image and the alternate catalog photo. Keep method IDs, metric values and the candidate mapping with the review coordinator.

Use two or more independent reviewers. Have reviewers assign integers 1–5 to each dimension and retain free-text notes for visible defects.

| Dimension | 1 | 3 | 5 |
| --- | --- | --- | --- |
| Product identity | Wrong object or key traits | Correct category with visible SKU differences | Key shape, color and distinctive details match |
| Brief alignment | Violates scene or composition | Partial match | Product, scene and composition satisfy the brief |
| Visual quality | Severe generation artifacts | Usable with edits | Publication-quality rendering and framing |
| Text integrity | Prominent illegible or invented text | Minor uncertain marks | Clean background and no invented text |

When `--candidates-root` is supplied, use `rater-packet/index.html` and its paired images. Use the exact assigned review IDs in `rater-packet/ratings-template.csv` and complete one row per rater and candidate. Concatenate their rows under one header and pass the merged file to `acf human --ratings`. Report item and rater counts. Attribute proxy correlations are Spearman with averaged tie ranks and require at least two votes per item. Inspect variation by SKU and evaluator disagreement before interpreting the correlations. No rater records are synthesized.

For bilingual copy, rate factual claims individually against the SKU facts and separately grade fluency, audience fit, brand tone and topic relevance. Record false positives and missed claims from the keyword screen. The supplied script exposes raw copy and the deterministic checks for this review.
