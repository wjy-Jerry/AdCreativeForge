# v0.3 data card

## Catalog and retrieval

The study reuses the CC BY 4.0 Amazon Berkeley Objects catalog frozen in v0.2. The 240 SKU groups span chairs, handbags, phone cases and shoes. Each category has 36 training, eight validation and 16 test SKUs. There are two views per unit. The original source and normalized-byte digests remain in the inherited manifest. The alignment loader checks image hashes and rejects repeated SKU groups and exact image bytes. [ABO official source](https://amazon-berkeley-objects.s3.amazonaws.com/index.html) [Historical data card](V02_DATA_CARD.md) [Frozen manifest](../data/catalog-v02/manifest.jsonl)

English retrieval descriptions concatenate catalog category, catalog color and the listing title. Six normalized descriptions appear in both the train and test partitions for different SKU groups. Equal descriptions inside one partition are treated as a relevance set. The report also records the 55 test queries with unique descriptions. Titles can contain brand names, ambiguous colors and marketing language. The retrieval data uses titles as attributes rather than as evidence for product claims. The catalog is English-oriented and covers four narrow product categories. [Paired analysis](../sessions/v03/alignment/paired-summary.json)

Training randomly selects between the two catalog views. The primary view anchors generation and feedback. The second view evaluates independent identity or retrieval. The view split is within each SKU and is distinct from the product-group split. Some alternate views contain hands, diagrams or scale cues. The chair transfer arm has 108 training groups and excludes chair examples from validation checkpoint selection.

The video study selects one validation product per category and three test products per category from the locked SKU sets. Motion-derived masks depend on the white-background catalog prior and can fail when generated backgrounds depart from it. Graphic logo regions require independent annotations. OCR wordmarks and foreground RGB equality have separate semantics.

## Public human-preference corpus

ImageRewardDB provides generic generated image ratings under Apache 2.0. The experiment uses the first public image shard of each upstream split and the corresponding metadata. It preserves upstream partition membership and screens retained prompt IDs, normalized prompt text, exact image bytes and exact native/mirrored perceptual fingerprints across partitions. A valid prompt contributes at least four candidates with at least two distinct human ranks. The targets are 180 training, 48 validation and 72 test prompts. The released evidence contains source member names, hashes, numeric ranks and model measurements. Raw image shards and free-text prompts are fetched from the pinned source when reproducing. [Publisher data card and licensing](https://huggingface.co/datasets/zai-org/ImageRewardDB) [Pinned source manifest](../configs/v03-reward-source.json)

The merchant review packets preserve the original two-candidate comparisons and give reviewers anonymous method labels. The generated pages collect identity, creative quality and overall preference in separate fields and export CSV for agreement checks. Human visual review of merchant creatives and independent graphic-logo annotation remain dependencies. [Review protocol](V03_ACCEPTANCE.md)
