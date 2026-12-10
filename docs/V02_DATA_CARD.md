# v0.2 Catalog Data Card

Amazon Berkeley Objects supplies the product listings and catalog photos under CC BY 4.0. Images and metadata credit Amazon.com. The source project credits the dataset and benchmark contributors from Amazon and UC Berkeley. This repository uses the S3 downsampled images, RGB conversion and EXIF orientation normalization. The manifest links each item to the original image URL and records both source-byte and normalized-image hashes. [Official ABO download and credits](https://amazon-berkeley-objects.s3.amazonaws.com/index.html) [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

| Category | ABO type | Train | Validation | Test |
| --- | --- | ---: | ---: | ---: |
| Shoe | SHOES | 36 | 8 | 16 |
| Phone case | CELLULAR_PHONE_CASE | 36 | 8 | 16 |
| Handbag | HANDBAG | 36 | 8 | 16 |
| Chair | CHAIR | 36 | 8 | 16 |
| Total | | 144 | 32 | 64 |

The frozen catalog has 480 normalized views. Each product contributes a conditioning view and an alternate catalog view. The split uses connected components over SKU, all source image IDs and brand/model aliases. It excludes all v0.1 groups and removes duplicate images across accepted products and within each selected pair using native and mirrored 64-bit dHash with a Hamming threshold of four. Seventeen candidate products were rejected by the perceptual filters during the recorded selection. Exact manifest hashes protect the frozen bytes. To recompute the perceptual hashes, use the original Pillow 13.0 WSL environment. Different resampling builds can change bits near comparison boundaries.

Product names, type and colors are catalog metadata. Alternate views may include scale diagrams, hands, multiple views and background differences. Some shoes appear as pairs. A category-level prompt can therefore disagree with the SKU's physical composition. Fingerprint screening cannot establish the absence of cropped duplicates or upstream pretraining overlap.

The transfer manifest removes 36 chair training SKUs. It retains the original validation and test SKUs. Its LoRA saw 108 product groups across shoe, phone case and handbag. Chair results measure transfer from this adapter's training categories under this protocol. [Manifest](../data/catalog-v02/manifest.jsonl) [Provenance](../data/catalog-v02/provenance.json)

## Japanese research-only preference data

The licensed `pt` configuration of AdParaphrase-v2.0 offers comparative human ratings of Japanese ad paraphrases. Training uses the stronger human-selected paraphrase when at least six judges favor it and the vote margin is at least three. The code keeps supplied partition boundaries and excludes normalized repeated source or candidate text across partitions. Only de-identified pair keys, hashes and computed scores travel with the open release. The original noncommercial/share-alike text and derived adapters stay in the local research workspace. These pairs measure Japanese paraphrase attractiveness, with limited applicability to grounded Chinese or English product advertising. [Dataset card and license](https://huggingface.co/datasets/cyberagent/AdParaphrase-v2.0)
