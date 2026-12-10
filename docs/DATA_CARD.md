# Data card

The ABO Drinks pilot contains 56 grouped product listings of the ABO `DRINKING_CUP` type, with two catalog images each. The fixed partitions use 36 training products, 8 validation products and 12 test products. The first view conditions the IP-Adapter. The second test view is used in DINOv2 similarity and blinded review. Training uses both views of its own grouped products.

## Source and rights

The product listings, metadata and photos come from Amazon Berkeley Objects. The current upstream download page and Open Data registry publish them under CC BY 4.0. Attribution for the images and product data goes to Amazon.com. Dataset and benchmark credits go to the team listed by the publisher, including Matthieu Guillaumin, Thomas Dideriksen, Kenan Deng, Himanshu Arora, Arnab Dhua, Xi (Brian) Zhang, Tomas Yago-Vicente, Jasmine Collins, Shubham Goel and Jitendra Malik. [ABO download page and full credits](https://amazon-berkeley-objects.s3.amazonaws.com/index.html) [Dataset paper](https://arxiv.org/abs/2110.06199) [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

The pipeline downloads publisher-resized assets at up to 256 pixels, normalizes EXIF orientation and writes RGB PNGs. The manifest preserves URLs, original and normalized SHA-256, attribution and license. ABO product titles and photos are licensed separately from the implementation.

The retained release snapshot was processed with Pillow 11.1.0 on Windows. For byte-level verification use the committed snapshot. Output bytes from a rebuild can vary with the PNG encoder or platform newline convention. Compare original download digests and grouped item IDs as well as normalized images when rebuilding on a different platform.

A second preparation on the same Windows environment reproduced the released manifest digest `bc93bb2a2f783c996a3a0a96109ee9b1ecc36db17ba25985bb94bc8097ee62c7`.

## Selection and leakage checks

The eligible set uses ABO types for water bottles, mugs, drinking cups and insulated flasks, an English title, a whitelisted single color, and two photos from the official image index. Actual per-category counts follow the released manifest. Each connected component merges item IDs, all available image IDs, and normalized brand plus model-number aliases. One eligible listing per component is selected, then components are deterministically ordered with seed 173. Validation checks item IDs, group IDs and normalized image digests across splits.

The grouping covers observed identifiers and exact duplicates. The variable views can have near-identical crops and some visually related products may lack a linking identifier. The test split holds out from this project's training set. The public dataset could overlap with pretraining corpora for some upstream models.

## Captions and scope

The training caption is a deterministic product-photo description from the listing's category and color. The bench brief asks for a stone counter to test background and composition transfer. Copy briefs include language, market, audience, brand-style direction and the allowlisted facts. The catalog color entry and product type are weak supervision and can differ from the apparent image color. Product names can contain brand marks. The corpus is small and does not represent the marketplace, long-tail categories, conversion behavior or demographic targeting.
