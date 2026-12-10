# Résumé descriptions for Shopee advertising creative AIGC

## English

- Built a reproducible multimodal creative research platform with 240 attributed ABO products across four categories, 64 held-out SKUs and split isolation by product group, exact image digest and mirror-aware perceptual fingerprint.
- Trained a rank-four SD 1.5 LoRA on a single RTX 4060 Laptop GPU for 96 steps. Held chair products out of LoRA training to measure cross-category transfer. Compared IP-Adapter, edge ControlNet and mask-guided background edits with validation-locked settings and SKU-level paired bootstrap estimates.
- Designed a product preservation pipeline that keeps source pixels inside an inferred foreground. Evaluated alternate views, local vision features, shape, color, OCR, and order-balanced VLM judgments. Built blinded review, pairwise training and budget-controlled ranking tools, with clear limits on proxy metrics and online business inference.
- Developed bilingual Qwen copy controls and a finite facts-first renderer with locale, audience and style settings. Reused PostTrainLab for separate Japanese SFT, NF4 QLoRA and DPO CUDA experiments. DPO agreed with human preferences on 66/96 held-out paraphrase pairs versus 58/96 for the base policy.

## 中文

- 构建面向电商广告创意的可复现多模态研究平台，整理 4 类 240 个合法授权商品和 64 个独立测试 SKU，按商品组划分并做精确哈希与镜像感知去重。
- 在单张 RTX 4060 Laptop 上完成 96 步 SD 1.5 LoRA 训练，留出椅类训练样本评估跨类迁移。对照 IP-Adapter、Canny ControlNet 和掩膜背景生成，以独立验证集选择参数并做 SKU 级配对 Bootstrap。
- 实现商品前景像素保护，结合独立视图、局部视觉特征、形状、颜色、OCR 与换序 VLM 进行离线评估。构建盲评、评审一致性、偏好训练与固定预算候选排序工具。
- 开发 Qwen 中英文广告文案控制与有限事实输出空间，支持本地化、目标受众和品牌风格。复用 PostTrainLab 完成独立日语许可数据的 SFT、NF4 QLoRA 与 DPO 实验，DPO 在 96 对独立改写样本中与人工偏好一致 66 对，原始模型一致 58 对。
