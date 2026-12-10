# Résumé wording

The figures below come from the fixed drinkware pilot. See the [experiment report](EXPERIMENTS.md) for the protocol and limitations.

## English

- Built AdCreativeForge, a local multimodal advertising research pipeline with an attributed, product-disjoint Amazon Berkeley Objects dataset and 192 paired outputs across an eight-arm Diffusion LoRA, prompt and IP-Adapter experiment.
- Completed 120 mixed-precision UNet LoRA updates with checkpoint recovery on an RTX 4060 Laptop at 2,128 MiB peak PyTorch reservation. Measured a +0.234 DINOv2 and −0.018 CLIP effect for image conditioning, with product-level bootstrap intervals and separate OCR and VLM checks.
- Developed a bilingual Qwen copy benchmark with explicit product facts, market and audience controls and traceable claim screens. Packaged a CLI, local Gradio results explorer, tests, model cards and reproducible experiment configurations.

## 中文

- 构建 AdCreativeForge 跨境电商多模态广告实验项目，基于有明确授权的 ABO 商品图划分商品组，在独立测试集完成八组对照和 192 张配对生成样本。
- 在 RTX 4060 Laptop 完成 120 次混合精度 UNet LoRA 更新并验证断点恢复，峰值保留显存 2,128 MiB。用 SKU 级配对 Bootstrap 量化图像条件的离线变化，DINOv2 相似度 +0.234，CLIP 对齐度 −0.018。
- 开发本地 Qwen 中英文文案基准，支持商品事实、市场、受众与品牌风格控制，并交付命令行、Gradio 实验浏览、测试和可复现配置。
