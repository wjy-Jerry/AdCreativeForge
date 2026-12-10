# Shopee AIGC algorithm résumé lines

## English

- Built a reproducible multimodal alignment study on 240 attributed catalog SKUs, with independent product groups, alternate-view retrieval, hard negatives and duplicate-description relevance sets.
- Completed 400 real CUDA updates across residual projection, hard-negative, two-tower CLIP LoRA, cross-attention and held-out-category controls on RTX 4060 Laptop. Cross-attention improved paired bidirectional MRR by 0.068 on 64 held-out products, with a 95% SKU bootstrap interval of 0.023 to 0.116.
- Designed a product video study with locked motion and reference-conditioning controls, source-to-frame identity and foreground movement metrics. Distinguished the effect of explicit foreground compositing from model behavior.
- Implemented a Bradley–Terry visual reward on a separately licensed human-ranking corpus, and an equal-budget campaign-creative feedback benchmark. On twelve held-out SKUs, fixed feedback gained 0.242 alternate-view DINOv2 versus fixed Best-of-4 while prompt CLIP decreased by 0.012. The workflow includes explicit foreground protection.
- Compared six flow-matching Sana LoRA designs on RTX 4060 Laptop. A validation-selected adapter reduced paired held-out velocity MSE by 0.0337, with generated-image proxy intervals spanning zero.

## 中文

- 构建覆盖 240 个合规商品 SKU 的多模态对齐实验，按商品组隔离数据，支持独立视图检索、同类别困难负样本和重复描述的多正样本评估。
- 在单张 RTX 4060 Laptop 上完成 400 次真实 CUDA 更新，对照残差投影、困难负样本、双塔 CLIP LoRA、跨注意力和留出类别迁移。跨注意力在 64 个独立 SKU 上将双向 MRR 提升 0.068，SKU 配对 Bootstrap 95% 区间为 0.023–0.116。
- 设计电商视频一致性实验，锁定运动和参考图像条件，分别量化主体漂移、前景运动、颜色与几何偏差，并单独评估显式前景合成。
- 构建基于合法通用图像人工排序的 Bradley–Terry Reward、匿名盲评导出和等生成预算的创意反馈实验。显式保护前景的固定反馈方案在 12 个独立 SKU 上较固定 Best-of-4 提高 0.242 替代视图 DINOv2，提示词 CLIP 下降 0.012。
- 完成 6 组 Sana Flow Matching LoRA 消融。验证集选择的权重使独立测试的速度场 MSE 配对下降 0.0337，实际生成图像的代理指标区间跨零。
