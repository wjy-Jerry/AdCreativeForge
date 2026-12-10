# v0.1.0-rc.1

AdCreativeForge's first research candidate packages a controlled product-image experiment, licensed data snapshot, local model runners, evidence files and reproducibility tools. See the experiment report for measured runs, failure cases and remaining validation work.

- 120 real CUDA LoRA updates on an RTX 4060 Laptop, with two successful resume points and retained adapter tensors.
- 192 paired test images over 12 unseen drinkware SKUs. Reference conditioning raises DINOv2 similarity while reducing CLIP alignment in the paired factorial estimates.
- Two bilingual Qwen prompt studies, retained raw copy, a Gradio results explorer, reproducible metrics and a 48-pair blinded rating packet.
- A genuine 14-frame Stable Video Diffusion XT result with raw frames, latency, VRAM and temporal similarity evidence.

The scope is a single GPU and a narrow product category. Independent human ratings and domain-specific language-model post-training remain open. The project has no measured commercial response or conversion outcomes.

The optimizer-state ZIP contains optimizer and scaler state for all eight checkpoints. Combine it with the checked-in adapter weights to resume. SHA-256 `62dd82252b2c3d3936fa62809fef2280e9729501811f5025ed4d7a8609310bce`.
