# Model card

AdCreativeForge's image adapter fine-tunes SD 1.5 attention projections using PEFT LoRA. The base VAE, text encoder and denoiser weights remain frozen. The experiment uses 256-pixel RGB training images, stochastic latent posterior samples, DDPM noise prediction, FP16 autocast, FP32 trainable weights, FP16 gradient scaling, accumulated gradients and recomputation. Diffusers safetensors contain adapter weights and require the pinned base checkpoint. The actual checkpoint path and write state are in the training evidence.

| Role | Source and terms |
| --- | --- |
| SD 1.5 | [Stable Diffusion v1.5 and CreativeML OpenRAIL-M](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5) |
| Image prompt conditioning | [IP-Adapter](https://huggingface.co/h94/IP-Adapter), Apache 2.0 |
| Text and image similarity | [OpenAI CLIP ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32), MIT |
| Image identity proxy | [DINOv2-small](https://huggingface.co/facebook/dinov2-small), Apache 2.0 |
| Image attribute judgment | [SmolVLM-256M-Instruct](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct), Apache 2.0 |
| Copy generation | [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct), Apache 2.0 |
| Image-to-video research probe | [Stable Video Diffusion XT](https://huggingface.co/stabilityai/stable-video-diffusion-img2vid-xt) and its [upstream model license](../sessions/pilot/video/LICENSE.md) |

Software files use MIT. The SD adapter ships with the [base model use terms](SD15-LICENSE.txt). Upstream weight and data licenses retain independent scope.

Candidate prompts omit textual overlays so detected text is treated as a review signal. The generators can hallucinate product geometry, labels, logos, material, capacity and marketing claims. Catalogue and market reviewers should verify product claims and the use of brand assets before deployment. Anticipate texture and prompt adherence differences outside the narrow drinkware slice.
