# Technical choices

## Candidate image models

| Checkpoint | Published characteristics | FP16/BF16 storage lower bound | Terms | Pilot role |
| --- | --- | --- | --- | --- |
| Stable Diffusion 1.5 | 512-pixel training regime. Latent UNet and CLIP text encoder. The model card reports limitations with readable text and compositionality. | The exact downloaded FP16 UNet is 1.60 GiB. Activations, adapter state and other components add runtime memory. | CreativeML OpenRAIL-M with use restrictions. | Fixed SD 1.5 baseline and trainable UNet attention LoRA. [Model card](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5) |
| Stable Diffusion XL 1.0 | 1024-class base model, two text encoders, 2.6B UNet, optional refiner. The paper reports human preference improvements on its own comparisons. | About 4.8 GiB for the UNet alone, so the full training path would need lower resolutions, careful offloading, or other memory savings. | CreativeML Open RAIL++-M. | Follow-up with identical SKU splits and separately reported resolution. [Paper](https://arxiv.org/abs/2307.01952) [Model card](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) |
| FLUX.1 schnell | 12B rectified-flow transformer with distilled 1–4-step inference. Benchmark prompt adherence on the product brief before adopting it. | About 22.4 GiB for the transformer alone. Quantization and CPU offload are separate experimental choices. | Apache 2.0. | Candidate for an offloaded inference comparison. [Model card](https://huggingface.co/black-forest-labs/FLUX.1-schnell) |
| FLUX.1 dev | 12B guidance-distilled transformer. | About 22.4 GiB before encoders, activations or optimizer state. | Model weights use a gated non-commercial license. Outputs are subject to the terms described in the license. | Excluded from the pilot given weight terms and hardware. [Model card](https://huggingface.co/black-forest-labs/FLUX.1-dev) |
| FLUX.2 klein 4B | Supports text-to-image and reference-based editing with a smaller distilled model. | The publisher reports around 13 GB of inference VRAM. | Apache 2.0. | Useful follow-up for multiple product reference views under an offloaded configuration. [Model card](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) |

The storage estimates multiply documented parameter counts by two bytes and convert to GiB. The comparison of SDXL and FLUX uses published model information. Local measurements in this repository concern the actual models and configurations in the run records.

## Product control

IP-Adapter injects image-reference tokens through the denoiser's image attention path. It makes a low-overhead conditioning comparison possible on the same UNet, given a separate image encoder. The alternate catalog photo is reserved for identity scoring. [Diffusers IP-Adapter guide](https://huggingface.co/docs/diffusers/using-diffusers/ip_adapter)

ControlNet can preserve silhouette and spatial structure when there is a useful edge, mask or depth signal. It inherits the limitations of the structural signal and adds a control network during inference. Inpainting can keep product pixels fixed with a reliable foreground mask and is suitable for a future background-only control. Segmentation quality, visible seams and occlusion would need their own checks. [ControlNet paper](https://arxiv.org/abs/2302.05543) [Diffusers inpainting guide](https://huggingface.co/docs/diffusers/using-diffusers/inpaint)

The copy benchmark isolates a prompt-level intervention using local Qwen2.5-0.5B-Instruct. Product catalog metadata supports a fact sheet and reproducible weak captions. Advertising preference data would need separate, licensed human supervision. [Qwen model card](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)

## Existing projects

- PostTrainLab provides an example of grouped holdouts and a tested PEFT recipe for SFT, NF4 QLoRA and DPO. Its tool trajectories target a different task. The advertising dataset would require task-specific supervision and a separate held-out test before measuring a post-training gain. [PostTrainLab](https://github.com/wjy-Jerry/PostTrainLab)
- ModelServe provides a separately evaluated Qwen serving and timing stack. The current copy benchmark uses direct Transformers inference to isolate model and prompt behavior. [ModelServe](https://github.com/wjy-Jerry/ModelServe)
- CookMate identified SmolVLM-256M as a local evaluation candidate. Its cooking-image results apply to its own test set and task. [CookMate](https://github.com/wjy-Jerry/CookMate)

## Video extension

Stable Video Diffusion XT provides image-conditioned temporal generation with model CPU offload and chunked VAE decoding. A 512×288, 14-frame probe is a reduced-memory experiment and differs from the model's usual resolution and frame count. Adjacent-frame cosine can be high for near-static clips, so interpret it together with reference similarity and frame inspection. [Diffusers SVD guide](https://huggingface.co/docs/diffusers/using-diffusers/svd) [SVD XT model card](https://huggingface.co/stabilityai/stable-video-diffusion-img2vid-xt)
