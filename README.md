<p align="center">
  <img src="figures/cover_editorial.jpg" alt="MOSS-Image-Base Turbo v1" width="100%">
</p>

<h1 align="center">MOSS-Image-Base Turbo v1.1</h1>

<p align="center">
  <strong>MOSS-Image-Base in ComfyUI, in 10 steps instead of 50</strong>
</p>

<p align="center">
  <a href="https://huggingface.co/kefallrain/moss-turbo-z3"><img src="https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fhuggingface.co%2Fapi%2Fmodels%2Fkefallrain%2Fmoss-turbo-z3%3Fexpand%3DdownloadsAllTime&query=%24.downloadsAllTime&label=HF%20Base%20Turbo&logo=huggingface&logoColor=black&color=FFD21E" alt="HF Base Turbo"></a>
  <a href="https://huggingface.co/kefallrain/moss-sft-turbo-v1"><img src="https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fhuggingface.co%2Fapi%2Fmodels%2Fkefallrain%2Fmoss-sft-turbo-v1%3Fexpand%3DdownloadsAllTime&query=%24.downloadsAllTime&label=HF%20SFT%20Turbo&logo=huggingface&logoColor=black&color=FFD21E" alt="HF SFT Turbo"></a>
  <a href="https://huggingface.co/kefallrain/comfyui-moss-accel"><img src="https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fhuggingface.co%2Fapi%2Fmodels%2Fkefallrain%2Fcomfyui-moss-accel%3Fexpand%3DdownloadsAllTime&query=%24.downloadsAllTime&label=HF%20Accel%20Suite&logo=huggingface&logoColor=black&color=FFD21E" alt="HF Accel Suite"></a>
  <a href="https://huggingface.co/kefallrain/comfyui-moss-sr"><img src="https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fhuggingface.co%2Fapi%2Fmodels%2Fkefallrain%2Fcomfyui-moss-sr%3Fexpand%3DdownloadsAllTime&query=%24.downloadsAllTime&label=HF%20LatentSR&logo=huggingface&logoColor=black&color=FFD21E" alt="HF LatentSR"></a>
  <a href="https://huggingface.co/collections/kefallrain/moss-and-fast-image-gen-suite-6b1e1b23429ea80612c70a82"><img src="https://img.shields.io/badge/HF%20Collection-MOSS%20Suite-FFD21E?logo=huggingface&logoColor=black" alt="MOSS HF Collection"></a>
  <a href="https://github.com/lepetitprince716-prog/moss-turbo-z3/releases"><img src="https://img.shields.io/github/v/release/lepetitprince716-prog/moss-turbo-z3?color=green" alt="Latest Release"></a>
  <a href="https://github.com/lepetitprince716-prog/moss-turbo-z3/actions/workflows/ci.yml"><img src="https://github.com/lepetitprince716-prog/moss-turbo-z3/actions/workflows/ci.yml/badge.svg" alt="Unit Tests"></a>
  <a href="LICENSE"><img src="https://img.shields.io/github/license/lepetitprince716-prog/moss-turbo-z3?color=blue" alt="License: Apache-2.0"></a>
  <a href="https://doi.org/10.5281/zenodo.25059596"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.25059596.svg" alt="v1 tech report DOI"></a>
</p>

<p align="center">
  <a href="https://huggingface.co/kefallrain/moss-turbo-z3">Hugging Face Weights</a> ·
  <a href="https://modelscope.cn/models/mypr1nce/moss-turbo-z3">ModelScope Mirror (China)</a> ·
  <a href="https://civitai.com/models/3079834">Civitai Checkpoint</a> ·
  <a href="https://civitai.com/models/3079814">Civitai LoRA</a> ·
  <a href="https://lepetitprince716-prog.github.io/moss-turbo-z3/">Interactive Showcase</a> ·
  <a href="https://zenodo.org/records/25059596">v1 Tech Report (DOI)</a> ·
  <a href="README.zh-CN.md">中文文档</a> ·
  <a href="AGENTS_QUICKSTART.md">Agent Quickstart</a>
</p>

---

Turbo runs [MOSS-Image-Base](https://huggingface.co/OpenMOSS-Team/MOSS-Image-Base) in 10 steps at CFG 1.0 instead of 50 steps at CFG 3.0. LoRAs trained on MOSS-Image-Base still work.

| 1024×1024, INT8 | 50 steps | Turbo, new prompt | Turbo, same prompt |
|---|---:|---:|---:|
| RTX 5080 16 GB | 18.2 s | 2.9 s | 2.0 s |
| RTX 4060 Ti 16 GB | 48.1 s | 7.5 s | 5.5 s |

Time for a whole image, measured with v1 at 10 steps. v1.1 samples at the same speed.

- **v1.1** runs 10 steps and stays closest to the 50-step image.
- **v1.1-Fast** runs 8 or 6 steps, with 16% or 32% less sampling time than 10 steps.

<p align="center">
  <img src="figures/fig_v11_metrics.png" alt="Structure and detail scores of v1, v1.1 and v1.1-Fast against the 50-step model" width="100%">
</p>

<p align="center">
  <img src="figures/fig_v11_compare.jpg" alt="Same seed: 50-step base, v1, v1.1 and v1.1-Fast" width="100%">
</p>

<p align="center">
  <img src="figures/fig_v11_crops_1to1.jpg" alt="Crops at full size: face, shadows and lettering" width="100%">
</p>

---

## Quickstart

You need ComfyUI 0.42 or later, or 0.46 or later if you load a LoRA. No custom nodes. Tested on 16 GB cards; cards with less memory have to offload.

### 1. Download the files

Pick one Turbo file from [Hugging Face](https://huggingface.co/kefallrain/moss-turbo-z3) or the [ModelScope mirror](https://modelscope.cn/models/mypr1nce/moss-turbo-z3):

| Turbo file | Use | Folder |
|---|---|---|
| `moss_base_turbo_v1.1_int8_convrot.safetensors` (5.06 GiB) | v1.1, complete model | `ComfyUI/models/diffusion_models/` |
| `moss_base_turbo_v1.1_comfy_fused_qkv.safetensors` | v1.1 as a LoRA | `ComfyUI/models/loras/` |
| `moss_base_turbo_v1.1_fast_comfy_fused_qkv.safetensors` | v1.1-Fast as a LoRA | `ComfyUI/models/loras/` |

Then add the shared files:

| Shared file | Use | Folder |
|---|---|---|
| [`qwen3.5_9b_bf16.safetensors`](https://huggingface.co/Comfy-Org/MOSS-Image/tree/main/text_encoders) | Text encoder | `ComfyUI/models/text_encoders/` |
| [`flux2-vae_small.safetensors`](https://huggingface.co/Comfy-Org/MOSS-Image/resolve/main/vae/flux2-vae_small.safetensors) | VAE | `ComfyUI/models/vae/` |
| [`moss_image_base_int8_convrot.safetensors`](https://huggingface.co/Comfy-Org/MOSS-Image/resolve/main/diffusion_models/moss_image_base_int8_convrot.safetensors) | Base model, only for the LoRAs | `ComfyUI/models/diffusion_models/` |

The text encoder [`qwen3.5_9b_int8_convrot.safetensors`](https://huggingface.co/Comfy-Org/MOSS-Image/resolve/main/text_encoders/qwen3.5_9b_int8_convrot.safetensors) is half the size. To use it, pick it in the `CLIPLoader` node.

For the older v1, download `moss_base_turbo_v1_int8_convrot.safetensors` and use [its own workflow](workflows/moss_base_turbo_10nfe_vanilla.api.json).

### 2. Open a workflow

Drag the canvas file into ComfyUI. The API file is for scripts: send it as `{"prompt": <file content>}`.

| Workflow | Canvas | API |
|---|---|---|
| v1.1, 10 steps | [JSON](workflows/moss_base_turbo_v1.1_10nfe_vanilla.json) | [JSON](workflows/moss_base_turbo_v1.1_10nfe_vanilla.api.json) |
| v1.1 LoRA, 10 steps | [JSON](workflows/moss_base_turbo_v1.1_lora_10nfe_vanilla.json) | [JSON](workflows/moss_base_turbo_v1.1_lora_10nfe_vanilla.api.json) |
| v1.1-Fast LoRA, 8 steps | [JSON](workflows/moss_base_turbo_v1.1_fast_8nfe_lora_vanilla.json) | [JSON](workflows/moss_base_turbo_v1.1_fast_8nfe_lora_vanilla.api.json) |
| v1.1-Fast LoRA, 6 steps | [JSON](workflows/moss_base_turbo_v1.1_fast_6nfe_lora_vanilla.json) | [JSON](workflows/moss_base_turbo_v1.1_fast_6nfe_lora_vanilla.api.json) |

### 3. Press Run

Change the prompt, size and seed as you like. To add a style or character LoRA, put a `LoraLoaderModelOnly` node before `ModelSamplingAuraFlow`.

If you build your own graph, use `euler`, CFG 1.0, `ModelSamplingAuraFlow` with shift 5.0, and these `ManualSigmas`:

- 10 steps, v1.1: `1.0, 0.969227, 0.931772, 0.885356, 0.827131, 0.75318, 0.657021, 0.531609, 0.369718, 0.172414, 0.0`
- 8 steps, v1.1-Fast: `1.0, 0.96038, 0.909586, 0.843099, 0.75318, 0.628728, 0.456853, 0.222039, 0.0`
- 6 steps, v1.1-Fast: `1.0, 0.945122, 0.867503, 0.75318, 0.577957, 0.305891, 0.0`

Leave out `SkipLayerGuidanceDiTSimple`, higher CFG and the AB2 or `tcfg` samplers. LoRAs trained on MOSS-Image-SFT do not work here.

For scripts and coding agents, see [AGENTS_QUICKSTART.md](AGENTS_QUICKSTART.md).

---

## Limitations

- **Brightness:** at 10 steps, 29 of 64 test images came out clearly brighter than at 50 steps, most of all in sunlight. v1.1-Fast is closer on average but lifts deep blacks. Keep it at 6 to 8 steps.
- **Hands and props:** held objects and intricate shapes go wrong more often than at 50 steps. In row 2 of the v1.1 comparison picture, the umbrella handle comes off.
- **Fine detail:** wet fabric, tiny background hands and, at 6 steps, small lettering can turn soft.

Try another seed first. For a final image that has to be right, use the 50-step model.

---

## Comparison with other few-step versions

<p align="center">
  <img src="figures/fig7_competitors_visual_compare.jpg" alt="Same prompts and seeds: the 50-step base, Turbo v1, three community versions and the base at 10 steps" width="100%">
</p>

Measured with v1 on an RTX 5080. Except for time, the closer a row is to the 50-step row, the better.

| Version (INT8, 24 prompts) | Passes / sampler | Sampling time | DINOv2 | SigLIP-2 image | SigLIP-2 text | Colour / sharpness | LoRA effect | Seed variety |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Base 50-step INT8** (reference) | 100 / Euler CFG 3 | 16.61 s | 1.0000 | 1.0000 | 0.1958 | 1.000 / 1.000 | 1.0000 | 0.2442 (100.0%) |
| **Turbo v1, 10 steps** | 10 / Euler CFG 1 | 2.03 s | 0.7783 | 0.9414 | 0.2017 | 0.985 / 0.791 | 0.3133 | 0.1843 (75.5%) |
| **Turbo v1, 8 steps** | 8 / Euler CFG 1 | 1.71 s | 0.7838 | 0.9465 | 0.2050 | 1.014 / 0.731 | - | - |
| HaDeS v2 (Community LoRA) | 8 / Euler CFG 1 | 1.40 s | 0.7953 | 0.9424 | 0.2011 | 0.988 / 0.822 | 0.2771 | 0.2065 (84.5%) |
| lvladikov 4-step (LoRA) | 4 / Custom Sigmas | 0.72 s | 0.7276 | 0.9201 | 0.2079 | 1.340 / 1.628 | 0.1988 | 0.1126 (46.1%) |
| data-archetype DMD2 v2 | 8 / LCM shift 4.48 | 4.61 s | 0.7254 | 0.9229 | 0.2013 | 0.927 / 0.673 | 0.2821 | 0.1705 (69.8%) |
| lodestones base8 (LoRA) | 8 / Euler CFG 1 | 1.40 s | 0.7830 | 0.9376 | 0.1970 | 1.156 / 0.601 | - | - |
| Base 10-step, not distilled | 10 / Euler CFG 1 | 2.02 s | 0.6051 | 0.8709 | 0.1701 | 0.943 / 0.474 | - | - |

LoRA effect shows how closely a LoRA that was not used in training changes the image the way it does at 50 steps. Sampling time leaves out the text encoder and the VAE.

<p align="center">
  <img src="figures/fig6_visual_gallery_matrix.jpg" alt="50-step base and Turbo v1 at 10 steps" width="100%">
</p>

## Benchmarks

<p align="center">
  <img src="figures/card3.png" alt="Time per stage on RTX 5080 and RTX 4060 Ti" width="100%">
</p>

<p align="center">
  <img src="figures/card4.png" alt="INT8 weight error with and without Hadamard rotation" width="100%">
</p>

<p align="center">
  <img src="figures/card5.png" alt="Training loss and image drift over 950 steps" width="100%">
</p>

The [technical report](docs/TECH_REPORT_EN.md) covers v1 in full. Its timing and quantization data are in [`benchmarks/`](benchmarks/). The charts show the main test run; the RTX 5080 times at the top of this page come from a repeat with a new prompt every time, so they are up to 0.1 s lower.

## Training

[`training/`](training/README.md) has the single-GPU training code, the CPU exporter and 16 unit tests. Run the tests with `bash training/check`.

## Related

- [comfyui-moss-accel](https://github.com/lepetitprince716-prog/comfyui-moss-accel): faster sampling for MOSS-Image without a distilled model
- [comfyui-moss-sr](https://github.com/lepetitprince716-prog/comfyui-moss-sr): 1K to 4K upscaling for MOSS-Image-Base Turbo
- [moss-sft-turbo-v1](https://github.com/lepetitprince716-prog/moss-sft-turbo-v1): 8-step LoRA for MOSS-Image-SFT
- [comfyui-blackwell-accel](https://github.com/lepetitprince716-prog/comfyui-blackwell-accel): faster kernels for RTX 50 cards

## License

[Apache-2.0](LICENSE), the same as [MOSS-Image-Base](https://huggingface.co/OpenMOSS-Team/MOSS-Image-Base).
