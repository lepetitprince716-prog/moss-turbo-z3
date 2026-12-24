<p align="center">
  <img src="figures/cover_editorial.jpg" alt="MOSS-Image-Base Turbo v1" width="100%">
</p>

<h1 align="center">MOSS-Image-Base Turbo v1.1</h1>

<p align="center">
  <strong>在 ComfyUI 里跑 MOSS-Image-Base，从 50 步减到 10 步</strong>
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
  <a href="https://doi.org/10.5281/zenodo.25059596"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.25059596.svg" alt="v1 技术报告 DOI"></a>
</p>

<p align="center">
  <a href="https://huggingface.co/kefallrain/moss-turbo-z3">HuggingFace 权重</a> ·
  <a href="https://modelscope.cn/models/mypr1nce/moss-turbo-z3">ModelScope 魔搭国内镜像</a> ·
  <a href="https://civitai.com/models/3079834">Civitai 主底模</a> ·
  <a href="https://civitai.com/models/3079814">Civitai 加速 LoRA</a> ·
  <a href="https://lepetitprince716-prog.github.io/moss-turbo-z3/">交互式展示页</a> ·
  <a href="https://zenodo.org/records/25059596">v1 技术报告 (DOI)</a> ·
  <a href="README.md">English README</a> ·
  <a href="AGENTS_QUICKSTART.md">Agent 接入</a>
</p>

---

Turbo 让 [MOSS-Image-Base](https://huggingface.co/OpenMOSS-Team/MOSS-Image-Base) 用 10 步、CFG 1.0 出图，原版要 50 步、CFG 3.0。基于 MOSS-Image-Base 训练的 LoRA 照常能用。

| 1024×1024，INT8 | 50 步 | Turbo，新提示词 | Turbo，提示词不变 |
|---|---:|---:|---:|
| RTX 5080 16 GB | 18.2 秒 | 2.9 秒 | 2.0 秒 |
| RTX 4060 Ti 16 GB | 48.1 秒 | 7.5 秒 | 5.5 秒 |

这是出一整张图的时间，用 v1 的 10 步测得。v1.1 的采样速度相同。

- **v1.1** 跑 10 步，最接近 50 步的画面。
- **v1.1-Fast** 跑 8 步或 6 步，采样时间比 10 步少 16% 或 32%。

<p align="center">
  <img src="figures/fig_v11_metrics_zh.png" alt="v1、v1.1、v1.1-Fast 与 50 步原版的结构和细节分数" width="100%">
</p>

<p align="center">
  <img src="figures/fig_v11_compare_zh.jpg" alt="同一种子：原版 50 步、v1、v1.1、v1.1-Fast" width="100%">
</p>

<p align="center">
  <img src="figures/fig_v11_crops_1to1_zh.jpg" alt="原尺寸局部：面部、暗部和文字" width="100%">
</p>

---

## 快速上手

需要 ComfyUI 0.42 或更新版本，挂 LoRA 需要 0.46 或更新版本。不用装自定义节点。在 16 GB 显卡上测过，显存更小的卡需要卸载到内存。

### 1. 下载文件

从 [Hugging Face](https://huggingface.co/kefallrain/moss-turbo-z3) 或 [ModelScope 镜像](https://modelscope.cn/models/mypr1nce/moss-turbo-z3) 选一个 Turbo 文件：

| Turbo 文件 | 用途 | 目录 |
|---|---|---|
| `moss_base_turbo_v1.1_int8_convrot.safetensors`（5.06 GiB） | v1.1 完整模型 | `ComfyUI/models/diffusion_models/` |
| `moss_base_turbo_v1.1_comfy_fused_qkv.safetensors` | v1.1 LoRA | `ComfyUI/models/loras/` |
| `moss_base_turbo_v1.1_fast_comfy_fused_qkv.safetensors` | v1.1-Fast LoRA | `ComfyUI/models/loras/` |

再下载共用文件：

| 共用文件 | 用途 | 目录 |
|---|---|---|
| [`qwen3.5_9b_bf16.safetensors`](https://huggingface.co/Comfy-Org/MOSS-Image/tree/main/text_encoders) | 文本编码器 | `ComfyUI/models/text_encoders/` |
| [`flux2-vae_small.safetensors`](https://huggingface.co/Comfy-Org/MOSS-Image/resolve/main/vae/flux2-vae_small.safetensors) | VAE | `ComfyUI/models/vae/` |
| [`moss_image_base_int8_convrot.safetensors`](https://huggingface.co/Comfy-Org/MOSS-Image/resolve/main/diffusion_models/moss_image_base_int8_convrot.safetensors) | 底模，只有用 LoRA 版才需要 | `ComfyUI/models/diffusion_models/` |

文本编码器 [`qwen3.5_9b_int8_convrot.safetensors`](https://huggingface.co/Comfy-Org/MOSS-Image/resolve/main/text_encoders/qwen3.5_9b_int8_convrot.safetensors) 只有一半大，想用就在 `CLIPLoader` 节点里选它。

旧版 v1 请下载 `moss_base_turbo_v1_int8_convrot.safetensors`，并用[它自己的工作流](workflows/moss_base_turbo_10nfe_vanilla.api.json)。

### 2. 打开工作流

把画布文件拖进 ComfyUI。API 文件给脚本用，发送时写成 `{"prompt": <文件内容>}`。

| 工作流 | 画布 | API |
|---|---|---|
| v1.1，10 步 | [JSON](workflows/moss_base_turbo_v1.1_10nfe_vanilla.json) | [JSON](workflows/moss_base_turbo_v1.1_10nfe_vanilla.api.json) |
| v1.1 LoRA，10 步 | [JSON](workflows/moss_base_turbo_v1.1_lora_10nfe_vanilla.json) | [JSON](workflows/moss_base_turbo_v1.1_lora_10nfe_vanilla.api.json) |
| v1.1-Fast LoRA，8 步 | [JSON](workflows/moss_base_turbo_v1.1_fast_8nfe_lora_vanilla.json) | [JSON](workflows/moss_base_turbo_v1.1_fast_8nfe_lora_vanilla.api.json) |
| v1.1-Fast LoRA，6 步 | [JSON](workflows/moss_base_turbo_v1.1_fast_6nfe_lora_vanilla.json) | [JSON](workflows/moss_base_turbo_v1.1_fast_6nfe_lora_vanilla.api.json) |

### 3. 点运行

提示词、尺寸和种子可以随便改。要加画风或角色 LoRA，在 `ModelSamplingAuraFlow` 前面加一个 `LoraLoaderModelOnly` 节点。

自己搭图时，用 `euler`、CFG 1.0、`ModelSamplingAuraFlow`（shift 5.0）和下面的 `ManualSigmas`：

- 10 步，v1.1：`1.0, 0.969227, 0.931772, 0.885356, 0.827131, 0.75318, 0.657021, 0.531609, 0.369718, 0.172414, 0.0`
- 8 步，v1.1-Fast：`1.0, 0.96038, 0.909586, 0.843099, 0.75318, 0.628728, 0.456853, 0.222039, 0.0`
- 6 步，v1.1-Fast：`1.0, 0.945122, 0.867503, 0.75318, 0.577957, 0.305891, 0.0`

不要加 `SkipLayerGuidanceDiTSimple`，不要调高 CFG，不要用 AB2 或 `tcfg` 采样器。基于 MOSS-Image-SFT 训练的 LoRA 在这里不能用。

脚本和 AI agent 接入见 [AGENTS_QUICKSTART.md](AGENTS_QUICKSTART.md)（英文）。

---

## 局限

- **亮度**：10 步时，64 张测试图里有 29 张明显比 50 步亮，强日光下最明显。v1.1-Fast 平均更接近原版，但会把最暗的地方抬亮，步数保持在 6 到 8 步。
- **手和道具**：手持物品和复杂结构比 50 步更容易画错。v1.1 对比图的第 2 行，雨伞的握把断开了。
- **细节**：湿布料、远景里很小的手，以及 6 步时的小字，可能发软。

先换个种子试试。必须画对的成品图，用 50 步原版。

---

## 与其他少步版本对比

<p align="center">
  <img src="figures/fig7_competitors_visual_compare.jpg" alt="同样的提示词和种子：原版 50 步、Turbo v1、三个社区版本、原版 10 步" width="100%">
</p>

用 v1 在 RTX 5080 上测得。除耗时外，越接近 50 步那一行越好。

| 版本（INT8，24 题） | 前向次数 / 采样器 | 采样耗时 | DINOv2 | SigLIP-2 图像 | SigLIP-2 图文 | 色彩 / 锐度 | LoRA 效果 | 换种子变化 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **原版 50 步 INT8**（参考） | 100 / Euler CFG 3 | 16.61 s | 1.0000 | 1.0000 | 0.1958 | 1.000 / 1.000 | 1.0000 | 0.2442 (100.0%) |
| **Turbo v1，10 步** | 10 / Euler CFG 1 | 2.03 s | 0.7783 | 0.9414 | 0.2017 | 0.985 / 0.791 | 0.3133 | 0.1843 (75.5%) |
| **Turbo v1，8 步** | 8 / Euler CFG 1 | 1.71 s | 0.7838 | 0.9465 | 0.2050 | 1.014 / 0.731 | - | - |
| HaDeS v2（社区 LoRA） | 8 / Euler CFG 1 | 1.40 s | 0.7953 | 0.9424 | 0.2011 | 0.988 / 0.822 | 0.2771 | 0.2065 (84.5%) |
| lvladikov 4 步（LoRA） | 4 / 自定义 Sigmas | 0.72 s | 0.7276 | 0.9201 | 0.2079 | 1.340 / 1.628 | 0.1988 | 0.1126 (46.1%) |
| data-archetype DMD2 v2 | 8 / LCM shift 4.48 | 4.61 s | 0.7254 | 0.9229 | 0.2013 | 0.927 / 0.673 | 0.2821 | 0.1705 (69.8%) |
| lodestones base8（LoRA） | 8 / Euler CFG 1 | 1.40 s | 0.7830 | 0.9376 | 0.1970 | 1.156 / 0.601 | - | - |
| 原版 10 步，未蒸馏 | 10 / Euler CFG 1 | 2.02 s | 0.6051 | 0.8709 | 0.1701 | 0.943 / 0.474 | - | - |

“LoRA 效果”比较的是：同一个没训练过的 LoRA，在这里改变画面的方式和在 50 步原版上有多像。采样耗时不含文本编码器和 VAE。

<p align="center">
  <img src="figures/fig6_visual_gallery_matrix.jpg" alt="原版 50 步与 Turbo v1 10 步" width="100%">
</p>

## 测试数据

<p align="center">
  <img src="figures/card3.png" alt="RTX 5080 与 RTX 4060 Ti 各阶段耗时" width="100%">
</p>

<p align="center">
  <img src="figures/card4.png" alt="有无 Hadamard 旋转时的 INT8 权重误差" width="100%">
</p>

<p align="center">
  <img src="figures/card5.png" alt="950 步训练中的损失与画面偏移" width="100%">
</p>

[技术报告](docs/TECH_REPORT_ZH.md)完整介绍 v1，v1 的测速与量化误差数据在 [`benchmarks/`](benchmarks/)。图里是第一轮测试的数字；页面开头 RTX 5080 的时间来自每次都换新提示词的重测，所以少了不到 0.1 秒。

## 训练

[`training/`](training/README.md) 里有单卡训练代码、CPU 导出脚本和 16 个单元测试。用 `bash training/check` 运行测试。

## 相关项目

- [comfyui-moss-accel](https://github.com/lepetitprince716-prog/comfyui-moss-accel)：不用蒸馏模型，加快 MOSS-Image 采样
- [comfyui-moss-sr](https://github.com/lepetitprince716-prog/comfyui-moss-sr)：给 MOSS-Image-Base Turbo 用的 1K 到 4K 放大
- [moss-sft-turbo-v1](https://github.com/lepetitprince716-prog/moss-sft-turbo-v1)：MOSS-Image-SFT 的 8 步 LoRA
- [comfyui-blackwell-accel](https://github.com/lepetitprince716-prog/comfyui-blackwell-accel)：给 RTX 50 系显卡的加速内核

## 许可证

[Apache-2.0](LICENSE)，与 [MOSS-Image-Base](https://huggingface.co/OpenMOSS-Team/MOSS-Image-Base) 相同。
