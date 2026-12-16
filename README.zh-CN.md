<p align="center">
  <img src="figures/cover_editorial.jpg" alt="MOSS-Image-Base Turbo v1" width="100%">
</p>

<h1 align="center">MOSS-Image-Base Turbo v1.1（中文文档）</h1>

<p align="center">
  <strong>10 步少步蒸馏 · Regular-Hadamard H<sub>256</sub> INT8 预融合 · 系统级正交叠加 · Apache-2.0 开源</strong>
</p>

<p align="center">
  <a href="https://huggingface.co/kefallrain/moss-turbo-z3"><img src="https://img.shields.io/badge/dynamic/json?url=https://huggingface.co/api/models/kefallrain/moss-turbo-z3&query=$.downloads&label=HF%20Downloads%20(30d)&color=FFD21E&logo=huggingface&logoColor=black" alt="Hugging Face 30d Downloads"></a>
  <a href="https://github.com/lepetitprince716-prog/moss-turbo-z3/releases"><img src="https://img.shields.io/github/v/release/lepetitprince716-prog/moss-turbo-z3?color=green" alt="Latest Release"></a>
  <a href="https://github.com/lepetitprince716-prog/moss-turbo-z3/actions/workflows/ci.yml"><img src="https://github.com/lepetitprince716-prog/moss-turbo-z3/actions/workflows/ci.yml/badge.svg" alt="Unit Tests"></a>
  <a href="LICENSE"><img src="https://img.shields.io/github/license/lepetitprince716-prog/moss-turbo-z3?color=blue" alt="License: Apache-2.0"></a>
  <a href="https://doi.org/10.5281/zenodo.25059596"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.25059596.svg" alt="v1.0.0 技术报告 DOI"></a>
</p>

<p align="center">
  <a href="https://huggingface.co/kefallrain/moss-turbo-z3">HuggingFace 权重</a> ·
  <a href="https://modelscope.cn/models/mypr1nce/moss-turbo-z3">ModelScope 魔搭国内镜像</a> ·
  <a href="https://civitai.com/models/3079834">Civitai 主底模</a> ·
  <a href="https://civitai.com/models/3079814">Civitai 加速 LoRA</a> ·
  <a href="https://lepetitprince716-prog.github.io/moss-turbo-z3/">交互式展示页</a> ·
  <a href="https://zenodo.org/records/25059596">v1.0.0 技术报告 (DOI)</a> ·
  <a href="README.md">English README</a> ·
  <a href="AGENTS_QUICKSTART.md">Agent 接入</a>
</p>

---

**MOSS-Image-Base Turbo v1** 将 `OpenMOSS-Team/MOSS-Image-Base` 的推理开销从原版 **50 步 CFG 3.0 + SLG-22（100 次前向）** 压缩至 **10 步 CFG 1.0（草稿 8 步，原生 `euler` / `simple`，`shift = 5.0`）**，同时保持第三方未见画风与角色 LoRA 开箱直挂。

- **RTX 5080 16 GB（`1024×1024`）**：原版 BF16 `49.28 s` / INT8 `18.15 s` → 独立 INT8 10 步 **`2.89 s`** 冷启 / **`1.99 s`** 热启（较同精度 INT8 热启提速 **`8.70×`**）；叠加 `w4a8_slim` 瘦身文本编码器后冷启直降 **`2.35 s`**（较原版 BF16 端到端提速 **`21.0×`**，峰值显存直降 **`-2.99 GiB`** 至 `12.09 GiB`）。
- **RTX 4060 Ti 16 GB（原版 ComfyUI 0.42.1，零自定义节点）**：BF16 `130.57 s` / INT8 `48.13 s` → 10 步 INT8 **`7.54 s`** 冷启 / **`5.47 s`** 热启（**`8.41×`**），8 步 `6.58 s` / `4.32 s`。
- **未见 LoRA 保真度**：在 10 题配对未见 LoRA 语义偏移评测的 4 个已打分蒸馏基线中排名 **第 1（`0.3133`）**，ComfyUI 0.46+ 原生 `LoraLoaderModelOnly` 双 LoRA 叠挂热启零额外损耗（`1.97 s`）。

---

## v1.1 更新亮点（10 步质量档 + 8/6 步极速双档阵容）

**MOSS-Image-Base Turbo v1.1** 升级为**双档阵容**，搭配原生 `tail-dense (p=1.4)` 步进表（`CFG 1.0`、`euler`、`shift = 5.0`、关闭 SLG）：

- **`v1.1`（10 步质量档）**：耗时与 v1 持平，结构与细节全面提升（开放 32 题 `SSIM 0.534 → 0.568` / 独立 32 题盲测 `0.510 → 0.541`；高频细节相关性 `+29%`）。提供独立 `INT8 ConvRot`（5.06 GiB）+ 双格式 LoRA。
- **`v1.1-Fast`（8 步日常 / 6 步草稿档）**：新增双格式加速 LoRA，DiT 耗时较 10 步分别减少约 **`16%`**（8 步）与 **`32%`**（6 步），在两套 32 题评测的 SSIM 与高频细节相关性（`rho_high`）上优于旧版 `v1` 10 步。
- **双卡实测速度**：`1024×1024` 纯 DiT 中位耗时——**RTX 5080**：`v1.1` 10 步 **`1.72–1.74 s`**；**RTX 4060 Ti**：`v1.1` 10 步 **`5.72–5.94 s`** → `v1.1-Fast` 8 步 **`4.84–5.01 s`** → 6 步 **`3.90–4.05 s`**。完整端到端（`896×1280`，新词重跑 `Qwen3.5-9B` + 加速与画风双 LoRA + VAE）：**RTX 5080** **`4.17 s` → `3.17 s`**；**RTX 4060 Ti** **`9.44 s` → `7.96 s`**。
- **已知局限**：
  - **`v1` 的整体偏亮问题尚未在 `v1.1` 中解决（已列入 `v1.2` 专项改进）**：按 64 题真实 `0–255` 整图平均亮度统计，`v1.1` 10 步仍有近一半样本（`29/64`）偏亮超 `+5/255`（开放集均值 `+4.65` / 盲测 `+3.78`，强日光与亮顶棚峰值 `+14` 到 `+16`）；`v1.1-Fast` 8 步整图均值更近原版（`+1.00` / `+1.15`），但最暗 5% 黑场更易浮灰（盲测 `+5.11`），且**切忌把 `v1.1-Fast` 拉到 10 步以上**。整体曝光与暗部校准将在 `v1.2` 重点推进。
  - **10 步偶发失误与上限差距**：复杂手持道具、多人武器或精细机械结构上 10 步仍会偶发穿帮（如对比图第 2 行 `v1.1` 10 步雨伞握把断开），6 步档小号副标题偶发发软；重明暗或高精度成品建议多抽 1–2 个种子或切回原版 50 步。

<p align="center">
  <img src="figures/fig_v11_metrics_zh.png" alt="MOSS-Image-Base Turbo v1 到 v1.1 核心指标对比" width="100%">
</p>

<p align="center">
  <img src="figures/fig_v11_compare_zh.jpg" alt="同种子对比：原版 50 步 vs v1 / v1.1 / v1.1-Fast" width="100%">
</p>

<p align="center">
  <img src="figures/fig_v11_crops_1to1_zh.jpg" alt="1:1 原像素局部放大：面部、夜景与标牌文字" width="100%">
</p>

**推荐原生 ComfyUI `ManualSigmas`（`tail-dense p=1.4`，零插件）**：
- **10 步（`v1.1`）**：`1.0, 0.969227, 0.931772, 0.885356, 0.827131, 0.75318, 0.657021, 0.531609, 0.369718, 0.172414, 0.0`
- **8 步（`v1.1-Fast` 日常）**：`1.0, 0.96038, 0.909586, 0.843099, 0.75318, 0.628728, 0.456853, 0.222039, 0.0`
- **6 步（`v1.1-Fast` 草稿）**：`1.0, 0.945122, 0.867503, 0.75318, 0.577957, 0.305891, 0.0`

---

## 3 步快速上手（ComfyUI）

### 第 1 步：只下 1 个主权重文件
前往 **[huggingface.co/kefallrain/moss-turbo-z3](https://huggingface.co/kefallrain/moss-turbo-z3)**（或国内高速直连镜像 **[modelscope.cn/models/mypr1nce/moss-turbo-z3](https://modelscope.cn/models/mypr1nce/moss-turbo-z3)**）按用途选择：

| 使用场景 / 显存 | 下载文件 | 放置目录 |
|---|---|---|
| **v1.1 10 步独立 INT8（16 GB 实测；更低显存需卸载）** | `moss_base_turbo_v1.1_int8_convrot.safetensors` | `ComfyUI/models/diffusion_models/` |
| **v1.1 10 步加速 LoRA（挂载到 Base INT8 / 融合底模）** | `moss_base_turbo_v1.1_comfy_fused_qkv.safetensors` | `ComfyUI/models/loras/` |
| **v1.1-Fast 8/6 步加速 LoRA** | `moss_base_turbo_v1.1_fast_comfy_fused_qkv.safetensors` | `ComfyUI/models/loras/` |
| **v1 独立 INT8（`5.04 GiB`）/ BF16（`9.47 GiB`，24 GB+）** | `moss_base_turbo_v1_int8_convrot.safetensors` / `moss_base_turbo_v1_bf16_stochastic.safetensors` | `ComfyUI/models/diffusion_models/` |
| **科研 / 训练用 Split-QKV LoRA（`v1` / `v1.1`）** | `moss_base_turbo_v1_split_qkv.safetensors`（`1.11 GiB`）及对应 `v1.1` 文件 | 训练或自定义加载器 |

公共组件沿用标准 MOSS-Image 配置：文本编码器 `qwen3.5_9b_bf16.safetensors`（或配合 `comfyui-moss-accel` 使用省 `2.99 GiB` 显存的 `qwen3.5_9b_w4a8_slim.safetensors`）放 `ComfyUI/models/text_encoders/`，VAE `flux2-vae_small.safetensors` 放 `ComfyUI/models/vae/`。

### 第 2 步：加载工作流
- **原版零插件 API 工作流（ComfyUI 0.42+，POST 需包成 `{"prompt": <graph>}` 或在前端开启 Dev Mode 导入）**：
  - **v1.1 10 步独立版**：[`workflows/moss_base_turbo_v1.1_10nfe_vanilla.api.json`](workflows/moss_base_turbo_v1.1_10nfe_vanilla.api.json)
  - **v1.1 10 步 LoRA 版**：[`workflows/moss_base_turbo_v1.1_lora_10nfe_vanilla.api.json`](workflows/moss_base_turbo_v1.1_lora_10nfe_vanilla.api.json)
  - **v1.1-Fast 8 步 / 6 步 LoRA 版**：[`workflows/moss_base_turbo_v1.1_fast_8nfe_lora_vanilla.api.json`](workflows/moss_base_turbo_v1.1_fast_8nfe_lora_vanilla.api.json) · [`workflows/moss_base_turbo_v1.1_fast_6nfe_lora_vanilla.api.json`](workflows/moss_base_turbo_v1.1_fast_6nfe_lora_vanilla.api.json)
  - **v1 10 步独立版**：[`workflows/moss_base_turbo_10nfe_vanilla.api.json`](workflows/moss_base_turbo_10nfe_vanilla.api.json)
- **自定义节点扩展工作流（需安装 [`comfyui-moss-accel`](https://github.com/lepetitprince716-prog/comfyui-moss-accel)）**：
  - **v1 拖入式 UI 工作流（含 `MOSSQuantLoRADelivery` + `MOSSRowW8A16CLIPLoader`）**：[`workflows/moss_base_turbo_10nfe.json`](workflows/moss_base_turbo_10nfe.json) · [`workflows/moss_base_turbo_lora_10nfe.json`](workflows/moss_base_turbo_lora_10nfe.json)
  - **W4A8 瘦身文本编码器叠加版（含 `MOSSSlimCLIPLoader`，API 格式）**：[`workflows/moss_base_turbo_w4a8_10nfe.api.json`](workflows/moss_base_turbo_w4a8_10nfe.api.json)

### 第 3 步：锁定参数，点 Queue 出图
- **Steps 与 Sigmas**：`v1.1` / `v1.1-Fast` 使用上方 `ManualSigmas`（`tail-dense p=1.4`，`10` / `8` / `6` 步）；`v1` 使用 `BasicScheduler("simple")`（`10` 步质量 / `8` 步草稿）
- **CFG**：**`1.0`**
- **Sampler**：**`euler`**
- **ModelSamplingAuraFlow `shift`**：**`5.0`**

> **注意事项（避免这 4 项误配置）**：(1) 不要启用 `SkipLayerGuidanceDiTSimple`（SLG-22）节点（`CFG 1.0` 下无有效负向分支，教师的 CFG+SLG 已蒸馏进权重）；(2) 不要把 CFG 拉到 `3.0`；(3) 不要叠 `AB2` / `tcfg` 等零训练采样加速节点（原生 `euler` 最干净，开 AB2 会导致 `+3.1..+3.9` 亮度过冲）；(4) 不要混挂 `MOSS-Image-SFT` 训练的旧 LoRA，只叠基于 `MOSS-Image-Base` 训练的画风或角色 LoRA。

AI Agent / 自动化脚本接入请直接阅读 **[`AGENTS_QUICKSTART.md`](AGENTS_QUICKSTART.md)** 与 **[`llms.txt`](llms.txt)**；单卡训练、导出与 16 项 CPU 单元测试说明见 **[`training/README.md`](training/README.md)**（本地运行 `bash training/check`）。

---

## 视觉对照与公开蒸馏基线对比

<p align="center">
  <img src="figures/fig6_visual_gallery_matrix.jpg" alt="原版 50 步 vs Turbo v1 10 步高清对照画廊" width="100%">
</p>

<p align="center">
  <img src="figures/fig7_competitors_visual_compare.jpg" alt="6 路公开蒸馏基线同种子对比" width="100%">
</p>

> **最直观结论（第 4 行未见角色 + 未见画风双 LoRA 叠挂）**：在完全相同的种子、提示词与未见双 LoRA 条件下，**Turbo v1 是唯一同时完整保住角色弯角、垂耳、脖铃与画风暖光的蒸馏方案**；`HaDeS v2` 丢失了弯角，`lvladikov 4 步` 出现严重多样性塌缩（`46.1%`）与过锐化，`data-archetype DMD2 v2` 偏向 2.5D 写实且单图 DiT 耗时 `4.61 s`，最右侧未蒸馏裸 Base 10 步则直接糊化失效。

---

## 数据图卡与核心工程

<p align="center">
  <img src="figures/card2.png" alt="49.28s 到 2.44s 四步叠加瀑布图" width="100%">
</p>

<p align="center">
  <img src="figures/card3.png" alt="RTX 5080 与 RTX 4060 Ti 双卡实测拆解" width="100%">
</p>

<p align="center">
  <img src="figures/card4.png" alt="H256 Hadamard 旋转 INT8 168 线性层量化误差分析" width="100%">
</p>

<p align="center">
  <img src="figures/card5.png" alt="两阶段蒸馏与 300 步尾段精修反塌缩曲线" width="100%">
</p>

### 开源内容一览
- **完整单卡训练与 4 档纯 CPU 导出源码**：[`training/`](training/)（`DualAdapterLinear`、`eDMD-PT / PDMD / SAP-DMD`、对称式 `Style-LoRA-Dropout`、`export_dual_artifacts.py`）
- **中英文完整技术报告**：[`docs/TECH_REPORT_ZH.md`](docs/TECH_REPORT_ZH.md) · [`docs/TECH_REPORT_EN.md`](docs/TECH_REPORT_EN.md)
- **全部基准测试原始汇总 JSON**：[`benchmarks/`](benchmarks/)
- **配套项目与上游修复 PR**：[`Comfy-Org/ComfyUI#18101`](https://github.com/Comfy-Org/ComfyUI/pull/18101)（动态 ConvRot LoRA 重量化对齐，待合入）、[`Comfy-Org/ComfyUI#18272`](https://github.com/Comfy-Org/ComfyUI/pull/18272)（多层 bypass LoRA 弹出顺序修复，待合入）、[`comfyui-moss-sr`](https://github.com/lepetitprince716-prog/comfyui-moss-sr)（1K→4K 超分）、[`comfyui-moss-accel`](https://github.com/lepetitprince716-prog/comfyui-moss-accel)（零训练加速与瘦身 TE 加载器）、[`moss-sft-turbo-v1`](https://github.com/lepetitprince716-prog/moss-sft-turbo-v1)
- **开源协议**：统一采用 **[Apache-2.0](LICENSE)**，与上游 `OpenMOSS-Team/MOSS-Image-Base` 保持一致。
