<p align="center">
  <img src="figures/cover_editorial.jpg" alt="MOSS-Image-Base Turbo v1" width="100%">
</p>

<h1 align="center">MOSS-Image-Base Turbo v1（中文文档）</h1>

<p align="center">
  <strong>10 步少步蒸馏 · Regular-Hadamard H<sub>256</sub> INT8 预融合 · 系统级正交叠加 · Apache-2.0 开源</strong>
</p>

<p align="center">
  <a href="https://doi.org/10.5281/zenodo.25059596"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.25059596.svg" alt="DOI"></a>
</p>

<p align="center">
  <a href="https://huggingface.co/kefallrain/moss-turbo-z3">HuggingFace 权重</a> ·
  <a href="https://modelscope.cn/models/mypr1nce/moss-turbo-z3">ModelScope 魔搭国内镜像</a> ·
  <a href="https://civitai.com/models/3079834">Civitai 主底模</a> ·
  <a href="https://civitai.com/models/3079814">Civitai 加速 LoRA</a> ·
  <a href="https://lepetitprince716-prog.github.io/moss-turbo-z3/">交互式展示页</a> ·
  <a href="https://zenodo.org/records/25059596">Zenodo 论文 (DOI)</a> ·
  <a href="README.md">English README</a> ·
  <a href="AGENTS_QUICKSTART.md">Agent 接入</a>
</p>

---

**MOSS-Image-Base Turbo v1** 将 `OpenMOSS-Team/MOSS-Image-Base` 的推理开销从原版 **50 步 CFG 3.0 + SLG-22（100 次前向）** 压缩至 **10 步 CFG 1.0（草稿 8 步，原生 `euler` / `simple`，`shift = 5.0`）**，同时保持第三方未见画风与角色 LoRA 开箱直挂。

- **RTX 5080 16 GB（`1024×1024`）**：原版 BF16 `49.28 s` / INT8 `18.15 s` → 独立 INT8 10 步 **`2.89 s`** 冷启 / **`1.99 s`** 热启（较同精度 INT8 热启提速 **`8.70×`**）；叠加 `w4a8_slim` 瘦身文本编码器后冷启直降 **`2.35 s`**（较原版 BF16 端到端提速 **`21.0×`**，峰值显存直降 **`-2.99 GiB`** 至 `12.09 GiB`）。
- **RTX 4060 Ti 16 GB（原版 ComfyUI 0.42.1，零自定义节点）**：BF16 `130.57 s` / INT8 `48.13 s` → 10 步 INT8 **`7.54 s`** 冷启 / **`5.47 s`** 热启（**`8.41×`**），8 步 `6.58 s` / `4.32 s`。
- **未见 LoRA 保真度**：在 12 臂全市场横向评测中，配对未见 LoRA 语义偏移方向对齐度排名 **第 1（`0.3133`）**，ComfyUI 0.46+ 原生 `LoraLoaderModelOnly` 双 LoRA 叠挂热启零额外损耗（`1.97 s`）。

---

## 真人 3 步超傻瓜一键上手教程（零门槛 · 原生 ComfyUI 直跑）

### 第 1 步：只下 1 个主权重文件
前往 **[huggingface.co/kefallrain/moss-turbo-z3](https://huggingface.co/kefallrain/moss-turbo-z3)**（或国内高速直连镜像 **[modelscope.cn/models/mypr1nce/moss-turbo-z3](https://modelscope.cn/models/mypr1nce/moss-turbo-z3)**）按显卡显存任选其一：

| 你的显卡显存 | 下载哪一个文件（选 1 个就够） | 体积 | 放到哪个目录 |
|---|---|---:|---|
| **8–16 GB 显卡（最推荐，默认选它）** | `moss_base_turbo_v1_int8_convrot.safetensors` | 5.04 GiB | `ComfyUI/models/diffusion_models/` |
| **24 GB+ 显卡 / 统一内存（无量化）** | `moss_base_turbo_v1_bf16_stochastic.safetensors` | 9.47 GiB | `ComfyUI/models/diffusion_models/` |
| **挂到其他 MOSS-Base 融合底模（LoRA）** | `moss_base_turbo_v1_comfy_fused_qkv.safetensors` | 1.48 GiB | `ComfyUI/models/loras/` |
| **科研 / 训练用 Split-QKV LoRA** | `moss_base_turbo_v1_split_qkv.safetensors` | 1.11 GiB | 训练或自定义加载器 |

公共组件沿用标准 MOSS-Image 配置：文本编码器 `qwen3.5_9b_bf16.safetensors`（或省 3 GB 显存的 `qwen3.5_9b_w4a8_slim.safetensors`）放 `ComfyUI/models/text_encoders/`，VAE `flux2-vae_small.safetensors` 放 `ComfyUI/models/vae/`。

### 第 2 步：把工作流直接拖进 ComfyUI
- **原版零插件工作流（ComfyUI 0.42+ 开箱即用）**：[`workflows/moss_base_turbo_10nfe.json`](workflows/moss_base_turbo_10nfe.json) / [`workflows/moss_base_turbo_10nfe_vanilla.api.json`](workflows/moss_base_turbo_10nfe_vanilla.api.json)
- **W4A8 瘦身文本编码器叠加版（最快最省显存）**：[`workflows/moss_base_turbo_w4a8_10nfe.api.json`](workflows/moss_base_turbo_w4a8_10nfe.api.json)
- **挂画风 / 角色 LoRA 工作流**：[`workflows/moss_base_turbo_lora_10nfe.json`](workflows/moss_base_turbo_lora_10nfe.json)

### 第 3 步：锁定这 5 个参数，点 Queue 出图
- **Steps**：**`10`**（日常成品）/ **`8`**（极速抽卡）
- **CFG**：**`1.0`**
- **Sampler / Scheduler**：**`euler`** / **`simple`**
- **ModelSamplingAuraFlow `shift`**：**`5.0`**

> **别做这 4 件事**：(1) 别挂 `SkipLayerGuidance`（SLG-22）；(2) 别把 CFG 拉到 `3.0`；(3) 别叠 `AB2` / `tcfg` 等零训练采样加速节点（Turbo v1 上原生 `euler` 最干净，开 AB2 会导致 `+3.1..+3.9` 亮度过冲）；(4) 别混挂 `MOSS-Image-SFT` 训练的旧 LoRA，只叠基于 `MOSS-Image-Base` 训练的画风或角色 LoRA。

AI Agent / 自动化脚本接入请直接阅读 **[`AGENTS_QUICKSTART.md`](AGENTS_QUICKSTART.md)** 与 **[`llms.txt`](llms.txt)**。

---

## 实拍视觉对照 & 全市场竞品 12 臂横评

<p align="center">
  <img src="figures/fig6_visual_gallery_matrix.jpg" alt="原版 50 步 vs Turbo v1 10 步高清对照画廊" width="100%">
</p>

<p align="center">
  <img src="figures/fig7_competitors_visual_compare.jpg" alt="6 路全市场公开竞品同种子实拍对比" width="100%">
</p>

> **最直观结论（第 4 行未见角色 + 未见画风双 LoRA 叠挂）**：在完全相同的种子、提示词与未见双 LoRA 条件下，**Turbo v1 是唯一同时完整保住角色弯角、垂耳、脖铃与画风暖光的蒸馏方案**；`HaDeS v2` 丢失了弯角，`lvladikov 4 步` 出现严重多样性塌缩（`46.1%`）与过锐化，`data-archetype DMD2 v2` 偏向 2.5D 写实且单图 DiT 耗时 `4.61 s`，最右侧未蒸馏裸 Base 10 步则直接糊化失效。

---

## 数据图卡与核心工程

<p align="center">
  <img src="figures/card2.png" alt="49.28s 到 2.35s 四步叠加瀑布图" width="100%">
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
- **开源协议**：统一采用 **[Apache-2.0](LICENSE)**，与上游 `OpenMOSS-Team/MOSS-Image-Base` 保持一致。
