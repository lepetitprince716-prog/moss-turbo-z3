<p align="center">
  <img src="figures/cover_editorial.jpg" alt="MOSS-Image-Base Turbo v1" width="100%">
</p>

<h1 align="center">MOSS-Image-Base Turbo v1.1</h1>

<p align="center">
  <strong>10-step CFG-free distillation, Regular-Hadamard H<sub>256</sub> INT8 pre-merge, and systems stacking for OpenMOSS-Team/MOSS-Image-Base</strong>
</p>

<p align="center">
  <a href="https://huggingface.co/kefallrain/moss-turbo-z3"><img src="https://img.shields.io/badge/dynamic/json?url=https://huggingface.co/api/models/kefallrain/moss-turbo-z3&query=$.downloads&label=HF%20Downloads%20(30d)&color=FFD21E&logo=huggingface&logoColor=black" alt="Hugging Face 30d Downloads"></a>
  <a href="https://github.com/lepetitprince716-prog/moss-turbo-z3/releases"><img src="https://img.shields.io/github/v/release/lepetitprince716-prog/moss-turbo-z3?color=green" alt="Latest Release"></a>
  <a href="https://github.com/lepetitprince716-prog/moss-turbo-z3/actions/workflows/ci.yml"><img src="https://github.com/lepetitprince716-prog/moss-turbo-z3/actions/workflows/ci.yml/badge.svg" alt="Unit Tests"></a>
  <a href="LICENSE"><img src="https://img.shields.io/github/license/lepetitprince716-prog/moss-turbo-z3?color=blue" alt="License: Apache-2.0"></a>
  <a href="https://doi.org/10.5281/zenodo.25059596"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.25059596.svg" alt="v1.0.0 Tech Report DOI"></a>
</p>

<p align="center">
  <a href="https://huggingface.co/kefallrain/moss-turbo-z3">HuggingFace Weights (Apache-2.0)</a> ·
  <a href="https://modelscope.cn/models/mypr1nce/moss-turbo-z3">ModelScope Mirror (China)</a> ·
  <a href="https://civitai.com/models/3079834">Civitai Checkpoint</a> ·
  <a href="https://civitai.com/models/3079814">Civitai LoRA</a> ·
  <a href="https://lepetitprince716-prog.github.io/moss-turbo-z3/">Interactive Showcase</a> ·
  <a href="https://zenodo.org/records/25059596">v1.0.0 Tech Report (DOI)</a> ·
  <a href="README.zh-CN.md">中文文档</a> ·
  <a href="AGENTS_QUICKSTART.md">Agent Quickstart</a>
</p>

---

**MOSS-Image-Base Turbo v1** cuts `OpenMOSS-Team/MOSS-Image-Base` generation from **100 DiT passes** (50 steps, CFG 3.0, Skip-Layer Guidance) down to **10 passes** (8 for drafts) at **CFG 1.0** with plain `euler` / `simple` (`shift = 5.0`), while keeping unmodified third-party MOSS-Image-Base style and character LoRAs drop-in compatible.

- **RTX 5080 16 GB (`1024×1024`)**: `49.28 s` BF16 / `18.15 s` INT8 → **`2.89 s`** uncached / **`1.99 s`** cached-TE (**`8.70×`** cached over matched INT8), or **`2.35 s`** uncached (**`21.0×`** over BF16 Base, **`-2.99 GiB`** VRAM at `12.09 GiB`) stacked with the stripped `w4a8_slim` Qwen3.5-9B text encoder.
- **RTX 4060 Ti 16 GB (Vanilla ComfyUI 0.42.1, zero custom nodes)**: `130.57 s` BF16 / `48.13 s` INT8 → **`7.54 s`** fresh / **`5.47 s`** cached (**`8.41×`** cached) at 10 steps, `6.58 s` / `4.32 s` at 8 steps.
- **Zero-Shot Unseen LoRA Fidelity**: Ranks **#1** among the four scored distilled baselines on the 10-prompt paired unseen-LoRA semantic shift probe (`SigLIP-2 dir = 0.3133`) and preserves both character anatomy and style lighting under simultaneous Character + Style dual-LoRA stacking on ComfyUI 0.46+ with zero per-step overhead (`1.97 s` cached).

---

## What's New in v1.1 (Dual-Tier Lineup)

**MOSS-Image-Base Turbo v1.1** upgrades the release into two tiers using a `tail-dense (p=1.4)` sigma schedule (`CFG 1.0`, `euler`, `shift = 5.0`, no SLG):

- **`v1.1` (10-Step Quality)**: Same 10-step speed as v1 with stronger structure and detail (`SSIM 0.534 → 0.568` open / `0.510 → 0.541` held-out; `rho_high +29%`). Ships standalone `INT8 ConvRot` (`5.06 GiB`) + dual-format LoRAs.
- **`v1.1-Fast` (8-Step Daily / 6-Step Draft)**: New dual-format LoRA cutting DiT latency by **`~16%`** (8 steps) and **`~32%`** (6 steps) while outperforming `v1` 10-step on SSIM and high-frequency detail correlation (`rho_high`) across both 32-prompt benchmarks.
- **Measured Latency**: `1024×1024` DiT medians — **RTX 5080**: `v1.1` 10st **`1.72–1.74 s`**; **RTX 4060 Ti**: `v1.1` 10st **`5.72–5.94 s`** → `v1.1-Fast` 8st **`4.84–5.01 s`** → 6st **`3.90–4.05 s`**. Full end-to-end (`896×1280`, fresh `Qwen3.5-9B` + Turbo & Style dual-LoRA + VAE): **RTX 5080** **`4.17 s` → `3.17 s`**; **RTX 4060 Ti** **`9.44 s` → `7.96 s`**.
- **Limitations**:
  - **Over-brightening from `v1` is NOT resolved in `v1.1` (slated for `v1.2`)**: Across all 64 paired test prompts (`0–255` mean luminance), `v1.1` 10-step still renders brighter than 50-step Base on `29/64` scenes (`>+5/255`; mean `+4.65` open / `+3.78` held-out, sunlit/canopy peaks `+14` to `+16`). `v1.1-Fast` 8-step stays closer in overall mean brightness (`+1.00` / `+1.15`) but lifts deep 5% blacks more visibly (`+5.11` held-out), and should stay at `6–8` steps (10+ steps worsens exposure drift and lowers SSIM). Exposure calibration is the main target for `v1.2`.
  - **10-step occasional misses & ceiling**: 10-step distillation still trails full 50-step `CFG 3.0 + SLG-22` on hard hand-prop interactions and intricate geometry (note the detached umbrella handle in Row 2 on `v1.1` 10-step). At 6 steps, small secondary signage text can also soften slightly. Re-roll 1–2 seeds or switch to 50-step Base for critical finals.

<p align="center">
  <img src="figures/fig_v11_metrics.png" alt="MOSS-Image-Base Turbo v1 to v1.1 Benchmark Summary" width="100%">
</p>

<p align="center">
  <img src="figures/fig_v11_compare.jpg" alt="Same-Seed Visual Comparison: Base 50-Step vs v1, v1.1, and v1.1-Fast" width="100%">
</p>

<p align="center">
  <img src="figures/fig_v11_crops_1to1.jpg" alt="1:1 Native Pixel Crops: Face Detail, Shadows, and Typography" width="100%">
</p>

**Recommended Vanilla ComfyUI `ManualSigmas` (`tail-dense p=1.4`, zero custom nodes)**:
- **10 steps (`v1.1`)**: `1.0, 0.969227, 0.931772, 0.885356, 0.827131, 0.75318, 0.657021, 0.531609, 0.369718, 0.172414, 0.0`
- **8 steps (`v1.1-Fast` Daily)**: `1.0, 0.96038, 0.909586, 0.843099, 0.75318, 0.628728, 0.456853, 0.222039, 0.0`
- **6 steps (`v1.1-Fast` Draft)**: `1.0, 0.945122, 0.867503, 0.75318, 0.577957, 0.305891, 0.0`

---

## 3-Step Quickstart (ComfyUI)

### Step 1: Download ONE Weight File
Grab the variant matching your GPU from **[huggingface.co/kefallrain/moss-turbo-z3](https://huggingface.co/kefallrain/moss-turbo-z3)** (or the China mirror at **[modelscope.cn/models/mypr1nce/moss-turbo-z3](https://modelscope.cn/models/mypr1nce/moss-turbo-z3)**):

| Use Case / VRAM | File to Download | Target Folder |
|---|---|---|
| **v1.1 10-step standalone (16 GB tested; lower VRAM needs offload)** | `moss_base_turbo_v1.1_int8_convrot.safetensors` | `ComfyUI/models/diffusion_models/` |
| **v1.1 10-step LoRA over Base INT8 / merges** | `moss_base_turbo_v1.1_comfy_fused_qkv.safetensors` | `ComfyUI/models/loras/` |
| **v1.1-Fast 8/6-step LoRA over Base INT8 / merges** | `moss_base_turbo_v1.1_fast_comfy_fused_qkv.safetensors` | `ComfyUI/models/loras/` |
| **v1 standalone INT8 (`5.04 GiB`) / BF16 (`9.47 GiB`, 24 GB+)** | `moss_base_turbo_v1_int8_convrot.safetensors` / `moss_base_turbo_v1_bf16_stochastic.safetensors` | `ComfyUI/models/diffusion_models/` |
| **Training / Diffusers Split-QKV LoRA (`v1` / `v1.1`)** | `moss_base_turbo_v1_split_qkv.safetensors` (`1.11 GiB`) / `v1.1` equivalent | Research / custom loaders |

Keep the standard MOSS-Image text encoder (`qwen3.5_9b_bf16.safetensors` in `ComfyUI/models/text_encoders/`, or `qwen3.5_9b_w4a8_slim.safetensors` with `comfyui-moss-accel` to save `2.99 GiB` VRAM and cut cold encode latency) and VAE (`flux2-vae_small.safetensors` in `ComfyUI/models/vae/`).

### Step 2: Load a Ready-to-Run Workflow
- **Zero custom nodes (vanilla ComfyUI 0.42+ API graphs — POST as `{"prompt": <graph>}` or load with Dev Mode)**:
  - **v1.1 10-step standalone**: [`workflows/moss_base_turbo_v1.1_10nfe_vanilla.api.json`](workflows/moss_base_turbo_v1.1_10nfe_vanilla.api.json)
  - **v1.1 10-step LoRA**: [`workflows/moss_base_turbo_v1.1_lora_10nfe_vanilla.api.json`](workflows/moss_base_turbo_v1.1_lora_10nfe_vanilla.api.json)
  - **v1.1-Fast 8-step / 6-step LoRA**: [`workflows/moss_base_turbo_v1.1_fast_8nfe_lora_vanilla.api.json`](workflows/moss_base_turbo_v1.1_fast_8nfe_lora_vanilla.api.json) · [`workflows/moss_base_turbo_v1.1_fast_6nfe_lora_vanilla.api.json`](workflows/moss_base_turbo_v1.1_fast_6nfe_lora_vanilla.api.json)
  - **v1 10-step standalone**: [`workflows/moss_base_turbo_10nfe_vanilla.api.json`](workflows/moss_base_turbo_10nfe_vanilla.api.json)
- **Optional custom-node graphs (requires [`comfyui-moss-accel`](https://github.com/lepetitprince716-prog/comfyui-moss-accel))**:
  - **v1 UI graphs (`MOSSQuantLoRADelivery` + `MOSSRowW8A16CLIPLoader`, drag-and-drop)**: [`workflows/moss_base_turbo_10nfe.json`](workflows/moss_base_turbo_10nfe.json) · [`workflows/moss_base_turbo_lora_10nfe.json`](workflows/moss_base_turbo_lora_10nfe.json)
  - **Fastest + lowest VRAM (`MOSSSlimCLIPLoader` `w4a8_slim` TE, API graph)**: [`workflows/moss_base_turbo_w4a8_10nfe.api.json`](workflows/moss_base_turbo_w4a8_10nfe.api.json)

### Step 3: Lock These Settings and Click Queue
- `Steps & Sigmas`: **`v1.1` / `v1.1-Fast`**: use the `ManualSigmas` (`tail-dense p=1.4`) schedules above (`10` / `8` / `6` steps); **`v1`**: `BasicScheduler("simple")` at `10` (quality) or `8` (draft) steps
- `CFG`: **`1.0`**
- `Sampler`: **`euler`**
- `ModelSamplingAuraFlow shift`: **`5.0`**

> **Do NOT enable on Turbo v1 / v1.1**: (1) Remove `SkipLayerGuidanceDiTSimple` (SLG-22): at `CFG 1.0` it only perturbs the uncond pass and is effectively a no-op because teacher CFG + SLG is already baked into the weights; (2) Do not raise CFG to 3.0; (3) Do not stack `AB2` or `tcfg` zero-training samplers (plain `euler` is cleaner and avoids `+3.1..+3.9` lightness overshoot); (4) Do not mix `MOSS-Image-SFT` LoRAs: only stack `MOSS-Image-Base` LoRAs.

For coding agents, MCP callers, and headless Python scripts, see **[`AGENTS_QUICKSTART.md`](AGENTS_QUICKSTART.md)** and **[`llms.txt`](llms.txt)**.

---

## Training, Export & Unit Tests

The full single-GPU PyTorch distillation pipeline (`DualAdapterLinear`, `eDMD-PT` / `PDMD` / `SAP-DMD`, Symmetric Style-LoRA-Dropout), offline Qwen3.5-9B embedding cache builder, pure-CPU 4-artifact exporter, and 16 CPU unit tests live in **[`training/`](training/)** (tested in CI via [`.github/workflows/ci.yml`](.github/workflows/ci.yml)):

```bash
bash training/check
```

See **[`training/README.md`](training/README.md)** for dependency setup, embedding cache preparation, training flags, and CPU export commands.

---

## Visual Proof & Head-to-Head Market Comparison

<p align="center">
  <img src="figures/fig6_visual_gallery_matrix.jpg" alt="Base 50-step vs Turbo v1 10-step Visual Gallery" width="100%">
</p>

### Head-to-Head Against Public MOSS-Image-Base Distillations (RTX 5080, N=24)

<p align="center">
  <img src="figures/fig7_competitors_visual_compare.jpg" alt="6-Way Competitor Visual Comparison" width="100%">
</p>

| Method (INT8 Base, N=24) | NFE / Sampler | Median DiT | DINOv2 | SigLIP-2 Img | SigLIP-2 Txt | Chroma / Lap | Unseen-LoRA Shift Dir | 4-Seed DINOv2 Div |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Base 50-step INT8** (Ref) | 100 / Euler CFG 3 | 16.61 s | 1.0000 | 1.0000 | 0.1958 | 1.000 / 1.000 | 1.0000 | 0.2442 (100.0%) |
| **Turbo v1 INT8 10st (Ours)** | 10 / Euler CFG 1 | 2.03 s | 0.7783 | 0.9414 | 0.2017 | **0.985** / 0.791 | **0.3133 (#1)** | 0.1843 (75.5%) |
| **Turbo v1 INT8 8st (Ours)** | 8 / Euler CFG 1 | 1.71 s | 0.7838 | **0.9465 (#1)** | 0.2050 | **1.014** / 0.731 | - | - |
| **Turbo v1 + W4A8 TE (Ours)** | 10 / Euler CFG 1 | 1.70 s (`2.35 s` cold) | 0.7826 | 0.9454 | 0.2007 | **0.993** / 0.781 | - | - |
| HaDeS v2 (Community LoRA) | 8 / Euler CFG 1 | 1.40 s | **0.7953** | 0.9424 | 0.2011 | 0.988 / 0.822 | 0.2771 | **0.2065 (84.5%)** |
| lvladikov 4-step (LoRA) | 4 / Custom Sigmas | 0.72 s | 0.7276 | 0.9201 | 0.2079 | 1.340 / 1.628 | 0.1988 | 0.1126 (46.1%) |
| data-archetype DMD2 v2 | 8 / LCM shift 4.48 | 4.61 s | 0.7254 | 0.9229 | 0.2013 | 0.927 / 0.673 | 0.2821 | 0.1705 (69.8%) |
| lodestones base8 (LoRA) | 8 / Euler CFG 1 | 1.40 s | 0.7830 | 0.9376 | 0.1970 | 1.156 / 0.601 | - | - |
| Plain Base 10st (No Distill) | 10 / Euler CFG 1 | 2.02 s | 0.6051 | 0.8709 | 0.1701 | 0.943 / 0.474 | - | - |

---

## Benchmarks & Engineering Highlights

<p align="center">
  <img src="figures/card2.png" alt="Four Changes from 49.28s to 2.44s" width="100%">
</p>

<p align="center">
  <img src="figures/card3.png" alt="RTX 5080 and RTX 4060 Ti Stage-Split Benchmarks" width="100%">
</p>

<p align="center">
  <img src="figures/card4.png" alt="Regular-Hadamard H256 INT8 Quantization Error" width="100%">
</p>

<p align="center">
  <img src="figures/card5.png" alt="Two-Stage Distillation Dynamics and Polish" width="100%">
</p>

### Single-GPU Training & Export Summary
- **Architecture**: Shared-backbone `DualAdapterLinear` across **256 projections** (all 42 DiT blocks at student rank 256 / critic rank 128 + 4 timestep/modulation heads at rank 64) trained directly on ComfyUI's discrete `shift=5.0` strided grid (`N ∈ {8, 10, 12}`).
- **Objective**: Stage 1 2-substep midpoint tangent warm-up (`1–250`) + critic pre-fit + Stage 2 purified eDMD (`eDMD-PT` + `PDMD` orthogonal projection + `SAP-DMD` spectral amplitude purification) + **Symmetric Style-LoRA-Dropout** (`W_eff` shared across teacher, student, and critic) + 300-step Phase 2 anti-collapse tail polish (`651–950`).
- **Hardware**: Runs on a single GPU without pre-rendered teacher datasets (`1× A100-SXM4 40GB` steps 1–500 & 901–950 at **`29.10 GiB`** peak VRAM, `1× H100 80GB` steps 501–900, 0 NaNs); pure-CPU export emits two unmerged LoRAs (Split-QKV, Fused-QKV) plus two FP32-merged standalone checkpoints (BF16 stochastic, H256 ConvRot INT8) in `1m 38s`.
- Full distillation and export source code lives in [`training/`](training/) and the complete paper-length reports live in [`docs/TECH_REPORT_EN.md`](docs/TECH_REPORT_EN.md) and [`docs/TECH_REPORT_ZH.md`](docs/TECH_REPORT_ZH.md).

## Known Limitations
- Extreme dark chiaroscuro scenes can lift shadow luminance slightly vs. 50-step CFG 3.0 (`+2.26` OKLab mean `dL`).
- Very fine translucent wet fabric or tiny crowded background fingers/toes can soften slightly vs. 50-step Base (`Lap 0.403` on bare hand close-ups); use local inpainting or zero-training `tcfg_20`/`tcfg_15_reuse20` when exact micro-texture parity is critical.
- Strictly distilled from `OpenMOSS-Team/MOSS-Image-Base`; do not cross-mix with `MOSS-Image-SFT` weights or SFT LoRAs.

## Related Repositories & Proposed Upstream Fixes
- **Proposed ComfyUI Upstream Fixes**: [`Comfy-Org/ComfyUI#18101`](https://github.com/Comfy-Org/ComfyUI/pull/18101) (matching dynamic ConvRot LoRA requantization to the static patcher) and [`Comfy-Org/ComfyUI#18272`](https://github.com/Comfy-Org/ComfyUI/pull/18272) (fixing stacked bypass LoRA overwriting and LIFO ejection order).
- **Companion MOSS-Image Tooling**: [`comfyui-moss-sr`](https://github.com/lepetitprince716-prog/comfyui-moss-sr) (1K→4K super-resolution for MOSS-Image-Base Turbo), [`comfyui-moss-accel`](https://github.com/lepetitprince716-prog/comfyui-moss-accel) (zero-training MOSS acceleration nodes & slim Qwen3.5-9B TE loaders), [`moss-sft-turbo-v1`](https://github.com/lepetitprince716-prog/moss-sft-turbo-v1) (8-step acceleration LoRA for MOSS SFT), and [`comfyui-blackwell-accel`](https://github.com/lepetitprince716-prog/comfyui-blackwell-accel) (bit-exact Triton acceleration & `O_DIRECT` safetensors loader for Blackwell).

## License & Attribution
Released under the **[Apache-2.0 License](LICENSE)**, matching upstream [`OpenMOSS-Team/MOSS-Image-Base`](https://huggingface.co/OpenMOSS-Team/MOSS-Image-Base).
