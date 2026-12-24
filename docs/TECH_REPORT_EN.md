# MOSS-Image-Base Turbo v1: 10-Step Few-Step Distillation, Regular-Hadamard INT8 Pre-Merge, and Systems Stacking

Tested on an RTX 5080 16 GB (ComfyUI 0.46.0) and an RTX 4060 Ti 16 GB (vanilla ComfyUI 0.42.1, zero custom nodes). Standalone pre-merged INT8 ConvRot Turbo v1 drops 1024×1024 generation from 18.15 s with a new prompt / 17.28 s cached (49.28 s BF16) to **2.89 s** with a new prompt / **1.99 s** cached at 10 steps (**8.70×** over matched INT8 cached; 2.55 s / 1.68 s at 8 steps) on RTX 5080, or **2.35 s** with a new prompt and the `w4a8_slim` text encoder (**21.0×** whole-system over 49.28 s BF16 Base, **-2.99 GiB** peak VRAM at 12.09 GiB). On RTX 4060 Ti with vanilla ComfyUI, 1024×1024 latency drops from 48.13 s INT8 / 46.00 s cached (130.57 s BF16) to **7.54 s** fresh / **5.47 s** cached at 10 steps (**8.41×** cached) and 6.58 s / 4.32 s at 8 steps.

## Abstract

Running `OpenMOSS-Team/MOSS-Image-Base` at its default 50-step, CFG 3.0, Skip-Layer Guidance (block 22) schedule takes 100 DiT forwards per image. That puts a single 1024×1024 render at 18.15–18.22 s on an RTX 5080 and 48.13 s on an RTX 4060 Ti in INT8 (49.28 s and 130.57 s in BF16). Earlier zero-training recipes in `comfyui-moss-accel` cut forwards from 100 NFE to 48 NFE (`fast_50`), 33 NFE (`tcfg_20`), 24 NFE (`tcfg_15` + restarted AB2), and 19–20 NFE (`tcfg_15_reuse19/20`, down to 3.51 s cached DiT). Pushing further down to 8–10 NFE at CFG 1.0 (where plain un-distilled Base collapses to `DINOv2 = 0.6051`, `Lap = 0.474`) requires few-step distillation.

MOSS-Image-Base Turbo v1 brings Base generation down to 10 NFE (8 NFE for drafts) at CFG 1.0 using `euler` and `simple` (`shift 5.0`), while keeping unmodified MOSS-Image-Base style and character LoRAs drop-in compatible. All four release files are exported from one step-950 EMA adapter (saved as BF16 factors and merged in FP32): Split-QKV LoRA, exact rank-$3r$ block-diagonal Fused-QKV LoRA, stochastically rounded BF16 standalone weights, and Regular-Hadamard ($H_{256}$) ConvRot INT8 standalone weights.

| Regime (RTX 5080 16 GB, 1024×1024) | NFE | Cold E2E | Warm E2E | Peak VRAM | DINOv2 (N=24) | SigLIP2-Img | SigLIP2-Txt |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base 50-step BF16 | 100 | 49.28 s | 47.59 s | 15.16 GiB | - | - | - |
| Base 50-step INT8 (ref) | 100 | 18.22 s | 17.28 s | 15.07 GiB | 1.0000 | 1.0000 | 0.1958 |
| `tcfg_20` (Zero-Training) | 33 | 6.77 s | 5.78 s | 15.09 GiB | 0.9244 | 0.9806 | 0.1962 |
| `tcfg_15` + AB2 (Zero-Training) | 24 | 5.29 s | 4.40 s | 15.09 GiB | 0.9107 | 0.9790 | 0.1965 |
| `tcfg_15_reuse20` (Zero-Training) | 20 | 4.66 s | 3.64 s | 15.08 GiB | 0.8837 | 0.9725 | 0.1971 |
| Turbo v1 Standalone INT8 (10st) | 10 | 2.97 s | 1.99 s | 15.06 GiB | 0.7783 | 0.9414 | 0.2017 |
| Turbo v1 Stacked INT8 (10st + `w4a8_slim`) | 10 | 2.44 s | 2.05 s | 12.09 GiB | 0.7825 | 0.9454 | 0.2008 |
| Turbo v1 Standalone INT8 (8st) | 8 | 2.59 s | 1.68 s | 15.07 GiB | 0.7838 | 0.9465 | 0.2051 |

Each RTX 5080 cold time in this table and in Sections 4, 5.1 and 5.2 is the median of three runs, one of which reused a cached prompt. Section 5.4 repeats the main setups with a new prompt every time, which gives the 18.15 s, 2.89 s, 2.55 s and 2.35 s quoted above.

---

## 1. Five Generations of MOSS-Image-Base Acceleration

Before training a distilled checkpoint, I pushed zero-training schedule and solver optimizations as far as they would hold on `MOSS-Image-Base` (42 DiT layers, hidden dimension 3072, 24 attention heads with 128 head dimension, SwiGLU FFN dimension 8192, 5.08B DiT parameters, 128-channel packed FLUX.2 latent space, Qwen3.5-9B text encoder). Each generation attacks a different redundancy in the 100-NFE sampling loop:

1. Baseline (50 steps, 100 NFE): standard `euler` / `simple` with `ModelSamplingAuraFlow(shift=5.0)`, CFG 3.0, and `SkipLayerGuidanceDiTSimple` on block 22. Every step runs both a conditional and an unconditional forward.
2. Gen 1, phased skip and reuse (`fast_50`, 48 NFE): keeps a 12-step full-CFG warmup to lock layout and anatomy, applies two-step linear `x0` skips across the dense high-noise plateau (`SSCSSF` repeated), tightens to single skips in mid-detail (`SCSCSCSF`), and finishes with an unguided polish tail (`CNNNNF`). That cuts forwards by 52% without touching the 50-step grid.
3. Gen 2, truncated CFG (`tcfg_20`, 33 NFE): drops the negative branch once macro-structure settles. On a 20-step grid, 13 full-CFG steps run down to `sigma 0.701`, followed by 7 unguided positive-only steps (`N`).
4. Gen 3, pinned TCFG + regime-restarted AB2 (`tcfg_15`, 24 NFE): pins the 15-step schedule so `sigmas[9] == 0.701` (`MOSSPinnedTCFGScheduler`) and replaces Euler with a variable-step Adams-Bashforth-2 solver (`MOSSRestartedAB2Sampler`, `ratio_cap=0.50`) that resets its velocity history back to Euler on the first unguided step. Without the regime restart at `sigma 0.701`, the guided velocity leaks across the CFG drop and distorts edge weights.
5. Gen 4, front-anchored velocity-space CFG reuse (`tcfg_15_reuse20`, 20 NFE): keeps full CFG on steps `[0, 1, 3, 5, 8]`, reuses cached velocity-space guidance on `[2, 4, 6, 7]`, and hands off to the 6-step unguided AB2 tail (`FFCFCFCCFNNNNNN`). Keeping step 1 full is load-bearing because composition still moves on the second step.
6. Gen 5, few-step distillation (`MOSS-Image-Base Turbo v1`, 8 to 10 NFE): absorbs CFG 3.0, SLG-22, and multi-step curvature directly into adapter weights so inference runs straight `euler` / `simple` at CFG 1.0 with zero guidance overhead.

![5-Generation Speed vs Quality Pareto Frontier](../figures/fig1_pareto_frontier.png)

The Pareto curve in Figure 1 splits cleanly into two operating regimes. Zero-training ODE schedules (`tcfg_20`, `ab2_cap05_24`, `tcfg_15_reuse20`) stay close to the exact same-seed 50-step trajectory (`SigLIP2-img 0.9725–0.9806`, `DINOv2 0.8837–0.9244`) while cutting cold RTX 5080 latency from 18.22 s down to 4.66 s. Crossing into the CFG-free distilled regime cuts cold latency another 1.6× to 2.0× (2.89 s bare, 2.55 s at 8 steps, 2.35 s stacked with `w4a8_slim` TE, or 21.0× faster than 50-step BF16), trading exact same-seed pixel matching (`DINOv2 0.7783–0.7838`) for strong semantic fidelity (`SigLIP2-img 0.9414–0.9465`) and slightly higher prompt alignment (`SigLIP2-txt 0.2008–0.2051` vs 0.1958 baseline).

---

## 2. Distillation Methodology

Naive distribution matching on flow-matching anime and illustration models tends to fail in three predictable ways: soft washed-out textures ("photo-washing"), mode collapse across random seeds, and broken compatibility when users stack third-party style LoRAs at inference time. The trainer targets all three inside a shared-backbone single-GPU training architecture.

### 2.1 Shared-Backbone Dual-Adapter Architecture

Instead of holding three 5.08B parameter copies of the DiT (teacher, student, and fake-score critic) in VRAM, every target linear projection is wrapped in `DualAdapterLinear`: one frozen BF16 base weight plus two independent FP32 LoRA branches (`student` and `critic`) and a runtime slot for frozen external style residuals. Switching between teacher, student, and critic is a zero-copy context flag (`adapter_mode`).

The adapter spans 256 linear projections in total:
- All 6 block linear projections (`proj.q`, `proj.k`, `proj.v`, `proj.o`, `proj.ffn_up_gate`, `proj.ffn_down`) across all 42 layers (`252` modules), with student rank 256 (`alpha = 256`) and critic rank 128 (`alpha = 128`).
- All 4 timestep and modulation projections (`time_embedding.0`, `time_embedding.2`, `shared_block_modulation`, `video_head_modulation`), with rank 64 (`alpha = 64`) for both student and critic.

Adapting the modulation projections matters at low step counts because a 10-step student traverses much coarser sigma intervals than a 50-step teacher; freezing `adaLN` modulation forces the attention and FFN weights to compensate for timestep-conditioning mismatch.

Prompt embeddings from Qwen3.5-9B are pre-computed offline into unpadded shards (`ShardedEmbeddingCache`), keeping text-encoder VRAM at 0 GiB during DiT training. Training runs across nine ~1.0 MP aspect buckets (sides divisible by 64, from `1024×1024` through `1280×768` and `768×1280`) on a curated 10,000-prompt SFW corpus split across anatomy-heavy anime scenes (35%), painting/editorial subjects for style mixing (35%), general photography/lighting (20%), and bilingual English/Chinese text/layout prompts (10%).

### 2.2 ComfyUI-Native Joint Rollout Schedule

Training samples the student trajectory on the exact ComfyUI `ModelSamplingAuraFlow(shift=5.0)` + `simple_scheduler` strided sigma table (`comfy_simple_sigmas`), drawing step count $N \in \{8, 10, 12\}$ with probabilities `(0.45, 0.20, 0.35)`. Training directly on ComfyUI's discrete strided grid removes the train/inference sigma mismatch that shows up when a model trained on continuous uniform timesteps is evaluated on a 10-step strided table.

### 2.3 Two-Stage Schedule and Purified eDMD Objective

Training runs in two stages with an intermediate critic pre-fit. In Stage 1 (trajectory warm-up), the student rolls out detached to step $k$ to form $z_k$ and predicts velocity $v_s(z_k, \sigma_k)$ against a 2-substep midpoint guided teacher tangent across $[\sigma_k \to \sigma_{\text{mid}} \to \sigma_{k+1}]$. Teacher guidance uses CFG with SLG on block 22 active for $\sigma \ge \sigma_{\text{slg}}$. An exact Frobenius delta penalty (`||s * B @ A||_F^2 = s^2 * tr((B^T B)(A A^T))`, computed with $O(r^2)$ temporary storage and $O((d_{\text{in}} + d_{\text{out}}) r^2)$ arithmetic without materializing `[out, in]`) keeps early adapter norms bounded.

Before turning on distribution matching, an endpoint critic pre-fit trains the critic LoRA on detached final student endpoints $x_0^{(N)}$ re-noised with stratified $\text{Beta}(2, 2)$ sigmas in $[0.02, 0.98]$ under clamped flow-matching MSE. Stage 2 then runs composite cycles of 4 endpoint critic updates followed by 1 student update on the same effective weight state $W_{\text{eff}}$. From student step $k$, the predicted clean endpoint $x_{0,k} = z_k - \sigma_k v_s$ is re-noised to a calibrated query noise level $\tau_g$ bounded above $\max(\sigma_{k+1}, \tau_{\min})$ (capped at `0.98` on the top edge of the 12-step grid), keeping supervision aligned with each step's noise band.

Three stabilization terms shape the DMD update direction $d = (x_s - x_t) - (x_s - x_c) = x_c - x_t$. On the final rollout step only ($k = N - 1$), eDMD Precise Teacher (`arXiv:2611.17194`) replaces single-step teacher endpoint estimation with a 4-node guided Euler walk from $(x_{\tau_g}, \tau_g)$ down to $\sigma = 0$ (`precise_teacher_walk`), reducing single-step truncation blur in the final detail band. Next, PDMD orthogonal projection (`arXiv:2609.35768`, Eq. 4, `pdmd_project`) removes the component of $d$ parallel to the fake-score residual $p_{\text{fake}} = x_s - x_c$ via $d_\perp = d - \frac{\langle d, p_{\text{fake}} \rangle}{\|p_{\text{fake}}\|^2 + \varepsilon} p_{\text{fake}}$, cutting critic-lag variance. Finally, SAP-DMD spectral amplitude purification (`arXiv:2609.29116`, Eqs. 10-13, `sap_dmd_purify`) runs a 2D FFT per latent channel, computes the log-amplitude mean $\mu$ and standard deviation $\sigma$, and clamps upper-tail amplitude spikes at $\exp(\mu + k_\sigma \sigma)$ (`sap_k_sigma = 1.25`) while keeping complex phase untouched, damping extreme spectral contrast and saturation spikes.

To prevent late-stage diversity loss and detail drift during extended Phase 2 refinement, the trainer supports a low-noise velocity anchor ($\sigma_k < 0.743$) and a $k = 0$ ($\sigma = 1.0$) 2-substep trajectory anchor (`k0_anchor_lambda`) that ties initial framing diversity to the teacher's noise-to-layout response.

For the v1 release, training ran for 950 total student steps: Stage 1 warm-up over steps 1 to 250, Stage 2 Phase 1 over steps 251 to 650, and a 300-step Stage 2 Phase 2 polish from step 651 to 950 with `teacher_cfg_high = 3.0`, `teacher_cfg_low = 2.75`, `teacher_slg_cutoff = 0.15`, `low_noise_vel_lambda = 0.1`, `k0_anchor_lambda = 0.25`, and a `1 - sqrt((step - 725) / 225)` tail learning-rate decay over the final 225 steps.

### 2.4 Symmetric Style-LoRA-Dropout

Standard speed LoRAs are distilled on the bare base model, so stacking an external style LoRA at inference shifts activations off the student's learned manifold. In `StyleLoRABank`, each training cycle samples one of three regimes: bare base (50%), a single style LoRA with strength in `[0.75, 1.15]` (35%), or a convex pair of two style LoRAs with summed strength in `[0.80, 1.10]` (15%). Each active style adapter gets a per-module rescaled Bernoulli rank mask (`rank_keep_prob = 0.85`). The exact same style weights and rank masks attach to teacher, student, and critic simultaneously (`W_eff`), so the student learns to distill the dynamics of `Base + arbitrary LoRA` instead of memorizing specific training styles. All evaluation style and character LoRAs in Section 5 are strict holdouts never loaded during training.

![Two-Stage Training Dynamics and Anti-Collapse Progression](../figures/fig5_training_dynamics_ablation.png)

Tracking checkpoints across the 7-prompt validation suite (which includes 4 unseen holdout style LoRAs; diversity measured on 1 prompt × 4 seeds) shows why continuing from step 650 to step 950 mattered. Between step 450 and step 650, continued Stage 2 updates pushed 10-step median luminance drift (`dL`) from +4.35 up to +6.93 (+9.96 on unseen style LoRAs), pulled chroma ratio down from 1.021 to 0.882, and dropped 4-seed pairwise RMSE diversity from 0.737 to 0.715 of the 24-NFE restarted-AB2 reference (`87.71`). Introducing the Phase 2 polish configuration (combining the $k = 0$ framing anchor, low-noise velocity anchor, tighter teacher CFG `2.75-3.0`, lower SLG cutoff `0.15`, and `1 - sqrt` tail decay over 300 additional steps) reversed all three regressions by step 950:

| Checkpoint | Phase | Seed Diversity Ratio (vs 24-NFE AB2) | 10-Step Median `lap_ratio` (All / Holdout) | 10-Step Median `chroma_ratio` (All / Holdout) | 10-Step Median `dL` (All / Holdout) | 10-Step Mean RMSE vs 50-Step |
|---|---|---:|---:|---:|---:|---:|
| Step 450 | Stage 2 Early | 0.737 (64.62) | 1.328 / 1.436 | 1.021 / 1.059 | +4.35 / +6.68 | 60.05 |
| Step 650 | Phase 1 End | 0.715 (62.72) | 1.239 / 1.372 | 0.882 / 0.926 | +6.93 / +9.96 | 68.97 |
| Step 950 | Phase 2 Polish (v1) | 0.871 (76.38) | 1.069 / 0.989 | 0.960 / 1.013 | +1.06 / +4.96 | 61.26 |
| 24-NFE AB2 Ref | Zero-Training Ref | 1.000 (87.71) | 1.016 / 1.039 | 0.981 / 0.956 | -0.71 / +0.13 | 35.09 |

At step 950, 8-step inference on the same 7-prompt validation suite reaches median `lap_ratio` 0.923, `chroma_ratio` 0.984, and `dL` +0.78 (mean RMSE 59.52). Split-QKV vs Fused-QKV LoRA output parity was verified at exact 0.0 RMSE and 0.0 maximum pixel difference.

### 2.5 Training Hardware, Compute Budget, and Reproducible Pipeline

The entire v1 distillation run fits on a **single-GPU** budget without multi-node infrastructure or pre-rendered teacher image datasets:

| Stage | Steps | Hardware | Precision & Memory | Key Configuration |
|---|---:|---|---|---|
| **Stage 1 Warm-Up + Early Stage 2** | 1 – 500 | 1× NVIDIA A100-SXM4 40GB | BF16 shared backbone + FP32 train state / BF16 EMA | Stage 1 midpoint tangent (`1–250`, `lr = 1.5e-5`) + Critic pre-fit + Stage 2 eDMD-PT/PDMD/SAP-DMD (`251–500`, `lr = 1.0e-5`, Style-LoRA-Dropout) |
| **Stage 2 Main + Early Polish** | 501 – 900 | 1× NVIDIA H100 80GB | BF16 shared backbone + FP32 train state / BF16 EMA | Stage 2 main (`501–650`) + Phase 2 polish (`651–900`: `k0_anchor = 0.25`, `low_noise_vel = 0.1`, `teacher_cfg = [2.75, 3.0]`, `slg_cutoff = 0.15`, `1 - sqrt` tail LR decay) |
| **Stage 2 Tail Polish (Final)** | 901 – 950 | 1× NVIDIA A100-SXM4 40GB | Peak VRAM **29.10 GiB**, 0 NaNs | Exact checkpoint & optimizer resume (`lr -> 2.22e-8`), EMA step-950 selection |
| **4-Variant Artifact Export** | Post-train | Pure CPU (0 GPU) | `1m 38s` wall time | BF16 EMA factors merged in FP32 (256/256 adapters) -> Split/Fused LoRA + Stochastic BF16 + $H_{256}$ ConvRot INT8 |

Reproducing the full pipeline takes four sequential steps:
1. **Prepare prompt embeddings and Style-LoRA pool**: Pre-encode the SFW training prompt bank once with `qwen3.5_9b_bf16` (no teacher images needed; the shared frozen backbone generates online guidance) and register training-split `MOSS-Image-Base` style LoRAs in `StyleLoRABank` while keeping evaluation style/character LoRAs strictly held out.
2. **Run Stage 1 + Stage 2 main distillation (Steps 1–650)**: Train the shared-backbone student (`r=256` blocks, `r=64` modulation) and critic LoRA over the joint `{8, 10, 12}` step grid (`shift=5.0`).
3. **Run Stage 2 tail polish (Steps 651–950)**: Resume from step 650 with the $k=0$ layout anchor (`0.25`), low-noise velocity anchor (`0.1`), tightened teacher CFG (`2.75–3.0`), and `1 - sqrt` tail LR decay down to step 950 (fits cleanly inside a single 40 GB GPU at `29.10 GiB` peak VRAM).
4. **Export all four deployment variants on CPU**: Run `export_dual_artifacts.py` against `moss_image_base_bf16.safetensors` and the step-950 FP32 EMA adapter to emit exact Split-QKV LoRA, Fused-QKV LoRA, stochastically rounded BF16, and Regular-Hadamard $H_{256}$ ConvRot INT8 checkpoints with SHA-256 verification.

---

## 3. Export Engineering: Exact Rank-$3r$ QKV Packing and Regular-Hadamard $H_{256}$ INT8 Pre-Merge

Distillation finishes with a step-950 EMA adapter saved as BF16 factors in Split-QKV layout (`proj.q`, `proj.k`, `proj.v`, `proj.o`, `proj.ffn_up_gate`, `proj.ffn_down` plus the 4 modulation layers), which the exporter promotes to FP32 for exact merging. Deploying a high-rank (rank 256) adapter onto consumer GPUs introduces two practical problems: ComfyUI fuses `q`, `k`, and `v` into a single `proj.qkv` linear layer, and naive BF16 merging or runtime dequantize-merge-requantize onto INT8 checkpoints either loses small adapter updates to BF16 ULP rounding or hurts throughput.

`scripts/export_dual_artifacts.py` branches all four release files from the exact FP32 master weights.

For the ComfyUI Fused-QKV LoRA, `convert_split_to_fused_qkv_lora` takes the separate rank $r = 256$ adapters $(A_q, B_q, s_q)$, $(A_k, B_k, s_k)$, and $(A_v, B_v, s_v)$, stacks $A_{\text{qkv}} = [A_q; A_k; A_v] \in \mathbb{R}^{3r \times d}$ (`[768, 3072]`), and places the scaled up-matrices on the block diagonal of $B_{\text{qkv}} \in \mathbb{R}^{3d \times 3r}$ (`[9216, 768]`) with `alpha = 768`. Because off-diagonal blocks are zero, $\frac{\alpha_{\text{qkv}}}{3r} B_{\text{qkv}} A_{\text{qkv}}$ matches the stacked split deltas bit-for-bit with zero SVD truncation loss.

For the BF16 standalone weights (`moss_base_turbo_v1_bf16_stochastic.safetensors`), `merge_lora_into_base_fp32` forms $W^* = W_{0,\text{FP32}} + (\alpha / r) B_{\text{FP32}} A_{\text{FP32}}$ in FP32 across all 256 adapters (mean relative L2 weight delta 0.001541). Modified tensors then pass through `stochastic_round_bf16`, which adds a uniform 16-bit integer carry to the FP32 significand before masking the lower 16 bits. In expectation, sub-ULP weight deltas survive instead of rounding systematically toward zero.

For the INT8 ConvRot standalone weights (`moss_base_turbo_v1_int8_convrot.safetensors`), `export_int8_convrot_from_base` merges all 256 adapters into `MOSS-Image-Base` in FP32 first, fuses `q/k/v` into `proj.qkv`, and quantizes all 168 block linear projections (4 per layer across 42 layers) with the exact Regular Hadamard matrix expected by ComfyUI's `comfy_kitchen` ConvRot backend. The normalized $256 \times 256$ matrix is built as the 4th Kronecker power of the symmetric $4 \times 4$ regular Hadamard block $H_4$ divided by $\sqrt{256} = 16$:

```python
h4 = torch.tensor(
    [[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]],
    dtype=torch.float32,
)
h = h4
while h.shape[0] < 256:
    h = torch.kron(h, h4)
h = h / (256 ** 0.5)
```

Each weight matrix is reshaped into groups of 256 along the input dimension, right-multiplied by $H_{256}^\top$ to disperse channel outliers across the group, and symmetrically quantized per output row to `int8` (`scale = abs_max / 127.0`). Each quantized linear stores `weight`, `weight_scale`, and `comfy_quant` (`{"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 256}`), alongside per-layer `comfy_attention.config` (`{"attention": "comfy_kitchen_int8"}`). Non-quantized modified parameters (norms, embeddings, modulation heads) keep stochastic BF16 rounding; unmodified FP32 tensors such as RoPE buffers stay untouched.

Because $H_{256}$ is orthogonal, quantization error measured in the rotated basis equals the exact dequantized weight-space L2 error. Across all 168 quantized linear projections (42 blocks × 4 projections), ConvRot INT8 cuts checkpoint size by 1.88× from 9.47 GiB (BF16) to 5.04 GiB while keeping relative Frobenius quantization error in a tight 0.841% to 0.981% band (mean 0.877%, std 0.028%, median 0.860%, p95 0.915%; compared directly against the stochastically rounded BF16 file, mean relative L2 is 0.894% and max is 0.994%).

Comparing against naive per-row symmetric INT8 without $H_{256}$ rotation shows why rotation matters on MOSS-Image-Base. Without rotation, weight outliers drive max kurtosis to 24.23 (mean 4.09) and max crest factor to 112.71 (mean 24.70), pushing naive per-row quantization error to 1.007% mean, 0.122% std (4.4× wider spread), and 1.482% worst-case on `ffn_down`. Applying $H_{256}$ pulls max kurtosis down to 6.59 (mean 3.35) and max crest factor down to 22.10 (mean 7.93):

| Projection (42 Layers Each) | ConvRot INT8 Mean Rel L2 | ConvRot INT8 Max Rel L2 | Naive Row INT8 Mean Rel L2 | Naive Row INT8 Max Rel L2 | Mean Kurtosis (Orig → Rotated) |
|---|---:|---:|---:|---:|---:|
| `proj.qkv` | 0.852% | 0.856% | 0.952% | 1.401% | 3.90 → 3.43 |
| `proj.o` | 0.897% | 0.981% | 0.941% | 1.077% | 3.51 → 3.34 |
| `proj.ffn_up_gate` | 0.853% | 0.856% | 0.968% | 1.440% | 4.60 → 3.51 |
| `proj.ffn_down` | 0.907% | 0.908% | 1.165% | 1.482% | 4.34 → 3.14 |
| All 168 Linears | 0.877% | 0.981% | 1.007% | 1.482% | 4.09 → 3.35 |

![Regular-Hadamard H256 ConvRot INT8 Layerwise Quantization Error](../figures/fig4_convrot_int8_quant_analysis.png)

---

## 4. Orthogonal Systems Stacking

Cutting DiT sampling from 100 NFE to 10 NFE changes where wall-clock time actually goes. Once diffusion drops from 20+ seconds down to a few seconds, Qwen3.5-9B text encoding, LoRA injection overhead, and eager kernel launch latency make up a large share of end-to-end latency. `comfyui-moss-accel` adds three orthogonal systems pieces that compose directly with Turbo v1.

First, stock Qwen3.5-9B checkpoints carry `lm_head`, `visual`, and `mtp` towers that text-to-image conditioning never touches. `MOSSRowW8A16CLIPLoader` (`slim_te.py`) loads a stripped 7.94 GB per-row INT8 weight + BF16 activation encoder through ComfyUI v0.46+ `aimdo` `ModelMMAP` (falling back to zero-mmap buffered `seek + readinto` streaming on older setups) and assigns tiny leaf tensors directly instead of calling `layer.load_state_dict(..., strict=False)`, avoiding a ~22 GB FP32 zero-fill commit spike on 32 GB Windows systems (`Comfy-Org/ComfyUI#18019`). On tighter VRAM budgets, `MOSSSlimCLIPLoader` loads a stripped 4.93 GB W4A8/FP8 checkpoint after a <1 ms header-only key inspection.

Second, merging a style LoRA into a ConvRot INT8 weight at load time forces dequantization and requantization. `MOSSQuantLoRADelivery` (`lora_delivery.py`) attaches forward hooks to physical linear modules (`style`, `speed`, and `character` slots) and adds the low-rank residual $B(A(x))$ in parallel without touching the quantized base weight. `reference_fp32` computes residuals in FP32 and casts back once; `packed_bf16` concatenates down-projections and packs output slices to cut BF16 GEMM launches. Hooked fused projections opt into standard module forward (`comfy_force_forward = True`) so ComfyUI's fused dispatch doesn't bypass the hook, and adapter buffers release cleanly when the model ejects.

Third, compiling DiT blocks with `torch.compile(mode="default", dynamic=True)` exposes real backend boundaries on ComfyUI 0.46.0 (PyTorch 2.10.0+cu130) rather than giving a free speedup everywhere. On standalone INT8 ConvRot, compilation fails inside TorchDynamo (`TorchRuntimeError`) because `comfy_kitchen` calls `__dlpack__` on a `FakeTensor`. On 50-step BF16 within 16 GB VRAM under `aimdo`, it fails with `RuntimeError: aimdo memory compile error`. On 10-step BF16 with the Fused-QKV LoRA, compilation succeeds after a 21.80 s warmup and cuts cached-TE warm latency from 5.50 s down to 4.47 s (1.23×), though cold-prompt runs slow from 6.80 s to 8.64 s from dynamic text-length recompilation and eager standalone INT8 ConvRot stays more than 2× faster at 1.97 s warm.

Fourth, low-step sampler choice on a distilled flow field behaves opposite to an un-distilled Base model. On the 15-step un-distilled Base (`tcfg_15`), `MOSSRestartedAB2Sampler` (`ratio_cap=0.50`) recovers crispness over Euler. On 10-step Turbo v1, the distilled velocity field is already nearly straight, so second-order extrapolation overshoots. Measured over 4 prompts against 10-step Euler:

| Sampler & Steps | Warm E2E (s) | DINOv2 Cos | SigLIP2 Cos | SSIM | OKLab `dL` | Laplacian Ratio |
|---|---:|---:|---:|---:|---:|---:|
| `euler` 10 steps (ref) | 1.97 | 1.0000 | 1.0000 | 1.0000 | 0.00 | 1.000 |
| `euler` 8 steps | 1.68 | 0.9229 | 0.9841 | 0.5740 | -0.90 | 1.000 |
| `euler` 7 steps | 1.46 | 0.9062 | 0.9767 | 0.5385 | -1.55 | 0.880 |
| `euler` 6 steps | 2.27 | 0.8813 | 0.9737 | 0.5056 | -2.26 | 0.922 |
| `ab2` 10 steps | 1.99 | 0.9520 | 0.9883 | 0.6569 | +3.13 | 1.275 |
| `ab2` 8 steps | 1.66 | 0.9288 | 0.9844 | 0.5492 | +3.42 | 1.168 |
| `ab2` 7 steps | 1.47 | 0.9109 | 0.9765 | 0.5114 | +3.50 | 1.079 |
| `ab2` 6 steps | 1.34 | 0.8717 | 0.9737 | 0.4762 | +3.91 | 1.084 |

Plain `euler` holds `lap_ratio = 1.000` and `SigLIP2 = 0.9841` down to 8 steps before softening at 6 to 7 steps. `ab2` adds +3.13 to +3.91 OKLab brightness lift and 1.08× to 1.27× Laplacian sharpening overshoot at every step count, so keep plain `euler` on Turbo v1.

On RTX 5080 16 GB (ComfyUI 0.46.0), testing both slim text encoders and LoRA delivery paths alongside standalone INT8 10-step gives clear defaults:

| Stack Ablation (RTX 5080 16 GB, 1024×1024, 10 steps) | Cold E2E (s) | TE / DiT / VAE (s) | Warm E2E (s) | Peak VRAM | Parity vs Ref (DINOv2 / SigLIP2 / `dL`) |
|---|---:|---|---:|---:|---|
| TE: BF16 Qwen3.5-9B (ref) | 2.96 | 0.61 / 2.03 / 0.12 | 2.01 | 15.08 GiB | reference |
| TE: `row_w8a16_slim` (7.94 GB) | 3.84 | 1.03 / 2.61 / 0.06 | 2.01 | 12.97 GiB | 0.8581 / 0.9688 / -0.12 |
| TE: `w4a8_slim` (4.93 GB) | 2.44 | 0.48 / 1.73 / 0.10 | 2.05 | 12.09 GiB | 0.8976 / 0.9789 / +0.03 |
| LoRA (1 style): vanilla `LoraLoaderModelOnly` | 3.11 | 0.60 / 2.17 / 0.12 | 1.98 | 15.11 GiB | reference |
| LoRA (1 style): `MOSSQuantLoRADelivery` (`packed_bf16`) | 5.70 | 0.63 / 4.72 / 0.11 | 4.51 | 15.12 GiB | 0.8177 / 0.9847 / +0.26 |
| LoRA (1 style): `MOSSQuantLoRADelivery` (`reference_fp32`) | 6.35 | 0.67 / 5.33 / 0.11 | 5.22 | 15.10 GiB | 0.8907 / 0.9858 / +1.42 |
| LoRA (dual stack): vanilla `LoraLoaderModelOnly` | 3.03 | 0.53 / 2.25 / 0.14 | 2.01 | 15.09 GiB | reference |
| LoRA (dual stack): `MOSSQuantLoRADelivery` (`packed_bf16`) | 5.79 | 0.65 / 4.90 / 0.08 | 4.65 | 15.08 GiB | 0.8698 / 0.9775 / +0.03 |
| LoRA (dual stack): `MOSSQuantLoRADelivery` (`reference_fp32`) | 23.35 | 0.69 / 22.45 / 0.06 | 22.14 | 15.09 GiB | 0.8370 / 0.9769 / +0.52 |

Two results stand out here. First, `w4a8_slim` wins on both latency and memory: cold-prompt E2E drops from 2.96 s to 2.44 s (-17.6%) and peak VRAM drops by 2.99 GiB (15.08 to 12.09 GiB), while matching BF16 TE closely (`SigLIP2 = 0.9789`, `dL = +0.03`). `row_w8a16_slim` saves 2.11 GiB of VRAM and avoids the Windows 32 GB RAM spike, though its on-the-fly row dequantization makes cold encode slower on RTX 5080 (3.84 s vs 2.96 s). Second, on ComfyUI 0.46.0, native `LoraLoaderModelOnly` patches ConvRot INT8 with essentially zero cached-TE overhead (1.99 s bare, 1.98 s single style, 1.97 s dual stack) and tracks `MOSSQuantLoRADelivery` closely (`SigLIP2 = 0.9775`, `dL = +0.03` on dual stack). Use `LoraLoaderModelOnly` for peak speed on ComfyUI 0.46.0, and keep `MOSSQuantLoRADelivery` (`packed_bf16`) for older ComfyUI builds or workflows that require strictly non-destructive parallel hooks.

![Orthogonal Acceleration Waterfall](../figures/fig3_stacking_waterfall.png)

---

## 5. Multi-GPU Benchmarks and Quantitative Quality Evaluation

All latency runs report the 3-run median (and IQR) after 1 warmup run (2 cold/cached runs for the RTX 4060 Ti BF16 baseline), splitting ComfyUI WebSocket node execution into text encoding (`CLIPTextEncode`), diffusion (`SamplerCustomAdvanced`), and decode (`VAEDecode`), alongside both cold-prompt E2E and cached-TE warm E2E timings plus 5 Hz `nvidia-smi` peak VRAM.

### 5.1 Stage-Split Latency, Multi-Resolution Scaling, and VRAM Across Two Desktop GPUs

On an RTX 5080 16 GB (ComfyUI 0.46.0, PyTorch 2.10.0+cu130) at 1024×1024, moving from the 50-step baseline through the four zero-training generations to Turbo v1 cuts warm diffusion E2E from 47.59 s (BF16) and 17.28 s (INT8) down to 1.99 s (10 steps) and 1.68 s (8 steps):

| Configuration (RTX 5080 16 GB, 1024×1024) | NFE | Cold E2E (IQR) | TE / DiT / VAE (s) | Warm E2E (IQR) | Peak VRAM | Speedup vs Base INT8 (Cold / Warm) |
|---|---:|---:|---|---:|---:|---:|
| Base 50-step BF16 (`base50_bf16`) | 100 | 49.28 s (1.22) | 1.12 / 47.52 / 0.11 | 47.59 s (0.12) | 15.16 GiB | 0.37× / 0.36× |
| Base 50-step INT8 (`base50_int8`) | 100 | 18.22 s (0.53) | 0.61 / 16.98 / 0.10 | 17.28 s (0.04) | 15.07 GiB | 1.00× / 1.00× |
| Gen 1: `fast_50` Pass 1 | 48 | 9.34 s (0.59) | 0.61 / 8.44 / 0.12 | 8.39 s (0.23) | 15.20 GiB | 1.95× / 2.06× |
| Gen 1: `fast_50` Two-Pass (2 MP) | 59 | 14.51 s (0.55) | 0.67 / 13.06 / 0.51 | 13.91 s (0.04) | 15.14 GiB | 1.26× / 1.24× |
| Gen 2: `tcfg_20` | 33 | 6.77 s (0.70) | 0.60 / 5.90 / 0.12 | 5.78 s (0.02) | 15.09 GiB | 2.69× / 2.99× |
| Gen 3: `tcfg_15` + Restarted AB2 | 24 | 5.29 s (0.26) | 0.61 / 4.41 / 0.12 | 4.40 s (0.02) | 15.09 GiB | 3.44× / 3.93× |
| Gen 4: `tcfg_15_reuse20` | 20 | 4.66 s (0.67) | 0.61 / 3.76 / 0.12 | 3.64 s (0.01) | 15.08 GiB | 3.91× / 4.75× |
| Gen 4: `tcfg_15_reuse19` | 19 | 4.49 s (0.68) | 0.61 / 3.59 / 0.12 | 3.51 s (0.04) | 15.09 GiB | 4.06× / 4.92× |
| Gen 5: Turbo v1 Split-QKV LoRA (10st) | 10 | 3.15 s (0.77) | 0.61 / 2.27 / 0.12 | 1.99 s (0.03) | 15.07 GiB | 5.78× / 8.68× |
| Gen 5: Turbo v1 Fused-QKV LoRA (10st) | 10 | 3.24 s (0.76) | 0.61 / 2.31 / 0.12 | 1.97 s (0.04) | 15.06 GiB | 5.62× / 8.77× |
| Gen 5: Turbo v1 Standalone INT8 (10st) | 10 | 2.97 s (0.64) | 0.60 / 2.09 / 0.12 | 1.99 s (0.03) | 15.06 GiB | 6.13× / 8.68× |
| Gen 5: Turbo v1 Standalone INT8 (8st) | 8 | 2.59 s (0.67) | 0.60 / 1.77 / 0.06 | 1.68 s (0.04) | 15.07 GiB | 7.03× / 10.29× |
| Gen 5 Stacked: INT8 (10st) + `w4a8_slim` TE | 10 | 2.44 s (0.46) | 0.48 / 1.73 / 0.10 | 2.05 s (0.02) | 12.09 GiB | 7.47× / 8.43× |

Scaling across non-square aspect ratios and 1.38 MP (`960×1440`) on RTX 5080 keeps the same speedup envelope: `1248×832` drops from 18.19 s to 2.98 s (10st) / 2.59 s (8st), `832×1248` drops from 17.61 s to 2.92 s (10st) / 2.60 s (8st), and `960×1440` drops from 24.63 s to 3.60 s (10st, 6.84×) / 3.13 s (8st, 7.87×). Adding single style, single character, or dual-stack LoRAs via `LoraLoaderModelOnly` leaves 10-step warm E2E flat at 1.98 s / 1.98 s / 1.97 s (cold E2E 3.11 s / 3.10 s / 3.11 s).

On an RTX 4060 Ti 16 GB running vanilla ComfyUI 0.42.1 with zero custom nodes installed (1024×1024), standalone Turbo v1 INT8 cuts a 48-second wait into a 6 to 7-second turn:

| Configuration (RTX 4060 Ti 16 GB, Vanilla ComfyUI 0.42.1, 1024×1024) | NFE | Cold E2E (IQR) | TE / DiT / VAE (s) | Warm E2E (IQR) | Peak VRAM | Speedup vs Base INT8 (Cold / Warm) |
|---|---:|---:|---|---:|---:|---:|
| Base 50-step BF16 (`base50_bf16`) | 100 | 130.57 s (5.29) | 5.18 / 124.60 / 0.41 | 121.62 s (0.03) | 15.06 GiB | 0.37× / 0.38× |
| Base 50-step INT8 (`base50_int8`) | 100 | 48.13 s (0.06) | 1.63 / 45.73 / 0.42 | 46.00 s (0.06) | 14.98 GiB | 1.00× / 1.00× |
| Turbo v1 Standalone BF16 (10st) | 10 | 16.65 s (0.13) | 2.44 / 13.49 / 0.41 | 13.07 s (0.09) | 15.06 GiB | 2.89× / 3.52× |
| Turbo v1 Standalone BF16 (10st + 1 style LoRA) | 10 | 17.00 s (0.04) | 2.44 / 13.76 / 0.42 | 13.10 s (0.09) | 15.06 GiB | 2.83× / 3.51× |
| Turbo v1 Standalone BF16 (10st + dual LoRA) | 10 | 17.23 s (0.48) | 2.42 / 14.03 / 0.42 | 13.11 s (0.01) | 15.06 GiB | 2.79× / 3.51× |
| Turbo v1 Standalone BF16 (8st) | 8 | 14.24 s (0.08) | 2.47 / 11.01 / 0.42 | 10.63 s (0.00) | 15.04 GiB | 3.38× / 4.33× |
| Turbo v1 Standalone INT8 (10st) | 10 | 7.54 s (0.16) | 1.64 / 5.32 / 0.43 | 5.47 s (0.12) | 15.04 GiB | 6.38× / 8.41× |
| Turbo v1 Standalone INT8 (8st) | 8 | 6.58 s (0.14) | 1.65 / 4.42 / 0.43 | 4.32 s (0.12) | 15.04 GiB | 7.31× / 10.65× |

![Multi-GPU Stage-Split Latency and VRAM Breakdown](../figures/fig2_latency_vram_breakdown.png)

### 5.2 Quantitative Fidelity, Sharpness, Prompt Alignment, and Seed Diversity

Quality was evaluated on a 24-prompt multi-genre benchmark (168 images across 7 configurations) covering 12 categories: unseen style LoRAs (6), complex hands (3), barefoot 960×1440 (2), dual-character action (2), portraits (2), unseen character LoRAs (2), dual LoRA stacks (2), chiaroscuro lighting (1), cluttered architecture (1), extreme foreshortening (1), gouache (1), and ink watercolor (1). Image similarity uses `facebook/dinov2-base` and `google/siglip2-base-patch16-384` against the matched-seed 50-step INT8 reference, with 95% confidence intervals computed over 2,000 bootstrap resamples:

| Configuration (N=24, vs Base 50-Step INT8) | Cold E2E (5080) | DINOv2 Cos (95% CI) | SigLIP2-Img (95% CI) | SigLIP2-Txt (95% CI) | SSIM | OKLab `dL` (95% CI) | Chroma Ratio | Laplacian Ratio (95% CI) |
|---|---:|---|---|---|---|---:|---:|---|
| Base 50-step INT8 (ref) | 18.22 s | 1.0000 | 1.0000 | 0.1958 [0.1853, 0.2065] | 1.0000 | 0.00 | 1.000 | 1.000 |
| `tcfg_20` (33 NFE) | 6.77 s | 0.9244 [0.9073, 0.9410] | 0.9806 [0.9763, 0.9846] | 0.1962 [0.1853, 0.2067] | 0.7586 | -0.84 [-1.30, -0.36] | 1.045 | 0.956 [0.919, 0.990] |
| `ab2_cap05_24` (24 NFE) | 5.29 s | 0.9107 [0.8930, 0.9275] | 0.9790 [0.9751, 0.9827] | 0.1965 [0.1858, 0.2071] | 0.7363 | -0.17 [-0.57, +0.26] | 1.041 | 1.026 [0.983, 1.068] |
| `tcfg_15_reuse20` (20 NFE) | 4.66 s | 0.8837 [0.8638, 0.9033] | 0.9725 [0.9668, 0.9775] | 0.1971 [0.1866, 0.2072] | 0.6793 | -1.08 [-1.79, -0.46] | 1.059 | 1.050 [0.967, 1.141] |
| Turbo v1 INT8 (10 NFE) | 2.97 s | 0.7783 [0.7427, 0.8130] | 0.9414 [0.9323, 0.9497] | 0.2017 [0.1901, 0.2133] | 0.4454 | +2.26 [+0.87, +3.60] | 0.985 | 0.791 [0.679, 0.905] |
| Turbo v1 Stacked (10 NFE + `w4a8_slim`) | 2.44 s | 0.7825 [0.7462, 0.8162] | 0.9454 [0.9382, 0.9518] | 0.2008 [0.1895, 0.2119] | 0.4478 | +1.95 [+0.52, +3.31] | 0.993 | 0.781 [0.670, 0.893] |
| Turbo v1 INT8 (8 NFE) | 2.59 s | 0.7838 [0.7512, 0.8154] | 0.9465 [0.9399, 0.9526] | 0.2051 [0.1936, 0.2161] | 0.4541 | +1.89 [+0.56, +3.22] | 1.014 | 0.731 [0.636, 0.822] |

Two trade-offs show up cleanly in the category breakdown for 10-step Turbo v1. First, high-frequency Laplacian energy averages 0.791 across all 24 prompts (0.731 at 8 steps): it holds near unity on unseen style LoRAs (0.932), unseen character LoRAs (1.102), dual LoRA stacks (0.866), chiaroscuro lighting (1.005), and dual-character action (0.891), but drops more sharply on bare fine-texture prompts such as complex hands (0.403) and ink/watercolor (0.488). Second, average luminance lifts by +2.26 OKLab units (driven largely by unseen character LoRAs at +5.58, cluttered architecture at +4.65, and chiaroscuro at +4.36, while barefoot 960×1440 sits at -0.15 and dual-character action at +0.30). Comparing the stacked 10-step run (`w4a8_slim` TE) directly against the BF16-TE 10-step run across all 24 prompts confirms `w4a8_slim` TE is nearly transparent: DINOv2 0.9265, SigLIP2-img 0.9840, OKLab `dL` -0.31, chroma ratio 1.008, and Laplacian ratio 0.993.

To test for mode collapse, I rendered 4 independent seeds across 6 representative prompts (96 images total) and measured pairwise inter-seed distance:

| Configuration (6 Prompts × 4 Seeds) | DINOv2 Diversity (95% CI) | vs Base 50-Step | SigLIP2 Diversity | Pixel RMSE Diversity (95% CI) | vs Base 50-Step |
|---|---:|---:|---:|---:|---:|
| Base 50-step INT8 (ref) | 0.2442 [0.1869, 0.2918] | 1.000× | 0.0534 | 76.87 [63.74, 87.97] | 1.000× |
| `ab2_cap05_24` (24 NFE) | 0.2519 [0.1932, 0.2986] | 1.031× | 0.0574 | 76.76 [63.95, 87.25] | 0.999× |
| `tcfg_15_reuse20` (20 NFE) | 0.2588 [0.1995, 0.3108] | 1.059× | 0.0628 | 75.38 [62.07, 86.29] | 0.981× |
| Turbo v1 INT8 (10 NFE) | 0.1843 [0.1362, 0.2253] | 0.755× | 0.0442 | 72.78 [62.03, 82.68] | 0.947× |

Turbo v1 retains 94.7% of 50-step pixel-space seed diversity and 75.5% of DINOv2 semantic diversity (82.9% on SigLIP2). Different seeds still produce distinct poses and layouts rather than collapsing onto one template, though semantic spread is roughly a quarter narrower than the un-distilled 50-step teacher.

### 5.3 Visual Comparison and Zero-Shot LoRA Stacking

![Visual Comparison Gallery](../figures/fig6_visual_gallery_matrix.jpg)

Figure 6 pairs the 50-step INT8 baseline (18.2 s) directly against 10-step INT8 Turbo v1 (3.0 s) across six matched-seed scenes plus four 2× detail crops: dual-character rapier action (1248×832), extreme foreshortening and foreground five-finger hand anatomy (832×1248), two unseen holdout style LoRAs (industrial key visual and painterly editorial), an unseen character LoRA, and a simultaneous character + style dual-LoRA stack. Across the holdout LoRA panels, Turbo v1 preserves linework character, color palette, facial structure, and five-finger foreshortened geometry at 6× lower cold latency without retraining any adapter.

---

### 5.4 Head-to-Head Against Public MOSS-Image-Base Distillations (N=24 + LoRA-Shift Probe)

To evaluate Turbo v1 fairly against existing public MOSS-Image-Base few-step LoRAs rather than only against 50-step Base, we ran all four major community checkpoints plus an un-distilled 10-step control on the **exact same 24-prompt suite** and **6×4 seed diversity grid** on RTX 5080 16GB using each author's recommended sampler and sigma schedule:

| Method (INT8 Base, N=24) | NFE / Sampler | Median DiT | All-24 DINOv2 | All-24 SigLIP-2 Img | All-24 SigLIP-2 Txt | Chroma / Lap (target 1.0) | LoRA-10 SigLIP-2 Shift Dir (`cos`) | 4-Seed DINOv2 Div (% of Base) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Base 50-step INT8** (Ref) | 100 / Euler CFG 3 | 16.61 s | 1.0000 | 1.0000 | 0.1958 | 1.000 / 1.000 | 1.0000 | 0.2442 (100.0%) |
| **Turbo v1 INT8 10-st (Ours)** | 10 / Euler CFG 1 | 2.03 s | 0.7783 | 0.9414 | 0.2017 | **0.985 / 0.791** | **0.3133 (#1)** | 0.1843 (75.5%) |
| **Turbo v1 INT8 8-st (Ours)** | 8 / Euler CFG 1 | 1.71 s | 0.7838 | **0.9465 (#1)** | 0.2050 | **1.014 / 0.731** | - | - |
| **Turbo v1 + W4A8 TE (Ours)** | 10 / Euler CFG 1 | 1.70 s (`2.35 s` uncached) | 0.7826 | 0.9454 | 0.2007 | **0.993 / 0.781** | - | - |
| HaDeS v2 (Community LoRA) | 8 / Euler CFG 1 | 1.40 s | **0.7953** | 0.9424 | 0.2011 | 0.988 / 0.822 | 0.2771 | 0.2065 (84.5%) |
| lvladikov 4-step (Community LoRA) | 4 / Custom Sigmas | 0.72 s | 0.7276 | 0.9201 | 0.2079 | 1.340 / 1.628 | 0.1988 | 0.1126 (46.1%) |
| data-archetype DMD2 v2 (Split LoRA) | 8 / LCM shift 4.48 | 4.61 s | 0.7254 | 0.9229 | 0.2013 | 0.927 / 0.673 | 0.2821 | 0.1705 (69.8%) |
| lodestones base8 (Community LoRA) | 8 / Euler CFG 1 | 1.40 s | 0.7830 | 0.9376 | 0.1970 | 1.156 / 0.601 | - | - |
| Plain Base 10-step (No Distill) | 10 / Euler CFG 1 | 2.02 s | 0.6051 | 0.8709 | 0.1701 | 0.943 / 0.474 | - | - |

The paired LoRA-shift test (`cos(phi(I_on) - phi(I_off), phi(T_on) - phi(T_off))` across the 10 unseen style and character prompts) isolates adapter transfer from generic image similarity. While HaDeS v2 posts slightly higher bare structural DINOv2 (`0.7953` vs. `0.7838`) and 4-seed DINOv2 diversity (`84.5%` vs. `75.5%`), **Turbo v1 ranks #1 in SigLIP-2 semantic fidelity (`0.9465` at 8st), #1 in unseen-LoRA semantic shift alignment (`0.3133`), and maintains near-1.0 color neutrality (`Chroma 0.985–1.014`)**. Visually under dual Character + Style LoRA stacking, Turbo v1 is the only distilled baseline that preserves both curved character horns, notched ears, and painterly style lighting simultaneously; `lvladikov 4-step` exhibits severe diversity collapse (`46.1%`), oversharpening (`Lap 1.63–1.81`), and character erasure, `data-archetype DMD2 v2` drifts anime prompts toward 2.5D realism at `4.61 s` DiT, and `HaDeS v2` loses the character's curved horns.

We also timed three different new prompts per configuration, so the text encoder ran every time (`1024×1024`, RTX 5080 16GB, data in [`clean_cold_timing.json`](../benchmarks/clean_cold_timing.json)): **Base 50-step INT8** `18.15 s` (`TE 0.57 s`, `DiT 16.61 s`) → **Turbo v1 INT8 10-step** `2.89 s` (`TE 0.59 s`, `DiT 2.03 s`) → **Turbo v1 INT8 8-step** `2.55 s` (`TE 0.56 s`, `DiT 1.71 s`) → **Turbo v1 INT8 10-step + W4A8 Slim TE** **`2.35 s`** (`TE 0.38 s`, `DiT 1.70 s`, `SSIM = 0.6527` / `SigLIP-2 = 0.9840` vs. BF16 TE, `-2.99 GiB` VRAM). Note that on N=24, 10-step SigLIP-2 text alignment (`0.2017` vs. `0.1958`, paired bootstrap `Δ = +0.0059`, 95% CI `[-0.0012, +0.0140]`) is statistically comparable to the 50-step reference rather than a claimed gain.

---

## 6. Reproducible ComfyUI Quickstart

The current release is v1.1; its quickstart is in the [README](../README.md#quickstart). To run v1 as measured in this report, load [`moss_base_turbo_10nfe_vanilla.api.json`](../workflows/moss_base_turbo_10nfe_vanilla.api.json). It needs no custom nodes: `UNETLoader` with `moss_base_turbo_v1_int8_convrot.safetensors` or `moss_base_turbo_v1_bf16_stochastic.safetensors`, `ModelSamplingAuraFlow(shift=5.0)`, `CFGGuider(cfg=1.0)`, `euler` and `BasicScheduler("simple")` at 10 steps, or 8 for drafts.

Two more v1 graphs are in [`comfyui-moss-accel`](https://github.com/lepetitprince716-prog/comfyui-moss-accel/tree/main/workflows) and need its nodes. They sample with `MOSSTailDenseScheduler(tail_power=1.4)`; set `tail_power=1.0` for the `simple` schedule used in this report.

1. `moss_base_turbo_10nfe.json`: the standalone checkpoint with an optional `MOSSQuantLoRADelivery` node (`packed_bf16`) for style or character LoRAs.
2. `moss_base_turbo_lora_10nfe.json`: `moss_image_base_int8_convrot.safetensors` with `moss_base_turbo_v1_split_qkv.safetensors` in the `speed` slot of `MOSSQuantLoRADelivery`, plus optional `style` and `character` slots.

---

## 7. Limitations

On very dark, high-contrast chiaroscuro scenes, 8 to 10-step distilled renders tend to lift shadow luminance slightly compared to the 50-step CFG 3.0 baseline. Extremely fine translucent wet fabric or tiny crowded background hands and feet can also lose crispness at 10 NFE; for those cases, either run a local inpainting pass or step up to the 50-step baseline (or zero-training `tcfg_20` / `tcfg_15_reuse20`).

Zero-training presets in `MOSSImageAccelerate` (`fast_50`, `tcfg_20`, `tcfg_15`, `tcfg_15_reuse20`) save forwards by skipping or reusing the negative CFG branch. Because Turbo v1 already runs at CFG 1.0 (one forward per step), those presets don't stack further on top of Turbo v1 and automatically step aside. Finally, Turbo v1 is distilled strictly from `OpenMOSS-Team/MOSS-Image-Base`; mixing its adapters with `MOSS-Image-SFT` weights or SFT-trained LoRAs is unsupported.

---

## References

- `comfyui-moss-accel` (Apache-2.0): [github.com/lepetitprince716-prog/comfyui-moss-accel](https://github.com/lepetitprince716-prog/comfyui-moss-accel)
- `OpenMOSS-Team/MOSS-Image-Base` (Apache-2.0): [huggingface.co/OpenMOSS-Team/MOSS-Image-Base](https://huggingface.co/OpenMOSS-Team/MOSS-Image-Base)
- eDMD Precise Teacher (`arXiv:2611.17194`), PDMD (`arXiv:2609.35768`), SAP-DMD (`arXiv:2609.29116`)
