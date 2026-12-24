# MOSS-Image-Base Turbo v1: training and export code

Trains the Turbo v1 LoRA from `OpenMOSS-Team/MOSS-Image-Base` on one GPU, then exports it on the CPU.

## Modules
- `moss_turbo/lora_adapters.py`: Shared-backbone `DualAdapterLinear` across 256 target linears (42 blocks × 6 projections + 4 timestep/modulation heads) + `StyleLoRABank` for Symmetric Style-LoRA-Dropout (`W_eff`).
- `moss_turbo/schedule.py`: Exact ComfyUI `ModelSamplingAuraFlow(shift=5.0)` + `simple` strided discrete sigma grid (`N ∈ {8, 10, 12}`).
- `moss_turbo/objectives.py`: Stage 1 2-substep midpoint tangent + exact Frobenius delta penalty (`O(r^2)` temp memory) + Stage 2 `eDMD-PT`, `PDMD` orthogonal projection, `SAP-DMD` spectral amplitude purification, and Phase 2 anti-collapse anchors (`k0_anchor`, `low_noise_vel`).
- `moss_turbo/train.py`: Two-stage single-GPU trainer (`29.10 GiB` peak VRAM on `1× A100-SXM4 40GB`).
- `scripts/build_embed_cache.py`: Offline Qwen3.5-9B unpadded `ShardedEmbeddingCache` builder (`0 GiB` text-encoder VRAM during DiT training).
- `scripts/export_dual_artifacts.py`: Pure-CPU (`1m 38s`) exporter emitting two unmerged LoRAs (Split-QKV, exact rank-`3r` Fused-QKV) plus two FP32-merged standalone checkpoints (stochastically rounded BF16 and Regular-Hadamard `H_256` ConvRot INT8).

## Setup & CPU Unit Tests

The 16 unit tests need no GPU and no weights:

```bash
python3 -m pip install torch numpy safetensors pytest
bash check
```

For full embedding caching and distillation runs, also install `diffusers` and `transformers`.

## Usage

Run the commands from this folder.

### 1. Build Offline Qwen3.5-9B Embedding Cache
```bash
PYTHONPATH=. python3 scripts/build_embed_cache.py \
  --model-id OpenMOSS-Team/MOSS-Image-Base \
  --manifest ./cache/prompts.jsonl \
  --cache-dir ./cache/embeds \
  --generate-prompts 2000
```

### 2. Train

The v1 release was trained for 950 steps with two groups of settings. Steps 1 to 650:

```bash
PYTHONPATH=. python3 -m moss_turbo.train \
  --model-id OpenMOSS-Team/MOSS-Image-Base \
  --cache-dir ./cache/embeds \
  --ckpt-root ./checkpoints \
  --total-steps 650 \
  --warmup-steps 250 \
  --critic-warmup-steps 200
```

Then resume to step 950 with the settings that reduce brightness drift and restore variety between seeds:

```bash
PYTHONPATH=. python3 -m moss_turbo.train \
  --model-id OpenMOSS-Team/MOSS-Image-Base \
  --cache-dir ./cache/embeds \
  --ckpt-root ./checkpoints \
  --resume ./checkpoints \
  --total-steps 950 \
  --decay-start-step 725 \
  --decay-steps 225 \
  --teacher-cfg-high 3.0 \
  --teacher-cfg-low 2.75 \
  --teacher-slg-cutoff 0.15 \
  --low-noise-vel-lambda 0.1 \
  --k0-anchor-lambda 0.25
```

To train with style LoRAs in the mix, as the release did, add `--style-loras name=/path/to/lora.safetensors` to both commands. It takes several files. Add `--smoke-gate` to run a short self-test and exit.

### 3. Export the two LoRAs and two checkpoints on CPU
```bash
PYTHONPATH=. python3 scripts/export_dual_artifacts.py \
  --split-lora ./checkpoints/step_000950/moss_turbo_ema_s000950_split_qkv.safetensors \
  --base-unet /path/to/moss_image_base_bf16.safetensors \
  --out-dir ./release_artifacts \
  --stem moss_base_turbo_v1 \
  --tier-b-dtype both \
  --convrot-groupsize 256 \
  --device cpu
```
