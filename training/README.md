# MOSS-Image-Base Turbo v1: Training & Export Code

Single-GPU distillation and pure-CPU 4-artifact export suite for `OpenMOSS-Team/MOSS-Image-Base`.

## Modules
- `moss_turbo/lora_adapters.py`: Shared-backbone `DualAdapterLinear` across 256 target linears (42 blocks × 6 projections + 4 timestep/modulation heads) + `StyleLoRABank` for Symmetric Style-LoRA-Dropout (`W_eff`).
- `moss_turbo/schedule.py`: Exact ComfyUI `ModelSamplingAuraFlow(shift=5.0)` + `simple` strided discrete sigma grid (`N ∈ {8, 10, 12}`).
- `moss_turbo/objectives.py`: Stage 1 2-substep midpoint tangent + exact Frobenius delta penalty (`O(r^2)` temp memory) + Stage 2 `eDMD-PT`, `PDMD` orthogonal projection, `SAP-DMD` spectral amplitude purification, and Phase 2 anti-collapse anchors (`k0_anchor`, `low_noise_vel`).
- `moss_turbo/train.py`: Two-stage single-GPU trainer (`29.10 GiB` peak VRAM on `1× A100-SXM4 40GB`).
- `scripts/build_embed_cache.py`: Offline Qwen3.5-9B unpadded `ShardedEmbeddingCache` builder (`0 GiB` text-encoder VRAM during DiT training).
- `scripts/export_dual_artifacts.py`: Pure-CPU (`1m 38s`) exporter emitting two unmerged LoRAs (Split-QKV, exact rank-`3r` Fused-QKV) plus two FP32-merged standalone checkpoints (stochastically rounded BF16 and Regular-Hadamard `H_256` ConvRot INT8).

## Setup & CPU Unit Tests

No GPU, downloaded weights, or credentials are required for the 16-test CPU suite:

```bash
python3 -m pip install torch numpy safetensors pytest
bash check
```

For full embedding caching and distillation runs, also install `diffusers` and `transformers`.

## Usage Examples

### 1. Build Offline Qwen3.5-9B Embedding Cache
```bash
python3 scripts/build_embed_cache.py \
  --model-id OpenMOSS-Team/MOSS-Image-Base \
  --manifest ./cache/prompts.jsonl \
  --cache-dir ./cache/embeds \
  --generate-prompts 2000
```

### 2. Run Two-Stage Single-GPU Distillation
```bash
PYTHONPATH=. python3 -m moss_turbo.train \
  --model-id OpenMOSS-Team/MOSS-Image-Base \
  --cache-dir ./cache/embeds \
  --ckpt-root ./checkpoints \
  --total-steps 650 \
  --warmup-steps 250 \
  --critic-warmup-steps 200
```

Add `--smoke-gate` to run the numerical parity self-test before a full run.

### 3. Export All 4 Release Artifacts on CPU
```bash
PYTHONPATH=. python3 scripts/export_dual_artifacts.py \
  --split-lora ./checkpoints/ema_split_qkv.safetensors \
  --base-unet /path/to/moss_image_base_bf16.safetensors \
  --out-dir ./release_artifacts \
  --stem moss_base_turbo_v1 \
  --tier-b-dtype both \
  --convrot-groupsize 256 \
  --device cpu
```
