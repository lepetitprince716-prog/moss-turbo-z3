# MOSS-Image-Base Turbo v1: Training & Export Code

Single-GPU distillation and 4-variant CPU artifact export suite for `OpenMOSS-Team/MOSS-Image-Base`.

## Modules
- `moss_turbo/lora_adapters.py`: Shared-backbone `DualAdapterLinear` across 256 target linears (42 blocks × 6 projections + 4 timestep/modulation heads) + `StyleLoRABank` for Symmetric Style-LoRA-Dropout (`W_eff`).
- `moss_turbo/schedule.py`: Exact ComfyUI `ModelSamplingAuraFlow(shift=5.0)` + `simple` strided discrete sigma grid (`N ∈ {8, 10, 12}`).
- `moss_turbo/objectives.py`: Stage 1 2-substep midpoint tangent + exact Frobenius delta penalty (`O(r^2)` temp memory) + Stage 2 `eDMD-PT`, `PDMD` orthogonal projection, `SAP-DMD` spectral amplitude purification, and Phase 2 anti-collapse anchors (`k0_anchor`, `low_noise_vel`).
- `moss_turbo/train.py`: Two-stage single-GPU trainer (fits in `29.10 GiB` peak VRAM on 1× A100-SXM4 40GB).
- `scripts/build_embed_cache.py`: Offline Qwen3.5-9B unpadded `ShardedEmbeddingCache` builder (0 GiB text-encoder VRAM during DiT training).
- `scripts/export_dual_artifacts.py`: Pure-CPU (`1m 38s`) FP32 master merge emitting Split-QKV LoRA, exact rank-`3r` Fused-QKV LoRA, stochastically rounded BF16 standalone weights, and Regular-Hadamard `H_256` ConvRot INT8 standalone weights.

## Unit Tests
```bash
bash check
```
