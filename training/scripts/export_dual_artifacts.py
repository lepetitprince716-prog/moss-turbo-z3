#!/usr/bin/env python3
"""Dual-Artifact Exporter for MOSS-Image-Base Turbo.

Tier A: Unmerged Split-QKV + exact rank-3r block-diagonal Fused-QKV ComfyUI LoRAs (0% BF16 merge loss).
Tier B: Exact FP32 pre-merged W_star = W_0_fp32 + (alpha/r) * B_fp32 @ A_fp32 exported to
        error-compensated stochastically-rounded BF16 and/or native ComfyUI Regular-Hadamard ConvRot INT8.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any, Mapping

import torch
from safetensors.torch import load_file, save_file

from moss_turbo.lora_adapters import convert_split_to_fused_qkv_lora, parse_moss_lora_state_dict

_LAYER_PROJ_RE = re.compile(r"^((?:diffusion_model\.|transformer\.)?layers\.\d+)\.proj\.(q|k|v|qkv|o|ffn_up_gate|ffn_down)\.weight$")
_CONVROT_QUANT_BYTES_TEMPLATE = '{{"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": {group_size}}}'
_COMFY_ATTN_CONFIG_BYTES = b'{"attention": "comfy_kitchen_int8"}'


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def stochastic_round_bf16(x_fp32: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
    """Unbiased stochastic rounding from FP32 to BF16 (preserves sub-ULP weight deltas in expectation)."""
    x = x_fp32.contiguous().to(torch.float32)
    bits = x.view(torch.int32)
    rand = torch.randint(0, 1 << 16, bits.shape, device=x.device, dtype=torch.int32, generator=generator)
    # Only add stochastic carry to finite values
    finite = torch.isfinite(x)
    rounded = torch.where(finite, (bits + rand) & (~0xFFFF), bits)
    return rounded.view(torch.float32).to(torch.bfloat16)


def build_regular_hadamard(
    size: int = 256,
    *,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Build normalized Regular Hadamard matrix matching comfy_kitchen ConvRot (power-of-4 Kronecker of H_4)."""
    if size < 4 or (size & (size - 1)) != 0 or math.log(size, 4) % 1 != 0:
        raise ValueError(f"Regular Hadamard size must be a power of 4, got {size}")
    h4 = torch.tensor(
        [[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]],
        dtype=dtype,
        device=device,
    )
    h = h4
    while h.shape[0] < size:
        h = torch.kron(h, h4)
    return h / (size**0.5)


def quantize_int8_convrot_weight(
    weight_fp32: torch.Tensor,
    *,
    group_size: int = 256,
    hadamard: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Offline Regular-Hadamard ConvRot rotation followed by per-row symmetric INT8 quantization."""
    if weight_fp32.dim() != 2:
        raise ValueError(f"Expected 2D weight, got shape {tuple(weight_fp32.shape)}")
    out_f, in_f = weight_fp32.shape
    if in_f % group_size != 0:
        raise ValueError(f"in_features {in_f} not divisible by group_size {group_size}")
    w = weight_fp32.to(torch.float32)
    h = build_regular_hadamard(group_size, device=w.device, dtype=torch.float32) if hadamard is None else hadamard.to(device=w.device, dtype=torch.float32)
    w_rot = torch.matmul(w.reshape(out_f, in_f // group_size, group_size), h.T).reshape(out_f, in_f)
    abs_max = w_rot.abs().amax(dim=-1, keepdim=True)
    scale = (abs_max / 127.0).clamp(min=1e-30)
    q = (w_rot / scale).round().clamp(-128.0, 127.0).to(torch.int8)
    return q.contiguous(), scale.contiguous()


def _merge_single_weight(
    key: str,
    tensor: torch.Tensor,
    parsed: Mapping[str, tuple[torch.Tensor, torch.Tensor, float]],
    strength: float,
) -> tuple[torch.Tensor, int, float | None]:
    w = tensor.detach().float()
    stem = key.removesuffix(".weight")
    norm_stem = stem.removeprefix("diffusion_model.").removeprefix("transformer.")
    if key.endswith(".weight") and norm_stem in parsed:
        down, up, scale = parsed[norm_stem]
        delta = (up @ down) * (scale * strength)
        if delta.shape != w.shape:
            raise ValueError(f"Shape mismatch at {key}: base {w.shape} vs delta {delta.shape}")
        w_norm = float(w.norm().item())
        rel = float(delta.norm().item()) / w_norm if w_norm > 0 else None
        return w + delta, 1, rel
    if key.endswith(".proj.qkv.weight"):
        layer_prefix = norm_stem[:-4]  # layers.N.proj
        if all(f"{layer_prefix}.{p}" in parsed for p in ("q", "k", "v")):
            parts = []
            for p in ("q", "k", "v"):
                down, up, scale = parsed[f"{layer_prefix}.{p}"]
                parts.append((up @ down) * (scale * strength))
            delta = torch.cat(parts, dim=0)
            if delta.shape != w.shape:
                raise ValueError(f"Fused shape mismatch at {key}: base {w.shape} vs delta {delta.shape}")
            w_norm = float(w.norm().item())
            rel = float(delta.norm().item()) / w_norm if w_norm > 0 else None
            return w + delta, 3, rel
    return w, 0, None


def merge_lora_into_base_fp32(
    base_sd: Mapping[str, torch.Tensor],
    split_lora_sd: Mapping[str, torch.Tensor],
    *,
    strength: float = 1.0,
    output_dtype: str = "fp32",
    seed: int = 20261208,
) -> tuple[dict[str, torch.Tensor], dict[str, float]]:
    """Merge Split-QKV LoRA into Base DiT weights in exact FP32 before quantization or stochastic BF16 rounding."""
    parsed = parse_moss_lora_state_dict(split_lora_sd, device="cpu", dtype=torch.float32)
    gen = torch.Generator(device="cpu").manual_seed(seed)

    merged: dict[str, torch.Tensor] = {}
    applied = 0
    rel_deltas: list[float] = []

    for key, tensor in base_sd.items():
        w, n_app, rel = _merge_single_weight(key, tensor, parsed, strength)
        applied += n_app
        if rel is not None:
            rel_deltas.append(rel)

        if output_dtype == "fp32":
            merged[key] = w.contiguous()
        elif output_dtype == "bf16_stochastic":
            if n_app == 0:
                merged[key] = tensor.detach().contiguous()
            else:
                merged[key] = stochastic_round_bf16(w, generator=gen).contiguous()
        elif output_dtype == "bf16":
            if n_app == 0 and tensor.dtype == torch.float32:
                merged[key] = tensor.detach().contiguous()
            else:
                merged[key] = w.to(torch.bfloat16).contiguous()
        else:
            raise ValueError(f"Unsupported output_dtype: {output_dtype}")

    stats = {
        "applied_adapters": float(applied),
        "expected_adapters": float(len(parsed)),
        "mean_rel_delta_l2": sum(rel_deltas) / max(1, len(rel_deltas)),
    }
    if applied != len(parsed):
        raise RuntimeError(f"Incomplete merge: applied {applied} != parsed {len(parsed)}")
    return merged, stats


def export_int8_convrot_from_base(
    base_sd: Mapping[str, torch.Tensor],
    split_lora_sd: Mapping[str, torch.Tensor],
    *,
    strength: float = 1.0,
    group_size: int = 256,
    seed: int = 20261208,
    device: str = "cpu",
) -> tuple[dict[str, torch.Tensor], dict[str, float]]:
    """Merge Split-QKV LoRA into Base DiT in exact FP32, fuse Q/K/V, and quantize block projections to ComfyUI ConvRot INT8."""
    parsed = parse_moss_lora_state_dict(split_lora_sd, device="cpu", dtype=torch.float32)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    work_device = torch.device(device)
    hadamard = build_regular_hadamard(group_size, device=work_device, dtype=torch.float32)
    quant_cfg = torch.tensor(
        list(_CONVROT_QUANT_BYTES_TEMPLATE.format(group_size=group_size).encode("utf-8")),
        dtype=torch.uint8,
    )
    attn_cfg = torch.tensor(list(_COMFY_ATTN_CONFIG_BYTES), dtype=torch.uint8)

    out: dict[str, torch.Tensor] = {}
    pending_qkv: dict[str, dict[str, torch.Tensor]] = {}
    layer_prefixes: set[str] = set()
    applied = 0
    quantized_linears = 0
    rel_deltas: list[float] = []
    rel_quant_errs: list[float] = []

    def _store_quantized(stem: str, w_fp32: torch.Tensor) -> None:
        nonlocal quantized_linears
        w_dev = w_fp32.to(device=work_device, dtype=torch.float32)
        q, scale = quantize_int8_convrot_weight(w_dev, group_size=group_size, hadamard=hadamard)
        # Measure exact dequantization roundtrip error in rotated basis (orthogonal H preserves L2 norm)
        w_rot = torch.matmul(w_dev.reshape(w_dev.shape[0], w_dev.shape[1] // group_size, group_size), hadamard.T).reshape_as(w_dev)
        err = float((w_rot - q.float() * scale).norm().item()) / max(float(w_rot.norm().item()), 1e-12)
        rel_quant_errs.append(err)
        out[f"{stem}.weight"] = q.cpu().contiguous()
        out[f"{stem}.weight_scale"] = scale.cpu().contiguous()
        out[f"{stem}.comfy_quant"] = quant_cfg.clone()
        quantized_linears += 1

    for key, tensor in base_sd.items():
        w, n_app, rel = _merge_single_weight(key, tensor, parsed, strength)
        applied += n_app
        if rel is not None:
            rel_deltas.append(rel)

        m = _LAYER_PROJ_RE.match(key)
        if m:
            layer_prefix, proj_name = m.group(1), m.group(2)
            layer_prefixes.add(layer_prefix)
            if proj_name in ("q", "k", "v"):
                bucket = pending_qkv.setdefault(layer_prefix, {})
                bucket[proj_name] = w
                if len(bucket) == 3:
                    w_qkv = torch.cat([bucket["q"], bucket["k"], bucket["v"]], dim=0)
                    del pending_qkv[layer_prefix]
                    _store_quantized(f"{layer_prefix}.proj.qkv", w_qkv)
            else:
                _store_quantized(f"{layer_prefix}.proj.{proj_name}", w)
            continue

        if n_app == 0:
            out[key] = tensor.detach().contiguous()
        else:
            out[key] = stochastic_round_bf16(w, generator=gen).contiguous()

    if pending_qkv:
        raise RuntimeError(f"Incomplete split Q/K/V projections for layers: {sorted(pending_qkv)}")
    if applied != len(parsed):
        raise RuntimeError(f"Incomplete merge: applied {applied} != parsed {len(parsed)}")

    for layer_prefix in sorted(layer_prefixes):
        out[f"{layer_prefix}.comfy_attention.config"] = attn_cfg.clone()

    stats = {
        "applied_adapters": float(applied),
        "expected_adapters": float(len(parsed)),
        "quantized_linears": float(quantized_linears),
        "mean_rel_delta_l2": sum(rel_deltas) / max(1, len(rel_deltas)),
        "mean_rel_quant_err": sum(rel_quant_errs) / max(1, len(rel_quant_errs)),
        "max_rel_quant_err": max(rel_quant_errs) if rel_quant_errs else 0.0,
    }
    return out, stats


def main() -> None:
    ap = argparse.ArgumentParser(description="Export Tier-A dual LoRAs and Tier-B FP32-merged MOSS Turbo weights")
    ap.add_argument("--split-lora", required=True, help="Trained Split-QKV EMA safetensors")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--stem", default="moss_base_turbo_v1")
    ap.add_argument("--base-unet", default="", help="Optional base DiT safetensors for Tier-B FP32 pre-merge")
    ap.add_argument(
        "--tier-b-dtype",
        choices=("fp32", "bf16_stochastic", "bf16", "int8_convrot", "both"),
        default="bf16_stochastic",
        help="Tier-B export format ('both' exports bf16_stochastic AND int8_convrot sequentially to cap RAM)",
    )
    ap.add_argument("--convrot-groupsize", type=int, default=256)
    ap.add_argument("--device", default="auto", help="Compute device for ConvRot INT8 quantization (auto|cpu|cuda)")
    ap.add_argument("--strength", type=float, default=1.0)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    split_sd = load_file(args.split_lora, device="cpu")
    fused_sd = convert_split_to_fused_qkv_lora(split_sd)

    p_split = out_dir / f"{args.stem}_split_qkv.safetensors"
    p_fused = out_dir / f"{args.stem}_comfy_fused_qkv.safetensors"
    save_file(split_sd, str(p_split))
    save_file(fused_sd, str(p_fused))
    receipt: dict[str, Any] = {
        "tier_a_split": {"file": p_split.name, "sha256": sha256_file(p_split), "bytes": p_split.stat().st_size},
        "tier_a_fused": {"file": p_fused.name, "sha256": sha256_file(p_fused), "bytes": p_fused.stat().st_size},
    }

    if args.base_unet:
        base_sd = load_file(args.base_unet, device="cpu")
        formats = ("bf16_stochastic", "int8_convrot") if args.tier_b_dtype == "both" else (args.tier_b_dtype,)
        work_device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device

        for fmt in formats:
            if fmt == "int8_convrot":
                quant_sd, stats = export_int8_convrot_from_base(
                    base_sd,
                    split_sd,
                    strength=args.strength,
                    group_size=args.convrot_groupsize,
                    device=work_device,
                )
                p_out = out_dir / f"{args.stem}_int8_convrot.safetensors"
                save_file(quant_sd, str(p_out))
                del quant_sd
                receipt["tier_b_int8_convrot"] = {
                    "file": p_out.name,
                    "sha256": sha256_file(p_out),
                    "bytes": p_out.stat().st_size,
                    "convrot_groupsize": args.convrot_groupsize,
                    **stats,
                }
            else:
                merged, stats = merge_lora_into_base_fp32(
                    base_sd, split_sd, strength=args.strength, output_dtype=fmt
                )
                p_out = out_dir / f"{args.stem}_{fmt}.safetensors"
                save_file(merged, str(p_out))
                del merged
                key_name = "tier_b_merged" if len(formats) == 1 else f"tier_b_{fmt}"
                receipt[key_name] = {
                    "file": p_out.name,
                    "sha256": sha256_file(p_out),
                    "bytes": p_out.stat().st_size,
                    **stats,
                }

    (out_dir / "SHA256SUMS.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
