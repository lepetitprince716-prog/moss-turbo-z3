"""Shared-backbone Dual-LoRA (Student + Endpoint Critic) + Symmetric Style-LoRA-Dropout + QKV converters."""
from __future__ import annotations

import math
import re
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Iterator, Mapping, Optional, Sequence

import torch
from safetensors.torch import load_file, save_file
from torch import Tensor, nn

BLOCK_PROJ_NAMES = ("q", "k", "v", "o", "ffn_up_gate", "ffn_down")
TIME_MOD_NAMES = (
    "time_embedding.0",
    "time_embedding.2",
    "shared_block_modulation",
    "video_head_modulation",
)

_LORA_KEY_RE = re.compile(
    r"^(?:diffusion_model\.|transformer\.|base_model\.model\.)?"
    r"(layers\.\d+\.proj\.(?:q|k|v|o|qkv|ffn_up_gate|ffn_down)"
    r"|time_embedding\.[02]|shared_block_modulation|video_head_modulation)"
    r"\.(lora_down\.weight|lora_up\.weight|lora_A(?:\.default)?\.weight|lora_B(?:\.default)?\.weight|alpha)$"
)


@dataclass(frozen=True)
class ActiveStyleSlice:
    """Frozen external Base Style-LoRA term applied symmetrically across Teacher, Student, and Critic."""

    down: Tensor  # [r_s, in_features]
    up: Tensor    # [out_features, r_s]
    scale: float
    rank_mask: Optional[Tensor] = None  # [r_s] rescaled Bernoulli mask (shared across all 3 branches)


class DualAdapterLinear(nn.Module):
    """Wraps one frozen BF16 base Linear with FP32 Student LoRA, FP32 Critic LoRA, and symmetric Style residuals."""

    def __init__(
        self,
        base: nn.Linear,
        module_name: str,
        student_rank: int,
        critic_rank: int,
        student_alpha: Optional[float] = None,
        critic_alpha: Optional[float] = None,
    ) -> None:
        super().__init__()
        self.base = base
        self.module_name = module_name
        for p in self.base.parameters():
            p.requires_grad_(False)

        in_f, out_f = base.in_features, base.out_features
        self.student_rank = int(student_rank)
        self.critic_rank = int(critic_rank)
        self.student_alpha = float(student_rank if student_alpha is None else student_alpha)
        self.critic_alpha = float(critic_rank if critic_alpha is None else critic_alpha)

        self.student_down = nn.Linear(in_f, self.student_rank, bias=False, dtype=torch.float32)
        self.student_up = nn.Linear(self.student_rank, out_f, bias=False, dtype=torch.float32)
        nn.init.kaiming_uniform_(self.student_down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.student_up.weight)

        self.critic_down = nn.Linear(in_f, self.critic_rank, bias=False, dtype=torch.float32)
        self.critic_up = nn.Linear(self.critic_rank, out_f, bias=False, dtype=torch.float32)
        nn.init.kaiming_uniform_(self.critic_down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.critic_up.weight)

        self.mode: str = "student"  # "teacher" | "student" | "critic"
        self.active_styles: tuple[ActiveStyleSlice, ...] = ()

    @property
    def weight(self) -> Tensor:
        return self.base.weight

    @property
    def bias(self) -> Optional[Tensor]:
        return self.base.bias

    def student_scale(self) -> float:
        return self.student_alpha / float(self.student_rank)

    def critic_scale(self) -> float:
        return self.critic_alpha / float(self.critic_rank)

    def frobenius_delta_sq(self) -> Tensor:
        """Exact ||s * B @ A||_F^2 = s^2 * tr((B^T B)(A A^T)) without materializing [out, in]."""
        s = self.student_scale()
        a = self.student_down.weight  # [r, in]
        b = self.student_up.weight    # [out, r]
        btb = b.transpose(0, 1) @ b   # [r, r]
        aat = a @ a.transpose(0, 1)   # [r, r]
        return (s * s) * (btb * aat).sum()

    def forward(self, x: Tensor) -> Tensor:
        out = self.base(x)
        if not self.active_styles and self.mode == "teacher":
            return out

        # Run adapter matmuls in activation dtype (BF16 Tensor Cores on GPU, FP32 on CPU) while keeping FP32 master weights.
        dt = x.dtype
        delta = None

        if self.active_styles:
            for st in self.active_styles:
                sd = st.down if st.down.dtype == dt else st.down.to(dt)
                su = st.up if st.up.dtype == dt else st.up.to(dt)
                h = torch.nn.functional.linear(x, sd)
                if st.rank_mask is not None:
                    rm = st.rank_mask if st.rank_mask.dtype == dt else st.rank_mask.to(dt)
                    h = h * rm
                term = torch.nn.functional.linear(h, su) * st.scale
                delta = term if delta is None else (delta + term)

        if self.mode == "student":
            wd = self.student_down.weight if self.student_down.weight.dtype == dt else self.student_down.weight.to(dt)
            wu = self.student_up.weight if self.student_up.weight.dtype == dt else self.student_up.weight.to(dt)
            stu = torch.nn.functional.linear(torch.nn.functional.linear(x, wd), wu) * self.student_scale()
            delta = stu if delta is None else (delta + stu)
        elif self.mode == "critic":
            wd = self.critic_down.weight if self.critic_down.weight.dtype == dt else self.critic_down.weight.to(dt)
            wu = self.critic_up.weight if self.critic_up.weight.dtype == dt else self.critic_up.weight.to(dt)
            cri = torch.nn.functional.linear(torch.nn.functional.linear(x, wd), wu) * self.critic_scale()
            delta = cri if delta is None else (delta + cri)
        elif self.mode != "teacher":
            raise ValueError(f"Unknown DualAdapterLinear mode: {self.mode!r}")

        return out if delta is None else (out + delta.to(out.dtype))


def wrap_moss_transformer(
    transformer: nn.Module,
    *,
    block_student_rank: int = 256,
    mod_student_rank: int = 64,
    block_critic_rank: int = 128,
    mod_critic_rank: int = 64,
    adapt_time_mod: bool = True,
) -> dict[str, DualAdapterLinear]:
    """Wrap all 252 block linears + optional 4 time/modulation linears in-place."""
    for p in transformer.parameters():
        p.requires_grad_(False)

    adapters: dict[str, DualAdapterLinear] = {}
    for i, layer in enumerate(transformer.layers):
        for proj_name in BLOCK_PROJ_NAMES:
            key = f"layers.{i}.proj.{proj_name}"
            base = layer.proj[proj_name]
            if not isinstance(base, nn.Linear):
                raise TypeError(f"Expected nn.Linear at {key}, got {type(base)}")
            wrapped = DualAdapterLinear(
                base=base,
                module_name=key,
                student_rank=block_student_rank,
                critic_rank=block_critic_rank,
            )
            layer.proj[proj_name] = wrapped
            adapters[key] = wrapped

    if adapt_time_mod:
        targets: list[tuple[str, nn.Module, str | int]] = [
            ("time_embedding.0", transformer.time_embedding, 0),
            ("time_embedding.2", transformer.time_embedding, 2),
            ("shared_block_modulation", transformer, "shared_block_modulation"),
            ("video_head_modulation", transformer, "video_head_modulation"),
        ]
        for key, parent, attr in targets:
            base = parent[attr] if isinstance(attr, int) else getattr(parent, attr)
            if not isinstance(base, nn.Linear):
                raise TypeError(f"Expected nn.Linear at {key}, got {type(base)}")
            wrapped = DualAdapterLinear(
                base=base,
                module_name=key,
                student_rank=mod_student_rank,
                critic_rank=mod_critic_rank,
            )
            if isinstance(attr, int):
                parent[attr] = wrapped
            else:
                setattr(parent, attr, wrapped)
            adapters[key] = wrapped

    return adapters


@contextmanager
def adapter_mode(adapters: Mapping[str, DualAdapterLinear], mode: str) -> Iterator[None]:
    """Switch all wrapped modules atomically between 'teacher', 'student', and 'critic'."""
    prev = {k: m.mode for k, m in adapters.items()}
    try:
        for m in adapters.values():
            m.mode = mode
        yield
    finally:
        for k, m in adapters.items():
            m.mode = prev[k]


def student_parameters(adapters: Mapping[str, DualAdapterLinear]) -> list[nn.Parameter]:
    params: list[nn.Parameter] = []
    for k in sorted(adapters):
        m = adapters[k]
        params.extend([m.student_down.weight, m.student_up.weight])
    return params


def critic_parameters(adapters: Mapping[str, DualAdapterLinear]) -> list[nn.Parameter]:
    params: list[nn.Parameter] = []
    for k in sorted(adapters):
        m = adapters[k]
        params.extend([m.critic_down.weight, m.critic_up.weight])
    return params


def student_frobenius_penalty(adapters: Mapping[str, DualAdapterLinear]) -> Tensor:
    """Mean per-layer squared Frobenius norm of Student LoRA deltas."""
    total: Optional[Tensor] = None
    for m in adapters.values():
        val = m.frobenius_delta_sq()
        total = val if total is None else (total + val)
    assert total is not None
    return total / float(len(adapters))


def parse_moss_lora_state_dict(
    raw_sd: Mapping[str, Tensor],
    *,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.bfloat16,
) -> dict[str, tuple[Tensor, Tensor, float]]:
    """Parse Split-QKV or Fused-QKV MOSS LoRA into canonical split keys -> ``(down, up, alpha_over_r)``.

    Any fused ``layers.N.proj.qkv`` adapter is losslessly split into ``proj.q``, ``proj.k``, ``proj.v``
    by slicing ``up`` along output dimension 0 into three equal blocks while sharing ``down``.
    """
    grouped: dict[str, dict[str, Tensor]] = {}
    for k, v in raw_sd.items():
        m = _LORA_KEY_RE.fullmatch(k)
        if not m:
            continue
        stem, part = m.groups()
        slot = "down" if part.startswith(("lora_down", "lora_A")) else ("up" if part.startswith(("lora_up", "lora_B")) else "alpha")
        grouped.setdefault(stem, {})[slot] = v

    out: dict[str, tuple[Tensor, Tensor, float]] = {}
    for stem, d in grouped.items():
        if "down" not in d or "up" not in d:
            raise ValueError(f"Incomplete LoRA pair for {stem}")
        down = d["down"].detach().to(device=device, dtype=dtype).requires_grad_(False)
        up = d["up"].detach().to(device=device, dtype=dtype).requires_grad_(False)
        rank = int(down.shape[0])
        alpha = float(d["alpha"].item()) if "alpha" in d else float(rank)
        scale = alpha / float(rank)
        if stem.endswith(".proj.qkv"):
            prefix = stem[:-4]  # layers.N.proj
            if up.shape[0] % 3 != 0:
                raise ValueError(f"Fused qkv up shape {up.shape} not divisible by 3")
            u_q, u_k, u_v = up.chunk(3, dim=0)
            out[f"{prefix}.q"] = (down, u_q.contiguous(), scale)
            out[f"{prefix}.k"] = (down, u_k.contiguous(), scale)
            out[f"{prefix}.v"] = (down, u_v.contiguous(), scale)
        else:
            out[stem] = (down, up, scale)
    return out


class StyleLoRABank:
    """Holds frozen Train Style-LoRAs on GPU and applies symmetric Style-LoRA-Dropout per cycle."""

    def __init__(
        self,
        style_specs: Sequence[tuple[str, str | Path]],
        *,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        self.names: list[str] = []
        self.weights: list[dict[str, tuple[Tensor, Tensor, float]]] = []
        for name, path in style_specs:
            sd = load_file(str(path), device="cpu")
            parsed = parse_moss_lora_state_dict(sd, device=device, dtype=dtype)
            if not parsed:
                raise ValueError(f"Style LoRA {name} ({path}) yielded 0 MOSS keys")
            self.names.append(name)
            self.weights.append(parsed)
        self.device = torch.device(device)

    def clear(self, adapters: Mapping[str, DualAdapterLinear]) -> None:
        for m in adapters.values():
            m.active_styles = ()

    def attach_cycle_style(
        self,
        adapters: Mapping[str, DualAdapterLinear],
        rng: torch.Generator,
        *,
        bare_prob: float = 0.50,
        pair_prob: float = 0.15,
        rank_keep_prob: float = 0.85,
        single_strength_range: tuple[float, float] = (0.75, 1.15),
        pair_sum_range: tuple[float, float] = (0.80, 1.10),
    ) -> dict[str, object]:
        """Attach either bare (50%), single rank-masked style (35%), or convex pair (15%) symmetrically."""
        self.clear(adapters)
        n = len(self.weights)
        if n == 0:
            return {"mode": "bare", "styles": []}

        u = float(torch.rand((), generator=rng).item())
        if u < bare_prob:
            return {"mode": "bare", "styles": []}

        chosen: list[tuple[int, float]] = []
        if u >= 1.0 - pair_prob and n >= 2:
            perm = torch.randperm(n, generator=rng).tolist()
            i, j = perm[0], perm[1]
            total_s = pair_sum_range[0] + (pair_sum_range[1] - pair_sum_range[0]) * float(torch.rand((), generator=rng).item())
            w = 0.25 + 0.50 * float(torch.rand((), generator=rng).item())
            chosen = [(i, total_s * w), (j, total_s * (1.0 - w))]
            mode = "pair"
        else:
            i = int(torch.randint(0, n, (1,), generator=rng).item())
            s = single_strength_range[0] + (single_strength_range[1] - single_strength_range[0]) * float(torch.rand((), generator=rng).item())
            chosen = [(i, s)]
            mode = "single"

        # Generate shared rank masks per (style_idx, module_key) so Teacher, Student, and Critic see exact same W_eff.
        for mod_key, mod in adapters.items():
            slices: list[ActiveStyleSlice] = []
            for idx, strength in chosen:
                entry = self.weights[idx].get(mod_key)
                if entry is None:
                    continue
                down, up, base_scale = entry
                rmask: Optional[Tensor] = None
                if 0.0 < rank_keep_prob < 1.0:
                    r = down.shape[0]
                    mask = (torch.rand((r,), generator=rng) < rank_keep_prob).to(torch.float32)
                    if mask.sum() == 0:
                        mask[0] = 1.0
                    rmask = (mask / float(rank_keep_prob)).to(device=self.device, dtype=down.dtype)
                slices.append(ActiveStyleSlice(down=down, up=up, scale=base_scale * strength, rank_mask=rmask))
            mod.active_styles = tuple(slices)

        return {
            "mode": mode,
            "styles": [(self.names[idx], round(strength, 4)) for idx, strength in chosen],
        }


class StudentEMA:
    """FP32 Exponential Moving Average for Student LoRA weights (fixed decay or Karras power-EMA)."""

    def __init__(
        self,
        adapters: Mapping[str, DualAdapterLinear],
        *,
        decay: float = 0.9985,
        karras_gamma: Optional[float] = None,
    ) -> None:
        self.decay = float(decay)
        self.karras_gamma = karras_gamma
        self.updates: int = 0
        self.shadow: dict[str, tuple[Tensor, Tensor]] = {
            k: (m.student_down.weight.detach().float().clone(), m.student_up.weight.detach().float().clone())
            for k, m in sorted(adapters.items())
        }

    @torch.no_grad()
    def update(self, adapters: Mapping[str, DualAdapterLinear]) -> float:
        self.updates += 1
        if self.karras_gamma is not None:
            beta = (1.0 - 1.0 / float(self.updates)) ** (self.karras_gamma + 1.0)
            beta = min(self.decay, max(0.0, beta))
        else:
            beta = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        for k, (sd, su) in self.shadow.items():
            m = adapters[k]
            sd.mul_(beta).add_(m.student_down.weight.detach().float(), alpha=1.0 - beta)
            su.mul_(beta).add_(m.student_up.weight.detach().float(), alpha=1.0 - beta)
        return beta

    def state_dict(self) -> dict[str, object]:
        return {
            "decay": self.decay,
            "karras_gamma": self.karras_gamma,
            "updates": self.updates,
            "shadow": {k: (d.cpu(), u.cpu()) for k, (d, u) in self.shadow.items()},
        }

    def load_state_dict(self, state: Mapping[str, object], device: torch.device | str) -> None:
        self.decay = float(state["decay"])  # type: ignore[arg-type]
        self.karras_gamma = state.get("karras_gamma")  # type: ignore[assignment]
        self.updates = int(state["updates"])  # type: ignore[arg-type]
        raw_shadow = state["shadow"]
        assert isinstance(raw_shadow, Mapping)
        self.shadow = {
            k: (d.to(device=device, dtype=torch.float32).clone(), u.to(device=device, dtype=torch.float32).clone())
            for k, (d, u) in raw_shadow.items()
        }


def extract_student_split_state_dict(
    adapters: Mapping[str, DualAdapterLinear],
    *,
    ema: Optional[StudentEMA] = None,
    dtype: torch.dtype = torch.bfloat16,
    prefix: str = "diffusion_model.",
) -> dict[str, Tensor]:
    """Export Student (or EMA) LoRA weights in canonical Split-QKV safetensors format."""
    sd: dict[str, Tensor] = {}
    for k in sorted(adapters):
        m = adapters[k]
        if ema is not None:
            down, up = ema.shadow[k]
        else:
            down, up = m.student_down.weight.detach(), m.student_up.weight.detach()
        stem = f"{prefix}{k}"
        sd[f"{stem}.lora_down.weight"] = down.to(device="cpu", dtype=dtype).contiguous()
        sd[f"{stem}.lora_up.weight"] = up.to(device="cpu", dtype=dtype).contiguous()
        sd[f"{stem}.alpha"] = torch.tensor(m.student_alpha, dtype=torch.float32)
    return sd


def convert_split_to_fused_qkv_lora(
    split_sd: Mapping[str, Tensor],
    *,
    prefix: str = "diffusion_model.",
) -> dict[str, Tensor]:
    """Losslessly pack Split-QKV (proj.q, proj.k, proj.v) into exact rank-3r block-diagonal proj.qkv.

    Guarantees ``(alpha_qkv / (3r)) * B_qkv @ A_qkv == [s_q*B_q@A_q; s_k*B_k@A_k; s_v*B_v@A_v]`` bit-for-bit.
    """
    out: dict[str, Tensor] = {}
    qkv_groups: dict[str, dict[str, tuple[Tensor, Tensor, float]]] = {}
    consumed: set[str] = set()

    qkv_re = re.compile(rf"^{re.escape(prefix)}(layers\.\d+\.proj)\.(q|k|v)\.(lora_down\.weight|lora_up\.weight|alpha)$")
    tmp: dict[tuple[str, str], dict[str, Tensor]] = {}
    for k, v in split_sd.items():
        m = qkv_re.fullmatch(k)
        if m:
            layer_proj, part, suffix = m.groups()
            tmp.setdefault((layer_proj, part), {})[suffix] = v
            consumed.add(k)

    for (layer_proj, part), d in tmp.items():
        down = d["lora_down.weight"]
        up = d["lora_up.weight"]
        alpha = float(d["alpha"].item()) if "alpha" in d else float(down.shape[0])
        qkv_groups.setdefault(layer_proj, {})[part] = (down, up, alpha)

    for layer_proj, parts in sorted(qkv_groups.items()):
        if set(parts.keys()) != {"q", "k", "v"}:
            raise ValueError(f"Incomplete q/k/v triplet at {layer_proj}: {sorted(parts.keys())}")
        dq, uq, aq = parts["q"]
        dk, uk, ak = parts["k"]
        dv, uv, av = parts["v"]
        dtype = dq.dtype

        rq, rk, rv = dq.shape[0], dk.shape[0], dv.shape[0]
        sq, sk, sv = aq / float(rq), ak / float(rk), av / float(rv)
        r_total = rq + rk + rv
        dim_out = uq.shape[0] + uk.shape[0] + uv.shape[0]

        a_qkv = torch.cat([dq, dk, dv], dim=0).contiguous()  # [3r, in]
        b_qkv = torch.zeros((dim_out, r_total), dtype=torch.float32)
        b_qkv[0 : uq.shape[0], 0:rq] = uq.float() * sq
        b_qkv[uq.shape[0] : uq.shape[0] + uk.shape[0], rq : rq + rk] = uk.float() * sk
        b_qkv[uq.shape[0] + uk.shape[0] :, rq + rk :] = uv.float() * sv

        stem = f"{prefix}{layer_proj}.qkv"
        out[f"{stem}.lora_down.weight"] = a_qkv.to(dtype).contiguous()
        out[f"{stem}.lora_up.weight"] = b_qkv.to(dtype).contiguous()
        out[f"{stem}.alpha"] = torch.tensor(float(r_total), dtype=torch.float32)

    for k, v in split_sd.items():
        if k not in consumed:
            out[k] = v.contiguous()
    return out


def save_dual_lora_artifacts(
    adapters: Mapping[str, DualAdapterLinear],
    out_dir: str | Path,
    stem: str,
    *,
    ema: Optional[StudentEMA] = None,
    dtype: torch.dtype = torch.bfloat16,
) -> tuple[Path, Path]:
    """Save both Split-QKV and exact rank-3r Fused-QKV ComfyUI safetensors."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    split_sd = extract_student_split_state_dict(adapters, ema=ema, dtype=dtype)
    fused_sd = convert_split_to_fused_qkv_lora(split_sd)
    p_split = out_path / f"{stem}_split_qkv.safetensors"
    p_fused = out_path / f"{stem}_comfy_fused_qkv.safetensors"
    save_file(split_sd, str(p_split))
    save_file(fused_sd, str(p_fused))
    return p_split, p_fused
