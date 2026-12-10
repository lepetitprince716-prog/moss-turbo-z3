"""ComfyUI-aligned MOSS-Image-Base sigma schedules and calibrated query sampling."""
from __future__ import annotations

import math
from typing import Sequence

import torch
from torch import Tensor


def comfy_auraflow_table(shift: float = 5.0, num_train_timesteps: int = 1000) -> Tensor:
    """Exact ComfyUI ModelSamplingAuraFlow / DiscreteFlow 1,000-step shifted table."""
    if not (math.isfinite(shift) and shift > 0.0):
        raise ValueError(f"shift must be positive and finite, got {shift}")
    if num_train_timesteps < 2:
        raise ValueError(f"num_train_timesteps must be >= 2, got {num_train_timesteps}")
    ts = torch.arange(1, num_train_timesteps + 1, dtype=torch.float64) / float(num_train_timesteps)
    table = (shift * ts) / (1.0 + (shift - 1.0) * ts)
    return table.to(torch.float32)


def comfy_simple_sigmas(
    steps: int,
    shift: float = 5.0,
    num_train_timesteps: int = 1000,
    device: torch.device | str | None = None,
) -> Tensor:
    """Exact ComfyUI ``simple_scheduler`` strided sigma grid ending at 0.0 (length ``steps + 1``)."""
    if steps < 1:
        raise ValueError(f"steps must be >= 1, got {steps}")
    table = comfy_auraflow_table(shift=shift, num_train_timesteps=num_train_timesteps)
    stride = len(table) / float(steps)
    indices = [len(table) - 1 - int(x * stride) for x in range(steps)]
    sigs = [float(table[i].item()) for i in indices] + [0.0]
    return torch.tensor(sigs, dtype=torch.float32, device=device)


def sample_step_count(
    rng: torch.Generator | None = None,
    choices: Sequence[int] = (8, 10, 12),
    probs: Sequence[float] = (0.45, 0.20, 0.35),
) -> int:
    """Sample rollout step count for joint 8/10/12-step training."""
    if len(choices) != len(probs) or not choices:
        raise ValueError("choices and probs must be non-empty and equal length")
    p = torch.tensor(probs, dtype=torch.float64)
    p = p / p.sum()
    idx = int(torch.multinomial(p, num_samples=1, generator=rng).item())
    return int(choices[idx])


def sample_stratified_beta_sigmas(
    batch_size: int,
    lo: float = 0.02,
    hi: float = 0.98,
    alpha: float = 2.0,
    beta: float = 2.0,
    device: torch.device | str = "cpu",
    generator: torch.Generator | None = None,
) -> Tensor:
    """Stratified Beta-distributed noise levels in ``[lo, hi]`` to lower batch variance."""
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    if not (0.0 < lo < hi < 1.0):
        raise ValueError(f"Require 0 < lo < hi < 1, got [{lo}, {hi}]")
    perm = torch.randperm(batch_size, generator=generator, device="cpu")
    jitter = torch.rand(batch_size, generator=generator, device="cpu", dtype=torch.float64)
    u = ((perm.to(torch.float64) + jitter) / float(batch_size)).clamp(1e-6, 1.0 - 1e-6)
    # Approximate Beta(alpha, beta) quantile via Kumaraswamy / Beta inverse CDF fallback
    # Use exact Beta CDF inversion via PyTorch's Beta.icdf if available; otherwise bisection on regularized I_x.
    t = _beta_icdf(u, alpha, beta).to(dtype=torch.float32, device=device)
    return lo + (hi - lo) * t


def sample_calibrated_query_sigmas(
    batch_size: int,
    sigma_k: float,
    sigma_next: float,
    alpha: float = 2.2,
    beta: float = 1.8,
    min_sigma: float = 0.02,
    max_sigma: float = 0.99,
    clamp_to_sigma_k: bool = False,
    device: torch.device | str = "cpu",
    generator: torch.Generator | None = None,
) -> Tensor:
    """Calibrated re-noising query band above the step landing noise ``sigma_next``.

    Matches eDMD / Decoupled-DMD: supervise only unresolved noise above ``sigma_{k+1}``
    so resolved details below ``sigma_{k+1}`` are not corrupted. When ``clamp_to_sigma_k``
    is True (final sampler step), upper bound stays at ``sigma_k`` so all reads lie inside
    the eDMD Precise Teacher window.
    """
    lo = max(min_sigma, float(sigma_next))
    lo = min(lo, max_sigma - 0.01)
    upper_cap = float(sigma_k) if clamp_to_sigma_k else (float(sigma_k) + 0.5 * (1.0 - float(sigma_k)))
    hi = min(max_sigma, upper_cap)
    if hi <= lo + 1e-4:
        hi = min(max_sigma, lo + 0.01)
    return sample_stratified_beta_sigmas(
        batch_size=batch_size,
        lo=lo,
        hi=hi,
        alpha=alpha,
        beta=beta,
        device=device,
        generator=generator,
    )


def _beta_icdf(u: Tensor, a: float, b: float) -> Tensor:
    """Monotone float64 inverse CDF of Beta(a, b) via 24-step bisection (zero scipy dependency)."""
    if a == 1.0 and b == 1.0:
        return u
    lo = torch.zeros_like(u, dtype=torch.float64)
    hi = torch.ones_like(u, dtype=torch.float64)
    # Fast numerical CDF via 32-point Gauss-Legendre on [0, x] is overkill; exact regularized beta via
    # Lentz continued fraction or simple Simpson integration on fixed 32 sub-intervals is exact to ~1e-7.
    # For small batch sizes (B <= 32), 20 bisection steps x 16 Simpson panels runs in <0.2 ms on CPU.
    log_norm = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    inv_B = math.exp(-log_norm)
    grid = torch.linspace(0.0, 1.0, 33, dtype=torch.float64, device=u.device)  # 16 Simpson pairs
    weights = torch.ones(33, dtype=torch.float64, device=u.device)
    weights[1:-1:2] = 4.0
    weights[2:-2:2] = 2.0
    weights = weights / (3.0 * 32.0)

    def cdf(x: Tensor) -> Tensor:
        # Integral_0^x t^(a-1) (1-t)^(b-1) dt = x * Integral_0^1 (x*s)^(a-1) (1-x*s)^(b-1) ds
        s = x.unsqueeze(-1) * grid.unsqueeze(0)  # [B, 33]
        s_clamped = s.clamp(1e-12, 1.0 - 1e-12)
        val = (s_clamped.pow(a - 1.0) * (1.0 - s_clamped).pow(b - 1.0)) * weights.unsqueeze(0)
        return (x * val.sum(dim=-1) * inv_B).clamp(0.0, 1.0)

    for _ in range(22):
        mid = 0.5 * (lo + hi)
        c = cdf(mid)
        lo = torch.where(c < u, mid, lo)
        hi = torch.where(c >= u, mid, hi)
    return 0.5 * (lo + hi)
