"""Core distillation objectives: eDMD-PT, PDMD, SAP-DMD, and optional anchors.

Primary sources verified:
- eDMD Precise Teacher (Westlake-AGI-Lab/eDMD, arXiv:2611.17194): final-step 4-node guided walk.
- PDMD (ZeamoxWang/pdmd, arXiv:2609.35768, Eq. 4): orthogonal critic-error projection.
- SAP-DMD (arXiv:2609.29116, Eqs. 10-13): 2D FFT channel-wise log-amplitude k-sigma clamp.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import torch
import torch.nn.functional as F
from torch import Tensor

VelocityFn = Callable[[Tensor, Tensor], Tensor]


@dataclass(frozen=True)
class PreciseTeacherConfig:
    """eDMD Precise Teacher walk active strictly on the final sampler step (index == N - 1)."""

    nodes: int = 4
    window_lo_frac: float = 0.0
    window_hi_frac: float = 1.0
    weight: float = 1.0


def endpoint_from_velocity(latents: Tensor, velocity: Tensor, sigma: Tensor | float) -> Tensor:
    """Rectified-Flow clean endpoint x0 = x_sigma - sigma * v (computed in FP32)."""
    s = _broadcast_sigma(sigma, latents)
    return latents.float() - s * velocity.float()


def renoise_linear(clean: Tensor, noise: Tensor, sigma: Tensor | float) -> Tensor:
    """Forward linear interpolation x_sigma = (1 - sigma) * x0 + sigma * eps."""
    if clean.shape != noise.shape:
        raise ValueError(f"clean {clean.shape} and noise {noise.shape} shapes differ")
    s = _broadcast_sigma(sigma, clean)
    return (1.0 - s) * clean.float() + s * noise.float()


def critic_flow_loss(velocity_pred: Tensor, clean_endpoint: Tensor, noise: Tensor, clamp_max: float = 5.0) -> Tensor:
    """Endpoint Fake-Score Critic flow-matching MSE on detached final student endpoints."""
    target = noise.detach().float() - clean_endpoint.detach().float()
    loss = F.mse_loss(velocity_pred.float(), target)
    return loss.clamp(0.0, clamp_max) if clamp_max > 0 else loss


def precise_teacher_walk_grid(t: Tensor, nodes: int) -> Tensor:
    """``[nodes + 1, B]`` FP32 grid: ``t * linspace(1, 1/nodes, nodes)`` then exact ``0.0``."""
    if nodes < 1:
        raise ValueError("nodes must be >= 1")
    t = t.detach().float().reshape(-1)
    if (t <= 0.0).any() or (t > 1.0).any():
        raise ValueError("query sigmas must lie in (0, 1]")
    scales = torch.linspace(1.0, 1.0 / nodes, steps=nodes, device=t.device, dtype=torch.float32)
    grid = torch.cat([scales.unsqueeze(1) * t.unsqueeze(0), torch.zeros_like(t).unsqueeze(0)], dim=0)
    grid[0] = t
    grid[-1] = 0.0
    return grid


@torch.no_grad()
def precise_teacher_walk(guided_fn: VelocityFn, x_t: Tensor, t: Tensor, nodes: int = 4) -> tuple[Tensor, Tensor, Tensor]:
    """K-node guided Euler walk from ``(x_t, t)`` to ``0``; returns ``(v_bar, v_first, end_x0)``.

    Matches Westlake-AGI-Lab/eDMD ``edmd/algo/precise_teacher.py``:
    ``x_t - t * v_bar == end_x0`` identically.
    """
    grid = precise_teacher_walk_grid(t, nodes=nodes)
    span = grid[0] - grid[-1]  # == t
    shape = (x_t.shape[0],) + (1,) * (x_t.ndim - 1)
    x = x_t.float()
    weighted = torch.zeros_like(x)
    v_first: Optional[Tensor] = None
    for j in range(nodes):
        t_curr = grid[j]
        t_next = grid[j + 1]
        v = guided_fn(x.to(x_t.dtype), t_curr).float()
        if v_first is None:
            v_first = v
        dt = (t_curr - t_next).reshape(shape)
        weighted = weighted + (dt / span.reshape(shape)) * v
        x = x - dt * v
    assert v_first is not None
    return weighted, v_first, x


def precise_teacher_window_mask(
    query_t: Tensor,
    step_index: int,
    num_steps: int,
    sigma_grid: Tensor,
    cfg: PreciseTeacherConfig,
) -> Tensor:
    """Strictly active only on the final rollout step ``step_index == num_steps - 1``."""
    t = query_t.detach().float().reshape(-1)
    if step_index != num_steps - 1:
        return torch.zeros(t.shape, dtype=torch.bool, device=t.device)
    last_sigma = float(sigma_grid[num_steps - 1].item())
    lo = cfg.window_lo_frac * last_sigma
    hi = cfg.window_hi_frac * last_sigma
    return (t >= lo) & (t <= hi)


def pdmd_project(direction: Tensor, residual: Tensor, eps: float = 1e-8) -> tuple[Tensor, float]:
    """Eq. 4 of PDMD (arXiv:2609.35768): remove component of ``direction`` parallel to ``residual``.

    Returns ``(projected_direction, removed_norm_fraction)``.
    """
    if direction.shape != residual.shape or direction.ndim < 2:
        raise ValueError("Expected equal shapes [batch, ...]")
    d = direction.float()
    r = residual.detach().float()
    dims = tuple(range(1, d.ndim))
    rr = r.square().sum(dim=dims, keepdim=True)
    dr = (d * r).sum(dim=dims, keepdim=True)
    proj = (dr / (rr + eps)) * r
    d_perp = d - proj
    d_norm = d.square().sum(dim=dims).sqrt().clamp_min(1e-8)
    p_norm = proj.square().sum(dim=dims).sqrt()
    removed_frac = float((p_norm / d_norm).mean().item())
    return d_perp, removed_frac


def sap_dmd_purify(direction: Tensor, k_sigma: float = 1.25, eps: float = 1e-6) -> tuple[Tensor, float]:
    """SAP-DMD (arXiv:2609.29116, p=inf): channel-wise 2D FFT log-amplitude k-sigma clamp.

    Suppresses upper-tail low-frequency amplitude spikes while preserving complex phase exactly.
    Returns ``(purified_direction, clamped_bin_fraction)``.
    """
    if direction.ndim != 4:
        raise ValueError(f"Expected 4D [B, C, H, W] latent tensor, got {direction.shape}")
    if k_sigma <= 0.0:
        return direction.float(), 0.0
    d = direction.float()
    spec = torch.fft.fft2(d, dim=(-2, -1))
    amp = spec.abs()
    log_amp = torch.log(amp + eps)
    mu = log_amp.mean(dim=(-2, -1), keepdim=True)
    std = log_amp.var(dim=(-2, -1), unbiased=False, keepdim=True).clamp_min(1e-12).sqrt()
    thresh = torch.exp(mu + float(k_sigma) * std)
    gain = torch.clamp(thresh / (amp + eps), max=1.0)
    clamped_frac = float((gain < 1.0).float().mean().item())
    purified = torch.fft.ifft2(spec * gain, dim=(-2, -1)).real
    return purified, clamped_frac


@torch.no_grad()
def compute_purified_edmd_update(
    student_x0: Tensor,
    teacher_x0: Tensor,
    critic_x0: Tensor,
    *,
    use_pdmd: bool = True,
    sap_k_sigma: float = 1.25,
    normalizer_floor: float = 1e-5,
    eps: float = 1e-8,
) -> tuple[Tensor, dict[str, float]]:
    """Compute normalized ``update`` such that minimizing ``||x0 - sg(x0 - update)||^2`` descends DMD.

    Sign convention (matching ZeamoxWang/pdmd):
    ``p_real = student_x0 - teacher_x0``, ``p_fake = student_x0 - critic_x0``,
    ``direction = p_real - p_fake = critic_x0 - teacher_x0``.
    Descending ``x0 -> x0 - direction / Z`` pushes ``student_x0`` toward ``teacher_x0`` and away from ``critic_x0``.
    """
    if not (student_x0.shape == teacher_x0.shape == critic_x0.shape):
        raise ValueError("student_x0, teacher_x0, critic_x0 shapes must match")
    xs = student_x0.detach().float()
    xt = teacher_x0.detach().float()
    xc = critic_x0.detach().float()

    p_real = xs - xt
    p_fake = xs - xc
    direction = p_real - p_fake  # == xc - xt

    removed_frac = 0.0
    if use_pdmd:
        direction, removed_frac = pdmd_project(direction, p_fake, eps=eps)

    clamped_frac = 0.0
    if sap_k_sigma > 0.0:
        direction, clamped_frac = sap_dmd_purify(direction, k_sigma=sap_k_sigma)

    dims = tuple(range(1, xs.ndim))
    normalizer = p_real.abs().mean(dim=dims, keepdim=True).clamp_min(normalizer_floor)
    update = direction / normalizer
    nonfinite = int((~torch.isfinite(update)).sum().item())
    update = torch.nan_to_num(update, nan=0.0, posinf=0.0, neginf=0.0)
    stats = {
        "pdmd_removed_frac": removed_frac,
        "sap_clamped_frac": clamped_frac,
        "normalizer_mean": float(normalizer.mean().item()),
        "direction_l1": float(direction.abs().mean().item()),
        "nonfinite_elems": float(nonfinite),
    }
    return update, stats


def edmd_surrogate_loss(student_x0: Tensor, update: Tensor, clamp_max: float = 5.0) -> Tensor:
    """Surrogate MSE ``0.5 * mean((x0 - sg(x0 - update))^2)`` with gradient ``update / numel``."""
    target = (student_x0.detach().float() - update.detach().float()).detach()
    loss = 0.5 * F.mse_loss(student_x0.float(), target)
    return loss.clamp(0.0, clamp_max) if clamp_max > 0 else loss


def _broadcast_sigma(sigma: Tensor | float, ref: Tensor) -> Tensor:
    if isinstance(sigma, Tensor):
        s = sigma.to(device=ref.device, dtype=torch.float32)
        if s.ndim == 0:
            return s
        return s.reshape((ref.shape[0],) + (1,) * (ref.ndim - 1))
    return torch.tensor(float(sigma), device=ref.device, dtype=torch.float32)
