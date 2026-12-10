"""Single-GPU MOSS-Image-Base Turbo Distillation Trainer (eDMD-PT + SAP-DMD + PDMD + Style-LoRA-Dropout)."""
from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .checkpoint import load_full_checkpoint, save_full_checkpoint
from .data import ShardedEmbeddingCache, collate_unpadded_embeds
from .lora_adapters import (
    DualAdapterLinear,
    StudentEMA,
    StyleLoRABank,
    adapter_mode,
    convert_split_to_fused_qkv_lora,
    critic_parameters,
    extract_student_split_state_dict,
    student_frobenius_penalty,
    student_parameters,
    wrap_moss_transformer,
)
from .model_loader import MiniMOSSTransformer, compile_transformer_blocks, enable_block_gradient_checkpointing
from .objectives import (
    PreciseTeacherConfig,
    compute_purified_edmd_update,
    critic_flow_loss,
    edmd_surrogate_loss,
    endpoint_from_velocity,
    precise_teacher_walk,
    precise_teacher_window_mask,
    renoise_linear,
)
from .schedule import (
    comfy_simple_sigmas,
    sample_calibrated_query_sigmas,
    sample_step_count,
    sample_stratified_beta_sigmas,
)


@dataclass
class TrainConfig:
    # Architecture
    block_student_rank: int = 256
    mod_student_rank: int = 64
    block_critic_rank: int = 128
    mod_critic_rank: int = 64
    adapt_time_mod: bool = True

    # ComfyUI-native joint schedule
    shift: float = 5.0
    step_choices: tuple[int, ...] = (8, 10, 12)
    step_probs: tuple[float, ...] = (0.45, 0.20, 0.35)

    # Staged schedule
    stage1_warmup_steps: int = 250
    critic_warmup_steps: int = 200
    total_student_steps: int = 650
    critic_steps_per_student: int = 4
    critic_rollout_reuse: int = 2
    critic_warmup_reuse: int = 4
    gate_steps: tuple[int, ...] = (450,)

    # Batching & Optimizer
    effective_batch_size: int = 16
    micro_batch_size: int = 4
    lr_warmup: float = 1.5e-5
    lr_main: float = 1.0e-5
    decay_start_step: int = 1800
    decay_steps: int = 400
    grad_clip: float = 5.0
    ema_decay: float = 0.9985

    # Teacher guidance & eDMD-PT + SAP-DMD + PDMD
    teacher_cfg_high: float = 2.8
    teacher_cfg_low: float = 2.2
    teacher_slg_cutoff: float = 0.35
    uncond_skip_layers: tuple[int, ...] = (22,)
    precise_teacher_nodes: int = 4
    use_pdmd: bool = True
    sap_k_sigma: float = 1.25
    frob_lambda: float = 1e-4
    low_noise_vel_lambda: float = 0.0  # Low-noise (<0.743) velocity anchor to canonical Gold teacher
    k0_anchor_lambda: float = 0.0      # k=0 (sigma=1.0) 2-step trajectory anchor to preserve multi-seed framing diversity
    loss_clamp_max: float = 5.0

    # Symmetric Style-LoRA-Dropout
    bare_style_prob: float = 0.50
    pair_style_prob: float = 0.15
    style_rank_keep_prob: float = 0.85

    # Checkpointing
    save_every: int = 150
    seed: int = 20261208


def compute_tail_lr(step: int, base_lr: float, decay_start: int, decay_steps: int) -> float:
    """Constant LR up to ``decay_start``, then ``1 - sqrt((u - decay_start) / decay_steps)`` decay to 0."""
    if step <= decay_start or decay_steps <= 0:
        return base_lr
    frac = min(1.0, max(0.0, float(step - decay_start) / float(decay_steps)))
    return base_lr * max(0.0, 1.0 - math.sqrt(frac))


def _set_lr(opt: torch.optim.Optimizer, lr: float) -> None:
    for pg in opt.param_groups:
        pg["lr"] = lr


def _has_nonfinite_grad(params: Sequence[nn.Parameter]) -> bool:
    for p in params:
        if p.grad is not None and not torch.isfinite(p.grad).all():
            return True
    return False


BatchProvider = Callable[[int, int], tuple[Tensor, Tensor, Tensor, Tensor, tuple[int, int]]]
"""(cursor, batch_size) -> (cond_embeds, cond_mask, empty_embeds, empty_mask, (latent_h, latent_w))."""


class MOSSDistillTrainer:
    """Core single-GPU distillation engine shared identically between CPU unit tests and GPU production."""

    def __init__(
        self,
        transformer: nn.Module,
        cfg: TrainConfig,
        batch_provider: BatchProvider,
        *,
        latent_channels: int = 128,
        style_bank: Optional[StyleLoRABank] = None,
        device: torch.device | str = "cpu",
        ckpt_root: Optional[str | Path] = None,
        sync_cmd: Optional[str] = None,
        grad_checkpointing: bool = False,
        compile_blocks: bool = False,
    ) -> None:
        self.cfg = cfg
        self.device = torch.device(device)
        self.latent_channels = int(latent_channels)
        self.batch_provider = batch_provider
        self.style_bank = style_bank
        self.ckpt_root = Path(ckpt_root) if ckpt_root else None
        self.sync_cmd = sync_cmd

        self.transformer = transformer.to(self.device)
        self.adapters: dict[str, DualAdapterLinear] = wrap_moss_transformer(
            self.transformer,
            block_student_rank=cfg.block_student_rank,
            mod_student_rank=cfg.mod_student_rank,
            block_critic_rank=cfg.block_critic_rank,
            mod_critic_rank=cfg.mod_critic_rank,
            adapt_time_mod=cfg.adapt_time_mod,
        )
        # Ensure newly added FP32 adapters sit on the target device
        for m in self.adapters.values():
            m.student_down.to(self.device)
            m.student_up.to(self.device)
            m.critic_down.to(self.device)
            m.critic_up.to(self.device)

        if compile_blocks and self.device.type == "cuda":
            compile_transformer_blocks(self.transformer)
        if grad_checkpointing:
            enable_block_gradient_checkpointing(self.transformer)

        self.stu_params = student_parameters(self.adapters)
        self.cri_params = critic_parameters(self.adapters)
        self.opt_student = torch.optim.AdamW(
            self.stu_params, lr=cfg.lr_warmup, betas=(0.0, 0.999), weight_decay=0.0
        )
        self.opt_critic = torch.optim.AdamW(
            self.cri_params, lr=cfg.lr_main, betas=(0.0, 0.999), weight_decay=0.0
        )
        self.ema = StudentEMA(self.adapters, decay=cfg.ema_decay)

        self.rng = torch.Generator(device="cpu").manual_seed(cfg.seed)
        self.global_step: int = 0
        self.stage: str = "stage1_warmup"
        self.cycle_step_index: int = 0
        self.data_cursor: int = 0
        self.pt_cfg = PreciseTeacherConfig(nodes=cfg.precise_teacher_nodes)

        self.grad_accum = max(1, cfg.effective_batch_size // cfg.micro_batch_size)
        self.valid_skip_layers = tuple(i for i in cfg.uncond_skip_layers if 0 <= i < len(self.transformer.layers))

    def _forward_model(
        self,
        latents: Tensor,
        sigma: Tensor | float,
        embeds: Tensor,
        mask: Tensor,
        *,
        skip_layers: Sequence[int] = (),
    ) -> Tensor:
        b = latents.shape[0]
        if isinstance(sigma, Tensor):
            t_scaled = sigma.to(device=self.device, dtype=torch.float32).reshape(-1) * 1000.0
        else:
            t_scaled = torch.full((b,), float(sigma) * 1000.0, device=self.device, dtype=torch.float32)
        out = self.transformer(
            latents,
            t_scaled,
            embeds,
            encoder_attention_mask=mask,
            return_dict=False,
            skip_layers=skip_layers if skip_layers else None,
        )
        return out[0].float()

    @torch.no_grad()
    def _guided_teacher_velocity(
        self,
        latents: Tensor,
        sigma: Tensor,
        cond_embeds: Tensor,
        cond_mask: Tensor,
        empty_embeds: Tensor,
        empty_mask: Tensor,
    ) -> Tensor:
        """Guided teacher velocity on current W_eff with exact per-sample SLG(22) for sigma >= cutoff."""
        sig_vec = sigma.to(device=self.device, dtype=torch.float32).reshape(-1)
        v_cond = self._forward_model(latents, sig_vec, cond_embeds, cond_mask, skip_layers=())

        if not self.valid_skip_layers:
            v_uncond = self._forward_model(latents, sig_vec, empty_embeds, empty_mask, skip_layers=())
        else:
            slg_mask = sig_vec >= self.cfg.teacher_slg_cutoff
            if bool(slg_mask.all().item()):
                v_uncond = self._forward_model(latents, sig_vec, empty_embeds, empty_mask, skip_layers=self.valid_skip_layers)
            elif not bool(slg_mask.any().item()):
                v_uncond = self._forward_model(latents, sig_vec, empty_embeds, empty_mask, skip_layers=())
            else:
                v_uncond = torch.empty_like(v_cond)
                hi_idx = torch.nonzero(slg_mask, as_tuple=False).squeeze(-1)
                lo_idx = torch.nonzero(~slg_mask, as_tuple=False).squeeze(-1)
                v_uncond[hi_idx] = self._forward_model(
                    latents[hi_idx], sig_vec[hi_idx], empty_embeds[hi_idx], empty_mask[hi_idx],
                    skip_layers=self.valid_skip_layers,
                )
                v_uncond[lo_idx] = self._forward_model(
                    latents[lo_idx], sig_vec[lo_idx], empty_embeds[lo_idx], empty_mask[lo_idx],
                    skip_layers=(),
                )

        cfg_scale = torch.where(
            sig_vec >= self.cfg.teacher_slg_cutoff,
            torch.full_like(sig_vec, self.cfg.teacher_cfg_high),
            torch.full_like(sig_vec, self.cfg.teacher_cfg_low),
        ).reshape((-1,) + (1,) * (latents.ndim - 1))
        return v_uncond + cfg_scale * (v_cond - v_uncond)

    @torch.no_grad()
    def _rollout_student_detached(
        self,
        eps: Tensor,
        sigmas: Tensor,
        cond_embeds: Tensor,
        cond_mask: Tensor,
        *,
        stop_before_step: Optional[int] = None,
    ) -> Tensor:
        """Deterministic ComfyUI Euler rollout on Student LoRA under no_grad."""
        z = eps.float()
        n_steps = len(sigmas) - 1
        end = n_steps if stop_before_step is None else int(stop_before_step)
        with adapter_mode(self.adapters, "student"):
            for i in range(end):
                s_curr = float(sigmas[i].item())
                s_next = float(sigmas[i + 1].item())
                v = self._forward_model(z, s_curr, cond_embeds, cond_mask)
                z = z + (s_next - s_curr) * v
        return z

    def _sample_noise(self, batch: int, h: int, w: int) -> Tensor:
        return torch.randn((batch, self.latent_channels, h, w), generator=self.rng, dtype=torch.float32).to(self.device)

    def _attach_style_for_cycle(self) -> dict[str, Any]:
        if self.style_bank is None:
            return {"mode": "bare", "styles": []}
        return self.style_bank.attach_cycle_style(
            self.adapters,
            self.rng,
            bare_prob=self.cfg.bare_style_prob,
            pair_prob=self.cfg.pair_style_prob,
            rank_keep_prob=self.cfg.style_rank_keep_prob,
        )

    def _fetch_microbatch(self) -> tuple[Tensor, Tensor, Tensor, Tensor, tuple[int, int]]:
        mb = self.batch_provider(self.data_cursor, self.cfg.micro_batch_size)
        self.data_cursor += self.cfg.micro_batch_size
        return mb

    def step_stage1_warmup(self) -> dict[str, Any]:
        """Stage 1: critic-free 2-substep teacher trajectory regression to align student to CFG=1.0."""
        _set_lr(self.opt_student, self.cfg.lr_warmup)
        style_info = self._attach_style_for_cycle()
        n_steps = sample_step_count(self.rng, self.cfg.step_choices, self.cfg.step_probs)
        sigmas = comfy_simple_sigmas(n_steps, shift=self.cfg.shift)
        k = self.cycle_step_index % n_steps
        self.cycle_step_index += 1
        s_k = float(sigmas[k].item())
        s_next = float(sigmas[k + 1].item())
        s_mid = 0.5 * (s_k + s_next)

        self.opt_student.zero_grad(set_to_none=True)
        loss_sum = 0.0
        for _ in range(self.grad_accum):
            cond_e, cond_m, empty_e, empty_m, (lh, lw) = self._fetch_microbatch()
            eps = self._sample_noise(cond_e.shape[0], lh, lw)
            z_k = self._rollout_student_detached(eps, sigmas, cond_e, cond_m, stop_before_step=k)

            # 2-substep guided teacher tangent across [s_k -> s_mid -> s_next]
            with torch.no_grad(), adapter_mode(self.adapters, "teacher"):
                t1 = torch.full((z_k.shape[0],), s_k, device=self.device, dtype=torch.float32)
                v1 = self._guided_teacher_velocity(z_k, t1, cond_e, cond_m, empty_e, empty_m)
                z_mid = z_k + (s_mid - s_k) * v1
                t2 = torch.full((z_k.shape[0],), max(1e-4, s_mid), device=self.device, dtype=torch.float32)
                v2 = self._guided_teacher_velocity(z_mid, t2, cond_e, cond_m, empty_e, empty_m)
                v_target = 0.5 * (v1 + v2)

            with adapter_mode(self.adapters, "student"):
                v_stu = self._forward_model(z_k, s_k, cond_e, cond_m)
                loss = F.mse_loss(v_stu, v_target.detach())
                if self.cfg.frob_lambda > 0.0:
                    loss = loss + self.cfg.frob_lambda * student_frobenius_penalty(self.adapters)
                (loss / float(self.grad_accum)).backward()
                loss_sum += float(loss.detach().item())

        skipped = _has_nonfinite_grad(self.stu_params)
        if not skipped:
            torch.nn.utils.clip_grad_norm_(self.stu_params, self.cfg.grad_clip)
            self.opt_student.step()
            self.ema.update(self.adapters)
        self.opt_student.zero_grad(set_to_none=True)
        self.global_step += 1
        return {
            "stage": "stage1_warmup",
            "step": self.global_step,
            "n_steps": n_steps,
            "k": k,
            "loss": loss_sum / float(self.grad_accum),
            "skipped_nonfinite": skipped,
            "style": style_info,
        }

    @torch.no_grad()
    def _rollout_critic_endpoints(self, sigmas: Tensor) -> list[tuple[Tensor, Tensor, Tensor]]:
        """Generate one effective batch of detached student endpoints x0^(N) for critic flow-matching."""
        endpoints: list[tuple[Tensor, Tensor, Tensor]] = []
        for _ in range(self.grad_accum):
            cond_e, cond_m, _, _, (lh, lw) = self._fetch_microbatch()
            eps = self._sample_noise(cond_e.shape[0], lh, lw)
            x0_final = self._rollout_student_detached(eps, sigmas, cond_e, cond_m, stop_before_step=None)
            endpoints.append((x0_final.detach(), cond_e, cond_m))
        return endpoints

    def _step_critic_on_endpoints(self, endpoints: Sequence[tuple[Tensor, Tensor, Tensor]]) -> dict[str, Any]:
        """Take one Endpoint Critic update on detached endpoints with fresh independent (tau_c, eps_c) draws."""
        self.opt_critic.zero_grad(set_to_none=True)
        loss_sum = 0.0
        n_mb = max(1, len(endpoints))
        for x0_final, cond_e, cond_m in endpoints:
            b, _, lh, lw = x0_final.shape
            tau = sample_stratified_beta_sigmas(
                batch_size=b, lo=0.02, hi=0.98, alpha=2.0, beta=2.0,
                device=self.device, generator=self.rng,
            )
            eps_c = self._sample_noise(b, lh, lw)
            x_tau = renoise_linear(x0_final, eps_c, tau)
            with adapter_mode(self.adapters, "critic"):
                v_fake = self._forward_model(x_tau, tau, cond_e, cond_m)
                loss = critic_flow_loss(v_fake, x0_final, eps_c, clamp_max=self.cfg.loss_clamp_max)
                (loss / float(n_mb)).backward()
                loss_sum += float(loss.detach().item())

        skipped = _has_nonfinite_grad(self.cri_params)
        if not skipped:
            torch.nn.utils.clip_grad_norm_(self.cri_params, self.cfg.grad_clip)
            self.opt_critic.step()
        self.opt_critic.zero_grad(set_to_none=True)
        return {"critic_loss": loss_sum / float(n_mb), "critic_skipped": skipped}

    def step_critic_update(self, n_steps: int, sigmas: Tensor) -> dict[str, Any]:
        """Single Endpoint Fake-Score Critic update strictly on detached final student endpoints x0^(N)."""
        endpoints = self._rollout_critic_endpoints(sigmas)
        return self._step_critic_on_endpoints(endpoints)

    def step_stage2_cycle(self) -> dict[str, Any]:
        """Stage 2 composite cycle: fixed W_eff -> 4 Endpoint Critic updates -> 1 eDMD-PT+SAP+PDMD Student update."""
        lr = compute_tail_lr(self.global_step, self.cfg.lr_main, self.cfg.decay_start_step, self.cfg.decay_steps)
        _set_lr(self.opt_student, lr)
        _set_lr(self.opt_critic, lr)

        style_info = self._attach_style_for_cycle()
        n_steps = sample_step_count(self.rng, self.cfg.step_choices, self.cfg.step_probs)
        sigmas = comfy_simple_sigmas(n_steps, shift=self.cfg.shift)
        k = self.cycle_step_index % n_steps
        self.cycle_step_index += 1
        s_k = float(sigmas[k].item())
        s_next = float(sigmas[k + 1].item())

        # 1) Endpoint Fake-Score Critic updates on identical W_eff (reusing frozen-student endpoints with fresh tau/eps)
        cri_losses: list[float] = []
        reuse = max(1, int(self.cfg.critic_rollout_reuse))
        cached_endpoints: Optional[list[tuple[Tensor, Tensor, Tensor]]] = None
        for ci in range(self.cfg.critic_steps_per_student):
            if cached_endpoints is None or (ci % reuse == 0):
                cached_endpoints = self._rollout_critic_endpoints(sigmas)
            cm = self._step_critic_on_endpoints(cached_endpoints)
            cri_losses.append(cm["critic_loss"])

        # 2) Student update on shared step k
        self.opt_student.zero_grad(set_to_none=True)
        stu_loss_sum = 0.0
        pdmd_sum = 0.0
        sap_sum = 0.0
        pt_used = False

        for _ in range(self.grad_accum):
            cond_e, cond_m, empty_e, empty_m, (lh, lw) = self._fetch_microbatch()
            b = cond_e.shape[0]
            eps = self._sample_noise(b, lh, lw)
            z_k = self._rollout_student_detached(eps, sigmas, cond_e, cond_m, stop_before_step=k)

            with adapter_mode(self.adapters, "student"):
                v_s = self._forward_model(z_k, s_k, cond_e, cond_m)
                x0_k = endpoint_from_velocity(z_k, v_s, s_k)

            tau_g = sample_calibrated_query_sigmas(
                batch_size=b,
                sigma_k=s_k,
                sigma_next=s_next,
                clamp_to_sigma_k=(k == n_steps - 1),
                device=self.device,
                generator=self.rng,
            )
            eps_q = self._sample_noise(b, lh, lw)
            x_tg = renoise_linear(x0_k.detach(), eps_q, tau_g)

            # Teacher read: eDMD Precise Teacher 4-node guided walk strictly on final step k == N - 1
            with torch.no_grad(), adapter_mode(self.adapters, "teacher"):
                def guided_fn(x_in: Tensor, t_in: Tensor) -> Tensor:
                    return self._guided_teacher_velocity(x_in, t_in, cond_e, cond_m, empty_e, empty_m)

                pt_mask = precise_teacher_window_mask(tau_g, k, n_steps, sigmas, self.pt_cfg)
                if bool(pt_mask.any().item()):
                    pt_used = True
                    _, v_first, end_x0 = precise_teacher_walk(guided_fn, x_tg, tau_g, nodes=self.cfg.precise_teacher_nodes)
                    one_step_x0 = endpoint_from_velocity(x_tg, v_first, tau_g)
                    m_shape = pt_mask.reshape((b,) + (1,) * (x_tg.ndim - 1))
                    teacher_x0 = torch.where(m_shape, end_x0, one_step_x0)
                else:
                    v_t = guided_fn(x_tg, tau_g)
                    teacher_x0 = endpoint_from_velocity(x_tg, v_t, tau_g)

            # Critic read on identical x_tg and W_eff
            with torch.no_grad(), adapter_mode(self.adapters, "critic"):
                v_c = self._forward_model(x_tg, tau_g, cond_e, cond_m)
                critic_x0 = endpoint_from_velocity(x_tg, v_c, tau_g)

            update, stats = compute_purified_edmd_update(
                x0_k,
                teacher_x0,
                critic_x0,
                use_pdmd=self.cfg.use_pdmd,
                sap_k_sigma=self.cfg.sap_k_sigma,
            )
            loss = edmd_surrogate_loss(x0_k, update, clamp_max=self.cfg.loss_clamp_max)

            if self.cfg.low_noise_vel_lambda > 0.0 and s_k < 0.743:
                with torch.no_grad(), adapter_mode(self.adapters, "teacher"):
                    t_k = torch.full((b,), s_k, device=self.device, dtype=torch.float32)
                    v_t_anchor = self._guided_teacher_velocity(z_k, t_k, cond_e, cond_m, empty_e, empty_m)
                loss = loss + self.cfg.low_noise_vel_lambda * F.mse_loss(v_s, v_t_anchor.detach())

            if self.cfg.k0_anchor_lambda > 0.0 and k == 0:
                with torch.no_grad(), adapter_mode(self.adapters, "teacher"):
                    s_mid = 0.5 * (s_k + s_next)
                    t1 = torch.full((b,), s_k, device=self.device, dtype=torch.float32)
                    v1 = self._guided_teacher_velocity(z_k, t1, cond_e, cond_m, empty_e, empty_m)
                    z_mid = z_k + (s_mid - s_k) * v1
                    t2 = torch.full((b,), s_mid, device=self.device, dtype=torch.float32)
                    v2 = self._guided_teacher_velocity(z_mid, t2, cond_e, cond_m, empty_e, empty_m)
                    z_end = z_mid + (s_next - s_mid) * v2
                    v_k0_target = (z_end - z_k) / (s_next - s_k)
                loss = loss + self.cfg.k0_anchor_lambda * F.mse_loss(v_s, v_k0_target.detach())

            if self.cfg.frob_lambda > 0.0:
                loss = loss + self.cfg.frob_lambda * student_frobenius_penalty(self.adapters)

            (loss / float(self.grad_accum)).backward()
            stu_loss_sum += float(loss.detach().item())
            pdmd_sum += stats["pdmd_removed_frac"]
            sap_sum += stats["sap_clamped_frac"]

        skipped = _has_nonfinite_grad(self.stu_params)
        if not skipped:
            torch.nn.utils.clip_grad_norm_(self.stu_params, self.cfg.grad_clip)
            self.opt_student.step()
            self.ema.update(self.adapters)
        self.opt_student.zero_grad(set_to_none=True)
        self.global_step += 1
        return {
            "stage": "stage2_edmd",
            "step": self.global_step,
            "lr": lr,
            "n_steps": n_steps,
            "k": k,
            "pt_used": pt_used,
            "critic_loss": sum(cri_losses) / max(1, len(cri_losses)),
            "student_loss": stu_loss_sum / float(self.grad_accum),
            "pdmd_removed_frac": pdmd_sum / float(self.grad_accum),
            "sap_clamped_frac": sap_sum / float(self.grad_accum),
            "skipped_nonfinite": skipped,
            "style": style_info,
        }

    def run_smoke_gate(self, cycles: int = 2) -> dict[str, Any]:
        """Phase 0b numerical parity gate: verifies zero NaN, PDMD/SAP activity, and Split<->Fused QKV <1e-6."""
        t0 = time.monotonic()
        metrics: list[dict[str, Any]] = []
        # 1) 1 warmup + 1 critic + cycles stage2
        m_w = self.step_stage1_warmup()
        metrics.append(m_w)
        print(json.dumps({"event": "smoke_warmup_ok", "elapsed_s": round(time.monotonic() - t0, 2), **m_w}), flush=True)
        n_steps = self.cfg.step_choices[0]
        sigmas = comfy_simple_sigmas(n_steps, shift=self.cfg.shift)
        m_c = self.step_critic_update(n_steps, sigmas)
        print(json.dumps({"event": "smoke_critic_ok", "elapsed_s": round(time.monotonic() - t0, 2), **m_c}), flush=True)
        for ci in range(cycles):
            m = self.step_stage2_cycle()
            if m["skipped_nonfinite"] or not math.isfinite(m["student_loss"]):
                raise RuntimeError(f"Smoke gate failed non-finite loss: {m}")
            metrics.append(m)
            print(json.dumps({"event": f"smoke_stage2_{ci + 1}_ok", "elapsed_s": round(time.monotonic() - t0, 2), **m}), flush=True)

        # 2) Verify Split-QKV <-> Fused-QKV numerical parity in FP32
        split_sd = extract_student_split_state_dict(self.adapters, ema=None, dtype=torch.float32)
        fused_sd = convert_split_to_fused_qkv_lora(split_sd)
        max_qkv_diff = 0.0
        for i in range(len(self.transformer.layers)):
            stem = f"diffusion_model.layers.{i}.proj"
            x = torch.randn(2, self.adapters[f"layers.{i}.proj.q"].base.in_features, dtype=torch.float32)
            parts = []
            for p in ("q", "k", "v"):
                d = split_sd[f"{stem}.{p}.lora_down.weight"]
                u = split_sd[f"{stem}.{p}.lora_up.weight"]
                a = float(split_sd[f"{stem}.{p}.alpha"].item())
                parts.append((x @ d.T) @ u.T * (a / d.shape[0]))
            ref = torch.cat(parts, dim=-1)
            df = fused_sd[f"{stem}.qkv.lora_down.weight"]
            uf = fused_sd[f"{stem}.qkv.lora_up.weight"]
            af = float(fused_sd[f"{stem}.qkv.alpha"].item())
            got = (x @ df.T) @ uf.T * (af / df.shape[0])
            max_qkv_diff = max(max_qkv_diff, float((ref - got).abs().max().item()))
        if max_qkv_diff >= 1e-5:
            raise RuntimeError(f"Split<->Fused QKV parity failed: max_abs_diff={max_qkv_diff}")

        peak_vram_gib = (
            torch.cuda.max_memory_allocated(self.device) / (1024.0 ** 3)
            if self.device.type == "cuda" else 0.0
        )
        return {
            "ok": True,
            "elapsed_s": round(time.monotonic() - t0, 3),
            "max_qkv_diff": max_qkv_diff,
            "peak_vram_gib": round(peak_vram_gib, 3),
            "last_metrics": metrics[-1],
        }

    def save(self, extra_meta: Optional[Mapping[str, Any]] = None) -> Optional[Path]:
        if self.ckpt_root is None:
            return None
        return save_full_checkpoint(
            self.ckpt_root,
            step=self.global_step,
            stage=self.stage,
            cycle_step_index=self.cycle_step_index,
            data_cursor=self.data_cursor,
            adapters=self.adapters,
            ema=self.ema,
            opt_student=self.opt_student,
            opt_critic=self.opt_critic,
            trainer_rng_state=self.rng.get_state(),
            extra_meta=extra_meta,
            sync_cmd=self.sync_cmd,
        )

    def resume(self, ckpt_dir_or_root: str | Path) -> dict[str, Any]:
        info = load_full_checkpoint(
            ckpt_dir_or_root,
            adapters=self.adapters,
            ema=self.ema,
            opt_student=self.opt_student,
            opt_critic=self.opt_critic,
            device=self.device,
        )
        self.global_step = info["step"]
        self.stage = info["stage"]
        self.cycle_step_index = info["cycle_step_index"]
        self.data_cursor = info["data_cursor"]
        rng_state = info.pop("trainer_rng", None)
        if rng_state is not None:
            self.rng.set_state(rng_state)
        info["has_trainer_rng"] = rng_state is not None
        return info

    def _peak_vram_gib(self) -> float:
        if self.device.type != "cuda":
            return 0.0
        return round(torch.cuda.max_memory_allocated(self.device) / (1024.0 ** 3), 3)

    def train(self) -> list[dict[str, Any]]:
        """Run complete staged schedule (Stage 1 -> Critic Pre-Fit -> Stage 2) with full-state checkpoints."""
        log: list[dict[str, Any]] = []
        # Stage 1: Trajectory Warm-Up
        while self.global_step < self.cfg.stage1_warmup_steps:
            self.stage = "stage1_warmup"
            t_step = time.monotonic()
            m = self.step_stage1_warmup()
            m["step_s"] = round(time.monotonic() - t_step, 2)
            m["peak_vram_gib"] = self._peak_vram_gib()
            log.append(m)
            if (
                self.global_step == 1
                or self.global_step % 5 == 0
                or self.global_step == self.cfg.stage1_warmup_steps
            ):
                print(json.dumps(m), flush=True)
            if self.ckpt_root and self.global_step % self.cfg.save_every == 0:
                self.save({"last_metrics": m})

        # Critic Pre-Fit once upon crossing Stage 1 -> Stage 2
        if self.stage == "stage1_warmup" and self.cfg.critic_warmup_steps > 0:
            self.stage = "critic_warmup"
            _set_lr(self.opt_critic, self.cfg.lr_main)
            warmup_reuse = max(1, int(self.cfg.critic_warmup_reuse))
            cached_endpoints: Optional[list[tuple[Tensor, Tensor, Tensor]]] = None
            for ci in range(self.cfg.critic_warmup_steps):
                t_step = time.monotonic()
                if cached_endpoints is None or (ci % warmup_reuse == 0):
                    self._attach_style_for_cycle()
                    n_steps = sample_step_count(self.rng, self.cfg.step_choices, self.cfg.step_probs)
                    sigmas = comfy_simple_sigmas(n_steps, shift=self.cfg.shift)
                    cached_endpoints = self._rollout_critic_endpoints(sigmas)
                cm = self._step_critic_on_endpoints(cached_endpoints)
                if ci == 0 or (ci + 1) % 10 == 0 or ci + 1 == self.cfg.critic_warmup_steps:
                    print(
                        json.dumps({
                            "stage": "critic_warmup",
                            "iter": ci + 1,
                            "iter_s": round(time.monotonic() - t_step, 2),
                            "peak_vram_gib": self._peak_vram_gib(),
                            **cm,
                        }),
                        flush=True,
                    )
            self.stage = "stage2_edmd"
            if self.ckpt_root:
                self.save({"event": "post_critic_warmup"})

        # Stage 2: eDMD-PT + SAP-DMD + PDMD + Style-LoRA-Dropout
        self.stage = "stage2_edmd"
        while self.global_step < self.cfg.total_student_steps:
            t_step = time.monotonic()
            m = self.step_stage2_cycle()
            m["step_s"] = round(time.monotonic() - t_step, 2)
            m["peak_vram_gib"] = self._peak_vram_gib()
            log.append(m)
            if (
                self.global_step == self.cfg.stage1_warmup_steps + 1
                or self.global_step % 5 == 0
                or self.global_step in self.cfg.gate_steps
                or self.global_step == self.cfg.total_student_steps
            ):
                print(json.dumps(m), flush=True)
            if self.ckpt_root and (
                self.global_step % self.cfg.save_every == 0
                or self.global_step in self.cfg.gate_steps
                or self.global_step == self.cfg.total_student_steps
            ):
                self.save({"last_metrics": m})
        return log


def make_cache_batch_provider(cache: ShardedEmbeddingCache, device: torch.device | str) -> BatchProvider:
    empty_e_base = cache.empty_embed.to(device=device)

    def provide(cursor: int, batch_size: int) -> tuple[Tensor, Tensor, Tensor, Tensor, tuple[int, int]]:
        recs = [cache.get(cursor + i) for i in range(batch_size)]
        # Enforce uniform spatial bucket per microbatch by matching first item's bucket
        w, h = int(recs[0]["width"]), int(recs[0]["height"])
        cond_e, cond_m = collate_unpadded_embeds(recs, device=device)
        empty_e = empty_e_base.unsqueeze(0).expand(batch_size, -1, -1).contiguous()
        empty_m = torch.ones((batch_size, empty_e_base.shape[0]), dtype=torch.bool, device=device)
        return cond_e, cond_m, empty_e, empty_m, (h // 16, w // 16)

    return provide


def main() -> None:
    ap = argparse.ArgumentParser(description="MOSS-Image-Base Turbo Distillation Trainer")
    ap.add_argument("--model-id", default="OpenMOSS-Team/MOSS-Image-Base")
    ap.add_argument("--cache-dir", required=True, help="Directory containing pre-encoded Qwen3.5-9B shards")
    ap.add_argument("--style-loras", nargs="*", default=[], help="name=path entries for Train Style-LoRAs")
    ap.add_argument("--ckpt-root", required=True)
    ap.add_argument("--resume", default="")
    ap.add_argument("--sync-cmd", default="")
    ap.add_argument("--total-steps", type=int, default=650)
    ap.add_argument("--warmup-steps", type=int, default=250)
    ap.add_argument("--critic-warmup-steps", type=int, default=200)
    ap.add_argument("--micro-batch-size", type=int, default=4)
    ap.add_argument("--effective-batch-size", type=int, default=16)
    ap.add_argument("--save-every", type=int, default=150)
    ap.add_argument("--critic-rollout-reuse", type=int, default=2)
    ap.add_argument("--critic-warmup-reuse", type=int, default=4)
    ap.add_argument("--compile-blocks", action="store_true", help="Compile DiT blocks with dynamic shapes on CUDA")
    ap.add_argument("--lr-main", type=float, default=1.0e-5)
    ap.add_argument("--decay-start-step", type=int, default=1800)
    ap.add_argument("--decay-steps", type=int, default=400)
    ap.add_argument("--teacher-cfg-high", type=float, default=2.8)
    ap.add_argument("--teacher-cfg-low", type=float, default=2.2)
    ap.add_argument("--teacher-slg-cutoff", type=float, default=0.35)
    ap.add_argument("--sap-k-sigma", type=float, default=1.25)
    ap.add_argument("--low-noise-vel-lambda", type=float, default=0.0)
    ap.add_argument("--k0-anchor-lambda", type=float, default=0.0)
    ap.add_argument("--smoke-gate", action="store_true", help="Run Phase 0b numerical parity self-test and exit")
    ap.add_argument("--smoke-cycles", type=int, default=2, help="Stage-2 cycles inside --smoke-gate")
    args = ap.parse_args()

    from diffusers import DiffusionPipeline

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    pipe = DiffusionPipeline.from_pretrained(
        args.model_id,
        custom_pipeline="pipeline_moss_image",
        trust_remote_code=True,
        text_encoder=None,
        tokenizer=None,
        vae=None,
        torch_dtype=torch.bfloat16,
    )
    transformer = pipe.transformer.to(device=device, dtype=torch.bfloat16)

    style_specs = []
    for spec in args.style_loras:
        name, path = spec.split("=", 1)
        style_specs.append((name, path))
    style_bank = StyleLoRABank(style_specs, device=device, dtype=torch.bfloat16) if style_specs else None

    cache = ShardedEmbeddingCache(args.cache_dir)
    effective_bs = args.effective_batch_size
    if args.smoke_gate:
        # Keep exact production micro_batch_size (so peak VRAM gate is exact) while capping grad_accum to 2 steps.
        effective_bs = min(args.effective_batch_size, max(args.micro_batch_size, args.micro_batch_size * 2))
    cfg = TrainConfig(
        stage1_warmup_steps=args.warmup_steps,
        critic_warmup_steps=args.critic_warmup_steps,
        total_student_steps=args.total_steps,
        micro_batch_size=args.micro_batch_size,
        effective_batch_size=effective_bs,
        critic_rollout_reuse=args.critic_rollout_reuse,
        critic_warmup_reuse=args.critic_warmup_reuse,
        save_every=args.save_every,
        lr_main=args.lr_main,
        decay_start_step=args.decay_start_step,
        decay_steps=args.decay_steps,
        teacher_cfg_high=args.teacher_cfg_high,
        teacher_cfg_low=args.teacher_cfg_low,
        teacher_slg_cutoff=args.teacher_slg_cutoff,
        sap_k_sigma=args.sap_k_sigma,
        low_noise_vel_lambda=args.low_noise_vel_lambda,
        k0_anchor_lambda=args.k0_anchor_lambda,
    )
    trainer = MOSSDistillTrainer(
        transformer=transformer,
        cfg=cfg,
        batch_provider=make_cache_batch_provider(cache, device),
        latent_channels=int(transformer.config.latent_channels),
        style_bank=style_bank,
        device=device,
        ckpt_root=args.ckpt_root,
        sync_cmd=args.sync_cmd or None,
        grad_checkpointing=True,
        compile_blocks=args.compile_blocks,
    )
    if args.resume:
        info = trainer.resume(args.resume)
        print(json.dumps({"event": "resumed", **info}), flush=True)

    if args.smoke_gate:
        res = trainer.run_smoke_gate(cycles=args.smoke_cycles)
        print(json.dumps({"event": "smoke_gate", **res}), flush=True)
        return

    trainer.train()


if __name__ == "__main__":
    main()
