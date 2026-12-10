"""MOSS-Image-Base transformer wrapper, block activation checkpointing, and mini test clone."""
from __future__ import annotations

import math
from typing import Iterable, Optional, Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from .lora_adapters import BLOCK_PROJ_NAMES


def compile_transformer_blocks(transformer: nn.Module) -> None:
    """Compile each DiT block with dynamic shapes (handles variable text_len and aspect buckets without recompiling)."""
    if hasattr(torch, "_dynamo"):
        torch._dynamo.config.cache_size_limit = max(64, int(getattr(torch._dynamo.config, "cache_size_limit", 8)))
    for layer in transformer.layers:
        if getattr(layer, "_moss_compiled", False):
            continue
        layer.forward = torch.compile(layer.forward, mode="default", dynamic=True)  # type: ignore[method-assign]
        layer._moss_compiled = True


def enable_block_gradient_checkpointing(transformer: nn.Module) -> None:
    """Wrap each DiT block's forward with non-reentrant activation checkpointing when grad is enabled."""
    for layer in transformer.layers:
        if getattr(layer, "_moss_ckpt_wrapped", False):
            continue
        orig_forward = layer.forward

        def make_wrapped(fn):
            def wrapped_forward(*args, **kwargs):
                if torch.is_grad_enabled():
                    return grad_checkpoint(fn, *args, use_reentrant=False, **kwargs)
                return fn(*args, **kwargs)
            return wrapped_forward

        layer.forward = make_wrapped(orig_forward)  # type: ignore[method-assign]
        layer._moss_ckpt_wrapped = True


def decode_flux2_latents_fp32(vae: nn.Module, latents: Tensor) -> Tensor:
    """Exact canonical FP32 FLUX.2 VAE decode (prevents bf16-vae NaN black outputs)."""
    z = latents.detach().to(device=next(vae.parameters()).device, dtype=torch.float32)
    bn = vae.bn
    eps = float(vae.config.batch_norm_eps)
    z = z * (bn.running_var.float() + eps).sqrt().to(z).view(1, -1, 1, 1) + bn.running_mean.float().to(z).view(1, -1, 1, 1)
    b, c, h, w = z.shape
    z = z.reshape(b, c // 4, 2, 2, h, w).permute(0, 1, 4, 2, 5, 3).reshape(b, c // 4, 2 * h, 2 * w)
    out = vae.decode(z, return_dict=False)[0].float().clamp(-1.0, 1.0)
    return out


class _MiniRMSNorm(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        y = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-6)
        return y.to(x.dtype) * self.weight


class _MiniBlock(nn.Module):
    def __init__(self, dim: int, ffn_dim: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.norm1 = _MiniRMSNorm(dim)
        self.norm2 = _MiniRMSNorm(dim)
        self.proj = nn.ModuleDict({
            "q": nn.Linear(dim, dim, bias=False),
            "k": nn.Linear(dim, dim, bias=False),
            "v": nn.Linear(dim, dim, bias=False),
            "o": nn.Linear(dim, dim, bias=False),
            "ffn_up_gate": nn.Linear(dim, 2 * ffn_dim, bias=False),
            "ffn_down": nn.Linear(ffn_dim, dim, bias=False),
        })

    def forward(self, x: Tensor, modulation: Tensor) -> Tensor:
        shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = modulation.unbind(1)
        y = self.norm1(x) * (1.0 + scale_a[:, None]) + shift_a[:, None]
        dtype = self.proj["q"].weight.dtype
        y = y.to(dtype)
        b, s, d = y.shape
        hd = d // self.heads
        q = self.proj["q"](y).view(b, s, self.heads, hd).transpose(1, 2)
        k = self.proj["k"](y).view(b, s, self.heads, hd).transpose(1, 2)
        v = self.proj["v"](y).view(b, s, self.heads, hd).transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, s, d)
        x = x + self.proj["o"](attn) * gate_a[:, None]
        y2 = self.norm2(x) * (1.0 + scale_f[:, None]) + shift_f[:, None]
        hidden, gate = self.proj["ffn_up_gate"](y2.to(dtype)).chunk(2, dim=-1)
        act = F.silu(gate) * hidden
        return x + self.proj["ffn_down"](act) * gate_f[:, None]


class MiniMOSSTransformer(nn.Module):
    """Tiny structural clone of OpenMOSS MOSSImageTransformer for fast CPU unit/integration tests.

    Preserves exact attribute names (layers.N.proj.{q,k,v,o,ffn_up_gate,ffn_down},
    time_embedding.{0,2}, shared_block_modulation, video_head_modulation) and forward signature.
    """

    def __init__(
        self,
        dim: int = 32,
        ffn_dim: int = 64,
        num_heads: int = 4,
        num_layers: int = 4,
        text_dim: int = 16,
        freq_dim: int = 16,
        latent_channels: int = 8,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.freq_dim = freq_dim
        self.latent_channels = latent_channels
        self.video_embedder = nn.Linear(latent_channels, dim)
        self.text_embedder = nn.Linear(text_dim, dim)
        self.time_embedding = nn.Sequential(nn.Linear(freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.shared_block_modulation = nn.Linear(dim, 6 * dim)
        self.layers = nn.ModuleList([_MiniBlock(dim, ffn_dim, num_heads) for _ in range(num_layers)])
        self.final_norm_video = _MiniRMSNorm(dim)
        self.final_linear_video = nn.Linear(dim, latent_channels, bias=False)
        self.video_head_modulation = nn.Linear(dim, 2 * dim)

    def forward(
        self,
        hidden_states: Tensor,
        timestep: Tensor,
        encoder_hidden_states: Tensor,
        encoder_attention_mask: Optional[Tensor] = None,
        return_dict: bool = False,
        skip_layers: Optional[Sequence[int]] = None,
    ) -> tuple[Tensor]:
        skip = frozenset(skip_layers or ())
        b, _, h, w = hidden_states.shape
        mask = encoder_attention_mask
        if mask is None:
            mask = torch.ones(encoder_hidden_states.shape[:2], dtype=torch.bool, device=hidden_states.device)
        times = torch.as_tensor(timestep, device=hidden_states.device, dtype=torch.float32).reshape(-1).expand(b)
        half = self.freq_dim // 2
        freq = 10000.0 ** (-torch.arange(half, device=times.device, dtype=torch.float64) / float(half))
        phase = times.double()[:, None] * freq
        emb = torch.cat((phase.cos(), phase.sin()), dim=-1).float()
        t_vec = self.time_embedding(emb.to(self.time_embedding[0].weight.dtype)).float()
        mod = self.shared_block_modulation(t_vec.to(self.shared_block_modulation.weight.dtype)).view(b, 6, -1)
        head = self.video_head_modulation(t_vec.to(self.video_head_modulation.weight.dtype)).view(b, 2, -1)

        outs: list[Tensor] = []
        for i in range(b):
            ctx = encoder_hidden_states[i : i + 1, mask[i].bool()]
            vid = hidden_states[i : i + 1].flatten(2).transpose(1, 2)
            vid = self.video_embedder(vid.to(self.video_embedder.weight.dtype))
            txt = self.text_embedder(ctx.to(self.text_embedder.weight.dtype))
            x = torch.cat((vid, txt), dim=1)
            for li, layer in enumerate(self.layers):
                if li not in skip:
                    x = layer(x, mod[i : i + 1])
            v_out = self.final_norm_video(x[:, : h * w].to(self.final_norm_video.weight.dtype))
            v_out = v_out * (1.0 + head[i : i + 1, 1, None]) + head[i : i + 1, 0, None]
            v_out = self.final_linear_video(v_out.to(self.final_linear_video.weight.dtype))
            outs.append(v_out.transpose(1, 2).reshape(1, -1, h, w))
        sample = torch.cat(outs, dim=0)
        if return_dict:
            class _Out:
                def __init__(self, s: Tensor) -> None:
                    self.sample = s
            return _Out(sample)  # type: ignore[return-value]
        return (sample,)
