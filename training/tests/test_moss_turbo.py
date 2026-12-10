"""Comprehensive CPU unit & mini-DiT end-to-end tests for moss-turbo-distill."""
from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import save_file

from moss_turbo.checkpoint import load_full_checkpoint, save_full_checkpoint
from moss_turbo.data import (
    ShardedEmbeddingCache,
    build_curated_sfw_prompts,
    collate_unpadded_embeds,
    load_prompt_manifest,
    save_prompt_manifest,
)
from moss_turbo.lora_adapters import (
    StyleLoRABank,
    adapter_mode,
    convert_split_to_fused_qkv_lora,
    extract_student_split_state_dict,
    parse_moss_lora_state_dict,
    student_frobenius_penalty,
    wrap_moss_transformer,
)
from moss_turbo.model_loader import MiniMOSSTransformer
from moss_turbo.objectives import (
    PreciseTeacherConfig,
    compute_purified_edmd_update,
    critic_flow_loss,
    edmd_surrogate_loss,
    endpoint_from_velocity,
    pdmd_project,
    precise_teacher_walk,
    precise_teacher_window_mask,
    renoise_linear,
    sap_dmd_purify,
)
from moss_turbo.schedule import (
    comfy_simple_sigmas,
    sample_calibrated_query_sigmas,
    sample_stratified_beta_sigmas,
)
from moss_turbo.train import MOSSDistillTrainer, TrainConfig, compute_tail_lr


class TestSchedules(unittest.TestCase):
    def test_comfy_simple_exact_grids(self) -> None:
        s8 = [round(x, 4) for x in comfy_simple_sigmas(8, shift=5.0).tolist()]
        self.assertEqual(s8, [1.0, 0.9722, 0.9375, 0.8929, 0.8333, 0.75, 0.625, 0.4167, 0.0])

        s10 = [round(x, 4) for x in comfy_simple_sigmas(10, shift=5.0).tolist()]
        self.assertEqual(s10, [1.0, 0.9783, 0.9524, 0.9211, 0.8824, 0.8333, 0.7692, 0.6818, 0.5556, 0.3571, 0.0])

        s12 = [round(x, 4) for x in comfy_simple_sigmas(12, shift=5.0).tolist()]
        self.assertEqual(
            s12,
            [1.0, 0.9822, 0.9617, 0.9375, 0.9092, 0.8753, 0.8333, 0.7815, 0.7149, 0.625, 0.5006, 0.3144, 0.0],
        )

    def test_calibrated_query_bounds(self) -> None:
        g = torch.Generator().manual_seed(7)
        s8 = comfy_simple_sigmas(8, shift=5.0)
        for k in range(8):
            sk, snext = float(s8[k]), float(s8[k + 1])
            q = sample_calibrated_query_sigmas(16, sk, snext, generator=g)
            self.assertEqual(tuple(q.shape), (16,))
            self.assertTrue(bool((q >= max(0.02, snext) - 1e-6).all()))
            self.assertTrue(bool((q <= 0.99 + 1e-6).all()))

    def test_stratified_beta_range(self) -> None:
        g = torch.Generator().manual_seed(42)
        t = sample_stratified_beta_sigmas(32, lo=0.02, hi=0.98, generator=g)
        self.assertTrue(bool((t >= 0.02).all() and (t <= 0.98).all()))
        self.assertAlmostEqual(float(t.mean()), 0.50, delta=0.08)


class TestObjectives(unittest.TestCase):
    def test_pdmd_orthogonality(self) -> None:
        torch.manual_seed(1)
        d = torch.randn(4, 8, 8, 8)
        r = torch.randn(4, 8, 8, 8)
        d_perp, frac = pdmd_project(d, r)
        dot = (d_perp * r).sum(dim=(1, 2, 3)).abs().max().item()
        self.assertLess(dot, 1e-4)
        self.assertGreater(frac, 0.0)

    def test_sap_dmd_clamps_spike_and_preserves_phase(self) -> None:
        torch.manual_seed(2)
        d = torch.randn(2, 4, 16, 16) * 0.1
        # Inject strong DC/low-frequency spike
        d[:, :, :, :] += 5.0
        purified, clamped_frac = sap_dmd_purify(d, k_sigma=1.0)
        self.assertGreater(clamped_frac, 0.0)
        spec_in = torch.fft.fft2(d, dim=(-2, -1))
        spec_out = torch.fft.fft2(purified, dim=(-2, -1))
        # Complex phase difference where amplitude > 1e-3 must be ~0
        mask = spec_in.abs() > 1e-3
        phase_diff = torch.angle(spec_in[mask] * spec_out[mask].conj()).abs().max().item()
        self.assertLess(phase_diff, 1e-4)
        # DC spike amplitude should be reduced
        self.assertLess(float(spec_out[:, :, 0, 0].abs().mean()), float(spec_in[:, :, 0, 0].abs().mean()))

    def test_precise_teacher_final_step_only_and_identity(self) -> None:
        s8 = comfy_simple_sigmas(8, shift=5.0)
        cfg = PreciseTeacherConfig(nodes=4)
        q = torch.tensor([0.20, 0.35])
        # Must be FALSE on intermediate steps 0..6
        for k in range(7):
            m = precise_teacher_window_mask(q, k, 8, s8, cfg)
            self.assertFalse(bool(m.any()))
        # Must be TRUE on final step k == 7 for q <= 0.4167
        m_last = precise_teacher_window_mask(q, 7, 8, s8, cfg)
        self.assertTrue(bool(m_last.all()))

        # Constant linear velocity field: walk end_x0 == x_t - t * v_bar identically
        x_t = torch.randn(2, 4, 4, 4)
        t = torch.tensor([0.30, 0.40])
        v_const = torch.randn_like(x_t)

        def guided_fn(x: torch.Tensor, tt: torch.Tensor) -> torch.Tensor:
            return v_const + 0.1 * tt.view(-1, 1, 1, 1)

        v_bar, _, end_x0 = precise_teacher_walk(guided_fn, x_t, t, nodes=4)
        recon = endpoint_from_velocity(x_t, v_bar, t)
        self.assertLess(float((recon - end_x0).abs().max().item()), 1e-5)

    def test_edmd_surrogate_gradient_direction(self) -> None:
        xs = torch.randn(2, 4, 4, 4, requires_grad=True)
        xt = torch.zeros_like(xs)
        xc = xs.detach().clone()  # critic matches student -> direction = xs - 0 = +xs
        upd, stats = compute_purified_edmd_update(xs, xt, xc, use_pdmd=False, sap_k_sigma=0.0)
        loss = edmd_surrogate_loss(xs, upd)
        loss.backward()
        assert xs.grad is not None
        # Per-sample gradient is +xs[i] / Z_i so gradient descent pulls each sample directly toward xt=0
        for i in range(xs.shape[0]):
            cos_i = torch.nn.functional.cosine_similarity(
                xs.grad[i].flatten(), xs.detach()[i].flatten(), dim=0
            ).item()
            self.assertGreater(cos_i, 0.99999)
        self.assertEqual(stats["nonfinite_elems"], 0.0)

    def test_critic_flow_loss_zero_at_exact_target(self) -> None:
        x0 = torch.randn(2, 4, 4, 4)
        eps = torch.randn_like(x0)
        self.assertLess(float(critic_flow_loss(eps - x0, x0, eps).item()), 1e-10)
        xt = renoise_linear(x0, eps, 0.5)
        self.assertLess(float((xt - 0.5 * (x0 + eps)).abs().max().item()), 1e-6)


class TestAdaptersAndQKV(unittest.TestCase):
    def test_frobenius_exact_formula_and_split_fused_parity(self) -> None:
        torch.manual_seed(3)
        model = MiniMOSSTransformer(dim=32, ffn_dim=64, num_heads=4, num_layers=3, text_dim=16, freq_dim=16, latent_channels=8)
        adapters = wrap_moss_transformer(model, block_student_rank=8, mod_student_rank=4, block_critic_rank=6, mod_critic_rank=4)
        # 3 * 6 + 4 = 22 modules
        self.assertEqual(len(adapters), 22)

        with torch.no_grad():
            for m in adapters.values():
                m.student_up.weight.normal_(0.0, 0.02)

        # Verify O(r^2 d) Frobenius equals dense ||s * B @ A||_F^2
        m0 = adapters["layers.0.proj.q"]
        fast = float(m0.frobenius_delta_sq().item())
        dense_w = (m0.student_alpha / m0.student_rank) * (m0.student_up.weight @ m0.student_down.weight)
        exact = float(dense_w.square().sum().item())
        self.assertAlmostEqual(fast, exact, places=5)
        self.assertGreater(float(student_frobenius_penalty(adapters).item()), 0.0)

        # Verify Split-QKV -> Fused-QKV bit-parity (<1e-6) AND round-trip parsing back to Split-QKV
        split_sd = extract_student_split_state_dict(adapters, dtype=torch.float32)
        fused_sd = convert_split_to_fused_qkv_lora(split_sd)
        parsed_back = parse_moss_lora_state_dict(fused_sd, dtype=torch.float32)

        x = torch.randn(3, 32, dtype=torch.float32)
        for i in range(3):
            stem = f"diffusion_model.layers.{i}.proj"
            qs = []
            for p in ("q", "k", "v"):
                d = split_sd[f"{stem}.{p}.lora_down.weight"]
                u = split_sd[f"{stem}.{p}.lora_up.weight"]
                a = float(split_sd[f"{stem}.{p}.alpha"].item())
                qs.append((x @ d.T) @ u.T * (a / d.shape[0]))
            ref = torch.cat(qs, dim=-1)

            df = fused_sd[f"{stem}.qkv.lora_down.weight"]
            uf = fused_sd[f"{stem}.qkv.lora_up.weight"]
            af = float(fused_sd[f"{stem}.qkv.alpha"].item())
            got = (x @ df.T) @ uf.T * (af / df.shape[0])
            self.assertLess(float((ref - got).abs().max().item()), 1e-6)

            # Check parse_moss_lora_state_dict recovers q/k/v identically from fused_sd
            backs = []
            for p in ("q", "k", "v"):
                bd, bu, bs = parsed_back[f"layers.{i}.proj.{p}"]
                backs.append((x @ bd.T) @ bu.T * bs)
            self.assertLess(float((ref - torch.cat(backs, dim=-1)).abs().max().item()), 1e-6)

    def test_style_lora_dropout_symmetric_and_zero_grad(self) -> None:
        torch.manual_seed(4)
        model = MiniMOSSTransformer(dim=32, ffn_dim=64, num_heads=4, num_layers=2, text_dim=16, freq_dim=16, latent_channels=8)
        adapters = wrap_moss_transformer(model, block_student_rank=4, mod_student_rank=4, block_critic_rank=4, mod_critic_rank=4)

        with tempfile.TemporaryDirectory() as td:
            style_paths = []
            for s_idx in range(2):
                sd = {}
                for i in range(2):
                    for p in ("q", "k", "v", "o", "ffn_up_gate", "ffn_down"):
                        base = adapters[f"layers.{i}.proj.{p}"].base
                        sd[f"diffusion_model.layers.{i}.proj.{p}.lora_down.weight"] = torch.randn(4, base.in_features) * 0.05
                        sd[f"diffusion_model.layers.{i}.proj.{p}.lora_up.weight"] = torch.randn(base.out_features, 4) * 0.05
                        sd[f"diffusion_model.layers.{i}.proj.{p}.alpha"] = torch.tensor(4.0)
                sp = Path(td) / f"style_{s_idx}.safetensors"
                save_file(sd, str(sp))
                style_paths.append((f"style_{s_idx}", sp))

            bank = StyleLoRABank(style_paths, device="cpu", dtype=torch.float32)
            rng = torch.Generator().manual_seed(99)
            info = bank.attach_cycle_style(adapters, rng, bare_prob=0.0, pair_prob=1.0, rank_keep_prob=0.85)
            self.assertEqual(info["mode"], "pair")

            # At initialization (student_up=0, critic_up=0), Teacher == Student == Critic WITH active styles!
            lat = torch.randn(2, 8, 4, 4)
            emb = torch.randn(2, 5, 16)
            msk = torch.ones(2, 5, dtype=torch.bool)
            t = torch.tensor([500.0, 500.0])
            with adapter_mode(adapters, "teacher"):
                y_t = model(lat, t, emb, msk)[0]
            with adapter_mode(adapters, "student"):
                y_s = model(lat, t, emb, msk)[0]
            with adapter_mode(adapters, "critic"):
                y_c = model(lat, t, emb, msk)[0]
            self.assertLess(float((y_t - y_s).abs().max().item()), 1e-6)
            self.assertLess(float((y_t - y_c).abs().max().item()), 1e-6)

            # Backward through student must NEVER create gradients on frozen style weights or base weights
            with adapter_mode(adapters, "student"):
                out = model(lat, t, emb, msk)[0]
                out.square().mean().backward()
            for w_dict in bank.weights:
                for down, up, _ in w_dict.values():
                    self.assertFalse(down.requires_grad)
                    self.assertFalse(up.requires_grad)
                    self.assertIsNone(down.grad)
                    self.assertIsNone(up.grad)
            for m in adapters.values():
                self.assertIsNone(m.base.weight.grad)


class TestEndToEndTrainerAndResume(unittest.TestCase):
    def test_prompts_cache_and_full_state_resume_exact(self) -> None:
        items = build_curated_sfw_prompts(count=1000, seed=123)
        self.assertEqual(len(items), 1000)
        self.assertEqual(len({it.text for it in items}), 1000)
        cats = {it.category for it in items}
        self.assertEqual(cats, {"anime_anatomy", "painting_media", "general_scene", "bilingual_layout"})

        with tempfile.TemporaryDirectory() as td:
            mp = Path(td) / "prompts.jsonl"
            save_prompt_manifest(items, mp)
            reloaded = load_prompt_manifest(mp)
            self.assertEqual(len(reloaded), 1000)

            # Mini sharded cache with variable unpadded lengths
            cache_dir = Path(td) / "cache"
            cache_dir.mkdir()
            torch.save(torch.randn(3, 16), cache_dir / "empty_embed.pt")
            recs = [
                {"prompt_id": f"p{i}", "width": 64, "height": 64, "embed": torch.randn(3 + (i % 4), 16)}
                for i in range(12)
            ]
            torch.save(recs[:6], cache_dir / "shard_0000.pt")
            torch.save(recs[6:], cache_dir / "shard_0001.pt")
            import json
            (cache_dir / "index.json").write_text(json.dumps({
                "total": 12,
                "shards": [
                    {"file": "shard_0000.pt", "start": 0, "end": 6},
                    {"file": "shard_0001.pt", "start": 6, "end": 12},
                ],
            }))
            cache = ShardedEmbeddingCache(cache_dir)
            emb, mask = collate_unpadded_embeds([cache.get(0), cache.get(2)], device="cpu")
            self.assertEqual(tuple(emb.shape), (2, 5, 16))
            self.assertEqual(mask.sum(dim=1).tolist(), [3, 5])

            # Mini-DiT full training smoke + full-state checkpoint & resume
            def make_trainer(ckpt_root: Path) -> MOSSDistillTrainer:
                torch.manual_seed(77)
                model = MiniMOSSTransformer(dim=32, ffn_dim=64, num_heads=4, num_layers=3, text_dim=16, freq_dim=16, latent_channels=8)
                cfg = TrainConfig(
                    block_student_rank=4,
                    mod_student_rank=4,
                    block_critic_rank=4,
                    mod_critic_rank=4,
                    step_choices=(4,),
                    step_probs=(1.0,),
                    stage1_warmup_steps=1,
                    critic_warmup_steps=1,
                    total_student_steps=3,
                    critic_steps_per_student=1,
                    effective_batch_size=2,
                    micro_batch_size=2,
                    uncond_skip_layers=(1,),
                    precise_teacher_nodes=2,
                    save_every=1,
                    seed=2026,
                )

                def provider(cursor: int, bs: int):
                    rs = [cache.get(cursor + i) for i in range(bs)]
                    ce, cm = collate_unpadded_embeds(rs, device="cpu")
                    ee = cache.empty_embed.unsqueeze(0).expand(bs, -1, -1).contiguous()
                    em = torch.ones((bs, cache.empty_embed.shape[0]), dtype=torch.bool)
                    return ce, cm, ee, em, (4, 4)

                return MOSSDistillTrainer(
                    transformer=model,
                    cfg=cfg,
                    batch_provider=provider,
                    latent_channels=8,
                    device="cpu",
                    ckpt_root=ckpt_root,
                )

            ckpt_dir = Path(td) / "ckpts"
            t1 = make_trainer(ckpt_dir)
            smoke = t1.run_smoke_gate(cycles=2)
            self.assertTrue(smoke["ok"])
            self.assertLess(smoke["max_qkv_diff"], 1e-5)

            # Train full short run -> save -> resume in fresh trainer -> verify exact weight & counter restoration
            t2 = make_trainer(ckpt_dir / "run2")
            t2.train()
            self.assertEqual(t2.global_step, 3)
            self.assertTrue((ckpt_dir / "run2" / "LATEST.json").exists())
            self.assertTrue((ckpt_dir / "run2" / "step_000003" / "moss_turbo_ema_s000003_comfy_fused_qkv.safetensors").exists())

            t3 = make_trainer(ckpt_dir / "run2")
            resumed = t3.resume(ckpt_dir / "run2")
            self.assertEqual(resumed["step"], 3)
            self.assertTrue(resumed["has_trainer_rng"])
            self.assertIsInstance(json.dumps({"event": "resumed", **resumed}), str)
            self.assertEqual(t3.cycle_step_index, t2.cycle_step_index)
            self.assertEqual(t3.data_cursor, t2.data_cursor)
            for k in t2.adapters:
                d_diff = (t2.adapters[k].student_up.weight - t3.adapters[k].student_up.weight).abs().max().item()
                self.assertLess(d_diff, 1e-7)
                c_diff = (t2.adapters[k].critic_up.weight - t3.adapters[k].critic_up.weight).abs().max().item()
                self.assertLess(c_diff, 1e-7)

            # Bitwise RNG-preserving continuation test: continuous step 4 == resumed step 4!
            m_cont = t2.step_stage2_cycle()
            m_res = t3.step_stage2_cycle()
            self.assertEqual(m_cont["k"], m_res["k"])
            self.assertAlmostEqual(m_cont["student_loss"], m_res["student_loss"], places=5)
            for k in t2.adapters:
                step4_diff = (t2.adapters[k].student_up.weight - t3.adapters[k].student_up.weight).abs().max().item()
                self.assertLess(step4_diff, 1e-6)

    def test_tail_lr_decay(self) -> None:
        self.assertAlmostEqual(compute_tail_lr(1000, 1e-5, 1800, 400), 1e-5)
        self.assertAlmostEqual(compute_tail_lr(1900, 1e-5, 1800, 400), 0.5e-5, places=10)
        self.assertAlmostEqual(compute_tail_lr(2200, 1e-5, 1800, 400), 0.0, places=10)

    def test_dual_artifact_fp32_merge_split_and_fused_base(self) -> None:
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
        from export_dual_artifacts import merge_lora_into_base_fp32, stochastic_round_bf16

        torch.manual_seed(11)
        model = MiniMOSSTransformer(dim=16, ffn_dim=32, num_heads=2, num_layers=2, text_dim=8, freq_dim=8, latent_channels=4)
        adapters = wrap_moss_transformer(model, block_student_rank=4, mod_student_rank=4, block_critic_rank=4, mod_critic_rank=4)
        with torch.no_grad():
            for m in adapters.values():
                m.student_up.weight.normal_(0.0, 0.01)

        split_lora = extract_student_split_state_dict(adapters, dtype=torch.float32)

        # Build a synthetic Fused-QKV base state dict (matching ComfyUI's proj.qkv layout)
        base_fused = {}
        for i in range(2):
            q = adapters[f"layers.{i}.proj.q"].base.weight.detach().float()
            k = adapters[f"layers.{i}.proj.k"].base.weight.detach().float()
            v = adapters[f"layers.{i}.proj.v"].base.weight.detach().float()
            base_fused[f"layers.{i}.proj.qkv.weight"] = torch.cat([q, k, v], dim=0)
            for p in ("o", "ffn_up_gate", "ffn_down"):
                base_fused[f"layers.{i}.proj.{p}.weight"] = adapters[f"layers.{i}.proj.{p}"].base.weight.detach().float()
        for k in ("time_embedding.0", "time_embedding.2", "shared_block_modulation", "video_head_modulation"):
            base_fused[f"{k}.weight"] = adapters[k].base.weight.detach().float()

        merged, stats = merge_lora_into_base_fp32(base_fused, split_lora, output_dtype="fp32")
        self.assertEqual(stats["applied_adapters"], stats["expected_adapters"])
        # Verify merged qkv output matches base + split LoRA bit-for-bit
        x = torch.randn(3, 16)
        ref_parts = []
        for p in ("q", "k", "v"):
            m = adapters[f"layers.0.proj.{p}"]
            with adapter_mode(adapters, "student"):
                ref_parts.append(m(x))
        ref_qkv = torch.cat(ref_parts, dim=-1)
        got_qkv = x @ merged["layers.0.proj.qkv.weight"].T
        self.assertLess(float((ref_qkv - got_qkv).abs().max().item()), 1e-5)

        # Verify stochastic BF16 rounding preserves sub-ULP delta in expectation
        base_val = torch.full((4096,), 0.01440, dtype=torch.float32)
        delta_val = 2.0e-5  # below BF16 half-ULP (3.05e-5) -> naive BF16 rounds 100% to 0!
        sr = stochastic_round_bf16(base_val + delta_val, generator=torch.Generator().manual_seed(5))
        naive = (base_val + delta_val).to(torch.bfloat16)
        self.assertAlmostEqual(float((naive.float() - base_val.to(torch.bfloat16).float()).mean()), 0.0, places=7)
        self.assertGreater(float((sr.float() - base_val.to(torch.bfloat16).float()).mean()), 1.0e-5)

    def test_dual_adapter_bf16_tensor_core_and_fp32_master_grads(self) -> None:
        from moss_turbo.lora_adapters import ActiveStyleSlice, DualAdapterLinear

        torch.manual_seed(99)
        base = torch.nn.Linear(32, 24, bias=False).to(torch.bfloat16)
        mod = DualAdapterLinear(base, "layers.0.proj.q", student_rank=8, critic_rank=4)
        with torch.no_grad():
            mod.student_up.weight.normal_(0.0, 0.05)
        st_down = torch.randn(4, 32, dtype=torch.bfloat16)
        st_up = torch.randn(24, 4, dtype=torch.bfloat16) * 0.05
        st_mask = torch.tensor([1.0, 0.0, 1.0, 1.0], dtype=torch.bfloat16)
        mod.active_styles = (ActiveStyleSlice(down=st_down, up=st_up, scale=0.8, rank_mask=st_mask),)

        x_bf16 = torch.randn(2, 16, 32, dtype=torch.bfloat16)
        mod.mode = "student"
        y = mod(x_bf16)
        self.assertEqual(y.dtype, torch.bfloat16)

        # Reference in FP32
        x32 = x_bf16.float()
        ref_base = torch.nn.functional.linear(x32, base.weight.float())
        ref_st = torch.nn.functional.linear(torch.nn.functional.linear(x32, st_down.float()) * st_mask.float(), st_up.float()) * 0.8
        ref_stu = mod.student_up(mod.student_down(x32)) * mod.student_scale()
        ref = (ref_base + ref_st + ref_stu).to(torch.bfloat16)
        self.assertLess(float((y.float() - ref.float()).abs().max().item()), 0.05)

        # Backward accumulates FP32 grads into FP32 master weights, zero grad on base/style
        y.float().square().mean().backward()
        self.assertIsNotNone(mod.student_down.weight.grad)
        self.assertEqual(mod.student_down.weight.grad.dtype, torch.float32)
        self.assertEqual(mod.student_up.weight.grad.dtype, torch.float32)
        self.assertTrue(torch.isfinite(mod.student_down.weight.grad).all())
        self.assertIsNone(base.weight.grad)

        # Bare teacher fast-path returns exact base(x)
        mod.active_styles = ()
        mod.mode = "teacher"
        y_t = mod(x_bf16)
        self.assertTrue(torch.equal(y_t, base(x_bf16)))

    def test_phase2_k0_and_low_noise_anchors_with_tail_decay(self) -> None:
        torch.manual_seed(321)
        model = MiniMOSSTransformer(dim=16, ffn_dim=32, num_heads=2, num_layers=2, text_dim=8, freq_dim=8, latent_channels=4)
        cfg = TrainConfig(
            block_student_rank=4,
            mod_student_rank=4,
            block_critic_rank=4,
            mod_critic_rank=4,
            step_choices=(4,),
            step_probs=(1.0,),
            stage1_warmup_steps=0,
            critic_warmup_steps=0,
            total_student_steps=4,
            critic_steps_per_student=2,
            critic_rollout_reuse=2,
            effective_batch_size=2,
            micro_batch_size=1,
            lr_main=1e-4,
            decay_start_step=1,
            decay_steps=3,
            teacher_cfg_high=3.0,
            teacher_cfg_low=2.75,
            teacher_slg_cutoff=0.15,
            low_noise_vel_lambda=0.10,
            k0_anchor_lambda=0.25,
            precise_teacher_nodes=2,
            seed=77,
        )

        def provider(cursor: int, bs: int):
            ce = torch.randn(bs, 3, 8)
            cm = torch.ones(bs, 3, dtype=torch.bool)
            ee = torch.randn(bs, 1, 8)
            em = torch.ones(bs, 1, dtype=torch.bool)
            return ce, cm, ee, em, (4, 4)

        tr = MOSSDistillTrainer(transformer=model, cfg=cfg, batch_provider=provider, latent_channels=4, device="cpu")
        log = tr.train()
        self.assertEqual(len(log), 4)
        self.assertEqual(log[0]["k"], 0)
        self.assertTrue(all(not m["skipped_nonfinite"] and math.isfinite(m["student_loss"]) for m in log))
        self.assertGreater(log[0]["lr"], log[-1]["lr"])

    def test_tier_b_convrot_int8_and_bf16_preservation(self) -> None:
        import json as _json
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
        from export_dual_artifacts import (
            build_regular_hadamard,
            export_int8_convrot_from_base,
            merge_lora_into_base_fp32,
            stochastic_round_bf16,
        )

        # Regular Hadamard orthogonality & constant row sum
        h16 = build_regular_hadamard(16)
        self.assertLess(float((h16 @ h16.T - torch.eye(16)).abs().max().item()), 1e-6)
        self.assertLess(float((h16.sum(dim=-1) - 1.0).abs().max().item()), 1e-6)
        h256 = build_regular_hadamard(256)
        self.assertLess(float((h256 @ h256.T - torch.eye(256)).abs().max().item()), 1e-5)

        # Stochastic BF16 rounding unbiased for negative values as well
        neg_base = torch.full((4096,), -0.01440, dtype=torch.float32)
        neg_delta = -2.0e-5
        neg_sr = stochastic_round_bf16(neg_base + neg_delta, generator=torch.Generator().manual_seed(7))
        self.assertLess(float((neg_sr.float() - neg_base.to(torch.bfloat16).float()).mean()), -1.0e-5)

        torch.manual_seed(55)
        model = MiniMOSSTransformer(dim=16, ffn_dim=32, num_heads=2, num_layers=2, text_dim=16, freq_dim=16, latent_channels=4)
        adapters = wrap_moss_transformer(model, block_student_rank=4, mod_student_rank=4, block_critic_rank=4, mod_critic_rank=4)
        with torch.no_grad():
            for m in adapters.values():
                m.student_up.weight.normal_(0.0, 0.05)
        split_lora = extract_student_split_state_dict(adapters, dtype=torch.float32)

        # Build split-QKV BF16 base dict + FP32 rope.bands + untouched BF16 norm
        base_split: dict[str, torch.Tensor] = {
            "rope.bands": torch.linspace(1.0, 16.0, 16, dtype=torch.float32),
            "layers.0.norm1.weight": torch.ones(16, dtype=torch.bfloat16),
            "layers.1.norm1.weight": torch.ones(16, dtype=torch.bfloat16),
        }
        for i in range(2):
            for p in ("q", "k", "v", "o", "ffn_up_gate", "ffn_down"):
                base_split[f"layers.{i}.proj.{p}.weight"] = adapters[f"layers.{i}.proj.{p}"].base.weight.detach().to(torch.bfloat16)
        for k in ("time_embedding.0", "time_embedding.2", "shared_block_modulation", "video_head_modulation"):
            base_split[f"{k}.weight"] = adapters[k].base.weight.detach().to(torch.bfloat16)

        # BF16 stochastic merge keeps rope.bands FP32 and untouched norm bit-exact
        bf16_sd, bf16_stats = merge_lora_into_base_fp32(base_split, split_lora, output_dtype="bf16_stochastic")
        self.assertEqual(bf16_stats["applied_adapters"], bf16_stats["expected_adapters"])
        self.assertEqual(bf16_sd["rope.bands"].dtype, torch.float32)
        self.assertTrue(torch.equal(bf16_sd["rope.bands"], base_split["rope.bands"]))
        self.assertTrue(torch.equal(bf16_sd["layers.0.norm1.weight"], base_split["layers.0.norm1.weight"]))

        # ConvRot INT8 export from split-QKV base fuses QKV and matches comfy_kitchen schema
        int8_sd, q_stats = export_int8_convrot_from_base(base_split, split_lora, group_size=16)
        self.assertEqual(q_stats["applied_adapters"], q_stats["expected_adapters"])
        self.assertEqual(int(q_stats["quantized_linears"]), 8)  # 2 layers * 4 projections (qkv, o, ffn_up_gate, ffn_down)
        self.assertLess(q_stats["max_rel_quant_err"], 0.015)
        self.assertEqual(int8_sd["rope.bands"].dtype, torch.float32)
        self.assertNotIn("layers.0.proj.q.weight", int8_sd)
        self.assertEqual(int8_sd["layers.0.proj.qkv.weight"].dtype, torch.int8)
        self.assertEqual(tuple(int8_sd["layers.0.proj.qkv.weight"].shape), (48, 16))
        self.assertEqual(int8_sd["layers.0.proj.qkv.weight_scale"].dtype, torch.float32)
        self.assertEqual(tuple(int8_sd["layers.0.proj.qkv.weight_scale"].shape), (48, 1))
        q_cfg = _json.loads(bytes(int8_sd["layers.0.proj.qkv.comfy_quant"].tolist()).decode("utf-8"))
        self.assertEqual(q_cfg, {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 16})
        a_cfg = _json.loads(bytes(int8_sd["layers.0.comfy_attention.config"].tolist()).decode("utf-8"))
        self.assertEqual(a_cfg, {"attention": "comfy_kitchen_int8"})

        # Online activation rotation forward equivalence: (rotate(x) @ W_int8.T) * scale ~= x @ W_fp32_merged.T
        fp32_sd, _ = merge_lora_into_base_fp32(base_split, split_lora, output_dtype="fp32")
        w_ref = torch.cat([fp32_sd["layers.0.proj.q.weight"], fp32_sd["layers.0.proj.k.weight"], fp32_sd["layers.0.proj.v.weight"]], dim=0)
        x = torch.randn(5, 16)
        y_ref = x @ w_ref.T
        x_rot = x @ h16
        y_int8 = (x_rot @ int8_sd["layers.0.proj.qkv.weight"].float().T) * int8_sd["layers.0.proj.qkv.weight_scale"].T
        rel_err = float((y_ref - y_int8).norm().item()) / float(y_ref.norm().item())
        self.assertLess(rel_err, 0.015)


if __name__ == "__main__":
    unittest.main()
