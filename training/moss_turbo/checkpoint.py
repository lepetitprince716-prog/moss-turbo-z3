"""Full-state atomic checkpoint & lossless resume (Student + EMA + Critic + 2x AdamW + RNG + Cursor)."""
from __future__ import annotations

import json
import os
import random
import subprocess
from pathlib import Path
from typing import Any, Mapping, Optional

import numpy as np
import torch

from .lora_adapters import DualAdapterLinear, StudentEMA, save_dual_lora_artifacts


def _capture_rng() -> dict[str, Any]:
    state: dict[str, Any] = {
        "py": random.getstate(),
        "np": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng(state: Mapping[str, Any]) -> None:
    if "py" in state:
        random.setstate(state["py"])
    if "np" in state:
        np.random.set_state(state["np"])
    if "torch_cpu" in state:
        torch.set_rng_state(state["torch_cpu"])
    if "torch_cuda" in state and torch.cuda.is_available():
        saved = state["torch_cuda"]
        if len(saved) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all(saved)


def save_full_checkpoint(
    ckpt_root: str | Path,
    *,
    step: int,
    stage: str,
    cycle_step_index: int,
    data_cursor: int,
    adapters: Mapping[str, DualAdapterLinear],
    ema: StudentEMA,
    opt_student: torch.optim.Optimizer,
    opt_critic: torch.optim.Optimizer,
    trainer_rng_state: Optional[torch.Tensor] = None,
    extra_meta: Optional[Mapping[str, Any]] = None,
    sync_cmd: Optional[str] = None,
) -> Path:
    """Atomically write full resume bundle + lightweight Split/Fused EMA LoRAs."""
    root = Path(ckpt_root)
    ckpt_dir = root / f"step_{step:06d}"
    tmp_dir = root / f".tmp_step_{step:06d}"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    adapter_tensors = {
        k: {
            "student_down": m.student_down.weight.detach().cpu().float(),
            "student_up": m.student_up.weight.detach().cpu().float(),
            "critic_down": m.critic_down.weight.detach().cpu().float(),
            "critic_up": m.critic_up.weight.detach().cpu().float(),
        }
        for k, m in sorted(adapters.items())
    }
    bundle = {
        "step": int(step),
        "stage": str(stage),
        "cycle_step_index": int(cycle_step_index),
        "data_cursor": int(data_cursor),
        "adapters": adapter_tensors,
        "ema": ema.state_dict(),
        "opt_student": opt_student.state_dict(),
        "opt_critic": opt_critic.state_dict(),
        "rng": _capture_rng(),
        "trainer_rng": trainer_rng_state.detach().cpu().clone() if trainer_rng_state is not None else None,
        "extra_meta": dict(extra_meta or {}),
    }
    torch.save(bundle, tmp_dir / "full_state.pt")
    save_dual_lora_artifacts(adapters, tmp_dir, f"moss_turbo_ema_s{step:06d}", ema=ema, dtype=torch.bfloat16)
    meta = {
        "step": int(step),
        "stage": str(stage),
        "cycle_step_index": int(cycle_step_index),
        "data_cursor": int(data_cursor),
        "ema_updates": int(ema.updates),
        **(dict(extra_meta or {})),
    }
    (tmp_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # Atomic promote without irreversible deletion: if step dir exists, rename it to .prev first.
    if ckpt_dir.exists():
        backup = root / f"step_{step:06d}.prev_{os.getpid()}"
        ckpt_dir.rename(backup)
    tmp_dir.rename(ckpt_dir)

    latest_ptr = root / "LATEST.json"
    tmp_ptr = root / ".LATEST.json.tmp"
    tmp_ptr.write_text(json.dumps({"latest_dir": ckpt_dir.name, **meta}, indent=2), encoding="utf-8")
    tmp_ptr.replace(latest_ptr)

    if sync_cmd:
        cmd = sync_cmd.replace("{CKPT_DIR}", str(ckpt_dir)).replace("{ROOT}", str(root))
        res = subprocess.run(cmd, shell=True, check=False)
        if res.returncode != 0:
            print(f"[WARN] checkpoint sync command exited {res.returncode} (local checkpoint {ckpt_dir} is intact)", flush=True)
    return ckpt_dir


def load_full_checkpoint(
    ckpt_dir_or_root: str | Path,
    *,
    adapters: Mapping[str, DualAdapterLinear],
    ema: StudentEMA,
    opt_student: torch.optim.Optimizer,
    opt_critic: torch.optim.Optimizer,
    device: torch.device | str,
    restore_rng: bool = True,
) -> dict[str, Any]:
    """Load full resume bundle cleanly onto ``device`` and return restored loop counters."""
    p = Path(ckpt_dir_or_root)
    if (p / "LATEST.json").exists():
        latest = json.loads((p / "LATEST.json").read_text(encoding="utf-8"))
        p = p / latest["latest_dir"]
    state_file = p / "full_state.pt"
    if not state_file.exists():
        raise FileNotFoundError(f"Missing checkpoint state: {state_file}")

    bundle = torch.load(state_file, map_location="cpu", weights_only=False)
    saved_adapters = bundle["adapters"]
    if set(saved_adapters.keys()) != set(adapters.keys()):
        raise KeyError("Checkpoint adapter module set does not match live model")

    with torch.no_grad():
        for k, m in adapters.items():
            t = saved_adapters[k]
            m.student_down.weight.copy_(t["student_down"].to(device=device, dtype=torch.float32))
            m.student_up.weight.copy_(t["student_up"].to(device=device, dtype=torch.float32))
            m.critic_down.weight.copy_(t["critic_down"].to(device=device, dtype=torch.float32))
            m.critic_up.weight.copy_(t["critic_up"].to(device=device, dtype=torch.float32))

    ema.load_state_dict(bundle["ema"], device=device)
    opt_student.load_state_dict(bundle["opt_student"])
    opt_critic.load_state_dict(bundle["opt_critic"])
    _move_optimizer_state(opt_student, device)
    _move_optimizer_state(opt_critic, device)

    if restore_rng and "rng" in bundle:
        _restore_rng(bundle["rng"])

    return {
        "step": int(bundle["step"]),
        "stage": str(bundle["stage"]),
        "cycle_step_index": int(bundle["cycle_step_index"]),
        "data_cursor": int(bundle["data_cursor"]),
        "trainer_rng": bundle.get("trainer_rng"),
        "extra_meta": bundle.get("extra_meta", {}),
        "ckpt_dir": str(p),
    }


def _move_optimizer_state(opt: torch.optim.Optimizer, device: torch.device | str) -> None:
    dev = torch.device(device)
    for st in opt.state.values():
        for k, v in list(st.items()):
            if isinstance(v, torch.Tensor):
                st[k] = v.to(device=dev)
