from __future__ import annotations

import os
from pathlib import Path

import torch

from loopmem.rng import capture_rng, restore_rng


def ckpt_path(run_dir: Path, step: int | None = None) -> Path:
    if step is None:
        return run_dir / "ckpt_latest.pt"
    return run_dir / f"ckpt_step{step:07d}.pt"


def save_checkpoint(
    path: Path,
    *,
    model,
    optimizer,
    scheduler,
    step: int,
    extra: dict | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "step": step,
        "rng": capture_rng(),
        "extra": extra or {},
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)
    latest = ckpt_path(path.parent)
    if path.resolve() != latest.resolve():
        tmp_latest = latest.with_suffix(latest.suffix + ".tmp")
        tmp_latest.unlink(missing_ok=True)
        try:
            os.link(path, tmp_latest)
        except OSError:
            torch.save(payload, tmp_latest)
        tmp_latest.replace(latest)
    # Prune older intermediate step checkpoints in this run dir so 16k / 83M runs don't bloat disk.
    for old in path.parent.glob("ckpt_step*.pt"):
        if old.resolve() != path.resolve():
            old.unlink(missing_ok=True)


def load_checkpoint(path: Path, model, optimizer=None, scheduler=None) -> dict:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(payload["model"])
    if optimizer is not None:
        optimizer.load_state_dict(payload["optimizer"])
    if scheduler is not None:
        scheduler.load_state_dict(payload["scheduler"])
    if payload.get("rng"):
        restore_rng(payload["rng"])
    return payload
