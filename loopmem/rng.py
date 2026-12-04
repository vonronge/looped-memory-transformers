from __future__ import annotations

import random
from typing import Any

import numpy as np
import torch


def episode_rng(split_seed: int, episode_id: int) -> np.random.Generator:
    ss = np.random.SeedSequence([int(split_seed), int(episode_id), 20261120])
    return np.random.default_rng(ss)


def sample_L(model_seed: int, step: int, lo: int, hi: int) -> int:
    """Same L for every arm at a given (seed, step). Independent of torch RNG."""
    ss = np.random.SeedSequence([int(model_seed), int(step), 7])
    return int(np.random.default_rng(ss).integers(lo, hi + 1))


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def capture_rng() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng(state: dict[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if torch.cuda.is_available() and state.get("cuda") is not None:
        torch.cuda.set_rng_state_all(state["cuda"])
