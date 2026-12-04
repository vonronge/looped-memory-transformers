from __future__ import annotations

import gc
import json
import time
import traceback
import unittest

import torch

from loopmem import config as C
from loopmem.data import assert_no_pair_repeats_above_chance, make_episode
from loopmem.flops import mem_reads_per_token
from loopmem.model import build_model, count_params
from loopmem.train import train_arm

BATCH_CANDIDATES = [1, 2, 4, 6, 8, 10, 12, 16]
MAX_LOCKED_STEPS = 16000


def _run_tests() -> None:
    loader = unittest.TestLoader()
    suite = loader.discover(str(C.ROOT / "tests"), pattern="test_*.py")
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        raise SystemExit("unit tests failed")


def _tiny_all_arms(device: torch.device) -> list[dict]:
    rows = []
    for arm in C.ARMS:
        t0 = time.time()
        train_arm(
            arm,
            seed=0,
            n_steps=2,
            batch_size=2,
            trunc=C.N_SESSIONS,
            activation_checkpointing=False,
            device=device,
            max_steps_override=2,
            skip_val=True,
            tiny=True,
            subdir="_smoke",
            fresh=True,
        )
        rows.append({"arm": arm, "tiny_ok": True, "seconds": time.time() - t0})
    return rows


def _one_step(arm: str, batch_size: int, trunc: int, ckpt: bool, device: torch.device) -> float:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    train_arm(
        arm,
        seed=99,
        n_steps=1,
        batch_size=batch_size,
        trunc=trunc,
        activation_checkpointing=ckpt,
        device=device,
        max_steps_override=1,
        profile_one_step=True,
        skip_val=True,
        tiny=False,
        subdir="_smoke",
    )
    peak = torch.cuda.max_memory_allocated() / (1024 ** 3)
    torch.cuda.empty_cache()
    return peak


def _is_oom(err: BaseException) -> bool:
    if isinstance(err, torch.cuda.OutOfMemoryError):
        return True
    return "out of memory" in str(err).lower()


def _probe_vram(device: torch.device) -> dict:
    chosen_bs = None
    peak = None
    trunc = C.N_SESSIONS
    ckpt = False
    log = []

    def try_step(arm: str, bs: int, trunc_: int, ckpt_: bool) -> float | None:
        try:
            p = _one_step(arm, bs, trunc_, ckpt_, device)
            log.append({"arm": arm, "batch": bs, "trunc": trunc_, "ckpt": ckpt_, "peak_gb": p, "ok": True})
            return p
        except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
            if not _is_oom(e):
                raise
            log.append({"arm": arm, "batch": bs, "trunc": trunc_, "ckpt": ckpt_, "ok": False, "oom": True})
            gc.collect()
            torch.cuda.empty_cache()
            return None

    def scan_b_and_cb(trunc_: int, ckpt_: bool) -> tuple[int | None, float | None]:
        best_bs, best_peak = None, None
        for bs in BATCH_CANDIDATES:
            pb = try_step("B", bs, trunc_, ckpt_)
            if pb is None or pb >= C.VRAM_BUDGET_GB:
                if pb is not None:
                    log[-1]["ok"] = False
                break
            pcb = try_step("CB", bs, trunc_, ckpt_)
            if pcb is None or pcb >= C.VRAM_BUDGET_GB:
                if pcb is not None:
                    log[-1]["ok"] = False
                break
            best_bs, best_peak = bs, max(pb, pcb)
        return best_bs, best_peak

    def fit_refs(start_bs: int, trunc_: int, ckpt_: bool, b_peak: float | None):
        for bs in reversed([b for b in BATCH_CANDIDATES if b <= start_bs]):
            pr = try_step("REF", bs, trunc_, ckpt_)
            if pr is None or pr >= 11.2:
                continue
            pcr = try_step("CREF", bs, trunc_, ckpt_)
            if pcr is not None and pcr < 11.2:
                return bs, max(b_peak or 0.0, pr, pcr)
        return None, b_peak

    chosen_bs, peak = scan_b_and_cb(trunc, False)
    if chosen_bs is not None:
        chosen_bs, peak = fit_refs(chosen_bs, trunc, False, peak)

    if chosen_bs is None or chosen_bs < 8:
        ckpt = True
        b_bs, b_peak = scan_b_and_cb(trunc, True)
        if b_bs is not None:
            chosen_bs, peak = fit_refs(b_bs, trunc, True, b_peak)

    if chosen_bs is None:
        ckpt = True
        trunc = 4
        b_bs, b_peak = scan_b_and_cb(trunc, True)
        if b_bs is None:
            raise RuntimeError(f"could not fit even batch 1: {log}")
        chosen_bs, peak = fit_refs(b_bs, trunc, True, b_peak)
        if chosen_bs is None:
            raise RuntimeError(f"REF/CREF would not fit: {log}")

    return {
        "batch_size": chosen_bs,
        "trunc_sessions": trunc,
        "activation_checkpointing": ckpt,
        "peak_vram_gb": peak,
        "probe_log": log,
    }


def _time_arm(arm: str, batch_size: int, trunc: int, ckpt: bool, n: int, device: torch.device) -> float:
    kw = dict(
        batch_size=batch_size,
        trunc=trunc,
        activation_checkpointing=ckpt,
        device=device,
        skip_val=True,
        subdir="_smoke",
    )
    train_arm(arm, seed=98, n_steps=2, max_steps_override=2, fresh=True, **kw)
    gc.collect()
    torch.cuda.synchronize()
    t0 = time.time()
    train_arm(arm, seed=97, n_steps=n, max_steps_override=n, fresh=True, **kw)
    torch.cuda.synchronize()
    return n / max(time.time() - t0, 1e-6)


def main() -> None:
    C.RUNS.mkdir(parents=True, exist_ok=True)
    print(f"chance = 1/{C.N_ATTRS} = {C.CHANCE:.6f}")
    pair_stats = assert_no_pair_repeats_above_chance()
    print("pair-repeat stats", pair_stats)

    _run_tests()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise SystemExit("smoke test needs the RTX 3080 Ti")
    print("GPU", torch.cuda.get_device_name(0), "bf16", torch.cuda.is_bf16_supported())

    tiny_rows = _tiny_all_arms(device)
    print("tiny arms ok", tiny_rows)
    gc.collect()
    torch.cuda.empty_cache()

    # Param count and B vs C / CB vs CC reads across all 10 Vanilla & Chocolate arms
    counts = {arm: count_params(build_model(arm)) for arm in C.ARMS}
    n_params = counts["B"]
    print("params", counts, "target 20-30M")
    for arm, cnt in counts.items():
        assert 20e6 <= cnt <= 30e6, (arm, cnt)
    mx, mn = max(counts.values()), min(counts.values())
    assert (mx - mn) / mx <= 0.05, counts
    assert mem_reads_per_token("B", 4) == mem_reads_per_token("C", 4) == 4
    assert mem_reads_per_token("CB", 4) == mem_reads_per_token("CC", 4) == 4
    torch.cuda.empty_cache()

    probe = _probe_vram(device)
    print("vram probe", {k: probe[k] for k in ("batch_size", "trunc_sessions", "activation_checkpointing", "peak_vram_gb")})

    bs, trunc, ckpt = probe["batch_size"], probe["trunc_sessions"], probe["activation_checkpointing"]
    timed = {}
    for arm in C.ARMS:
        sps = _time_arm(arm, bs, trunc, ckpt, n=6, device=device)
        timed[arm] = sps
        print(f"steps/s {arm:4s} = {sps:.4f}")

    # One fixed step count for every arm across all 26 runs (Vanilla 13 + Chocolate 13).
    seconds_per_step_all_runs = (
        3 * sum(1.0 / timed[a] for a in ("A", "B", "C", "D", "CA", "CB", "CC", "CD"))
        + 1.0 / timed["REF"]
        + 1.0 / timed["CREF"]
    )
    seconds_per_step_all_runs *= 1.16  # eval every 1,000 steps + ckpt + final test + B/CB L-sweeps
    n_steps = int(C.TARGET_HOURS * 3600.0 / seconds_per_step_all_runs)
    n_steps = min(MAX_LOCKED_STEPS, max(8000, (n_steps // 500) * 500))
    hours = n_steps * seconds_per_step_all_runs / 3600.0

    locked = C.Locked(
        batch_size=bs,
        n_steps=n_steps,
        trunc_sessions=trunc,
        activation_checkpointing=ckpt,
        steps_per_sec_b=timed["B"],
        steps_per_sec_cb=timed["CB"],
        peak_vram_gb=float(probe["peak_vram_gb"]),
        estimated_hours=hours,
        param_count=n_params,
    )
    C.save_locked(locked)

    smoke = {
        "chance": C.CHANCE,
        "n_attrs": C.N_ATTRS,
        "pair_stats": pair_stats,
        "tiny": tiny_rows,
        "param_counts": counts,
        "vram_probe": probe,
        "steps_per_sec": timed,
        "locked": locked.__dict__,
        "replay_check": None,
    }
    a = make_episode(C.TEST_GEN_SEED, 0, ref=False)
    b = make_episode(C.TEST_GEN_SEED, 0, ref=False)
    assert (a.sessions[5].tokens == b.sessions[5].tokens).all()
    smoke["replay_check"] = True
    (C.RUNS / "smoke_results.json").write_text(json.dumps(smoke, indent=2, default=str) + "\n")
    print("LOCKED", json.dumps(locked.__dict__, indent=2))
    print(
        f"Estimated wall time for {C.N_RUNS} runs (13 Vanilla + 13 Chocolate): "
        f"{hours:.1f} hours ({hours/24:.2f} days) at {n_steps} steps/arm"
    )


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        raise
