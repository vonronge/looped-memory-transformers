from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
import signal
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from loopmem import config as C
from loopmem.checkpoint import ckpt_path, load_checkpoint, save_checkpoint
from loopmem.data import make_batch
from loopmem.eval import evaluate, shift_for_next_token
from loopmem.flops import compute_row
from loopmem.model import build_model, count_params, memory_grad_norm
from loopmem.rng import sample_L, seed_everything


STOP = False


def _handle_stop(signum, frame):
    global STOP
    STOP = True


def masked_ce(logits: torch.Tensor, tokens: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    logits, labels, mask = shift_for_next_token(logits, tokens, mask)
    v = logits.size(-1)
    loss = F.cross_entropy(logits.reshape(-1, v), labels.reshape(-1), reduction="none")
    loss = loss.reshape(labels.shape)
    denom = mask.sum().clamp_min(1.0)
    return (loss * mask).sum() / denom


def make_lr_lambda(
    n_steps: int,
    *,
    schedule: str = "cosine",
    origin_step: int = 0,
    base_lr: float = C.LR,
):
    warmup = C.WARMUP_STEPS if n_steps > C.WARMUP_STEPS * 2 else 0
    min_ratio = min(C.MIN_LR / max(base_lr, 1e-12), 1.0)

    if schedule == "cosine":
        def _cos_fn(step: int) -> float:
            if warmup > 0 and step < warmup:
                return float(step + 1) / float(warmup)
            denom = max(n_steps - warmup, 1)
            frac = min(max((step - warmup) / denom, 0.0), 1.0)
            cos = 0.5 * (1.0 + math.cos(math.pi * frac))
            return min_ratio + (1.0 - min_ratio) * cos

        return _cos_fn

    if schedule != "wsd":
        raise ValueError(f"unknown lr schedule {schedule!r}")

    if origin_step > 0:
        # Checkpoint rescue WSD: gentle linear re-warmup from min_ratio -> peak, flat plateau, late cosine decay.
        span = max(n_steps - origin_step, 1)
        rewarm = min(C.REWARMUP_STEPS, max(span // 5, 1))
        peak = max(C.REWARMUP_PEAK_RATIO, min_ratio)
        stable_end = origin_step + max(rewarm, int(0.70 * span))

        def _wsd_rescue(step: int) -> float:
            if step < origin_step:
                return min_ratio
            rel = step - origin_step
            if rewarm > 0 and rel < rewarm:
                alpha = float(rel + 1) / float(rewarm)
                return min_ratio + (peak - min_ratio) * alpha
            if step < stable_end:
                return peak
            denom = max(n_steps - stable_end, 1)
            frac = min(max((step - stable_end) / denom, 0.0), 1.0)
            cos = 0.5 * (1.0 + math.cos(math.pi * frac))
            return min_ratio + (peak - min_ratio) * cos

        return _wsd_rescue

    stable_end = max(warmup, int(C.WSD_STABLE_FRAC * n_steps))

    def _wsd_fn(step: int) -> float:
        if warmup > 0 and step < warmup:
            return float(step + 1) / float(warmup)
        if step < stable_end:
            return 1.0
        denom = max(n_steps - stable_end, 1)
        frac = min(max((step - stable_end) / denom, 0.0), 1.0)
        cos = 0.5 * (1.0 + math.cos(math.pi * frac))
        return min_ratio + (1.0 - min_ratio) * cos

    return _wsd_fn


def attach_schedule(
    opt,
    n_steps: int,
    start_step: int = 0,
    *,
    schedule: str = "cosine",
    origin_step: int = 0,
    base_lr: float = C.LR,
):
    """LambdaLR for n_steps, with LR already set for the upcoming `start_step`."""
    for group in opt.param_groups:
        group["initial_lr"] = base_lr
    return torch.optim.lr_scheduler.LambdaLR(
        opt,
        lr_lambda=make_lr_lambda(
            max(n_steps, 1), schedule=schedule, origin_step=origin_step, base_lr=base_lr
        ),
        last_epoch=max(start_step, 0) - 1,
    )


def _write_pid(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(str(os.getpid()))


def train_arm(
    arm: str,
    seed: int,
    *,
    n_steps: int | None = None,
    batch_size: int | None = None,
    trunc: int | None = None,
    activation_checkpointing: bool | None = None,
    device: torch.device | None = None,
    max_steps_override: int | None = None,
    profile_one_step: bool = False,
    skip_val: bool = False,
    tiny: bool = False,
    subdir: str | None = None,
    fresh: bool = False,
    init_from: str | Path | None = None,
    lr_schedule: str = "cosine",
    base_lr: float = C.LR,
    v2: bool = False,
    d_model: int | None = None,
    n_heads: int | None = None,
    d_ff: int | None = None,
    n_slots: int | None = None,
    hops: int = 1,
    compile_model: bool = False,
    pid_file: str | Path | None = None,
    freeze_late_writes: bool = False,
    aux_1hop: bool = False,
    no_usage_deflect: bool = False,
    sleep_loops: int | None = None,
) -> dict:
    global STOP
    STOP = False
    signal.signal(signal.SIGTERM, _handle_stop)
    signal.signal(signal.SIGINT, _handle_stop)

    arm, sleep_loops = C.parse_arm_spec(arm, sleep_loops)
    is_sleep = C.is_sleep_arm(arm)
    if arm == "Sleep-B":
        no_usage_deflect = True
    if hops == 2:
        freeze_late_writes = True

    locked = C.load_locked()
    if n_steps is None:
        if is_sleep:
            n_steps = C.followup_n_steps()
        else:
            n_steps = locked.n_steps if locked else 100
    if batch_size is None:
        batch_size = locked.batch_size if locked else 2
    if trunc is None:
        trunc = locked.trunc_sessions if locked else C.N_SESSIONS
    if activation_checkpointing is None:
        activation_checkpointing = locked.activation_checkpointing if locked else False
    if max_steps_override is not None:
        n_steps = max_steps_override
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    is_smoke = tiny or profile_one_step or subdir == "_smoke"
    if is_smoke and (subdir is None or subdir == "_smoke"):
        tag = f"{arm}_N{sleep_loops}_seed{seed}" if is_sleep else f"{arm}_seed{seed}"
        run = C.ROOT / "_scratch" / "_smoke" / tag
    else:
        run = C.run_dir(arm, seed, subdir=subdir, sleep_loops=sleep_loops)
    run.mkdir(parents=True, exist_ok=True)
    lock_fh = None
    if not profile_one_step and not tiny and subdir != "_smoke":
        lock_path = run / "train.lock"
        lock_fh = lock_path.open("w")
        try:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            lock_fh.close()
            raise SystemExit(
                f"Concurrent train blocked: {run} is already locked by another loopmem.train process"
            ) from exc
        lock_fh.write(f"{os.getpid()}\n")
        lock_fh.flush()
    pid_path = Path(pid_file) if pid_file else (C.RUNS / "train.pid")
    if not profile_one_step and not tiny and subdir != "_smoke":
        _write_pid(pid_path)
    log_path = run / "train.log"

    def log(msg: str) -> None:
        line = msg if msg.endswith("\n") else msg + "\n"
        sys.stdout.write(line)
        sys.stdout.flush()
        with log_path.open("a") as f:
            f.write(line)

    latest = ckpt_path(run)
    probe: dict | None = None
    prior_elapsed_sec = 0.0
    prior_peak_vram_gb = 0.0
    if latest.exists() and not tiny and not profile_one_step and subdir != "_smoke":
        probe = torch.load(latest, map_location="cpu", weights_only=False)
        ex_probe = probe.get("extra", {})
        no_usage_deflect = bool(ex_probe.get("no_usage_deflect", no_usage_deflect))
        freeze_late_writes = bool(ex_probe.get("freeze_late_writes", freeze_late_writes))
        aux_1hop = bool(ex_probe.get("aux_1hop", aux_1hop))
        v2 = bool(ex_probe.get("v2", v2))
        hops = int(ex_probe.get("hops", hops))
        if is_sleep and ex_probe.get("sleep_loops") is not None:
            sleep_loops = int(ex_probe["sleep_loops"])
        prior_peak_vram_gb = float(ex_probe.get("peak_vram_gb", 0.0))

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    seed_everything(seed)
    model_kwargs: dict = {"usage_deflect": not no_usage_deflect}
    if tiny:
        model_kwargs.update(d_model=64, n_heads=4, d_ff=128, n_slots=32)
    else:
        if d_model is not None:
            model_kwargs["d_model"] = d_model
        if n_heads is not None:
            model_kwargs["n_heads"] = n_heads
        if d_ff is not None:
            model_kwargs["d_ff"] = d_ff
        if n_slots is not None:
            model_kwargs["n_slots"] = n_slots
    if v2:
        model_kwargs["mem_aware_write"] = True
        model_kwargs["loop_step_emb"] = True

    raw_model = build_model(arm, **model_kwargs).to(device)
    model = raw_model
    session_fn = (
        torch.compile(raw_model.session)
        if (compile_model and device.type == "cuda")
        else raw_model.session
    )
    try:
        opt = torch.optim.AdamW(
            raw_model.parameters(), lr=base_lr, weight_decay=C.WEIGHT_DECAY, fused=device.type == "cuda"
        )
    except RuntimeError:
        opt = torch.optim.AdamW(raw_model.parameters(), lr=base_lr, weight_decay=C.WEIGHT_DECAY)
    start_step = 0
    origin_step = 0
    val_history: list[dict] = []
    init_from_path = Path(init_from) if init_from else None
    # A checkpoint already in this run dir always wins, including over --fresh, so a
    # restarted queue can pick up a paused job instead of wiping it.
    if probe is not None:
        ex = probe.get("extra", {})
        origin_step = int(ex.get("origin_step", 0))
        prior_elapsed_sec = float(ex.get("elapsed_sec", 0.0))
        eff_sched = str(ex.get("lr_schedule", lr_schedule))
        eff_lr = float(ex.get("base_lr", base_lr))
        lr_schedule = eff_sched
        base_lr = eff_lr
        sched = attach_schedule(opt, n_steps, 0, schedule=lr_schedule, origin_step=origin_step, base_lr=base_lr)
        payload = load_checkpoint(latest, raw_model, opt, sched)
        start_step = int(payload["step"])
        val_history = list(payload.get("extra", {}).get("val_history", []))
        log(f"resumed {arm} seed {seed} from step {start_step} (sched={lr_schedule}, origin={origin_step})")
    elif init_from_path is not None and init_from_path.exists() and not tiny and not profile_one_step:
        payload = load_checkpoint(init_from_path, raw_model, opt, scheduler=None)
        start_step = int(payload["step"])
        origin_step = start_step
        prior_elapsed_sec = float(payload.get("extra", {}).get("elapsed_sec", 0.0))
        val_history = list(payload.get("extra", {}).get("val_history", []))
        sched = attach_schedule(
            opt, n_steps, start_step, schedule=lr_schedule, origin_step=origin_step, base_lr=base_lr
        )
        log(
            f"continued {arm} seed {seed} from {init_from_path} step {start_step} "
            f"with {n_steps}-step {lr_schedule} schedule lr={sched.get_last_lr()[0]:.3e}"
        )
        for row in val_history:
            log("val " + json.dumps(row))
    else:
        sched = attach_schedule(opt, n_steps, 0, schedule=lr_schedule, origin_step=0, base_lr=base_lr)

    use_amp = device.type == "cuda"
    base = C.base_arm(arm)
    flavor = C.arm_flavor(arm)
    ref = base == "REF"
    n_params = count_params(raw_model)
    compute_L = int(sleep_loops or 1) if is_sleep else C.L_TEST
    compute = compute_row(
        arm, compute_L, d=raw_model.d_model, d_ff=raw_model.d_ff, slots=raw_model.n_slots
    )
    sleep_tag = f" sleep_loops={sleep_loops}" if is_sleep else ""
    log(
        f"arm={arm} flavor={flavor} seed={seed} params={n_params} batch={batch_size} "
        f"steps={n_steps} trunc={trunc} ckpt={activation_checkpointing} "
        f"v2={v2} sched={lr_schedule} lr={base_lr} d={raw_model.d_model} slots={raw_model.n_slots} hops={hops} "
        f"freeze_late={freeze_late_writes} aux_1hop={aux_1hop} no_deflect={no_usage_deflect}{sleep_tag}"
    )
    log(f"compute {compute}")

    t0 = time.time()
    last_log_t = t0

    def _current_peak_vram_gb() -> float:
        cur = (torch.cuda.max_memory_allocated(device) / (1024 ** 3)) if device.type == "cuda" else 0.0
        return max(prior_peak_vram_gb, float(cur))

    def save(step: int) -> None:
        extra = {
            "val_history": val_history,
            "arm": arm,
            "flavor": flavor,
            "seed": seed,
            "n_params": n_params,
            "compute": compute,
            "origin_step": origin_step,
            "lr_schedule": lr_schedule,
            "base_lr": base_lr,
            "v2": v2,
            "hops": hops,
            "freeze_late_writes": freeze_late_writes,
            "aux_1hop": aux_1hop,
            "no_usage_deflect": no_usage_deflect,
            "sleep_loops": sleep_loops,
            "peak_vram_gb": _current_peak_vram_gb(),
            "elapsed_sec": prior_elapsed_sec + (time.time() - t0),
        }
        save_checkpoint(ckpt_path(run, step), model=raw_model, optimizer=opt, scheduler=sched, step=step, extra=extra)

    try:
        if start_step > 0 and not latest.exists() and not tiny and not profile_one_step:
            save(start_step)
        for step in range(start_step, n_steps):
            if STOP:
                save(step)
                log(f"checkpointed on signal at step {step}")
                break
            model.train()
            if is_sleep:
                L = int(sleep_loops or 1)
            else:
                L = 1 if base == "C" else sample_L(seed, step, C.L_TRAIN_MIN, C.L_TRAIN_MAX)
                if profile_one_step:
                    L = C.L_TRAIN_MAX if base != "C" else 1
            batch = make_batch(
                C.TRAIN_GEN_SEED,
                step * batch_size,
                batch_size,
                ref=ref,
                device=device,
                hops=hops,
                aux_1hop=(aux_1hop and hops == 2),
            )
            b = batch.tokens[0].shape[0]
            if raw_model.use_memory:
                assert raw_model.memory is not None
                mk, mv, usage = raw_model.memory.initial_state(b, device)
            else:
                mk = mv = usage = None

            opt.zero_grad(set_to_none=True)
            pending: list[torch.Tensor] = []
            last_aux_loss = 0.0
            for s in range(C.N_SESSIONS):
                if raw_model.reset_each_session and raw_model.use_memory:
                    assert raw_model.memory is not None
                    mk, mv, usage = raw_model.memory.initial_state(b, device)
                    init_k = raw_model.memory.init_k.float().unsqueeze(0).expand_as(mk)
                    init_v = raw_model.memory.init_v.float().unsqueeze(0).expand_as(mv)
                    assert torch.allclose(mk, init_k), "arm D/CD memory was not reset to the learned initial memory"
                    assert torch.allclose(mv, init_v), "arm D/CD memory was not reset to the learned initial memory"
                    assert torch.all(usage == 0)

                tok = batch.tokens[s]
                mask = batch.loss_mask[s]
                is_late = s >= C.N_EARLY_SESSIONS
                do_write = not (is_late and (freeze_late_writes or is_sleep) and not ref)

                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    if activation_checkpointing:
                        if mk is not None and do_write:
                            def _sess_rw(tok_, mk_, mv_, us_):
                                return session_fn(tok_, mk_, mv_, us_, L, True)

                            logits, mk, mv, usage = torch.utils.checkpoint.checkpoint(
                                _sess_rw, tok, mk, mv, usage, use_reentrant=False
                            )
                        elif mk is not None:
                            def _sess_ro(tok_, mk_, mv_, us_):
                                out, _, _, _ = session_fn(tok_, mk_, mv_, us_, L, False)
                                return out

                            logits = torch.utils.checkpoint.checkpoint(
                                _sess_ro, tok, mk, mv, usage, use_reentrant=False
                            )
                        else:
                            def _sess_a(tok_):
                                out, _, _, _ = session_fn(tok_, None, None, None, L, False)
                                return out

                            logits = torch.utils.checkpoint.checkpoint(_sess_a, tok, use_reentrant=False)
                            mk = mv = usage = None
                    else:
                        logits, mk, mv, usage = session_fn(tok, mk, mv, usage, L, do_write)
                    loss = masked_ce(logits, tok, mask)
                pending.append(loss)
                last_aux_loss = float(loss.detach().item())

                if len(pending) == trunc or s == C.N_SESSIONS - 1:
                    stacked = torch.stack(pending).mean()
                    stacked.backward()
                    pending = []
                    if s != C.N_SESSIONS - 1 and raw_model.use_memory:
                        mk = mk.detach()
                        mv = mv.detach()
                        usage = usage.detach()

            mem_gn = memory_grad_norm(raw_model)
            torch.nn.utils.clip_grad_norm_(raw_model.parameters(), C.GRAD_CLIP)
            opt.step()
            sched.step()

            if profile_one_step:
                return {
                    "loss": last_aux_loss,
                    "mem_grad_norm": mem_gn,
                    "peak_vram_gb": _current_peak_vram_gb(),
                    "aux": None if raw_model.last_aux is None else raw_model.last_aux.__dict__,
                }

            if (step + 1) % C.LOG_EVERY == 0 or step == start_step:
                aux = raw_model.last_aux
                slot_norm = 0.0 if aux is None else aux.slot_norm
                ent = 0.0 if aux is None else aux.usage_entropy
                now = time.time()
                sps = C.LOG_EVERY / max(now - last_log_t, 1e-6) if step > start_step else 0.0
                last_log_t = now
                log(
                    json.dumps(
                        {
                            "step": step + 1,
                            "loss": last_aux_loss,
                            "lr": sched.get_last_lr()[0],
                            "L": L,
                            "mem_grad_norm": mem_gn,
                            "slot_norm": slot_norm,
                            "usage_entropy": ent,
                            "steps_per_sec": sps,
                            "layer_passes": None if aux is None else aux.layer_passes,
                            "mem_reads": None if aux is None else aux.mem_reads,
                        }
                    )
                )

            if (step + 1) % C.CKPT_EVERY == 0:
                save(step + 1)

            if not skip_val and (step + 1) % C.VAL_EVERY == 0:
                val_bs = min(batch_size, 16)
                L_val = int(sleep_loops or 1) if is_sleep else (1 if base == "C" else C.L_TEST)
                metrics = evaluate(
                    raw_model,
                    C.VAL_GEN_SEED,
                    C.N_VAL_EPISODES,
                    L_val,
                    val_bs,
                    device,
                    ref=ref,
                    hops=hops,
                    freeze_late_writes=(freeze_late_writes or is_sleep),
                )
                row = {
                    "step": step + 1,
                    "val_recall_14": metrics["recall_14"],
                    "val_recall_58": metrics["recall_58"],
                    "val_recall_58_shuf": metrics["recall_58_shuf"],
                    "val_old_facts_58": metrics["old_facts_recall_58"],
                }
                val_history.append(row)
                log("val " + json.dumps(row))
                model.train()

            if STOP:
                save(step + 1)
                log(f"checkpointed on signal at step {step + 1}")
                break
        else:
            if not tiny and not profile_one_step and subdir != "_smoke":
                save(n_steps)
            if not skip_val and not tiny and not profile_one_step and subdir != "_smoke":
                _finalize(
                    raw_model,
                    arm,
                    flavor,
                    base,
                    seed,
                    n_steps,
                    batch_size,
                    device,
                    ref,
                    n_params,
                    compute,
                    t0,
                    val_history,
                    run,
                    log,
                    v2=v2,
                    lr_schedule=lr_schedule,
                    base_lr=base_lr,
                    hops=hops,
                    freeze_late_writes=freeze_late_writes,
                    aux_1hop=aux_1hop,
                    no_usage_deflect=no_usage_deflect,
                    sleep_loops=sleep_loops,
                    peak_vram_gb=_current_peak_vram_gb(),
                    prior_elapsed_sec=prior_elapsed_sec,
                )
    finally:
        if pid_path.exists() and pid_path.read_text().strip() == str(os.getpid()):
            pid_path.unlink()
        if lock_fh is not None:
            try:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass
            lock_fh.close()

    return {"arm": arm, "seed": seed, "steps": n_steps}


def _finalize(
    model,
    arm,
    flavor,
    base,
    seed,
    n_steps,
    batch_size,
    device,
    ref,
    n_params,
    compute,
    t0,
    val_history,
    run,
    log,
    *,
    v2: bool = False,
    lr_schedule: str = "cosine",
    base_lr: float = C.LR,
    hops: int = 1,
    freeze_late_writes: bool = False,
    aux_1hop: bool = False,
    no_usage_deflect: bool = False,
    sleep_loops: int | None = None,
    peak_vram_gb: float = 0.0,
    prior_elapsed_sec: float = 0.0,
):
    eval_bs = min(batch_size, 16)
    is_sleep = C.is_sleep_arm(arm)
    L_test = int(sleep_loops or 1) if is_sleep else (1 if base == "C" else C.L_TEST)
    test = evaluate(
        model,
        C.TEST_GEN_SEED,
        C.N_TEST_EPISODES,
        L_test,
        eval_bs,
        device,
        ref=ref,
        hops=hops,
        freeze_late_writes=(freeze_late_writes or is_sleep),
        track_batch_survival=(hops == 1 and model.use_memory),
    )
    sweep = None
    if base == "B" and not is_sleep:
        sweep = {}
        for L in C.L_SWEEP:
            sweep[str(L)] = evaluate(
                model,
                C.TEST_GEN_SEED,
                C.N_TEST_EPISODES,
                L,
                eval_bs,
                device,
                ref=False,
                hops=hops,
                freeze_late_writes=freeze_late_writes,
                check_entity_binding=False,
            )["recall_58"]
    if device.type == "cuda":
        peak_vram_gb = max(peak_vram_gb, float(torch.cuda.max_memory_allocated(device) / (1024 ** 3)))
    minutes = (prior_elapsed_sec + (time.time() - t0)) / 60.0
    metrics = {
        "arm": arm,
        "flavor": flavor,
        "base_arm": base,
        "sleep_loops": sleep_loops,
        "seed": seed,
        "recall_14": test["recall_14"],
        "recall_58": test["recall_58"],
        "recall_58_shuf": test["recall_58_shuf"],
        "recall_58_bound": test["recall_58_bound"],
        "old_facts_recall_58": test["old_facts_recall_58"],
        "origin_batch_recall_58": test["origin_batch_recall_58"],
        "batch1_survival_by_batch": test["batch1_survival_by_batch"],
        "episode_recall_58": test["episode_recall_58"],
        "steps": n_steps,
        "train_minutes": minutes,
        "peak_vram_gb": peak_vram_gb,
        "n_params": n_params,
        "d_model": model.d_model,
        "n_slots": model.n_slots,
        "v2": v2,
        "lr_schedule": lr_schedule,
        "base_lr": base_lr,
        "hops": hops,
        "freeze_late_writes": freeze_late_writes,
        "aux_1hop": aux_1hop,
        "no_usage_deflect": no_usage_deflect,
        "compute": compute,
        "val_history": val_history,
        "l_sweep_recall_58": sweep,
        "chance": C.CHANCE,
    }
    (run / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    (run / "DONE").write_text(f"step {n_steps}\n")
    old_s = f" old_facts={test['old_facts_recall_58']:.4f}" if test["old_facts_recall_58"] is not None else ""
    log(
        f"DONE arm={arm}" + (f" N={sleep_loops}" if is_sleep else "")
        + f" recall_14={test['recall_14']:.4f} recall_58={test['recall_58']:.4f}{old_s} "
        f"shuf={test['recall_58_shuf']:.4f} vram={peak_vram_gb:.2f}GB minutes={minutes:.1f}"
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--arm",
        required=True,
        help="Arm name: A..CREF, or optional Sleep-B / Sleep-CB (with --sleep-loops N or Sleep-B-N4 shorthand)",
    )
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--sleep-loops", type=int, default=None, help="Offline sleep consolidation loops N (1, 2, 4, 8; N=1 is no-sleep control)")
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--trunc", type=int, default=None)
    p.add_argument("--checkpoint-activations", action="store_true")
    p.add_argument("--no-checkpoint-activations", action="store_true")
    p.add_argument("--profile-one-step", action="store_true")
    p.add_argument("--skip-val", action="store_true")
    p.add_argument("--tiny", action="store_true")
    p.add_argument("--subdir", default=None)
    p.add_argument("--fresh", action="store_true")
    p.add_argument("--init-from", default=None, help="load model/opt/rng from this checkpoint, rebuild the LR schedule for --max-steps")
    p.add_argument("--lr-schedule", choices=("cosine", "wsd"), default="cosine")
    p.add_argument("--lr", type=float, default=C.LR)
    p.add_argument("--v2", action="store_true", help="enable memory-aware prelude write + loop-step embeddings")
    p.add_argument("--d-model", type=int, default=None)
    p.add_argument("--n-heads", type=int, default=None)
    p.add_argument("--d-ff", type=int, default=None)
    p.add_argument("--n-slots", type=int, default=None)
    p.add_argument("--hops", type=int, default=1, choices=(1, 2))
    p.add_argument("--compile", action="store_true")
    p.add_argument("--pid-file", default=None)
    p.add_argument("--freeze-late-writes", action="store_true", help="freeze memory.write during fact-free query sessions S5..S8")
    p.add_argument("--aux-1hop", action="store_true", help="supervise disjoint cross-session 1-hop hops alongside 2-hop chains during training")
    p.add_argument("--no-usage-deflect", action="store_true", help="disable write-only -usage deflection on fixed keys in Vanilla PermanentMemory")
    args = p.parse_args()
    ckpt_act: bool | None = None
    if args.checkpoint_activations:
        ckpt_act = True
    elif args.no_checkpoint_activations:
        ckpt_act = False
    train_arm(
        args.arm,
        args.seed,
        n_steps=args.max_steps,
        batch_size=args.batch_size,
        trunc=args.trunc,
        activation_checkpointing=ckpt_act,
        max_steps_override=args.max_steps,
        profile_one_step=args.profile_one_step,
        skip_val=args.skip_val,
        tiny=args.tiny,
        subdir=args.subdir,
        fresh=args.fresh,
        init_from=args.init_from,
        lr_schedule=args.lr_schedule,
        base_lr=args.lr,
        v2=args.v2,
        d_model=args.d_model,
        n_heads=args.n_heads,
        d_ff=args.d_ff,
        n_slots=args.n_slots,
        hops=args.hops,
        compile_model=args.compile,
        pid_file=args.pid_file,
        freeze_late_writes=args.freeze_late_writes,
        aux_1hop=args.aux_1hop,
        no_usage_deflect=args.no_usage_deflect,
        sleep_loops=args.sleep_loops,
    )


if __name__ == "__main__":
    main()
