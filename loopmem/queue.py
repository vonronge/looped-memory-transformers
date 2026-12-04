from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from loopmem import config as C
from loopmem.checkpoint import ckpt_path

STOP = False
CHILDREN: dict[int, subprocess.Popen] = {}


def _handle(signum, frame):
    global STOP
    STOP = True
    for proc in list(CHILDREN.values()):
        if proc.poll() is None:
            proc.send_signal(signal.SIGTERM)


def gpu_count() -> int:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
            text=True,
        )
        return len([l for l in out.splitlines() if l.strip()])
    except Exception:
        return 1


def gpu_used_mib(gpu_id: int = 0) -> int:
    out = subprocess.check_output(
        ["nvidia-smi", "-i", str(gpu_id), "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        text=True,
    )
    return int(float(out.strip().split("\n")[0]))


def gpu_apps(gpu_id: int = 0) -> list[str]:
    out = subprocess.check_output(
        ["nvidia-smi", "-i", str(gpu_id), "--query-compute-apps=pid,process_name", "--format=csv,noheader"],
        text=True,
    )
    return [l.strip() for l in out.splitlines() if l.strip()]


def wait_gpu_free(timeout: int = 180, gpu_id: int = 0) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if not gpu_apps(gpu_id) and gpu_used_mib(gpu_id) < 400:
            return
        time.sleep(1)
    raise SystemExit(
        f"GPU {gpu_id} not free after {timeout}s: apps={gpu_apps(gpu_id)} used={gpu_used_mib(gpu_id)} MiB"
    )


def wait_all_gpus_free(timeout: int = 180) -> None:
    for gid in range(max(gpu_count(), 1)):
        wait_gpu_free(timeout=timeout, gpu_id=gid)


@dataclass
class JobSpec:
    label: str
    done: Path
    cmd: list[str]
    prereq_done: Path | None = None


def build_local_plan(py: str) -> list[JobSpec]:
    jobs: list[JobSpec] = []
    # Stage 0: Locked 26-run 8,000-step baseline (untouched behavior).
    for arm, seed in C.queue_jobs():
        jobs.append(
            JobSpec(
                label=f"{arm} seed {seed} (locked 8k)",
                done=C.run_dir(arm, seed) / "DONE",
                cmd=[py, "-m", "loopmem.train", "--arm", arm, "--seed", str(seed)],
            )
        )

    # Stage 1: WSD checkpoint rescue on the 3 late-grokking seeds (CB s1, B s2, C s0).
    for arm, seed, steps in C.extend_jobs():
        dest = C.run_dir(arm, seed, C.EXTEND_SUBDIR)
        src = C.run_dir(arm, seed)
        src_ckpt = ckpt_path(src)
        cmd = [
            py, "-m", "loopmem.train",
            "--arm", arm, "--seed", str(seed),
            "--max-steps", str(steps),
            "--subdir", C.EXTEND_SUBDIR,
            "--lr-schedule", "wsd",
        ]
        if not ckpt_path(dest).exists():
            cmd.extend(["--init-from", str(src_ckpt)])
        jobs.append(
            JobSpec(
                label=f"{arm} seed {seed} ({C.EXTEND_SUBDIR} -> {steps} wsd)",
                done=dest / "DONE",
                cmd=cmd,
                prereq_done=src / "DONE",
            )
        )

    # Stage 2: v2 (memory-aware prelude write + loop-step embeddings) + 12k WSD + CD leak check.
    for arm, seed, steps in C.v2_jobs():
        dest = C.run_dir(arm, seed, C.V2_SUBDIR)
        cmd = [
            py, "-m", "loopmem.train",
            "--arm", arm, "--seed", str(seed),
            "--max-steps", str(steps),
            "--subdir", C.V2_SUBDIR,
            "--lr-schedule", "wsd",
            "--v2",
        ]
        jobs.append(
            JobSpec(
                label=f"{arm} seed {seed} ({C.V2_SUBDIR} {steps})",
                done=dest / "DONE",
                cmd=cmd,
            )
        )

    # Stage 3: ~83.6M scaled pilot (d_model=768, n_heads=12, n_slots=2048) with v2 + WSD.
    for arm, seed, steps in C.scale_jobs():
        dest = C.run_dir(arm, seed, C.SCALE_SUBDIR)
        cmd = [
            py, "-m", "loopmem.train",
            "--arm", arm, "--seed", str(seed),
            "--max-steps", str(steps),
            "--subdir", C.SCALE_SUBDIR,
            "--lr-schedule", "wsd",
            "--lr", str(C.LARGE_LR),
            "--v2",
            "--d-model", str(C.LARGE_D_MODEL),
            "--n-heads", str(C.LARGE_N_HEADS),
            "--n-slots", str(C.LARGE_N_SLOTS),
        ]
        jobs.append(
            JobSpec(
                label=f"{arm} seed {seed} ({C.SCALE_SUBDIR} {steps})",
                done=dest / "DONE",
                cmd=cmd,
            )
        )

    # Stage 4: Cross-session 2-hop composition pilot (CB vs CC vs B + CD leak check).
    for arm, seed, steps in C.multihop_jobs():
        dest = C.run_dir(arm, seed, C.MULTIHOP_SUBDIR)
        cmd = [
            py, "-m", "loopmem.train",
            "--arm", arm, "--seed", str(seed),
            "--max-steps", str(steps),
            "--subdir", C.MULTIHOP_SUBDIR,
            "--lr-schedule", "wsd",
            "--v2",
            "--hops", "2",
        ]
        jobs.append(
            JobSpec(
                label=f"{arm} seed {seed} ({C.MULTIHOP_SUBDIR} {steps})",
                done=dest / "DONE",
                cmd=cmd,
            )
        )

    return jobs


def build_sleep_plan(py: str, extra_flags: list[str], include_long_ref: bool = False) -> list[JobSpec]:
    """Optional parked Sleep suite (Lee et al., arXiv:2605.26099):
    Sleep-B and Sleep-CB across N = 1, 2, 4, 8 (N=1 is no-sleep control) and seeds 0, 1, 2
    at 16,000 steps, matched directly to the B/CB 16k reruns (`runs/long/`).
    Schedules seed-0 first across all 8 variants, then seed-1 and seed-2; never discards an N early."""
    jobs: list[JobSpec] = []
    for arm, n_loops, seed, steps in C.sleep_jobs():
        dest = C.run_dir(arm, seed, C.SLEEP_SUBDIR, sleep_loops=n_loops)
        arm_flags = ["--no-usage-deflect"] if arm == "Sleep-B" and "--no-usage-deflect" not in extra_flags else []
        jobs.append(
            JobSpec(
                label=f"{arm} N={n_loops} seed {seed} ({C.SLEEP_SUBDIR} {steps})",
                done=dest / "DONE",
                cmd=[
                    py, "-m", "loopmem.train",
                    "--arm", arm,
                    "--sleep-loops", str(n_loops),
                    "--seed", str(seed),
                    "--max-steps", str(steps),
                    "--subdir", C.SLEEP_SUBDIR,
                    *arm_flags,
                    *extra_flags,
                ],
            )
        )
    if include_long_ref:
        long_steps = C.followup_n_steps()
        for arm, seed in C.followup_jobs():
            dest = C.run_dir(arm, seed, C.FOLLOWUP_SUBDIR)
            jobs.append(
                JobSpec(
                    label=f"{arm} seed {seed} ({C.FOLLOWUP_SUBDIR} {long_steps} ref)",
                    done=dest / "DONE",
                    cmd=[
                        py, "-m", "loopmem.train",
                        "--arm", arm,
                        "--seed", str(seed),
                        "--max-steps", str(long_steps),
                        "--subdir", C.FOLLOWUP_SUBDIR,
                        *extra_flags,
                    ],
                )
            )
    return jobs


def build_colab_plan(py: str, extra_flags: list[str]) -> list[JobSpec]:
    """Single-GPU online queue (e.g. Colab L4): runs non-overlapping Stages 4 & 3 first
    (while local GPU finishes Stage 0 -> Stage 1 -> Stage 2), then continues into cloud_84m."""
    jobs: list[JobSpec] = []
    for arm, seed, steps in C.multihop_jobs():
        dest = C.run_dir(arm, seed, C.MULTIHOP_SUBDIR)
        jobs.append(
            JobSpec(
                label=f"{arm} seed {seed} ({C.MULTIHOP_SUBDIR} {steps})",
                done=dest / "DONE",
                cmd=[
                    py, "-m", "loopmem.train", "--arm", arm, "--seed", str(seed),
                    "--max-steps", str(steps), "--subdir", C.MULTIHOP_SUBDIR,
                    "--lr-schedule", "wsd", "--v2", "--hops", "2", *extra_flags,
                ],
            )
        )
    for arm, seed, steps in C.scale_jobs():
        dest = C.run_dir(arm, seed, C.SCALE_SUBDIR)
        jobs.append(
            JobSpec(
                label=f"{arm} seed {seed} ({C.SCALE_SUBDIR} {steps})",
                done=dest / "DONE",
                cmd=[
                    py, "-m", "loopmem.train", "--arm", arm, "--seed", str(seed),
                    "--max-steps", str(steps), "--subdir", C.SCALE_SUBDIR,
                    "--lr-schedule", "wsd", "--lr", str(C.LARGE_LR), "--v2",
                    "--d-model", str(C.LARGE_D_MODEL), "--n-heads", str(C.LARGE_N_HEADS),
                    "--n-slots", str(C.LARGE_N_SLOTS), *extra_flags,
                ],
            )
        )
    jobs.extend(build_cloud_plan(py, extra_flags))
    return jobs


def build_cloud_plan(py: str, extra_flags: list[str]) -> list[JobSpec]:
    """Cloud 84M sweep:
    1) 83.7M (d=768, slots=2048) 3-seed head-to-head on 1-hop (`cloud_84m_1hop`) &
       leak-free / bridge-supervised 2-hop (`cloud_84m_2hop_v3`: --freeze-late-writes --aux-1hop --no-usage-deflect).
    2) Optional ~190M (d=1024, h=16, slots=4096) 3-seed 2-hop scaling tier (multi-GPU cloud only)."""
    jobs: list[JobSpec] = []
    hop_suites = (
        (2, C.CLOUD_2HOP_V3_SUBDIR, ["--freeze-late-writes", "--aux-1hop", "--no-usage-deflect"]),
        (1, C.CLOUD_1HOP_SUBDIR, ["--no-usage-deflect"]),
    )
    for hops, sub, hop_flags in hop_suites:
        jobs.append(
            JobSpec(
                label=f"CD seed 0 ({sub} leak check)",
                done=C.run_dir("CD", 0, sub) / "DONE",
                cmd=[
                    py, "-m", "loopmem.train", "--arm", "CD", "--seed", "0",
                    "--max-steps", "4000", "--subdir", sub,
                    "--lr-schedule", "wsd", "--lr", str(C.LARGE_LR), "--v2",
                    "--d-model", "768", "--n-heads", "12", "--n-slots", "2048",
                    "--hops", str(hops), *hop_flags, *extra_flags,
                ],
            )
        )
        for seed in (0, 1, 2):
            for arm in ("CB", "CC", "B"):
                jobs.append(
                    JobSpec(
                        label=f"{arm} seed {seed} ({sub} 20k)",
                        done=C.run_dir(arm, seed, sub) / "DONE",
                        cmd=[
                            py, "-m", "loopmem.train", "--arm", arm, "--seed", str(seed),
                            "--max-steps", "20000", "--subdir", sub,
                            "--lr-schedule", "wsd", "--lr", str(C.LARGE_LR), "--v2",
                            "--d-model", "768", "--n-heads", "12", "--n-slots", "2048",
                            "--hops", str(hops), *hop_flags, *extra_flags,
                        ],
                    )
                )
    # Tier 2: ~190M (d=1024, h=16, slots=4096) 3-seed on 2-hop (24k steps WSD, lr=2.5e-4)
    sub190 = "cloud_190m_2hop"
    for seed in (0, 1, 2):
        for arm in ("CB", "CC", "B"):
            jobs.append(
                JobSpec(
                    label=f"{arm} seed {seed} ({sub190} 24k)",
                    done=C.run_dir(arm, seed, sub190) / "DONE",
                    cmd=[
                        py, "-m", "loopmem.train", "--arm", arm, "--seed", str(seed),
                        "--max-steps", "24000", "--subdir", sub190,
                        "--lr-schedule", "wsd", "--lr", "0.00025", "--v2",
                        "--d-model", "1024", "--n-heads", "16", "--n-slots", "4096",
                        "--hops", "2", "--freeze-late-writes", "--aux-1hop", "--no-usage-deflect",
                        *extra_flags,
                    ],
                )
            )
    return jobs


def _refresh_report(py: str) -> None:
    try:
        subprocess.check_call([py, "-m", "loopmem.report"], cwd=str(C.ROOT))
    except Exception as exc:
        print(f"report refresh warning: {exc}", flush=True)


def run_single_gpu(jobs: list[JobSpec], py: str, paused: Path, gpu_id: int = 0) -> None:
    for job in jobs:
        if STOP or paused.exists():
            print("queue paused; stopping", flush=True)
            return
        if job.done.exists():
            print(f"skip {job.label} (DONE)", flush=True)
            continue
        if job.prereq_done is not None and not job.prereq_done.exists():
            print(f"skip {job.label} (prerequisite {job.prereq_done} not DONE)", flush=True)
            continue
        wait_gpu_free(gpu_id=gpu_id)
        if STOP or paused.exists():
            print("queue paused; stopping", flush=True)
            return
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        print("start", " ".join(job.cmd), flush=True)
        proc = subprocess.Popen(job.cmd, cwd=str(C.ROOT), env=env)
        CHILDREN[gpu_id] = proc
        rc = proc.wait()
        CHILDREN.pop(gpu_id, None)
        if rc != 0:
            print(f"{job.label} exited {rc}", flush=True)
            if STOP or paused.exists():
                return
            raise SystemExit(rc)
        # Always refresh report after a clean job completion (even if PAUSED was set while finishing).
        _refresh_report(py)


def run_multi_gpu(jobs: list[JobSpec], py: str, paused: Path, gpu_ids: list[int]) -> None:
    pending = [j for j in jobs if not j.done.exists()]
    active_jobs: dict[int, JobSpec] = {}
    while (pending or CHILDREN) and not STOP and not paused.exists():
        # Reap finished workers
        for gid in list(CHILDREN.keys()):
            proc = CHILDREN[gid]
            rc = proc.poll()
            if rc is not None:
                CHILDREN.pop(gid, None)
                finished_job = active_jobs.pop(gid)
                if rc != 0:
                    print(f"[gpu {gid}] {finished_job.label} exited {rc}", flush=True)
                    if STOP or paused.exists():
                        return
                    raise SystemExit(rc)
                print(f"[gpu {gid}] finished {finished_job.label}", flush=True)
                _refresh_report(py)

        # Dispatch ready jobs onto idle GPUs
        for gid in gpu_ids:
            if gid in CHILDREN or STOP or paused.exists():
                continue
            next_idx = None
            for i, cand in enumerate(pending):
                if cand.done.exists():
                    continue
                if cand.prereq_done is None or cand.prereq_done.exists():
                    next_idx = i
                    break
            if next_idx is None:
                continue
            job = pending.pop(next_idx)
            if job.done.exists():
                continue
            wait_gpu_free(gpu_id=gid)
            pid_file = C.RUNS / f"train_gpu{gid}.pid"
            cmd = [*job.cmd, "--pid-file", str(pid_file)]
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(gid)
            print(f"[gpu {gid}] start {' '.join(cmd)}", flush=True)
            CHILDREN[gid] = subprocess.Popen(cmd, cwd=str(C.ROOT), env=env)
            active_jobs[gid] = job

        if CHILDREN:
            time.sleep(2)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("local", "sleep", "colab", "cloud"), default="local")
    p.add_argument("--gpus", default="0", help="'0', '0,1,2,3', or 'auto' for multi-GPU cloud nodes")
    p.add_argument("--compile", action="store_true", help="pass --compile to training jobs")
    p.add_argument("--no-ckpt", action="store_true", help="disable activation checkpointing on 80GB cloud GPUs")
    p.add_argument("--batch-size", type=int, default=None, help="override batch size on cloud GPUs (e.g. 32 or 64)")
    p.add_argument("--include-long-ref", action="store_true", help="in --mode sleep, also queue unfinished 16k B/CB reruns (`runs/long/`)")
    args = p.parse_args()

    signal.signal(signal.SIGTERM, _handle)
    signal.signal(signal.SIGINT, _handle)
    C.RUNS.mkdir(parents=True, exist_ok=True)
    paused = C.RUNS / "PAUSED"
    (C.RUNS / "queue.pid").write_text(str(os.getpid()))
    py = sys.executable

    if args.gpus == "auto":
        gids = list(range(max(gpu_count(), 1)))
    else:
        gids = [int(x.strip()) for x in args.gpus.split(",") if x.strip()]

    extra_flags: list[str] = []
    if args.compile:
        extra_flags.append("--compile")
    if args.no_ckpt:
        extra_flags.append("--no-checkpoint-activations")
    if args.batch_size is not None:
        extra_flags.extend(["--batch-size", str(args.batch_size)])

    if args.mode == "cloud":
        jobs = build_cloud_plan(py, extra_flags)
    elif args.mode == "colab":
        jobs = build_colab_plan(py, extra_flags)
    elif args.mode == "sleep":
        jobs = build_sleep_plan(py, extra_flags, include_long_ref=args.include_long_ref)
    else:
        jobs = build_local_plan(py)

    try:
        if len(gids) <= 1:
            run_single_gpu(jobs, py, paused, gpu_id=gids[0] if gids else 0)
        else:
            run_multi_gpu(jobs, py, paused, gids)
        if not STOP and not paused.exists():
            _refresh_report(py)
    finally:
        qpid = C.RUNS / "queue.pid"
        if qpid.exists() and qpid.read_text().strip() == str(os.getpid()):
            qpid.unlink()


if __name__ == "__main__":
    main()
