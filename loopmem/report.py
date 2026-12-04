from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
from pathlib import Path

import numpy as np

from loopmem import config as C
from loopmem.flops import compute_row

_STEP_RE = re.compile(r'"step":\s*(\d+)')
_VAL_RE = re.compile(r"^val\s+(\{.*\})\s*$")


def _load_dir(d: Path) -> dict | None:
    p = d / "metrics.json"
    if not p.exists():
        return None
    return json.loads(p.read_text())


def _load(arm: str, seed: int, subdir: str | None = None) -> dict | None:
    return _load_dir(C.run_dir(arm, seed, subdir))


def bootstrap_diff(a: np.ndarray, b: np.ndarray, n: int = 10000, seed: int = 0) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    diffs = np.empty(n, dtype=np.float64)
    idx_n = len(a)
    for i in range(n):
        ix = rng.integers(0, idx_n, idx_n)
        diffs[i] = a[ix].mean() - b[ix].mean()
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float(lo), float(hi), float(diffs.mean())


def _pct(x: float | None) -> str:
    if x is None:
        return "n/a"
    return f"{100.0 * x:.2f}%"


def _spct(x: float | None) -> str:
    if x is None:
        return "n/a"
    return f"{100.0 * x:+.2f}%"


def _bound_val(m: dict) -> float | None:
    if m.get("recall_58_bound") is not None:
        return float(m["recall_58_bound"])
    if m.get("recall_58") is not None and m.get("recall_58_shuf") is not None:
        return float(m["recall_58"]) - float(m["recall_58_shuf"])
    return None


def _prefix_r58(m: dict) -> float | None:
    if m.get("pre_fix_recall_58") is not None:
        return float(m["pre_fix_recall_58"])
    pf = m.get("pre_fix")
    if isinstance(pf, dict) and pf.get("recall_58") is not None:
        return float(pf["recall_58"])
    return None


def _followup_blurb() -> str:
    return (
        "After the locked 26 runs finish, the adjusted local queue runs four targeted de-risking stages "
        "ahead of the cloud GPU phase (without altering the locked 8,000-step pass/fail rule): "
        f"(1) `runs/{C.EXTEND_SUBDIR}/` rescues the 3 late-grokking 8k checkpoints (`CB s1`, `B s2`, `C s0`) "
        f"to {C.EXTEND_STEPS} steps with 200-step re-warmup + Warmup-Stable-Decay (WSD); "
        f"(2) `runs/{C.V2_SUBDIR}/` re-runs `CB` vs `B` (seeds 0-2, {C.V2_STEPS} steps WSD + `CD s0` leak check) "
        "with v2 memory-aware prelude writes and loop-step embeddings; "
        f"(3) `runs/{C.SCALE_SUBDIR}/` pilots ~83.6M (`d_model=768, n_slots=2048`, {C.SCALE_STEPS} steps) on `CB s0` vs `B s0`; "
        f"(4) `runs/{C.MULTIHOP_SUBDIR}/` pilots cross-session 2-hop composition (`CB s0`, `CC s0`, `B s0`, `CD s0`)."
    )


def _parse_log_note(
    log_p: Path,
    label: str,
    target_steps: int | None = None,
    pre_fix: bool = True,
) -> str | None:
    if not log_p.exists():
        return None
    last_step = None
    last_val = None
    for line in log_p.read_text(errors="replace").splitlines():
        if line.startswith("{"):
            m = _STEP_RE.search(line)
            if m:
                last_step = int(m.group(1))
        vm = _VAL_RE.match(line)
        if vm:
            try:
                last_val = json.loads(vm.group(1))
            except Exception:
                pass
    if last_step is None and last_val is None:
        return None
    cur_step = last_step or (last_val["step"] if last_val else 0)
    step_s = f"{cur_step}/{target_steps}" if target_steps else str(cur_step)
    if last_val:
        shuf_v = last_val.get("val_recall_58_shuf")
        shuf_s = _pct(shuf_v) if shuf_v is not None else "n/a"
        if pre_fix:
            return (
                f"`{log_p.parent.relative_to(C.ROOT)}` ({label}, step {step_s}, "
                f"pre-fix last val 1-4 {_pct(last_val['val_recall_14'])} / "
                f"5-8 {_pct(last_val['val_recall_58'])}, uses question-order shortcut, "
                f"shuf-entity 5-8 {shuf_s}, no checkpoint saved)"
            )
        return (
            f"`{log_p.parent.relative_to(C.ROOT)}` ({label}, step {step_s}, "
            f"last val 1-4 {_pct(last_val['val_recall_14'])} / "
            f"5-8 {_pct(last_val['val_recall_58'])}, "
            f"shuf-entity 5-8 {shuf_s})"
        )
    return f"`{log_p.parent.relative_to(C.ROOT)}` ({label}, step {step_s}, no checkpoint saved)"


def _sleep_partial_note(arm: str, n_loops: int, seed: int, target_steps: int) -> str | None:
    d = C.run_dir(arm, seed, C.SLEEP_SUBDIR, sleep_loops=n_loops)
    return _parse_log_note(d / "train.log", f"{arm} N={n_loops} seed {seed}", target_steps)


def _partial_log_note(arm: str, seed: int, subdir: str, target_steps: int) -> str | None:
    d = C.run_dir(arm, seed, subdir)
    return _parse_log_note(d / "train.log", f"{arm} seed {seed}", target_steps)


def _sleep_table(lines: list[str], covered_dirs: set[Path]) -> None:
    lines.append(
        f"## Parked Experiment: Offline Sleep Consolidation (`runs/{C.SLEEP_SUBDIR}/`, {C.followup_n_steps()} steps vs `B`/`CB` 16k reruns)"
    )
    lines.append("")
    lines.append(
        "Optional arm based on Lee, McLeish, Goldstein, Fanti (*\"Do Language Models Need Sleep?\"*, arXiv:2605.26099): "
        "Wake reads facts and answers questions with **1 pass** of `core` (`L_wake = 1`); after each fact batch (no new input), "
        "Sleep runs $N \\in \\{1, 2, 4, 8\\}$ offline consolidation loops over the stored context writing into permanent memory "
        "before clearing context completely. Note: existing checkpoints in `runs/sleep/` were trained prior to Fixes 1-4 "
        "(when Sleep `N` ran `N - 1` offline loops, `Sleep-B` still had `usage_deflect=True`, and late questions used the stride-4 order shortcut); "
        "both pre-fix numbers (labeled `pre-fix, uses question-order shortcut`) and post-fix shuffled-question re-evaluations are shown side by side."
    )
    lines.append("")

    rows: list[tuple[Path, dict]] = []
    interrupted = []
    missing_counts: dict[str, int] = {}
    for arm, n_loops, seed, steps in C.sleep_jobs():
        d = C.run_dir(arm, seed, C.SLEEP_SUBDIR, sleep_loops=n_loops)
        covered_dirs.add(d.resolve())
        m = _load_dir(d)
        if m is not None:
            rows.append((d, m))
            continue
        part = _sleep_partial_note(arm, n_loops, seed, steps)
        if part is not None:
            interrupted.append(part)
        else:
            key = f"{arm} N={n_loops}"
            missing_counts[key] = missing_counts.get(key, 0) + 1

    sleep_root = C.RUNS / C.SLEEP_SUBDIR
    if sleep_root.is_dir():
        for extra_d in sorted(sleep_root.iterdir()):
            if not extra_d.is_dir() or extra_d.name.startswith("_") or extra_d.resolve() in covered_dirs:
                continue
            covered_dirs.add(extra_d.resolve())
            m = _load_dir(extra_d)
            if m is not None:
                rows.append((extra_d, m))
            else:
                part = _parse_log_note(extra_d / "train.log", extra_d.name)
                if part is not None:
                    interrupted.append(part)

    long_rows: list[tuple[Path, dict]] = []
    for arm, seed in C.followup_jobs():
        d = C.run_dir(arm, seed, C.FOLLOWUP_SUBDIR)
        covered_dirs.add(d.resolve())
        m = _load_dir(d)
        if m is not None:
            long_rows.append((d, m))
        else:
            part = _partial_log_note(arm, seed, C.FOLLOWUP_SUBDIR, C.followup_n_steps())
            if part is not None:
                interrupted.append(part)

    long_root = C.RUNS / C.FOLLOWUP_SUBDIR
    if long_root.is_dir():
        for extra_d in sorted(long_root.iterdir()):
            if not extra_d.is_dir() or extra_d.name.startswith("_") or extra_d.resolve() in covered_dirs:
                continue
            covered_dirs.add(extra_d.resolve())
            m = _load_dir(extra_d)
            if m is not None:
                long_rows.append((extra_d, m))
            else:
                part = _parse_log_note(extra_d / "train.log", extra_d.name)
                if part is not None:
                    interrupted.append(part)

    all_sleep_rows = rows + long_rows
    if all_sleep_rows:
        has_prefix = any(_prefix_r58(m) is not None for _, m in all_sleep_rows)
        if has_prefix:
            lines.append(
                "| folder | arm | flavor | sleep N | seed | wake 1-4 | old facts (S1-S3) | by origin batch (B1 / B2 / B3 / B4) | B1 survival (+0->+3 batches) | pre-fix 5-8 (pre-fix, uses question-order shortcut) | held-out 5-8 | shuf-entity 5-8 | entity-bound 5-8 | peak VRAM | steps | min |"
            )
            lines.append(
                "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"
            )
        else:
            lines.append(
                "| folder | arm | flavor | sleep N | seed | wake 1-4 | old facts (S1-S3) | by origin batch (B1 / B2 / B3 / B4) | B1 survival (+0->+3 batches) | held-out 5-8 | shuf-entity 5-8 | entity-bound 5-8 | peak VRAM | steps | min |"
            )
            lines.append(
                "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"
            )
        for d, m in all_sleep_rows:
            rel = str(d.relative_to(C.ROOT))
            fl = m.get("flavor", C.arm_flavor(m["arm"]))
            n_val = m.get("sleep_loops")
            n_s = str(n_val) if n_val is not None else "online"
            old_s = _pct(m.get("old_facts_recall_58"))
            ob = m.get("origin_batch_recall_58")
            ob_s = " / ".join(_pct(x) for x in ob) if ob else "n/a"
            b1s = m.get("batch1_survival_by_batch")
            b1_s = " -> ".join(_pct(x) for x in b1s) if b1s else "n/a"
            shuf_s = _pct(m.get("recall_58_shuf"))
            bnd_s = _spct(_bound_val(m))
            vram = m.get("peak_vram_gb")
            vram_s = f"{vram:.2f} GB" if vram else "n/a"
            if has_prefix:
                pf_s = _pct(_prefix_r58(m))
                lines.append(
                    f"| `{rel}` | {m['arm']} | {fl} | {n_s} | {m['seed']} | {_pct(m['recall_14'])} | {old_s} | {ob_s} | {b1_s} | {pf_s} | {_pct(m['recall_58'])} | {shuf_s} | {bnd_s} | {vram_s} | {m['steps']} | {m['train_minutes']:.1f} |"
                )
            else:
                lines.append(
                    f"| `{rel}` | {m['arm']} | {fl} | {n_s} | {m['seed']} | {_pct(m['recall_14'])} | {old_s} | {ob_s} | {b1_s} | {_pct(m['recall_58'])} | {shuf_s} | {bnd_s} | {vram_s} | {m['steps']} | {m['train_minutes']:.1f} |"
                )
        lines.append("")

        by_var: dict[tuple[str, int], list[dict]] = {}
        for _, m in rows:
            key_t = (m["arm"], int(m.get("sleep_loops") or 1))
            by_var.setdefault(key_t, []).append(m)
        mean_lines = []
        for (arm, n_loops), ms in sorted(by_var.items()):
            if len(ms) == len(C.SEEDS_AD):
                r58_m = float(np.mean([x["recall_58"] for x in ms]))
                shuf_vals = [x["recall_58_shuf"] for x in ms if x.get("recall_58_shuf") is not None]
                shuf_m = _pct(float(np.mean(shuf_vals))) if shuf_vals else "n/a"
                bnd_vals = [_bound_val(x) for x in ms]
                bnd_clean = [v for v in bnd_vals if v is not None]
                bnd_m = _spct(float(np.mean(bnd_clean))) if bnd_clean else "n/a"
                old_vals = [x["old_facts_recall_58"] for x in ms if x.get("old_facts_recall_58") is not None]
                old_m = _pct(float(np.mean(old_vals))) if old_vals else "n/a"
                pf_vals = [_prefix_r58(x) for x in ms]
                pf_clean = [v for v in pf_vals if v is not None]
                pf_part = (
                    f"pre-fix 5-8 {_pct(float(np.mean(pf_clean)))} (pre-fix, uses question-order shortcut), "
                    if pf_clean
                    else ""
                )
                max_vram = max((float(x.get("peak_vram_gb") or 0.0) for x in ms), default=0.0)
                ctrl_tag = " (N=1 control)" if n_loops == 1 else ""
                mean_lines.append(
                    f"- **{arm} N={n_loops}{ctrl_tag}** (3-seed mean): {pf_part}"
                    f"held-out 5-8 {_pct(r58_m)}, shuf-entity 5-8 {shuf_m}, entity-bound 5-8 {bnd_m}, "
                    f"old facts (S1-S3) {old_m}, max peak VRAM {max_vram:.2f} GB"
                )
        if mean_lines:
            lines.extend(mean_lines)
            lines.append("")

    if interrupted:
        lines.append("In progress / paused: " + "; ".join(interrupted) + ".")
        lines.append("")
    if missing_counts:
        summary_missing = ", ".join(f"{k} ({v}/3 seeds pending)" for k, v in missing_counts.items())
        lines.append("Parked (launch with `./gpu_resume --mode sleep`, pause with `./gpu_pause`): " + summary_missing + ".")
        lines.append("")


def _mean_std_pct(vals: list[float]) -> str:
    if not vals:
        return "n/a"
    arr = np.asarray(vals, dtype=np.float64)
    mu = float(arr.mean())
    sd = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    return f"{100.0 * mu:.2f}% ± {100.0 * sd:.2f}"


def _sleep_v2_table(lines: list[str], covered_dirs: set[Path]) -> None:
    lines.append(
        f"## Post-fix Sleep Consolidation Suite (`runs/{C.SLEEP_V2_SUBDIR}/`, {C.followup_n_steps()} steps)"
    )
    lines.append("")
    lines.append(
        "Clean 24-run rerun of Sleep-B / Sleep-CB at current `master` (shuffled late questions in train & eval, "
        "exact $N$ offline sleep loops, `usage_deflect=False` on `Sleep-B`, `N_FACTS=100`). "
        "Does not overwrite `runs/sleep/`."
    )
    lines.append("")

    rows: list[tuple[Path, dict]] = []
    interrupted = []
    missing_counts: dict[str, int] = {}
    for arm, n_loops, seed, steps in C.sleep_jobs():
        d = C.run_dir(arm, seed, C.SLEEP_V2_SUBDIR, sleep_loops=n_loops)
        covered_dirs.add(d.resolve())
        m = _load_dir(d)
        if m is not None:
            rows.append((d, m))
            continue
        part = _parse_log_note(d / "train.log", f"{arm} N={n_loops} seed {seed}", steps, pre_fix=False)
        if part is not None:
            interrupted.append(part)
        else:
            key = f"{arm} N={n_loops}"
            missing_counts[key] = missing_counts.get(key, 0) + 1

    v2_root = C.RUNS / C.SLEEP_V2_SUBDIR
    if v2_root.is_dir():
        for extra_d in sorted(v2_root.iterdir()):
            if not extra_d.is_dir() or extra_d.name.startswith("_") or extra_d.resolve() in covered_dirs:
                continue
            covered_dirs.add(extra_d.resolve())
            m = _load_dir(extra_d)
            if m is not None:
                rows.append((extra_d, m))
            else:
                part = _parse_log_note(extra_d / "train.log", extra_d.name, pre_fix=False)
                if part is not None:
                    interrupted.append(part)

    if rows:
        lines.append(
            "| folder | arm | flavor | sleep N | seed | wake 1-4 | old facts (S1-S3) | by origin batch (B1 / B2 / B3 / B4) | B1 survival (+0->+3 batches) | held-out 5-8 | shuf-entity 5-8 | entity-bound 5-8 | peak VRAM | steps | min |"
        )
        lines.append(
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"
        )
        for d, m in rows:
            rel = str(d.relative_to(C.ROOT))
            fl = m.get("flavor", C.arm_flavor(m["arm"]))
            n_val = m.get("sleep_loops")
            n_s = str(n_val) if n_val is not None else "online"
            old_s = _pct(m.get("old_facts_recall_58"))
            ob = m.get("origin_batch_recall_58")
            ob_s = " / ".join(_pct(x) for x in ob) if ob else "n/a"
            b1s = m.get("batch1_survival_by_batch")
            b1_s = " -> ".join(_pct(x) for x in b1s) if b1s else "n/a"
            shuf_s = _pct(m.get("recall_58_shuf"))
            bnd_s = _spct(_bound_val(m))
            vram = m.get("peak_vram_gb")
            vram_s = f"{vram:.2f} GB" if vram else "n/a"
            lines.append(
                f"| `{rel}` | {m['arm']} | {fl} | {n_s} | {m['seed']} | {_pct(m['recall_14'])} | {old_s} | {ob_s} | {b1_s} | {_pct(m['recall_58'])} | {shuf_s} | {bnd_s} | {vram_s} | {m['steps']} | {m['train_minutes']:.1f} |"
            )
        lines.append("")

        by_var: dict[tuple[str, int], list[dict]] = {}
        for _, m in rows:
            key_t = (m["arm"], int(m.get("sleep_loops") or 1))
            by_var.setdefault(key_t, []).append(m)
        mean_lines = []
        for (arm, n_loops), ms in sorted(by_var.items()):
            if len(ms) != len(C.SEEDS_AD):
                continue
            ctrl_tag = " (N=1 control)" if n_loops == 1 else ""
            r58 = _mean_std_pct([x["recall_58"] for x in ms])
            shuf = _mean_std_pct([x["recall_58_shuf"] for x in ms if x.get("recall_58_shuf") is not None])
            bnd_vals = [_bound_val(x) for x in ms]
            bnd = _mean_std_pct([v for v in bnd_vals if v is not None])
            old = _mean_std_pct([x["old_facts_recall_58"] for x in ms if x.get("old_facts_recall_58") is not None])
            vrams = [float(x.get("peak_vram_gb") or 0.0) for x in ms]
            vram_s = f"{float(np.mean(vrams)):.2f} ± {float(np.std(vrams, ddof=1)) if len(vrams) > 1 else 0.0:.2f} GB"
            b1_cols = []
            for k in range(4):
                col = []
                for x in ms:
                    b1 = x.get("batch1_survival_by_batch")
                    if b1 and len(b1) > k:
                        col.append(float(b1[k]))
                b1_cols.append(_mean_std_pct(col) if col else "n/a")
            mean_lines.append(
                f"- **{arm} N={n_loops}{ctrl_tag}** (3-seed mean ± std): "
                f"held-out 5-8 {r58}, shuf-entity 5-8 {shuf}, entity-bound 5-8 {bnd}, "
                f"old facts (S1-S3) {old}, B1 survival {b1_cols[0]} -> {b1_cols[1]} -> {b1_cols[2]} -> {b1_cols[3]}, "
                f"peak VRAM {vram_s}"
            )
        if mean_lines:
            lines.extend(mean_lines)
            lines.append("")

    if interrupted:
        lines.append("In progress / paused: " + "; ".join(interrupted) + ".")
        lines.append("")
    if missing_counts:
        summary_missing = ", ".join(f"{k} ({v}/3 seeds pending)" for k, v in missing_counts.items())
        lines.append("Pending on Colab (`--subdir sleep_v2`): " + summary_missing + ".")
        lines.append("")


def _suite_table(
    lines: list[str],
    subdir: str,
    job_list: list[tuple[str, int, int]],
    title: str,
    intro: str,
    covered_dirs: set[Path],
) -> None:
    rows: list[tuple[Path, dict]] = []
    interrupted: list[str] = []
    missing: list[str] = []
    for arm, seed, steps in job_list:
        d = C.run_dir(arm, seed, subdir)
        covered_dirs.add(d.resolve())
        m = _load_dir(d)
        if m is not None:
            rows.append((d, m))
            continue
        part = _partial_log_note(arm, seed, subdir, steps)
        if part is not None:
            interrupted.append(part)
        else:
            missing.append(f"{arm} seed {seed}")

    suite_root = C.RUNS / subdir
    if suite_root.is_dir():
        for extra_d in sorted(suite_root.iterdir()):
            if not extra_d.is_dir() or extra_d.name.startswith("_") or extra_d.resolve() in covered_dirs:
                continue
            covered_dirs.add(extra_d.resolve())
            m = _load_dir(extra_d)
            if m is not None:
                rows.append((extra_d, m))
            else:
                part = _parse_log_note(extra_d / "train.log", extra_d.name)
                if part is not None:
                    interrupted.append(part)

    lines.append(f"## {title}")
    lines.append("")
    lines.append(intro)
    lines.append("")
    if rows:
        has_prefix = any(_prefix_r58(m) is not None for _, m in rows)
        if has_prefix:
            lines.append(
                "| folder | arm | flavor | seed | params | sessions 1-4 | pre-fix 5-8 (pre-fix, uses question-order shortcut) | sessions 5-8 | shuf-entity 5-8 | entity-bound 5-8 | L-sweep (1 / 2 / 4 / 8) | steps | min |"
            )
            lines.append(
                "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"
            )
        else:
            lines.append(
                "| folder | arm | flavor | seed | params | sessions 1-4 | sessions 5-8 | shuf-entity 5-8 | entity-bound 5-8 | L-sweep (1 / 2 / 4 / 8) | steps | min |"
            )
            lines.append(
                "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"
            )
        for d, m in rows:
            rel = str(d.relative_to(C.ROOT))
            fl = m.get("flavor", C.arm_flavor(m["arm"]))
            n_p = f"{m.get('n_params', 0) / 1e6:.1f}M"
            sw = m.get("l_sweep_recall_58")
            if sw:
                sw_s = " / ".join(_pct(sw[str(k)]) for k in (1, 2, 4, 8) if str(k) in sw)
            else:
                sw_s = "n/a"
            shuf_s = _pct(m.get("recall_58_shuf"))
            bnd_s = _spct(_bound_val(m))
            if has_prefix:
                pf_s = _pct(_prefix_r58(m))
                lines.append(
                    f"| `{rel}` | {m['arm']} | {fl} | {m['seed']} | {n_p} | {_pct(m['recall_14'])} | {pf_s} | {_pct(m['recall_58'])} | {shuf_s} | {bnd_s} | {sw_s} | {m['steps']} | {m['train_minutes']:.1f} |"
                )
            else:
                lines.append(
                    f"| `{rel}` | {m['arm']} | {fl} | {m['seed']} | {n_p} | {_pct(m['recall_14'])} | {_pct(m['recall_58'])} | {shuf_s} | {bnd_s} | {sw_s} | {m['steps']} | {m['train_minutes']:.1f} |"
                )
        lines.append("")
    if interrupted:
        lines.append("Interrupted mid-run (preempted before `DONE`, no checkpoint pulled): " + "; ".join(interrupted) + ".")
        lines.append("")
    if missing:
        lines.append("Not run / pending: " + ", ".join(missing) + ".")
        lines.append("")


def _score_flavor(
    label: str,
    arms_tuple: tuple[str, str, str, str, str],
    by_arm: dict[str, list[dict]],
    chance: float,
) -> tuple[list[str], dict]:
    arm_a, arm_b, arm_c, arm_d, arm_ref = arms_tuple
    lines: list[str] = []
    lines.append(f"### {label}")
    lines.append("")
    means = {}
    shuf_means = {}
    for arm in (arm_a, arm_b, arm_c, arm_d):
        vals = [x["recall_58"] for x in by_arm[arm]]
        vals14 = [x["recall_14"] for x in by_arm[arm]]
        svals = [x["recall_58_shuf"] for x in by_arm[arm] if x.get("recall_58_shuf") is not None]
        bvals = [_bound_val(x) for x in by_arm[arm]]
        bclean = [v for v in bvals if v is not None]
        pvals = [_prefix_r58(x) for x in by_arm[arm]]
        pclean = [v for v in pvals if v is not None]
        means[arm] = float(np.mean(vals))
        shuf_means[arm] = float(np.mean(svals)) if svals else None
        shuf_s = _pct(shuf_means[arm])
        bnd_s = _spct(float(np.mean(bclean))) if bclean else "n/a"
        pf_part = (
            f", pre-fix 5-8 {_pct(float(np.mean(pclean)))} (pre-fix, uses question-order shortcut)"
            if pclean
            else ""
        )
        lines.append(
            f"- {arm}: sessions 1-4 {_pct(float(np.mean(vals14)))}{pf_part}, "
            f"sessions 5-8 {_pct(means[arm])}, shuf-entity 5-8 {shuf_s}, entity-bound 5-8 {bnd_s}"
        )
    ref = by_arm[arm_ref][0]
    ref_pf = _prefix_r58(ref)
    ref_pf_part = (
        f", pre-fix 5-8 {_pct(ref_pf)} (pre-fix, uses question-order shortcut)"
        if ref_pf is not None
        else ""
    )
    lines.append(
        f"- {arm_ref} (seed 0, ceiling): sessions 1-4 {_pct(ref['recall_14'])}{ref_pf_part}, "
        f"sessions 5-8 {_pct(ref['recall_58'])}, shuf-entity 5-8 {_pct(ref.get('recall_58_shuf'))}, "
        f"entity-bound 5-8 {_spct(_bound_val(ref))}"
    )
    lines.append(f"- Chance: {_pct(chance)}")
    lines.append("")

    others = (arm_a, arm_c, arm_d)
    best_other = max(others, key=lambda a: means[a])
    margin = {a: means[arm_b] - means[a] for a in others}
    b_seeds = sorted(by_arm[arm_b], key=lambda x: x["seed"])
    best_other_mean = means[best_other]
    all_b_beat = all(x["recall_58"] > best_other_mean for x in b_seeds)

    b_ep = np.mean([np.asarray(x["episode_recall_58"]) for x in by_arm[arm_b]], axis=0)
    o_ep = np.mean([np.asarray(x["episode_recall_58"]) for x in by_arm[best_other]], axis=0)
    lo, hi, md = bootstrap_diff(b_ep, o_ep)

    leak_a = means[arm_a] > chance * 5 and means[arm_a] > 0.05
    leak_d = means[arm_d] > chance * 5 and means[arm_d] > 0.05

    def trained(arm: str) -> bool:
        return by_arm[arm][0]["recall_14"] > 0.2

    void = leak_a or leak_d or (not all(trained(a) for a in (arm_a, arm_b, arm_c, arm_d)))
    ten_pts = all(margin[a] >= 0.10 for a in others)
    above_chance = means[arm_b] > max(0.05, chance * 10)
    ci_ok = lo > 0
    passed = (not void) and ten_pts and all_b_beat and above_chance and ci_ok

    lines.append(
        f"- Best other arm on sessions 5-8: {best_other} at {_pct(best_other_mean)} "
        f"(shuf-entity 5-8 {_pct(shuf_means[best_other])})"
    )
    lines.append(
        f"- {arm_b} minus {arm_a}/{arm_c}/{arm_d} (3-seed mean): "
        + ", ".join(f"{a} {100*margin[a]:+.2f} points" for a in others)
    )
    lines.append(f"- All 3 {arm_b} seeds beat the best other arm: {all_b_beat}")
    lines.append(f"- {arm_b} above chance: {above_chance} ({arm_b} {_pct(means[arm_b])}, chance {_pct(chance)})")
    lines.append(
        f"- Bootstrap 95% interval for ({arm_b} - {best_other}) over 500 test episodes: "
        f"[{100*lo:.2f}, {100*hi:.2f}] points (mean {100*md:.2f})"
    )
    if void:
        reason = []
        if leak_a:
            reason.append(f"{arm_a} is clearly above chance on sessions 5-8 (leak)")
        if leak_d:
            reason.append(f"{arm_d} is clearly above chance on sessions 5-8 (leak)")
        if not all(trained(a) for a in (arm_a, arm_b, arm_c, arm_d)):
            reason.append("a control did not learn in-context questions")
        lines.append("**VOID.** " + "; ".join(reason) + ".")
        verdict = "VOID"
    elif passed:
        lines.append(f"**PASS.** {arm_b} met every pass rule.")
        verdict = "PASS"
    else:
        why = []
        if not ten_pts:
            why.append(f"{arm_b} did not beat every other arm by 10 points on the 3-seed average")
        if not all_b_beat:
            why.append(f"not every {arm_b} seed beat the best other arm")
        if not above_chance:
            why.append(f"{arm_b} was not clearly above chance")
        if not ci_ok:
            why.append("the bootstrap interval was not entirely above zero")
        lines.append("**FAIL.** " + "; ".join(why) + ".")
        verdict = "FAIL"
    lines.append("")

    summary = {
        "verdict": verdict,
        "means": means,
        "shuf_means": shuf_means,
        "margin": margin,
        "ci": [lo, hi, md],
        "ref_58": ref["recall_58"],
    }
    return lines, summary


def discover_all_run_dirs() -> list[Path]:
    """Return every directory under C.RUNS that holds a metrics.json or train.log (excluding _* scratch dirs)."""
    found: set[Path] = set()
    if not C.RUNS.is_dir():
        return []
    for marker in ("metrics.json", "train.log"):
        for p in C.RUNS.rglob(marker):
            rel_parts = p.parent.relative_to(C.RUNS).parts
            if any(part.startswith("_") for part in rel_parts):
                continue
            found.add(p.parent.resolve())
    return sorted(found, key=lambda d: str(d.relative_to(C.ROOT)))


def write_results(write_files: bool = True) -> str:
    chance = C.CHANCE
    covered_dirs: set[Path] = set()
    rows: list[tuple[Path, dict]] = []
    missing = []
    for arm, seed in C.queue_jobs():
        d = C.run_dir(arm, seed)
        covered_dirs.add(d.resolve())
        m = _load_dir(d)
        if m is None:
            missing.append(f"{arm} seed {seed}")
            continue
        rows.append((d, m))

    lines: list[str] = []
    lines.append("# Results")
    lines.append("")
    lines.append(
        "> **Audit & Re-Evaluation Notice (2026-11-27):** Prior to the 2026-11-27 fixes, 1-hop late-session "
        "questions in `loopmem/data.py` were dealt in a deterministic stride-4 order (`i % 4`) without shuffling, "
        "allowing models with un-frozen late-session memory writes (`CB`, `CC`) to answer by question-slot position "
        "rather than entity lookup (`shuf-entity 5-8` matching `sessions 5-8`). In addition, non-Sleep memory writes "
        "used pre-loop `x0 + pre` instead of post-loop `x0 + loop_out`, `Sleep N` ran `N - 1` offline loops with "
        "`usage_deflect=True` on `Sleep-B`, `N_FACTS` was set to 200 while presenting 100, and 2-hop asked 12-13 late "
        "questions per session instead of 25. Every pre-fix score below is explicitly labeled "
        "`pre-fix, uses question-order shortcut`, and every checkpoint on disk has been re-evaluated on the fixed "
        "shuffled-question data generator with `shuf-entity 5-8` (`recall_58_shuf`) and `entity-bound 5-8` "
        "(`recall_58 - recall_58_shuf`) shown beside every recall column."
    )
    lines.append("")
    lines.append("## Pass rule (written before training)")
    lines.append("")
    lines.append("We evaluate two matched flavors on the identical world stream and fixed step budget:")
    lines.append("")
    lines.append("- **Vanilla (`A, B, C, D, REF`)**: Looped transformer with continuous dense 1,024-slot `PermanentMemory` (no sparse associative-memory tables).")
    lines.append("- **Chocolate (`CA, CB, CC, CD, CREF`)**: Looped transformer incorporating a Tensor-Core sparse associative-memory table inside every LLM block (`InLLMSparseAssocTable`) plus a 1,024-slot Multi-Head Kanerva `SparseAssociativeMemory` across sessions.")
    lines.append("")
    lines.append("Within each flavor, the permanent-memory looped arm (`B` or `CB`) passes only if all of these hold:")
    lines.append("")
    lines.append("1. On the 3-seed average, it beats its matched `A`, `C`, and `D` controls on sessions 5-8 recall by at least 10 points.")
    lines.append("2. All 3 of its seeds beat the best other arm in that flavor.")
    lines.append("3. Its sessions 5-8 recall is clearly above chance.")
    lines.append("4. A bootstrap 95% interval over the 500 test episodes for (`B` minus best other arm) is above zero.")
    lines.append("")
    lines.append("A flavor is VOID, not a win, if its `A` or `D` control is clearly above chance on sessions 5-8 (a leak), or if any control fails to learn in-context questions (`recall_14 <= 20%`). The L-sweep is descriptive only.")
    lines.append("")
    lines.append("Chance is 1 / 240 attribute tokens = 0.4167%.")
    lines.append("")

    lines.append("## Compute per arm (test L=4, typical session length 180)")
    lines.append("")
    lines.append("| arm | flavor | layer passes per token | memory reads per token | approx FLOPs per token |")
    lines.append("| --- | --- | --- | --- | --- |")
    for arm in C.ARMS:
        r = compute_row(arm, C.L_TEST)
        lines.append(
            f"| {arm} | {r['flavor']} | {r['layer_passes_per_token']} | {r['mem_reads_per_token']} | {r['flops_per_token_approx']:,} |"
        )
    lines.append("")

    if rows:
        lines.append("## Completed runs (`runs/*_seed*`, locked 8,000-step suite)")
        lines.append("")
        has_prefix = any(_prefix_r58(m) is not None for _, m in rows)
        if has_prefix:
            lines.append(
                "| folder | arm | flavor | seed | sessions 1-4 recall | pre-fix 5-8 (pre-fix, uses question-order shortcut) | sessions 5-8 recall | shuf-entity 5-8 | entity-bound 5-8 | steps | training minutes |"
            )
            lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        else:
            lines.append(
                "| folder | arm | flavor | seed | sessions 1-4 recall | sessions 5-8 recall | shuf-entity 5-8 | entity-bound 5-8 | steps | training minutes |"
            )
            lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        for d, m in rows:
            rel = str(d.relative_to(C.ROOT))
            fl = m.get("flavor", C.arm_flavor(m["arm"]))
            shuf_s = _pct(m.get("recall_58_shuf"))
            bnd_s = _spct(_bound_val(m))
            if has_prefix:
                pf_s = _pct(_prefix_r58(m))
                lines.append(
                    f"| `{rel}` | {m['arm']} | {fl} | {m['seed']} | {_pct(m['recall_14'])} | {pf_s} | {_pct(m['recall_58'])} | {shuf_s} | {bnd_s} | {m['steps']} | {m['train_minutes']:.1f} |"
                )
            else:
                lines.append(
                    f"| `{rel}` | {m['arm']} | {fl} | {m['seed']} | {_pct(m['recall_14'])} | {_pct(m['recall_58'])} | {shuf_s} | {bnd_s} | {m['steps']} | {m['train_minutes']:.1f} |"
                )
        lines.append("")
        lines.append(
            "_Note: `C` seed 2 (`3.3` min) and `CC` seed 2 (`13.8` min) were paused and resumed near the end of 8,000 steps "
            "before cumulative `elapsed_sec` checkpoint tracking was added; their full wall times matched seeds 0-1 (~47-48 min)._"
        )
        lines.append("")

    if missing:
        lines.append("## Status")
        lines.append("")
        lines.append(f"Training in progress ({len(rows)}/{C.N_RUNS} finished). Remaining: " + ", ".join(missing) + ".")
        lines.append(_followup_blurb())
        lines.append("")
        text = "\n".join(lines) + "\n"
        if write_files:
            (C.ROOT / "RESULTS.md").write_text(text)
            try:
                from loopmem.curves import write as write_curves

                write_curves()
            except Exception:
                pass
        return text

    by_arm: dict[str, list[dict]] = {a: [] for a in C.ARMS}
    for _, m in rows:
        by_arm[m["arm"]].append(m)

    lines.append("## 3-seed averages & Pass / Fail / Void")
    lines.append("")
    v_lines, v_sum = _score_flavor("Vanilla (no sparse associative-memory table)", C.VANILLA_ARMS, by_arm, chance)
    c_lines, c_sum = _score_flavor("Chocolate (with in-LLM + cross-session sparse associative-memory tables)", C.CHOCOLATE_ARMS, by_arm, chance)
    lines.extend(v_lines)
    lines.extend(c_lines)

    cb_ep = np.mean([np.asarray(x["episode_recall_58"]) for x in by_arm["CB"]], axis=0)
    vb_ep = np.mean([np.asarray(x["episode_recall_58"]) for x in by_arm["B"]], axis=0)
    h_lo, h_hi, h_md = bootstrap_diff(cb_ep, vb_ep)
    lines.append("### Chocolate (`CB`) vs Vanilla (`B`) head-to-head")
    lines.append("")
    cb_pf = [_prefix_r58(x) for x in by_arm["CB"] if _prefix_r58(x) is not None]
    vb_pf = [_prefix_r58(x) for x in by_arm["B"] if _prefix_r58(x) is not None]
    if cb_pf and vb_pf:
        lines.append(
            f"- Pre-fix 3-seed mean sessions 5-8 recall (pre-fix, uses question-order shortcut): "
            f"Chocolate `CB` {_pct(float(np.mean(cb_pf)))} vs Vanilla `B` {_pct(float(np.mean(vb_pf)))}"
        )
    lines.append(
        f"- Re-evaluated 3-seed mean sessions 5-8 recall: Chocolate `CB` {_pct(c_sum['means']['CB'])} "
        f"(shuf-entity 5-8 {_pct(c_sum['shuf_means']['CB'])}) vs Vanilla `B` {_pct(v_sum['means']['B'])} "
        f"(shuf-entity 5-8 {_pct(v_sum['shuf_means']['B'])}) "
        f"({100*(c_sum['means']['CB'] - v_sum['means']['B']):+.2f} points)"
    )
    lines.append(
        f"- Bootstrap 95% interval for (`CB` - `B`) over 500 test episodes: [{100*h_lo:.2f}, {100*h_hi:.2f}] points (mean {100*h_md:.2f})"
    )
    lines.append("")

    lines.append("## Loop-depth sweep (sessions 5-8 recall, 3-seed mean)")
    lines.append("")
    for label, arm_b in (("Vanilla `B`", "B"), ("Chocolate `CB`", "CB")):
        b_seeds = sorted(by_arm[arm_b], key=lambda x: x["seed"])
        if b_seeds and b_seeds[0].get("l_sweep_recall_58"):
            pf_parts = []
            for L in C.L_SWEEP:
                pf_vals = [
                    x["pre_fix"]["l_sweep_recall_58"][str(L)]
                    for x in b_seeds
                    if isinstance(x.get("pre_fix"), dict)
                    and isinstance(x["pre_fix"].get("l_sweep_recall_58"), dict)
                    and str(L) in x["pre_fix"]["l_sweep_recall_58"]
                ]
                if pf_vals:
                    pf_parts.append(f"L={L}: {_pct(float(np.mean(pf_vals)))}")
            if pf_parts:
                lines.append(
                    f"- {label} (pre-fix, uses question-order shortcut): " + ", ".join(pf_parts)
                )
            parts = []
            for L in C.L_SWEEP:
                vals = [x["l_sweep_recall_58"][str(L)] for x in b_seeds if x.get("l_sweep_recall_58") and str(L) in x["l_sweep_recall_58"]]
                if vals:
                    parts.append(f"L={L}: {_pct(float(np.mean(vals)))}")
            shuf_s = _pct(c_sum["shuf_means"]["CB"] if arm_b == "CB" else v_sum["shuf_means"]["B"])
            lines.append(f"- {label} re-evaluated (L=4 shuf-entity 5-8: {shuf_s}): " + ", ".join(parts))
    lines.append("")

    _suite_table(
        lines,
        C.EXTEND_SUBDIR,
        C.extend_jobs(),
        f"Stage 1: WSD Checkpoint Rescue (`runs/{C.EXTEND_SUBDIR}/`, 8k -> {C.EXTEND_STEPS}, skipped, moved to 84M/Colab)",
        "Continues the 3 late-grokking 8k checkpoints (`CB s1`, `B s2`, `C s0`) with a 200-step linear "
        "re-warmup (`1e-5 -> 3.5e-4`), flat WSD plateau, and late cosine decay.",
        covered_dirs,
    )
    _suite_table(
        lines,
        C.V2_SUBDIR,
        C.v2_jobs(),
        f"Stage 2: v2 Memory-Aware Write + Loop-Step Emb (`runs/{C.V2_SUBDIR}/`, {C.V2_STEPS} steps WSD, skipped, moved to 84M/Colab)",
        "Fresh random init with v2 looped architecture (`prelude[0] -> mem_read -> prelude[1] -> pre` "
        "plus `loop_step` embeddings) and WSD schedule, plus `CD s0` leak check.",
        covered_dirs,
    )
    _suite_table(
        lines,
        C.SCALE_SUBDIR,
        C.scale_jobs(),
        f"Stage 3: ~83.7M Scaling Pilot (`runs/{C.SCALE_SUBDIR}/`, `d=768, slots=2048`, 1-hop)",
        "3.2x parameter / 4x slot-capacity pilot (`16` sparse heads x `128` slots x `d_v=48`, `512`-entry in-LLM tables, `--v2`, WSD). "
        "Pre-fix checkpoints trained before `write_src` and late-question shuffle fixes; see `shuf-entity 5-8` and `entity-bound 5-8` alongside recall.",
        covered_dirs,
    )
    _suite_table(
        lines,
        C.MULTIHOP_SUBDIR,
        C.multihop_jobs(),
        f"Stage 4: Cross-Session 2-Hop Pilot, Un-Bridged (`runs/{C.MULTIHOP_SUBDIR}/`, `--hops 2`, 25.8M)",
        "Cold-start 2-hop composition (`E1 -> E2` in session $i$, `E2 -> Attr` in session $j \\neq i$, `QUERY E1 -> Attr` in S5-S8) "
        "trained with late-session `memory.write` enabled (`9.62%-11.12%` pre-fix, uses question-order shortcut and late-write multiset elimination; "
        "re-evaluated `4.56%-5.43%` with `-0.04%` to `+0.00%` entity binding). "
        "_Note: `CB` seed 0 had two concurrent processes race on `ckpt_latest.pt` before per-run `flock` locking was added._",
        covered_dirs,
    )
    _suite_table(
        lines,
        C.MULTIHOP_V3_SUBDIR,
        C.multihop_jobs(),
        f"Stage 4b: Cross-Session 2-Hop v3 Pilot, From Scratch (`runs/{C.MULTIHOP_V3_SUBDIR}/`, 25.8M)",
        "Cold-start 2-hop runs with `--freeze-late-writes --aux-1hop --no-usage-deflect` on 25.8M (`CD s0` 3k leak check + `CB s0` 10k WSD).",
        covered_dirs,
    )
    if (C.RUNS / "multihop_v3_2stage").exists():
        _suite_table(
            lines,
            "multihop_v3_2stage",
            [("B", 0, 12000), ("CB", 0, 12000)],
            "Stage 4c: Cross-Session 2-Hop v3, Stage-2 Bridge Warm-Start (`runs/multihop_v3_2stage/`, 8k -> 12k)",
            "Warm-started from 8k 1-hop checkpoints (`B_seed0`, `CB_seed0`) to 12k steps with `--hops 2 --aux-1hop --freeze-late-writes`.",
            covered_dirs,
        )
    if (C.RUNS / "multihop_v3_2stage_20k").exists():
        _suite_table(
            lines,
            "multihop_v3_2stage_20k",
            [("B", 0, 20000)],
            "Stage 4d: Cross-Session 2-Hop v3, Extended Stage-2 Bridge (`runs/multihop_v3_2stage_20k/`, 12k -> 20k)",
            "Continued `multihop_v3_2stage/B_seed0` from 12k to 20k steps with `--hops 2 --aux-1hop --freeze-late-writes` (single seed 0).",
            covered_dirs,
        )
    if (C.RUNS / "multihop_v3_3stage").exists():
        _suite_table(
            lines,
            "multihop_v3_3stage",
            [("B", 0, 24000)],
            "Stage 4e: Cross-Session 2-Hop v3, Stage-3 Pure 2-Hop Fine-Tune (`runs/multihop_v3_3stage/`, 20k -> 24k)",
            "Continued `multihop_v3_2stage_20k/B_seed0` from 20k to 24k steps on pure 2-hop (`--hops 2 --freeze-late-writes`, without `--aux-1hop`). "
            "Tested on seed 0 only (`CB_seed0` did not grok in Stage 4b/4c).",
            covered_dirs,
        )
    _suite_table(
        lines,
        C.CLOUD_1HOP_SUBDIR,
        C.cloud_84m_jobs(),
        f"Cloud 84M: 1-Hop Sweep (`runs/{C.CLOUD_1HOP_SUBDIR}/`, `d=768, slots=2048`, 20k WSD)",
        "Colab L4 83.7M 1-hop sweep (`--v2`, `--lr 3.5e-4`, `--compile`). Pre-fix checkpoints trained with deterministic stride-4 late question order; "
        "`CC` seed 0 was preempted at step 9,900 with no checkpoint pulled.",
        covered_dirs,
    )
    _suite_table(
        lines,
        C.CLOUD_2HOP_SUBDIR,
        C.cloud_84m_jobs(),
        f"Cloud 84M: 2-Hop Sweep, Un-Bridged (`runs/{C.CLOUD_2HOP_SUBDIR}/`, `d=768, slots=2048`, 20k WSD)",
        "Colab L4 83.7M cold-start 2-hop runs prior to `--freeze-late-writes --aux-1hop` (`10.32%-10.60%` pre-fix, uses question-order shortcut "
        "and late-write multiset elimination; re-evaluated `3.28%-3.82%` with `-0.02%` entity binding). "
        "`B` seed 0 was preempted at step 5,000 with no checkpoint pulled.",
        covered_dirs,
    )
    if (C.RUNS / C.CLOUD_2HOP_V3_SUBDIR).exists():
        _suite_table(
            lines,
            C.CLOUD_2HOP_V3_SUBDIR,
            C.cloud_84m_jobs(),
            f"Cloud 84M: 2-Hop v3 Sweep, Bridge-Supervised & Frozen Late Writes (`runs/{C.CLOUD_2HOP_V3_SUBDIR}/`, 20k WSD)",
            "83.7M 2-hop runs with `--freeze-late-writes --aux-1hop --no-usage-deflect`.",
            covered_dirs,
        )

    _sleep_table(lines, covered_dirs)
    _sleep_v2_table(lines, covered_dirs)

    # Guarantee that NO run folder under runs/ is ever omitted from RESULTS.md.
    uncovered = [d for d in discover_all_run_dirs() if d not in covered_dirs]
    if uncovered:
        lines.append("## Additional Run Folders")
        lines.append("")
        extra_rows: list[tuple[Path, dict]] = []
        extra_logs: list[str] = []
        for d in uncovered:
            covered_dirs.add(d)
            m = _load_dir(d)
            if m is not None:
                extra_rows.append((d, m))
            else:
                part = _parse_log_note(d / "train.log", d.name)
                if part is not None:
                    extra_logs.append(part)
        if extra_rows:
            has_prefix = any(_prefix_r58(m) is not None for _, m in extra_rows)
            if has_prefix:
                lines.append(
                    "| folder | arm | flavor | seed | sessions 1-4 | pre-fix 5-8 (pre-fix, uses question-order shortcut) | sessions 5-8 | shuf-entity 5-8 | entity-bound 5-8 | steps | min |"
                )
                lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
            else:
                lines.append(
                    "| folder | arm | flavor | seed | sessions 1-4 | sessions 5-8 | shuf-entity 5-8 | entity-bound 5-8 | steps | min |"
                )
                lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
            for d, m in extra_rows:
                rel = str(d.relative_to(C.ROOT))
                fl = m.get("flavor", C.arm_flavor(m["arm"]))
                shuf_s = _pct(m.get("recall_58_shuf"))
                bnd_s = _spct(_bound_val(m))
                if has_prefix:
                    lines.append(
                        f"| `{rel}` | {m['arm']} | {fl} | {m['seed']} | {_pct(m['recall_14'])} | {_pct(_prefix_r58(m))} | {_pct(m['recall_58'])} | {shuf_s} | {bnd_s} | {m['steps']} | {m['train_minutes']:.1f} |"
                    )
                else:
                    lines.append(
                        f"| `{rel}` | {m['arm']} | {fl} | {m['seed']} | {_pct(m['recall_14'])} | {_pct(m['recall_58'])} | {shuf_s} | {bnd_s} | {m['steps']} | {m['train_minutes']:.1f} |"
                    )
            lines.append("")
        if extra_logs:
            lines.append("Log-only folders (no `metrics.json`): " + "; ".join(extra_logs) + ".")
            lines.append("")

    text = "\n".join(lines) + "\n"
    if write_files:
        (C.ROOT / "RESULTS.md").write_text(text)
        try:
            from loopmem.curves import write as write_curves

            write_curves()
        except Exception:
            pass
        (C.RUNS / "verdict.json").write_text(
            json.dumps(
                {
                    "vanilla": v_sum,
                    "chocolate": c_sum,
                    "chocolate_minus_vanilla_ci": [h_lo, h_hi, h_md],
                },
                indent=2,
            )
            + "\n"
        )
    return text


def commit_results() -> None:
    env = os.environ.copy()
    files = ["RESULTS.md"]
    for d in discover_all_run_dirs():
        for name in ("metrics.json", "DONE", "train.log"):
            p = d / name
            if p.exists():
                files.append(str(p.relative_to(C.ROOT)))
    verdict = C.RUNS / "verdict.json"
    if verdict.exists():
        files.append(str(verdict.relative_to(C.ROOT)))
    subprocess.check_call(["git", "add", "--", *files], cwd=str(C.ROOT))
    staged = subprocess.check_output(["git", "diff", "--cached", "--name-only", "--", *files], cwd=str(C.ROOT), text=True).strip()
    if not staged:
        return
    subprocess.check_call(
        ["git", "commit", "--only", "-m", "Record Vanilla vs Chocolate looped-memory test scores and verdicts.\n", "--", *files],
        cwd=str(C.ROOT),
        env=env,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--commit", action="store_true", help="git commit RESULTS.md and finished run metrics/logs")
    args = ap.parse_args()
    print(write_results())
    if args.commit and all((C.run_dir(arm, seed) / "DONE").exists() for arm, seed in C.queue_jobs()):
        commit_results()


if __name__ == "__main__":
    main()
