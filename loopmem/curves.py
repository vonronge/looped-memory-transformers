"""Collect validation curves from train logs into runs/curves.json (and a JS twin for file://)."""
from __future__ import annotations

import argparse
import json
import re
import threading
from datetime import datetime, timezone
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from loopmem import config as C

VAL_RE = re.compile(r"^val\s+(\{.*\})\s*$")
DONE_RE = re.compile(r"^DONE\b")
HEADER_RE = re.compile(r"^arm=(\S+)\s+flavor=(\S+)\s+seed=(\d+)\s+params=(\d+)\s+batch=(\d+)\s+steps=(\d+)")
SLEEP_LOOPS_RE = re.compile(r"\bsleep_loops=(\d+)\b")
SLEEP_DIR_RE = re.compile(r"^(Sleep-(?:B|CB))_N(\d+)_seed(\d+)$")

ARM_COLORS = {
    "A": "#00e5ff",
    "B": "#4dff91",
    "C": "#ffe14d",
    "D": "#ff8a3d",
    "REF": "#f4f7ff",
    "CA": "#ff3cac",
    "CB": "#c084fc",
    "CC": "#39ff14",
    "CD": "#ff5d73",
    "CREF": "#7afcff",
    "Sleep-B": "#38bdf8",
    "Sleep-CB": "#f472b6",
}

JSON_PATH = C.RUNS / "curves.json"
JS_PATH = C.RUNS / "curves.js"


def _parse_log(path: Path) -> dict | None:
    text = path.read_text(errors="replace")
    arm = flavor = None
    seed = steps_budget = params = sleep_loops = None
    by_step14: dict[int, float] = {}
    by_step58: dict[int, float] = {}
    done = (path.parent / "DONE").exists()
    for line in text.splitlines():
        mh = HEADER_RE.match(line)
        if mh:
            arm = mh.group(1)
            flavor = mh.group(2)
            seed = int(mh.group(3))
            params = int(mh.group(4))
            steps_budget = int(mh.group(6))
            sm = SLEEP_LOOPS_RE.search(line)
            if sm:
                sleep_loops = int(sm.group(1))
            continue
        vm = VAL_RE.match(line)
        if vm:
            row = json.loads(vm.group(1))
            step = int(row["step"])
            by_step14[step] = float(row["val_recall_14"])
            by_step58[step] = float(row["val_recall_58"])
            continue
        if DONE_RE.match(line):
            done = True

    # Prefer canonical val_history from metrics.json when finished (avoids duplicate/raced log lines).
    mf = path.parent / "metrics.json"
    if mf.exists():
        try:
            m = json.loads(mf.read_text())
            arm = m.get("arm", arm)
            flavor = m.get("flavor", flavor)
            seed = int(m["seed"]) if "seed" in m else seed
            params = int(m["n_params"]) if "n_params" in m else params
            steps_budget = int(m["steps"]) if "steps" in m else steps_budget
            if m.get("sleep_loops") is not None:
                sleep_loops = int(m["sleep_loops"])
            vh = m.get("val_history") or []
            if vh:
                by_step14 = {int(r["step"]): float(r["val_recall_14"]) for r in vh}
                by_step58 = {int(r["step"]): float(r["val_recall_58"]) for r in vh}
        except Exception:
            pass

    if arm is None or seed is None:
        # fall back to directory name A_seed0 or Sleep-B_N4_seed0
        name = path.parent.name
        sdm = SLEEP_DIR_RE.match(name)
        if sdm:
            arm = sdm.group(1)
            sleep_loops = int(sdm.group(2))
            seed = int(sdm.group(3))
            flavor = C.arm_flavor(arm)
        else:
            if "_seed" not in name:
                return None
            arm, _, seed_s = name.partition("_seed")
            try:
                seed = int(seed_s)
            except ValueError:
                return None
            flavor = C.arm_flavor(arm) if arm in C.ALL_ARMS else "unknown"
    points14 = [{"step": k, "y": by_step14[k]} for k in sorted(by_step14)]
    points58 = [{"step": k, "y": by_step58[k]} for k in sorted(by_step58)]
    if not points14 and not points58:
        return None
    return {
        "arm": arm,
        "sleep_loops": sleep_loops,
        "seed": seed,
        "flavor": flavor or C.arm_flavor(arm),
        "params": params,
        "steps_budget": steps_budget,
        "status": "done" if done else "running",
        "recall_14": points14,
        "recall_58": points58,
        "log": str(path.relative_to(C.ROOT)),
    }


def collect() -> dict:
    runs: list[dict] = []
    for log in sorted(C.RUNS.glob("*/train.log")):
        if log.parent.name.startswith("_"):
            continue
        parsed = _parse_log(log)
        if parsed is None:
            continue
        parsed["suite"] = "locked"
        runs.append(parsed)
    suite_dirs = (
        (C.EXTEND_SUBDIR, "extend"),
        (C.V2_SUBDIR, "v2"),
        (C.SCALE_SUBDIR, "scale84m"),
        (C.MULTIHOP_SUBDIR, "hop2"),
        (C.MULTIHOP_V3_SUBDIR, "hop2_v3"),
        ("multihop_v3_2stage", "hop2_v3_s2"),
        ("multihop_v3_2stage_20k", "hop2_v3_20k"),
        ("multihop_v3_3stage", "hop2_v3_s3"),
        (C.FOLLOWUP_SUBDIR, "long"),
        (C.SLEEP_SUBDIR, "sleep"),
        (C.SLEEP_V2_SUBDIR, "sleep_v2"),
        ("cloud_84m_2hop", "c84m_hop2"),
        ("cloud_84m_2hop_v3", "c84m_hop2_v3"),
        ("cloud_84m_1hop", "c84m_hop1"),
        ("cloud_190m_2hop", "c190m_hop2"),
    )
    for subdir, suite in suite_dirs:
        root = C.RUNS / subdir
        if not root.is_dir():
            continue
        for log in sorted(root.glob("*/train.log")):
            parsed = _parse_log(log)
            if parsed is None:
                continue
            parsed["suite"] = suite
            runs.append(parsed)

    series = []
    suite_tags = {
        "locked": "8k",
        "extend": "ext",
        "v2": "v2",
        "scale84m": "84M",
        "hop2": "2hop",
        "hop2_v3": "2hop·v3",
        "long": "16k",
        "sleep": "sleep",
        "sleep_v2": "sleep_v2",
        "c84m_hop2": "c84M·2h",
        "c84m_hop2_v3": "c84M·2h·v3",
        "c84m_hop1": "c84M·1h",
        "c190m_hop2": "c190M·2h",
    }
    for run in runs:
        color = ARM_COLORS.get(run["arm"], "#ffffff")
        dash = {0: "solid", 1: "dash", 2: "dot"}.get(run["seed"], "dash")
        suite_tag = suite_tags.get(run["suite"], run["suite"])
        n_loops = run.get("sleep_loops")
        arm_disp = f"{run['arm']} N={n_loops}" if n_loops is not None else run["arm"]
        arm_id = f"{run['arm']}_N{n_loops}" if n_loops is not None else run["arm"]
        short_suffix = "" if run["suite"] in ("locked", "sleep") else f" {suite_tag}"
        for metric, key, nice in (
            ("recall_58", "recall_58", "sessions 5–8"),
            ("recall_14", "recall_14", "sessions 1–4"),
        ):
            pts = run[key]
            if not pts:
                continue
            series.append(
                {
                    "id": f"{run['suite']}:{arm_id}:s{run['seed']}:{metric}",
                    "arm": run["arm"],
                    "sleep_loops": n_loops,
                    "seed": run["seed"],
                    "flavor": run["flavor"],
                    "suite": run["suite"],
                    "metric": metric,
                    "status": run["status"],
                    "steps_budget": run["steps_budget"],
                    "color": color,
                    "dash": dash,
                    "label": f"{arm_disp} seed {run['seed']} · {suite_tag} · {nice}",
                    "short": f"{arm_disp} s{run['seed']}{short_suffix}",
                    "last": pts[-1]["y"],
                    "last_step": pts[-1]["step"],
                    "points": pts,
                }
            )
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "chance": C.CHANCE,
        "n_attrs": C.N_ATTRS,
        "n_runs": len(runs),
        "series": series,
    }


def write(payload: dict | None = None) -> dict:
    payload = payload or collect()
    C.RUNS.mkdir(parents=True, exist_ok=True)
    JSON_PATH.write_text(json.dumps(payload, indent=2) + "\n")
    JS_PATH.write_text("window.CURVES_DATA = " + json.dumps(payload) + ";\n")
    return payload


class _RootHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(C.ROOT), **kwargs)

    def log_message(self, fmt, *args):
        print("[curves]", fmt % args, flush=True)


def serve(host: str, port: int, rebuild_every: float) -> None:
    stop = threading.Event()

    def loop():
        while not stop.wait(rebuild_every):
            try:
                write()
            except Exception as e:
                print("rebuild failed:", e, flush=True)

    write()
    threading.Thread(target=loop, daemon=True).start()
    httpd = ThreadingHTTPServer((host, port), _RootHandler)
    url = f"http://127.0.0.1:{port}/curves.html"
    print(f"curves dashboard {url}  (rebuild every {rebuild_every:.0f}s)", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        stop.set()
        httpd.server_close()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--serve", action="store_true")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--rebuild-every", type=float, default=20.0)
    args = p.parse_args()
    if args.serve:
        serve(args.host, args.port, args.rebuild_every)
        return
    payload = write()
    print(f"wrote {JSON_PATH.relative_to(C.ROOT)}  ({payload['n_runs']} runs, {len(payload['series'])} series)")


if __name__ == "__main__":
    main()
