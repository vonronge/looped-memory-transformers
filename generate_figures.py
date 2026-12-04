#!/usr/bin/env python3
"""Generate native 1:1 (6.5-inch) Type-42 vector PDF figures for Paper 02.

Reads canonical experimental results from verified_metrics.json and the backing
looped_memory_test repository (via LOOPMEM_ROOT or sibling default) with zero
hardcoded user paths and zero em dashes.
"""
from __future__ import annotations

import json
import os
import statistics
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

mpl.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "serif",
    "font.size": 8.2,
    "axes.titlesize": 8.6,
    "axes.labelsize": 8.2,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.6,
    "legend.fontsize": 6.8,
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

# Okabe-Ito colorblind-safe palette
C_BLUE = "#0072B2"
C_VERM = "#D55E00"
C_GREEN = "#009E73"
C_AMBER = "#E69F00"
C_GRAY = "#6B7280"
C_LGRAY = "#9CA3AF"

PAPER_DIR = Path(__file__).resolve().parent
OUT_DIR = PAPER_DIR / "paper" / "figures" if (PAPER_DIR / "paper").is_dir() else PAPER_DIR / "figures"
if (PAPER_DIR / "loopmem").is_dir():
    DEFAULT_REPO = PAPER_DIR
elif (PAPER_DIR.parent / "loopmem").is_dir():
    DEFAULT_REPO = PAPER_DIR.parent
else:
    DEFAULT_REPO = PAPER_DIR.parents[2] / "looped_memory_test"
REPO_ROOT = Path(os.environ.get("LOOPMEM_ROOT", str(DEFAULT_REPO))).resolve()


def _load_repo_json(rel: str) -> dict:
    return json.loads((REPO_ROOT / rel).read_text())


def build_fig1_shortcut_audit(verified: dict) -> None:
    """Two-panel figure: (a) 1-hop shortcut collapse vs post-fix Sleep-CB; (b) 2-hop Prop 2 ceilings."""
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(6.5, 2.75), gridspec_kw={"width_ratios": [1.36, 1.0], "wspace": 0.36}
    )

    def mean_pre_post(rels: list[str]) -> tuple[float, float]:
        pres, posts = [], []
        for r in rels:
            m = _load_repo_json(r)
            pres.append(m["pre_fix"]["recall_58"] * 100.0)
            posts.append(m["recall_58"] * 100.0)
        return statistics.mean(pres), statistics.mean(posts)

    pre_groups = [
        ("B\n8k", [f"runs/B_seed{s}/metrics.json" for s in range(3)]),
        ("C\n8k", [f"runs/C_seed{s}/metrics.json" for s in range(3)]),
        ("CB\n8k", [f"runs/CB_seed{s}/metrics.json" for s in range(3)]),
        ("CC\n8k", [f"runs/CC_seed{s}/metrics.json" for s in range(3)]),
        ("CB\n84M", ["runs/cloud_84m_1hop/CB_seed0/metrics.json"]),
        ("Pre-fix\nN=2", [f"runs/sleep/Sleep-CB_N2_seed{s}/metrics.json" for s in range(3)]),
    ]
    n1_post = statistics.mean(
        [_load_repo_json(f"runs/sleep_v2/Sleep-CB_N1_seed{s}/metrics.json")["recall_58"] * 100.0 for s in range(3)]
    )
    n2_post = statistics.mean(
        [_load_repo_json(f"runs/sleep_v2/Sleep-CB_N2_seed{s}/metrics.json")["recall_58"] * 100.0 for s in range(3)]
    )

    xs = np.arange(len(pre_groups), dtype=float)
    w = 0.36
    pre_vals, post_vals = [], []
    for _, rels in pre_groups:
        pr, po = mean_pre_post(rels)
        pre_vals.append(pr)
        post_vals.append(po)

    b_pre = ax1.bar(xs - w / 2, pre_vals, width=w, color=C_LGRAY, edgecolor="none", label="Pre-fix eval (stride-4)")
    b_post = ax1.bar(xs + w / 2, post_vals, width=w, color=C_VERM, edgecolor="none", label="Shuffled-query re-eval")

    for rect, v in zip(b_pre, pre_vals):
        ax1.text(rect.get_x() + rect.get_width() / 2 - 0.02, v + 1.6, f"{v:.1f}", ha="center", va="bottom", fontsize=5.8, color="#374151")
    for rect, v in zip(b_post, post_vals):
        ax1.text(rect.get_x() + rect.get_width() / 2 + 0.05, v + 1.6, f"{v:.1f}", ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=C_VERM)

    ax1.axvline(5.65, color="#9CA3AF", linestyle="--", linewidth=0.8)
    x_post_ctrl = np.array([6.35, 7.35])
    vals_ctrl = [n1_post, n2_post]
    b_clean = ax1.bar(x_post_ctrl, vals_ctrl, width=0.52, color=[C_AMBER, C_BLUE], edgecolor="none")
    ax1.bar([0], [0], color=C_BLUE, label="Post-fix Sleep-CB")
    for rect, v, col in zip(b_clean, vals_ctrl, ["#92400E", C_BLUE]):
        ax1.text(rect.get_x() + rect.get_width() / 2, v + 1.8, f"{v:.1f}", ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=col)

    all_xticks = list(xs) + list(x_post_ctrl)
    all_xlabels = [g[0] for g in pre_groups] + ["Clean\nN=1", "Clean\nN=2"]
    ax1.set_xticks(all_xticks)
    ax1.set_xticklabels(all_xlabels, fontsize=6.6)
    ax1.set_xlim(-0.65, 7.95)
    ax1.set_ylim(0, 116)
    ax1.set_yticks([0, 25, 50, 75, 100])
    ax1.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax1.grid(axis="y", color="#E5E7EB", linewidth=0.6)
    ax1.set_axisbelow(True)
    ax1.set_ylabel("Recall S5-S8 (%)")
    ax1.set_title("(a) 1-Hop Shortcut Collapse vs. Clean", fontweight="bold", pad=30)
    ax1.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2,
        frameon=False, fontsize=6.4, handlelength=1.1, columnspacing=0.9,
    )

    # Panel (b): Proposition 2 2-hop zero-binding Bayes ceilings vs observed plateaus
    th = verified["theory"]
    bars_lbl = [
        "Chance",
        "Static Mode",
        "Scratch CB",
        "Frozen 25-q",
        "Frozen CC",
        "Unfrozen 84M",
        "Active Elim.",
    ]
    m_cc = _load_repo_json("runs/multihop_pilot/CC_seed0/metrics.json")["recall_58"] * 100.0
    m_cb_scr = _load_repo_json("runs/multihop_v3/CB_seed0/metrics.json")["recall_58"] * 100.0
    m_84m_2h = _load_repo_json("runs/cloud_84m_2hop/CB_seed0/metrics.json")["pre_fix"]["recall_58"] * 100.0

    bars_val = [
        th["chance_pct"],
        th["multihop_K50_static_mode_pct"],
        m_cb_scr,
        th["multihop_K50_frozen_25q_pct"],
        m_cc,
        m_84m_2h,
        th["multihop_K50_active_elim_50q_pct"],
    ]
    bars_col = [C_LGRAY, C_GREEN, C_VERM, C_GREEN, C_VERM, C_VERM, C_GREEN]
    yb = np.arange(len(bars_lbl))
    hb = ax2.barh(yb, bars_val, height=0.60, color=bars_col, edgecolor="none")
    for rect, v, col in zip(hb, bars_val, bars_col):
        txt_col = "#065F46" if col == C_GREEN else ("#374151" if col == C_LGRAY else C_VERM)
        ax2.text(v + 0.25, rect.get_y() + rect.get_height() / 2, f"{v:.2f}%", va="center", ha="left", fontsize=6.5, fontweight="bold", color=txt_col)

    ax2.set_yticks(yb)
    ax2.set_yticklabels(bars_lbl, fontsize=6.9)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 14.8)
    ax2.set_xticks([0, 4, 8, 12])
    ax2.set_xticklabels(["0%", "4%", "8%", "12%"])
    ax2.grid(axis="x", color="#E5E7EB", linewidth=0.6)
    ax2.set_axisbelow(True)
    ax2.set_xlabel("2-Hop Accuracy (0.0% Entity Bound)")
    ax2.set_title("(b) Prop. 2 Bounds vs. Observed", fontweight="bold", pad=30)
    ax2.bar([0], [0], color=C_GREEN, label="Exact Prop. 2 Bound")
    ax2.bar([0], [0], color=C_VERM, label="Observed Run")
    ax2.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.03), ncol=2,
        frameon=False, fontsize=6.4, handlelength=1.1, columnspacing=0.8,
    )

    fig.subplots_adjust(left=0.09, right=0.99, bottom=0.19, top=0.76, wspace=0.38)
    fig.savefig(OUT_DIR / "fig1_shortcut_audit.pdf")
    plt.close(fig)


def build_fig2_sleep_and_survival(verified: dict) -> None:
    """Aligned two-panel figure: (a) Sleep N dose-response; (b) Progressive Batch-1 survival."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.5, 2.75), sharey=True)

    ns = [1, 2, 4, 8]
    xpos = np.arange(len(ns))
    xswap_db = verified["sleep_v2_xswap_and_seed2_test"]

    cb_seeds: dict[int, list[float]] = {}
    b_seeds: dict[int, list[float]] = {}
    for n in ns:
        cb_vals, b_vals = [], []
        for s in range(3):
            k_cb = f"Sleep-CB_N{n}_seed{s}"
            if k_cb in xswap_db:
                cb_vals.append(xswap_db[k_cb]["recall_58"])
            else:
                cb_vals.append(_load_repo_json(f"runs/sleep_v2/Sleep-CB_N{n}_seed{s}/metrics.json")["recall_58"] * 100.0)
            b_vals.append(_load_repo_json(f"runs/sleep_v2/Sleep-B_N{n}_seed{s}/metrics.json")["recall_58"] * 100.0)
        cb_seeds[n] = cb_vals
        b_seeds[n] = b_vals

    ax1.axhspan(0.0, 3.33, color="#F3F4F6", zorder=0)
    ax1.axhline(3.33, color=C_LGRAY, linestyle=":", linewidth=0.9, zorder=1, label="1-hop bag ceiling (3.3%)")

    cb_means = [statistics.mean(cb_seeds[n]) for n in ns]
    b_means = [statistics.mean(b_seeds[n]) for n in ns]

    for idx, n in enumerate(ns):
        for j, v in enumerate(cb_seeds[n]):
            ax1.scatter(idx + 0.08 + (j - 1) * 0.045, v, s=19, marker="o", facecolor="white", edgecolor=C_BLUE, linewidth=0.95, zorder=3)
        for j, v in enumerate(b_seeds[n]):
            ax1.scatter(idx - 0.08 + (j - 1) * 0.045, v, s=19, marker="s", facecolor="white", edgecolor=C_AMBER, linewidth=0.95, zorder=3)

    ax1.plot(xpos, cb_means, color=C_BLUE, marker="o", markersize=5.2, linewidth=2.0, label="Sleep-CB (Kanerva)", zorder=4)
    ax1.plot(xpos, b_means, color=C_AMBER, marker="s", markersize=4.8, linewidth=1.8, linestyle="--", label="Sleep-B (Dense)", zorder=4)

    ax1.text(1.0, 105.0, f"{cb_means[1]:.1f}% (3/3)", ha="center", fontsize=6.8, fontweight="bold", color=C_BLUE)
    ax1.text(2.05, 105.0, f"{cb_means[2]:.2f}% (3/3)", ha="center", fontsize=6.8, fontweight="bold", color=C_BLUE)
    ax1.text(1.0, 58.5, f"{b_means[1]:.1f}% (2/3)", ha="center", fontsize=6.6, fontweight="bold", color="#B45309")
    ax1.annotate(f"{cb_means[3]:.2f}%\n(0/3)", xy=(3.03, 2.5), xytext=(2.95, 42.0), ha="center", arrowprops={"arrowstyle": "->", "color": C_BLUE, "lw": 0.75}, fontsize=6.5, fontweight="bold", color=C_BLUE)

    ax1.set_xticks(xpos)
    ax1.set_xticklabels(["N = 1\n(ctrl)", "N = 2", "N = 4", "N = 8"])
    ax1.set_xlim(-0.35, 3.38)
    ax1.set_ylim(-3, 114)
    ax1.set_yticks([0, 25, 50, 75, 100])
    ax1.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax1.grid(axis="y", color="#E5E7EB", linewidth=0.6)
    ax1.set_axisbelow(True)
    ax1.set_xlabel("Offline Sleep Loops N per Fact Session")
    ax1.set_ylabel("Held-Out Recall S5-S8 (%)")
    ax1.set_title("(a) Inverted-U Sleep Dose-Response", fontweight="bold", pad=27)
    ax1.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2,
        frameon=False, fontsize=6.3, handlelength=1.2, columnspacing=0.8,
    )

    # Panel (b): Progressive read-only Batch-1 survival (exact coordinates, legend cleanly above plot)
    bx = np.arange(4)
    series = [
        ("Sleep-CB", 2, C_BLUE, "-", "o", 5.0, "CB N=2 (100%)"),
        ("Sleep-CB", 4, C_GREEN, "--", "^", 5.2, "CB N=4 (99.99%)"),
        ("Sleep-B", 2, C_AMBER, "-.", "s", 4.6, "B N=2 (66->53%)"),
        ("Sleep-CB", 1, C_GRAY, ":", "D", 4.2, "CB N=1 (50->37%)"),
        ("Sleep-CB", 8, C_VERM, "-", "v", 4.4, "CB N=8 (7->2%)"),
    ]
    for arm, n, col, ls, mk, ms, lbl in series:
        step_lists = [[] for _ in range(4)]
        for s in range(3):
            k_key = f"{arm}_N{n}_seed{s}"
            if k_key in xswap_db:
                surv = xswap_db[k_key]["batch1_survival"]
            else:
                surv = [x * 100.0 for x in _load_repo_json(f"runs/sleep_v2/{arm}_N{n}_seed{s}/metrics.json")["batch1_survival_by_batch"]]
            for k in range(4):
                step_lists[k].append(surv[k])
        means = [statistics.mean(v) for v in step_lists]
        mfc = "white" if (arm == "Sleep-CB" and n == 4) else col
        ax2.plot(bx, means, color=col, linestyle=ls, marker=mk, markersize=ms, markerfacecolor=mfc, markeredgewidth=1.1, linewidth=1.8, label=lbl, zorder=4 if n in (2, 4) else 3)

    ax2.set_xticks(bx)
    ax2.set_xticklabels(["+0\n(after S1)", "+1\n(after S2)", "+2\n(after S3)", "+3\n(after S4)"])
    ax2.set_xlim(-0.25, 3.25)
    ax2.grid(axis="y", color="#E5E7EB", linewidth=0.6)
    ax2.set_axisbelow(True)
    ax2.set_xlabel("Subsequent 25-Fact Batches Written")
    ax2.set_title("(b) Batch-1 Survival Across New Batches", fontweight="bold", pad=27)
    ax2.legend(
        loc="lower center", bbox_to_anchor=(0.48, 1.01), ncol=3,
        frameon=False, fontsize=5.85, handlelength=1.05, handletextpad=0.35, columnspacing=0.48,
    )

    fig.subplots_adjust(left=0.09, right=0.985, bottom=0.19, top=0.77, wspace=0.16)
    fig.savefig(OUT_DIR / "fig2_sleep_and_survival.pdf")
    plt.close(fig)


def build_fig3_multihop_lsweep(verified: dict) -> None:
    """Two-panel figure: (a) Pure readout loop sweep L in {1,2,4,6,8}; (b) Forward vs reverse chains."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.5, 2.65), sharey=True)

    ls_str = ["1", "2", "4", "6", "8"]
    xp = np.arange(len(ls_str))
    s3_bd = verified["multihop_stage3_breakdown"]

    m_pilot = _load_repo_json("runs/multihop_pilot/B_seed0/metrics.json")["l_sweep_recall_58"]
    m_s2 = _load_repo_json("runs/multihop_v3_2stage_20k/B_seed0/metrics.json")["l_sweep_recall_58"]

    y_s3 = [s3_bd[k]["recall_58"] for k in ls_str]
    y_s2 = [m_s2[k] * 100.0 for k in ls_str]
    y_pi = [m_pilot[k] * 100.0 for k in ls_str]
    y_xs = [s3_bd[k]["xswap_shuf"] for k in ls_str]

    ax1.plot(xp, y_s3, color=C_BLUE, marker="o", markersize=5.0, linewidth=2.0, label="Stage 3 pure 2-hop (24k)")
    ax1.plot(xp, y_s2, color=C_AMBER, marker="s", markersize=4.6, linewidth=1.7, linestyle="--", label="Stage 2 bridged (20k)")
    ax1.plot(xp, y_pi, color=C_GRAY, marker="D", markersize=4.2, linewidth=1.4, linestyle=":", label="Unbridged (0% bound)")
    ax1.plot(xp, y_xs, color=C_VERM, marker="^", markersize=4.2, linewidth=1.3, linestyle="-.", label="Stage 3 x-session swap")

    ax1.text(0.18, 16.6, "15.2%", fontsize=6.8, fontweight="bold", color=C_BLUE)
    ax1.text(1.0, 31.1, "29.4%", ha="center", fontsize=7.0, fontweight="bold", color=C_BLUE)
    ax1.text(1.0, 12.6, "11.1%", ha="center", fontsize=6.6, color="#B45309")

    ax1.set_xticks(xp)
    ax1.set_xticklabels([f"L = {k}" for k in ls_str])
    ax1.set_xlim(-0.3, 4.3)
    ax1.set_ylim(-1.5, 35.5)
    ax1.set_yticks([0, 10, 20, 30])
    ax1.set_yticklabels(["0%", "10%", "20%", "30%"])
    ax1.grid(axis="y", color="#E5E7EB", linewidth=0.6)
    ax1.set_axisbelow(True)
    ax1.set_xlabel("Test-Time Readout Loops L")
    ax1.set_ylabel("2-Hop Recall S5-S8 (%)")
    ax1.set_title("(a) Curriculum Stages Across Readout L", fontweight="bold", pad=30)
    ax1.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2,
        frameon=False, fontsize=6.2, handlelength=1.2, columnspacing=0.8,
    )

    # Panel (b): Forward (s1 < s2) vs Reverse (s1 > s2) chain order on Stage 3 B_seed0
    y_fwd = [s3_bd[k]["forward_s1_lt_s2"] for k in ls_str]
    y_rev = [s3_bd[k]["reverse_s1_gt_s2"] for k in ls_str]

    ax2.plot(xp, y_fwd, color=C_BLUE, marker="o", markersize=5.0, linewidth=1.9, label="Forward (s1 < s2)")
    ax2.plot(xp, y_rev, color=C_GREEN, marker="s", markersize=4.8, linewidth=1.9, linestyle="--", label="Reverse (s1 > s2)")
    ax2.plot(xp, y_xs, color=C_VERM, marker="^", markersize=4.2, linewidth=1.3, linestyle="-.", label="X-session entity swap")

    ax2.annotate("15.2% fwd /\n15.3% rev", xy=(0.03, 14.8), xytext=(0.55, 7.5), arrowprops={"arrowstyle": "->", "color": "#374151", "lw": 0.7}, fontsize=6.6, color="#1F2937")
    ax2.text(1.0, 32.1, "30.8%", ha="center", fontsize=6.8, fontweight="bold", color=C_BLUE)
    ax2.text(1.15, 24.4, "28.0%", ha="center", fontsize=6.8, fontweight="bold", color="#065F46")

    ax2.set_xticks(xp)
    ax2.set_xticklabels([f"L = {k}" for k in ls_str])
    ax2.set_xlim(-0.3, 4.3)
    ax2.grid(axis="y", color="#E5E7EB", linewidth=0.6)
    ax2.set_axisbelow(True)
    ax2.set_xlabel("Test-Time Readout Loops L")
    ax2.set_title("(b) Stage 3 Forward vs. Reverse Chains", fontweight="bold", pad=30)
    ax2.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2,
        frameon=False, fontsize=6.3, handlelength=1.2, columnspacing=0.8,
    )

    fig.subplots_adjust(left=0.09, right=0.99, bottom=0.17, top=0.75, wspace=0.18)
    fig.savefig(OUT_DIR / "fig3_multihop_lsweep.pdf")
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    verified = json.loads((PAPER_DIR / "verified_metrics.json").read_text())
    build_fig1_shortcut_audit(verified)
    build_fig2_sleep_and_survival(verified)
    build_fig3_multihop_lsweep(verified)
    print("Generated native 6.5-inch Type-42 vector PDF figures in", OUT_DIR)


if __name__ == "__main__":
    main()
