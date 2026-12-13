#!/usr/bin/env python3
"""Figures 2 & 3 (+ Table 1): Q1 task-diversity transitions (M_{1/2} and M*) across 5 seeds.

Matches Figures 2 & 3 and Table 1 of the paper.

Reads:  data/e1_runs.json, data/stage3_plan.json  (no W&B key required)
Writes: figures/fig2_q1_transitions.{png,pdf}        (2-panel: d_rel@500K, 500K->1M Delta_ridge)
        figures/fig3_q1_thresholds_summary.{png,pdf} (2-panel: 5-seed median & min-max ranges)
        figures/table1_thresholds.md                 (Markdown Table 1 matching the paper)
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

from icl_opt.metrics import estimate_m_half, estimate_m_star, is_far_from_both
from icl_opt.plotting import OPT_COLORS, OPT_LABELS, _setup_style

OPT_ORDER = ["sgd", "adam", "muon"]


def _fmt_symlog_paper(val: float, _pos: int) -> str:
    if abs(val) < 1e-12:
        return "0"
    neg = "−" if val < 0 else ""
    av = abs(val)
    exp = int(round(math.log10(av)))
    if abs(av - 10**exp) / (10**exp) < 1e-2:
        return rf"${neg}10^{{{exp}}}$"
    return f"{neg}{av:g}"


def _build_per_seed_tables(runs: list[dict]) -> dict:
    """Organize clean E1 runs into per-(opt, seed) lookups for 500K and 1M readings."""
    drel_500: dict[tuple[str, int], dict[int, float]] = defaultdict(dict)
    off_500: dict[tuple[str, int], dict[int, bool]] = defaultdict(dict)
    diff_1m_500: dict[tuple[str, int], dict[int, float]] = defaultdict(dict)

    # Sort so 1M runs overwrite 500K runs when both exist for the same (opt, seed, M)
    for r in sorted(runs, key=lambda x: int(x["total_steps"])):
        opt = r["optimizer"]
        seed = int(r["seed"])
        m = int(r["num_tasks"])
        k = (opt, seed)

        if r.get("seen_d_rel_500k") is not None:
            drel_500[k][m] = float(r["seen_d_rel_500k"])
            off_500[k][m] = is_far_from_both(
                r.get("seen_delta_ridge_500k"), r.get("seen_delta_dmmse_500k"), threshold=0.05
            )
        if r.get("new_delta_ridge_1m") is not None and r.get("new_delta_ridge_500k") is not None:
            diff_1m_500[k][m] = float(r["new_delta_ridge_1m"]) - float(r["new_delta_ridge_500k"])

    return {
        "drel_500": drel_500,
        "off_500": off_500,
        "diff_1m_500": diff_1m_500,
    }


def _compute_all_seed_thresholds(tables: dict, stage3_plan: dict) -> dict:
    """Compute per-seed M_{1/2} (500K unfiltered & filtered) and M* (500K->1M)."""
    out: dict[str, dict] = {}
    for opt in OPT_ORDER:
        mh_500, mh_500_filt = [], []
        ms_1m, ms_1m_censored = [], []

        plan_long = stage3_plan.get(opt, {}).get("long_1m_ms", [])
        grid_max_log2 = math.log2(max(plan_long)) if plan_long else 12.0

        for seed in range(5):
            k = (opt, seed)
            if tables["drel_500"].get(k):
                ms = sorted(tables["drel_500"][k])
                vals = [tables["drel_500"][k][m] for m in ms]
                res_raw = estimate_m_half(ms, vals)
                if res_raw.get("log2_m_half") is not None:
                    mh_500.append(float(res_raw["log2_m_half"]))
                flags = [tables["off_500"][k].get(m, False) for m in ms]
                res_f = estimate_m_half(ms, vals, far_from_both_flags=flags)
                if res_f.get("log2_m_half") is not None:
                    mh_500_filt.append(float(res_f["log2_m_half"]))

            if tables["diff_1m_500"].get(k):
                ms = sorted(tables["diff_1m_500"][k])
                res = estimate_m_star(ms, [0.0] * len(ms), [tables["diff_1m_500"][k][m] for m in ms])
                if res.get("log2_m_star") is not None:
                    ms_1m.append(float(res["log2_m_star"]))
                elif res.get("status") == "above_grid_max":
                    ms_1m_censored.append(grid_max_log2)

        out[opt] = {
            "mh_500": mh_500,
            "mh_500_filt": mh_500_filt,
            "ms_1m": ms_1m,
            "ms_1m_censored": ms_1m_censored,
        }
    return out


def _plot_fig2_transitions(tables: dict, stats: dict, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.85))

    # --- Panel (a): d_rel at 500K steps ---
    ax = axes[0]
    for opt in OPT_ORDER:
        color = OPT_COLORS[opt]
        by_m: dict[int, list[float]] = defaultdict(list)
        for (o, _), mp in tables["drel_500"].items():
            if o == opt:
                for m, v in mp.items():
                    by_m[m].append(v)
        if not by_m:
            continue
        ms = sorted(by_m)
        xs = [math.log2(m) for m in ms]
        meds = [float(np.median(by_m[m])) for m in ms]
        lows = [float(np.min(by_m[m])) for m in ms]
        highs = [float(np.max(by_m[m])) for m in ms]
        if any(len(by_m[m]) > 1 for m in ms):
            ax.fill_between(xs, lows, highs, color=color, alpha=0.16, zorder=2)
        ax.plot(
            xs,
            meds,
            color=color,
            marker="o",
            markersize=3.2,
            linewidth=1.55,
            label=OPT_LABELS[opt],
            zorder=4,
        )
        if stats[opt]["mh_500"]:
            med_mh = float(np.median(stats[opt]["mh_500"]))
            ax.axvline(med_mh, ymin=0.0, ymax=0.065, color=color, linewidth=1.8, zorder=5)

    ax.axhline(0.5, color="#888888", ls="--", lw=0.95, alpha=0.85, zorder=1)
    ax.set_xlim(1.35, 15.65)
    ax.set_ylim(-0.03, 1.05)
    ax.set_xticks([2, 4, 6, 8, 10, 12, 14])
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel(r"$\log_2 M$")
    ax.set_ylabel(r"seen-task $d_{\mathrm{rel}}$ at 500K")
    ax.set_title(r"(a) $d_{\mathrm{rel}}$ at 500K steps")
    ax.legend(loc="upper right", frameon=False, fontsize=8.5)

    # --- Panel (b): change in new-task Delta_ridge, 500K to 1M ---
    ax = axes[1]
    tbl = tables["diff_1m_500"]
    all_v: list[float] = []
    for opt in OPT_ORDER:
        color = OPT_COLORS[opt]
        by_m = defaultdict(list)
        for (o, _), mp in tbl.items():
            if o == opt:
                for m, v in mp.items():
                    by_m[m].append(v)
        if not by_m:
            continue
        ms = sorted(by_m)
        xs = [math.log2(m) for m in ms]
        meds = [float(np.median(by_m[m])) for m in ms]
        lows = [float(np.min(by_m[m])) for m in ms]
        highs = [float(np.max(by_m[m])) for m in ms]
        all_v.extend(lows + highs)
        if any(len(by_m[m]) > 1 for m in ms):
            ax.fill_between(xs, lows, highs, color=color, alpha=0.16, zorder=2)
        ax.plot(
            xs,
            meds,
            color=color,
            marker="o",
            markersize=3.2,
            linewidth=1.55,
            label=OPT_LABELS[opt],
            zorder=4,
        )

    ax.axhline(0.0, color="#888888", ls="--", lw=0.95, alpha=0.85, zorder=1)
    ax.set_yscale("symlog", linthresh=1e-3, linscale=0.85)
    lo_y = min(-0.012, min(all_v, default=-0.01) * 1.25)
    hi_y = max(0.04, max(all_v, default=0.03) * 1.45)
    ax.set_ylim(lo_y, hi_y)

    for opt in OPT_ORDER:
        vals = list(stats[opt]["ms_1m"]) + list(stats[opt]["ms_1m_censored"])
        if vals:
            med_v = float(np.median(vals))
            ax.axvline(med_v, ymin=0.0, ymax=0.065, color=OPT_COLORS[opt], linewidth=1.8, zorder=5)

    yticks = [t for t in [-0.1, -0.01, -0.001, 0.0, 0.001, 0.01, 0.1] if lo_y * 1.02 <= t <= hi_y * 1.02]
    ax.set_yticks(yticks)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(_fmt_symlog_paper))
    ax.minorticks_off()
    ax.set_xlim(8.7, 15.3)
    ax.set_xticks([9, 10, 11, 12, 13, 14, 15])
    ax.set_xlabel(r"$\log_2 M$")
    ax.set_ylabel(r"$\Delta_{\mathrm{ridge}}^{\mathrm{new}}(1\mathrm{M}) - \Delta_{\mathrm{ridge}}^{\mathrm{new}}(500\mathrm{K})$")
    ax.set_title(r"(b) change in new-task $\Delta_{\mathrm{ridge}}$, 500K to 1M")

    fig.tight_layout(w_pad=2.2)
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"fig2_q1_transitions.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"[fig2] Saved -> {out_dir / 'fig2_q1_transitions.png'}")


def _plot_fig3_summary(stats: dict, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.75))
    x_pos = np.arange(len(OPT_ORDER))
    rng = np.random.default_rng(11)

    panels = [
        (axes[0], "mh_500", None, r"(a) $\log_2 M_{1/2}$ at 500K"),
        (axes[1], "ms_1m", "ms_1m_censored", r"(b) $\log_2 M^*$, 500K vs. 1M"),
    ]

    for ax, key, key_cens, title in panels:
        all_y: list[float] = []
        for i, opt in enumerate(OPT_ORDER):
            color = OPT_COLORS[opt]
            vals = list(stats[opt][key])
            cens = list(stats[opt][key_cens]) if key_cens else []
            combined = vals + cens
            if not combined:
                continue
            med = float(np.median(combined))
            lo, hi = min(combined), max(combined)
            all_y.extend(combined)

            # Vertical min-max seed range bar with small horizontal endcaps at x = i
            if hi > lo:
                ax.vlines(i, lo, hi, color=color, linewidth=1.7, alpha=0.85, zorder=3)
                ax.hlines([lo, hi], i - 0.055, i + 0.055, color=color, linewidth=1.5, alpha=0.85, zorder=3)

            # Solid median circle on the bar
            ax.scatter([i], [med], color=color, marker="o", s=54, zorder=5)

            # Small individual seed dots offset cleanly to the right of the bar
            if vals:
                xs_dots = i + 0.14 + rng.uniform(-0.045, 0.095, size=len(vals))
                ax.scatter(xs_dots, vals, color=color, marker="o", s=14, alpha=0.65, zorder=4)

            # Upward arrow for right-censored seed(s) above grid max (matches PDF Fig 3b)
            if cens:
                c_y = max(cens)
                all_y.append(c_y + 0.55)
                ax.annotate(
                    "",
                    xy=(i + 0.19, c_y + 0.48),
                    xytext=(i + 0.19, c_y),
                    arrowprops={"arrowstyle": "->", "color": color, "lw": 1.6},
                    zorder=6,
                )

            # Numeric median label placed cleanly to the left of the median circle
            ax.annotate(
                f"{med:.2f}",
                xy=(i, med),
                xytext=(-10, 0),
                textcoords="offset points",
                ha="right",
                va="center",
                fontsize=8.2,
                color=color,
            )

        if all_y:
            span = max(0.3, max(all_y) - min(all_y))
            ax.set_ylim(min(all_y) - span * 0.10, max(all_y) + span * 0.12)
        ax.set_xlim(-0.55, len(OPT_ORDER) - 0.45)
        ax.set_xticks(x_pos, [OPT_LABELS[o] for o in OPT_ORDER])
        ax.set_ylabel(r"$\log_2 M$")
        ax.set_title(title)

    fig.tight_layout(w_pad=2.4)
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"fig3_q1_thresholds_summary.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"[fig3] Saved -> {out_dir / 'fig3_q1_thresholds_summary.png'}")


def _write_table1(stats: dict, out_path: Path) -> None:
    def _cell(vals: list[float], cens: list[float] | None = None) -> str:
        comb = vals + (cens or [])
        if not comb:
            return "n/a"
        med = float(np.median(comb))
        lo = min(vals) if vals else min(comb)
        hi_str = f">{int(round(max(cens)))}" if cens else f"{max(vals):.2f}"
        return f"{med:.2f} [{lo:.2f}, {hi_str}]"

    lines = [
        "# Table 1: Task-Diversity Thresholds ($\\log_2 M$: median [min, max] over 5 seeds)",
        "",
        "| Optimizer | $M_{1/2}$ (500K, unfiltered) | $M_{1/2}$ (500K, filtered) | $M^*$ (500K vs. 1M) |",
        "|---|---:|---:|---:|",
    ]
    for opt in OPT_ORDER:
        s = stats[opt]
        lines.append(
            f"| {OPT_LABELS[opt]} | {_cell(s['mh_500'])} | "
            f"{_cell(s['mh_500_filt'])} | {_cell(s['ms_1m'], s['ms_1m_censored'])} |"
        )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[table1] Saved -> {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Figures 2 & 3 and write Table 1 from local data/.")
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--out-dir", type=str, default="figures")
    args = parser.parse_args()

    _setup_style()
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    runs = json.loads((data_dir / "e1_runs.json").read_text(encoding="utf-8"))
    stage3_plan = json.loads((data_dir / "stage3_plan.json").read_text(encoding="utf-8"))

    tables = _build_per_seed_tables(runs)
    stats = _compute_all_seed_thresholds(tables, stage3_plan)
    _plot_fig2_transitions(tables, stats, out_dir)
    _plot_fig3_summary(stats, out_dir)
    _write_table1(stats, out_dir / "table1_thresholds.md")


if __name__ == "__main__":
    main()
