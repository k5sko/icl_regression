#!/usr/bin/env python3
"""Figures 2 & 3 (+ Table 2): Q1 task-diversity transitions (M_{1/2} and M*) across 5 seeds.

Reads:  data/e1_runs.json, data/thresholds.json, data/stage3_plan.json  (no W&B key required)
Writes: figures/fig2_q1_transitions.{png,pdf}        (3-panel: d_rel@500K, 1M-500K, 500K-250K)
        figures/fig3_q1_thresholds_summary.{png,pdf} (3-panel: 5-seed median & min-max ranges)
        figures/table2_thresholds.md                 (Markdown Table 2 matching the paper)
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
from icl_opt.plotting import OPT_COLORS, OPT_LABELS, OPT_MARKERS, _setup_style

OPT_ORDER = ["sgd", "adam", "muon"]


def _fmt_symlog(val: float, _pos: int) -> str:
    if abs(val) < 1e-12:
        return "0"
    sign = "+" if val > 0 else "−"
    av = abs(val)
    if av >= 0.099:
        return f"{sign}{av:g}"
    exp = int(round(math.log10(av)))
    if abs(av - 10**exp) / (10**exp) < 1e-2:
        return rf"${sign}10^{{{exp}}}$"
    return f"{sign}{av:g}"


def _build_per_seed_tables(runs: list[dict]) -> dict:
    """Organize clean E1 runs into per-(opt, seed) lookups for 250K, 500K, and 1M readings."""
    drel_250: dict[tuple[str, int], dict[int, float]] = defaultdict(dict)
    drel_500: dict[tuple[str, int], dict[int, float]] = defaultdict(dict)
    off_500: dict[tuple[str, int], dict[int, bool]] = defaultdict(dict)
    diff_1m_500: dict[tuple[str, int], dict[int, float]] = defaultdict(dict)
    diff_500_250: dict[tuple[str, int], dict[int, float]] = defaultdict(dict)

    # Sort so 1M runs overwrite 500K runs when both exist for the same (opt, seed, M)
    for r in sorted(runs, key=lambda x: int(x["total_steps"])):
        opt = r["optimizer"]
        seed = int(r["seed"])
        m = int(r["num_tasks"])
        k = (opt, seed)

        if r.get("seen_d_rel_250k") is not None:
            drel_250[k][m] = float(r["seen_d_rel_250k"])
        if r.get("seen_d_rel_500k") is not None:
            drel_500[k][m] = float(r["seen_d_rel_500k"])
            off_500[k][m] = is_far_from_both(
                r.get("seen_delta_ridge_500k"), r.get("seen_delta_dmmse_500k"), threshold=0.05
            )
        if r.get("new_delta_ridge_500k") is not None and r.get("new_delta_ridge_250k") is not None:
            diff_500_250[k][m] = float(r["new_delta_ridge_500k"]) - float(r["new_delta_ridge_250k"])
        if r.get("new_delta_ridge_1m") is not None and r.get("new_delta_ridge_500k") is not None:
            diff_1m_500[k][m] = float(r["new_delta_ridge_1m"]) - float(r["new_delta_ridge_500k"])

    return {
        "drel_250": drel_250,
        "drel_500": drel_500,
        "off_500": off_500,
        "diff_1m_500": diff_1m_500,
        "diff_500_250": diff_500_250,
    }


def _compute_all_seed_thresholds(tables: dict, stage3_plan: dict) -> dict:
    """Compute per-seed M_{1/2} (250K, 500K, 500K filtered) and M* (500K->1M, 250K->500K)."""
    out: dict[str, dict] = {}
    for opt in OPT_ORDER:
        mh_250, mh_500, mh_500_filt = [], [], []
        ms_1m, ms_1m_censored, ms_500 = [], [], []

        plan_long = stage3_plan.get(opt, {}).get("long_1m_ms", [])
        grid_max_log2 = math.log2(max(plan_long)) if plan_long else 12.0

        for seed in range(5):
            k = (opt, seed)
            if tables["drel_250"].get(k):
                ms = sorted(tables["drel_250"][k])
                res = estimate_m_half(ms, [tables["drel_250"][k][m] for m in ms])
                if res.get("log2_m_half") is not None:
                    mh_250.append(float(res["log2_m_half"]))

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
                # Pass (0, diff) since estimate_m_star computes high - low
                res = estimate_m_star(ms, [0.0] * len(ms), [tables["diff_1m_500"][k][m] for m in ms])
                if res.get("log2_m_star") is not None:
                    ms_1m.append(float(res["log2_m_star"]))
                elif res.get("status") == "above_grid_max":
                    ms_1m_censored.append(grid_max_log2)

            if tables["diff_500_250"].get(k):
                ms = sorted(tables["diff_500_250"][k])
                res = estimate_m_star(ms, [0.0] * len(ms), [tables["diff_500_250"][k][m] for m in ms])
                if res.get("log2_m_star") is not None:
                    ms_500.append(float(res["log2_m_star"]))

        out[opt] = {
            "mh_250": mh_250,
            "mh_500": mh_500,
            "mh_500_filt": mh_500_filt,
            "ms_1m": ms_1m,
            "ms_1m_censored": ms_1m_censored,
            "ms_500": ms_500,
        }
    return out


def _plot_fig2_transitions(tables: dict, stats: dict, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.5))

    # --- Panel (a): d_rel at 500K ---
    ax = axes[0]
    for opt in OPT_ORDER:
        color = OPT_COLORS[opt]
        by_m: dict[int, list[float]] = defaultdict(list)
        for (o, _), mp in tables["drel_500"].items():
            if o == opt:
                for m, v in mp.items():
                    by_m[m].append(v)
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
            marker=OPT_MARKERS[opt],
            markersize=4.8,
            linewidth=2.1,
            markeredgecolor="white",
            markeredgewidth=0.4,
            label=OPT_LABELS[opt],
            zorder=4,
        )
        if stats[opt]["mh_500"]:
            med_mh = float(np.median(stats[opt]["mh_500"]))
            ax.plot([med_mh, med_mh], [-0.03, 0.5], color=color, ls=":", lw=1.3, alpha=0.75)
            ax.scatter([med_mh], [-0.03], color=color, marker="^", s=44, clip_on=False, zorder=5)

    ax.axhline(0.5, color="#555555", ls="--", lw=1.05, alpha=0.85)
    ax.set_xlim(1.6, 15.4)
    ax.set_ylim(-0.04, 1.05)
    ax.set_xticks([2, 4, 6, 8, 10, 12, 14])
    ax.set_xlabel(r"Task pool size $\log_2 M$")
    ax.set_ylabel(r"Seen-task $d_{\mathrm{rel}}$ at 500K steps")
    ax.set_title(r"(a) $d_{\mathrm{rel}}$ at 500K steps ($M_{1/2}$)")

    # --- Panels (b) 1M - 500K and (c) 500K - 250K ---
    specs = [
        (axes[1], tables["diff_1m_500"], "ms_1m", "ms_1m_censored", (8.75, 15.35), [9, 10, 11, 12, 13, 14, 15],
         r"$\Delta_{\mathrm{ridge}}^{\mathrm{new}}(1\mathrm{M}) - \Delta_{\mathrm{ridge}}^{\mathrm{new}}(500\mathrm{K})$",
         r"(b) $\Delta_{\mathrm{ridge}}^{\mathrm{new}}$: 1M $-$ 500K ($M^*$)"),
        (axes[2], tables["diff_500_250"], "ms_500", None, (1.6, 15.4), [2, 4, 6, 8, 10, 12, 14],
         r"$\Delta_{\mathrm{ridge}}^{\mathrm{new}}(500\mathrm{K}) - \Delta_{\mathrm{ridge}}^{\mathrm{new}}(250\mathrm{K})$",
         r"(c) $\Delta_{\mathrm{ridge}}^{\mathrm{new}}$: 500K $-$ 250K ($M^*$)"),
    ]
    for ax, tbl, key_ms, key_cens, xlim, xticks, ylabel, title in specs:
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
                ax.fill_between(xs, lows, highs, color=color, alpha=0.15, zorder=2)
            ax.plot(
                xs,
                meds,
                color=color,
                marker=OPT_MARKERS[opt],
                markersize=4.8,
                linewidth=2.1,
                markeredgecolor="white",
                markeredgewidth=0.4,
                label=OPT_LABELS[opt],
                zorder=4,
            )

        y_bound = max(0.03, min(0.18, max((abs(v) for v in all_v), default=0.05) * 1.5))
        ax.set_yscale("symlog", linthresh=1e-3, linscale=0.65)
        ax.set_ylim(-y_bound, y_bound)
        ax.axhspan(0, y_bound, color="#d95f02", alpha=0.035, zorder=0)
        ax.axhspan(-y_bound, 0, color="#1b9e77", alpha=0.035, zorder=0)
        ax.axhline(0.0, color="#444444", ls="--", lw=1.1, alpha=0.9, zorder=1)

        for opt in OPT_ORDER:
            vals = list(stats[opt][key_ms])
            if key_cens:
                vals += list(stats[opt][key_cens])
            if vals:
                med_v = float(np.median(vals))
                color = OPT_COLORS[opt]
                ax.plot([med_v, med_v], [-y_bound, 0.0], color=color, ls=":", lw=1.3, alpha=0.75)
                ax.scatter([med_v], [-y_bound], color=color, marker="^", s=44, clip_on=False, zorder=5)

        yticks = [t for t in [-0.1, -0.01, -0.001, 0.0, 0.001, 0.01, 0.1] if abs(t) <= y_bound * 1.01]
        ax.set_yticks(yticks)
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(_fmt_symlog))
        ax.minorticks_off()
        ax.set_xlim(*xlim)
        ax.set_xticks(xticks)
        ax.set_xlabel(r"Task pool size $\log_2 M$")
        ax.set_ylabel(ylabel)
        ax.set_title(title)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.04), ncol=len(handles), frameon=False, fontsize=9.8)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"fig2_q1_transitions.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"[fig2] Saved -> {out_dir / 'fig2_q1_transitions.png'}")


def _plot_fig3_summary(stats: dict, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.2))
    x_pos = np.arange(len(OPT_ORDER))
    rng = np.random.default_rng(7)

    panels = [
        (axes[0], "mh_500", None, r"(a) $M_{1/2}$ at 500K steps", r"Threshold $\log_2 M$"),
        (axes[1], "ms_1m", "ms_1m_censored", r"(b) $M^*$: 500K vs. 1M steps", ""),
        (axes[2], "ms_500", None, r"(c) $M^*$: 250K vs. 500K steps", ""),
    ]

    for ax, key, key_cens, title, ylabel in panels:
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

            # Vertical min-max seed range bar + bold median marker + individual seed dots
            ax.vlines(i, lo, hi, color=color, linewidth=2.4, alpha=0.85, zorder=3)
            ax.hlines([lo, hi], i - 0.12, i + 0.12, color=color, linewidth=1.8, alpha=0.85, zorder=3)
            ax.scatter([i], [med], color=color, marker="o", s=72, edgecolors="white", linewidths=0.9, zorder=5)

            if vals:
                jit = rng.uniform(-0.14, 0.14, size=len(vals))
                ax.scatter(i + jit, vals, color=color, marker=OPT_MARKERS[opt], s=26, alpha=0.45, zorder=4)
            if cens:
                ax.scatter([i] * len(cens), cens, facecolors="white", edgecolors=color, marker="^", s=64, linewidths=1.6, zorder=6)

            suf = f" (+{len(cens)} > {int(round(cens[0]))})" if cens else ""
            ax.annotate(
                f"{med:.2f}\n[{min(vals):.2f}, {max(vals):.2f}]{suf}",
                xy=(i, hi),
                xytext=(0, 8),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.8,
                fontweight="bold",
                color=color,
            )

        if all_y:
            span = max(0.5, max(all_y) - min(all_y))
            ax.set_ylim(min(all_y) - span * 0.22, max(all_y) + span * 0.42)
        ax.set_xlim(-0.55, len(OPT_ORDER) - 0.45)
        ax.set_xticks(x_pos, [OPT_LABELS[o] for o in OPT_ORDER])
        if ylabel:
            ax.set_ylabel(ylabel)
        ax.set_title(title)

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"fig3_q1_thresholds_summary.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"[fig3] Saved -> {out_dir / 'fig3_q1_thresholds_summary.png'}")


def _write_table2(stats: dict, out_path: Path) -> None:
    def _cell(vals: list[float], cens: list[float] | None = None) -> str:
        comb = vals + (cens or [])
        if not comb:
            return "n/a"
        med = float(np.median(comb))
        lo = min(vals) if vals else min(comb)
        hi_str = f">{int(round(max(cens)))}" if cens else f"{max(vals):.2f}"
        return f"{med:.2f} [{lo:.2f}, {hi_str}]"

    lines = [
        "# Table 2: Task-Diversity Thresholds ($\\log_2 M$: median [min, max] over 5 seeds)",
        "",
        "| Optimizer | $M_{1/2}$ (250K) | $M_{1/2}$ (500K) | $M_{1/2}$ (500K, filtered) | $M^*$ (500K vs 1M) | $M^*$ (250K vs 500K) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for opt in OPT_ORDER:
        s = stats[opt]
        lines.append(
            f"| {OPT_LABELS[opt]} | {_cell(s['mh_250'])} | {_cell(s['mh_500'])} | "
            f"{_cell(s['mh_500_filt'])} | {_cell(s['ms_1m'], s['ms_1m_censored'])} | {_cell(s['ms_500'])} |"
        )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[table2] Saved -> {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Figures 2 & 3 and write Table 2 from local data/.")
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
    _write_table2(stats, out_dir / "table2_thresholds.md")


if __name__ == "__main__":
    main()
