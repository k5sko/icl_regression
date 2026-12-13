#!/usr/bin/env python3
"""Figure 4: Q2 distribution-shift probes for M=inf models (Adam & Muon, 5 seeds).

Matches Figure 4 of the paper:
  - Adam (orange #e69f00) and Muon (blue #1f77b4); SGD omitted because it stays on the
    predict-zero plateau at M=inf.
  - Row 1 (a-c): Final 500K checkpoints — medians with min-max bands for query scaling
    and input scaling; per-seed points + median bars for in-dist vs. skewed covariance.
  - Row 2 (d-f): Per-seed trajectories from 17K steps onward vs. reversed ID Delta_ridge,
    with dots marking 500K.

Reads:  data/ood_results.json, data/thresholds.json  (no W&B API key required)
Writes: figures/fig4_q2_ood.{png,pdf}
        figures/summary_report.md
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

from icl_opt.plotting import _fmt_scale_tick, write_markdown_report

FIG4_OPTS = ["adam", "muon"]
FIG4_COLORS = {"adam": "#e69f00", "muon": "#1f77b4"}
FIG4_LABELS = {"adam": "Adam", "muon": "Muon"}


def _fmt_plain(val: float, _pos: int = 0) -> str:
    if abs(val - round(val)) < 1e-6:
        return str(int(round(val)))
    return f"{val:g}"


def _fmt_id_x(val: float, _pos: int = 0) -> str:
    if abs(val - 1e-2) < 1e-5:
        return r"$10^{-2}$"
    if abs(val - 3e-3) < 1e-5:
        return r"$3\times 10^{-3}$"
    if abs(val - 1e-3) < 1e-6:
        return r"$10^{-3}$"
    return f"{val:g}"


def plot_paper_fig4(ood_records: list[dict], out_dir: Path, min_traj_step: int = 17_000) -> None:
    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 10.0,
            "axes.labelsize": 9.5,
            "legend.fontsize": 8.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
            "figure.dpi": 220,
        }
    )

    # Latest (500K) checkpoint per (optimizer, seed)
    final_by_os: dict[tuple[str, int], dict] = {}
    for r in ood_records:
        opt = r.get("optimizer")
        if opt not in FIG4_OPTS:
            continue
        k = (opt, int(r["seed"]))
        if k not in final_by_os or int(r["step"]) > int(final_by_os[k]["step"]):
            final_by_os[k] = r

    fig, axes = plt.subplots(2, 3, figsize=(10.6, 6.2))

    # --- Panel (a): query scaling, 500K ---
    ax = axes[0, 0]
    for opt in FIG4_OPTS:
        by_scale: dict[float, list[float]] = defaultdict(list)
        for (o, _), rec in final_by_os.items():
            if o != opt:
                continue
            for p in rec["probes"].values():
                if p["shift_type"] == "query_scale" and abs(p["noise_var"] - 0.25) < 1e-6:
                    by_scale[float(p["shift_param"])].append(float(p["rel_ridge_err_last"]))
        if not by_scale:
            continue
        xs = sorted(by_scale)
        meds = [float(np.median(by_scale[x])) for x in xs]
        los = [float(np.min(by_scale[x])) for x in xs]
        his = [float(np.max(by_scale[x])) for x in xs]
        col = FIG4_COLORS[opt]
        if any(len(by_scale[x]) > 1 for x in xs):
            ax.fill_between(xs, los, his, color=col, alpha=0.20, zorder=2)
        ax.plot(xs, meds, color=col, marker="o", markersize=3.2, linewidth=1.6, label=FIG4_LABELS[opt], zorder=4)

    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    q_ticks = [1 / 16, 1 / 4, 1.0, 4.0, 16.0]
    ax.set_xticks(q_ticks)
    ax.set_xticklabels([_fmt_scale_tick(t) for t in q_ticks])
    ax.xaxis.set_minor_locator(mticker.NullLocator())
    ax.set_ylim(0.0016, 1.45)
    ax.set_yticks([1e-2, 1e-1, 1.0])
    ax.set_xlabel(r"query scale $c$")
    ax.set_ylabel("relative error")
    ax.set_title("(a) query scaling, 500K")
    ax.legend(loc="upper left", frameon=False, handlelength=1.4)

    # --- Panel (b): input scaling, 500K ---
    ax = axes[0, 1]
    for opt in FIG4_OPTS:
        by_scale = defaultdict(list)
        for (o, _), rec in final_by_os.items():
            if o != opt:
                continue
            for p in rec["probes"].values():
                if p["shift_type"] == "input_scale" and abs(p["noise_var"] - 0.25) < 1e-6:
                    by_scale[float(p["shift_param"])].append(float(p["rel_ridge_err_all"]))
        if not by_scale:
            continue
        xs = sorted(by_scale)
        meds = [float(np.median(by_scale[x])) for x in xs]
        los = [float(np.min(by_scale[x])) for x in xs]
        his = [float(np.max(by_scale[x])) for x in xs]
        col = FIG4_COLORS[opt]
        if any(len(by_scale[x]) > 1 for x in xs):
            ax.fill_between(xs, los, his, color=col, alpha=0.20, zorder=2)
        ax.plot(xs, meds, color=col, marker="o", markersize=3.2, linewidth=1.6, zorder=4)

    ax.set_xscale("log")
    ax.set_yscale("log")
    i_ticks = [1 / 3, 1 / 2, 1.0, 2.0, 3.0]
    ax.set_xticks(i_ticks)
    ax.set_xticklabels([_fmt_scale_tick(t) for t in i_ticks])
    ax.xaxis.set_minor_locator(mticker.NullLocator())
    ax.set_ylim(0.0016, 1.45)
    ax.set_yticks([1e-2, 1e-1, 1.0])
    ax.set_xlabel(r"input scale $c$")
    ax.set_title("(b) input scaling, 500K")

    # --- Panel (c): covariance shift, 500K (in dist. vs skewed cov.) ---
    ax = axes[0, 2]
    rng = np.random.default_rng(3)
    offsets = {"adam": -0.14, "muon": +0.14}
    cats = [
        (0, "id_nv0.25", "in dist."),
        (1, "skewed_cov_p2_nv0.25", "skewed cov."),
    ]
    for cat_x, pkey, _ in cats:
        for opt in FIG4_OPTS:
            vals = [
                float(rec["probes"][pkey]["rel_ridge_err_all"])
                for (o, _), rec in sorted(final_by_os.items())
                if o == opt and pkey in rec.get("probes", {})
            ]
            if not vals:
                continue
            col = FIG4_COLORS[opt]
            cx = cat_x + offsets[opt]
            med = float(np.median(vals))
            jit = rng.uniform(-0.04, 0.04, size=len(vals)) if len(vals) > 1 else np.zeros(1)
            ax.scatter(cx + jit, vals, color=col, marker="o", s=16, alpha=0.55, zorder=3)
            ax.hlines(med, cx - 0.11, cx + 0.11, color=col, linewidth=2.3, zorder=5)

    ax.set_yscale("log")
    ax.set_xlim(-0.55, 1.55)
    ax.set_xticks([0, 1], ["in dist.", "skewed cov."])
    ax.set_ylim(0.0020, 0.24)
    ax.set_yticks([1e-2, 1e-1])
    ax.set_title("(c) covariance shift, 500K")

    # --- Row 2 (d-f): per-seed trajectories from 17K steps onward vs reversed ID Delta_ridge ---
    row2_specs = [
        (axes[1, 0], "query_scale_4_nv0.25", "rel_ridge_err_last", "(d) query 4× vs ID error", "relative error", [0.1, 0.3, 1.0], (0.095, 1.18)),
        (axes[1, 1], "input_scale_3_nv0.25", "rel_ridge_err_all", "(e) input 3× vs ID error", "", [0.2, 0.5, 1.0], (0.145, 1.15)),
        (axes[1, 2], "skewed_cov_p2_nv0.25", "rel_ridge_err_all", "(f) skewed cov. vs ID error", "", [0.02, 0.05, 0.1, 0.2], (0.017, 0.26)),
    ]

    for ax, pkey, field, title, ylabel, yticks, ylim in row2_specs:
        all_x: list[float] = []
        for opt in FIG4_OPTS:
            col = FIG4_COLORS[opt]
            by_seed: dict[int, list[tuple[int, float, float]]] = defaultdict(list)
            for rec in ood_records:
                if rec.get("optimizer") != opt or int(rec["step"]) < min_traj_step:
                    continue
                probe = rec.get("probes", {}).get(pkey)
                if probe is None:
                    continue
                id_dr = float(rec["id_delta_ridge"])
                val = float(probe[field])
                if id_dr > 0 and val > 0 and math.isfinite(id_dr) and math.isfinite(val):
                    by_seed[int(rec["seed"])].append((int(rec["step"]), id_dr, val))

            for seed in sorted(by_seed):
                pts = sorted(by_seed[seed], key=lambda t: t[0])
                xs = [t[1] for t in pts]
                ys = [t[2] for t in pts]
                all_x.extend(xs)
                if len(pts) > 1:
                    ax.plot(xs, ys, color=col, linewidth=1.2, alpha=0.72, zorder=3)
                # Solid dot marking the 500K final checkpoint
                ax.scatter([xs[-1]], [ys[-1]], color=col, marker="o", s=22, zorder=5)

        ax.set_xscale("log")
        ax.set_yscale("log")
        hi_x = max(0.055, max(all_x, default=0.05) * 1.12)
        lo_x = min(0.0014, min(all_x, default=0.0016) * 0.85)
        ax.set_xlim(hi_x, lo_x)
        ax.set_xticks([1e-2, 3e-3])
        ax.xaxis.set_major_formatter(mticker.FuncFormatter(_fmt_id_x))
        ax.xaxis.set_minor_formatter(mticker.NullFormatter())
        ax.set_ylim(*ylim)
        ax.set_yticks(yticks)
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(_fmt_plain))
        ax.yaxis.set_minor_formatter(mticker.NullFormatter())
        ax.set_xlabel(r"ID $\Delta_{\mathrm{ridge}}$ (better $\to$)")
        if ylabel:
            ax.set_ylabel(ylabel)
        ax.set_title(title)

    fig.tight_layout(w_pad=1.8, h_pad=1.6)
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"fig4_q2_ood.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"[fig4] Saved -> {out_dir / 'fig4_q2_ood.png'}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Figure 4: Q2 distribution-shift probes.")
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--out-dir", type=str, default="figures")
    parser.add_argument("--min-traj-step", type=int, default=17_000)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ood_records = json.loads((data_dir / "ood_results.json").read_text(encoding="utf-8"))
    plot_paper_fig4(ood_records, out_dir, min_traj_step=args.min_traj_step)

    thresholds_path = data_dir / "thresholds.json"
    if thresholds_path.exists():
        thresholds = json.loads(thresholds_path.read_text(encoding="utf-8"))
        write_markdown_report(thresholds, ood_records, out_dir / "summary_report.md")


if __name__ == "__main__":
    main()
