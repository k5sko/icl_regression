#!/usr/bin/env python3
"""5x3 Loss-Curve Grids (Seeds 0-4 x Optimizers) for Train, Seen-Task, and New-Task Loss.

Each figure plots all finite-M trajectories colored by log2(M) (viridis, 2..15) plus
M=inf (dashed black), together with the exact Ridge baseline (dashed red), per-M
color-matched dMMSE(M) baselines (dotted + right-of-endpoint ticks), and the predict-0
reference line (1.03125).

Reads:  data/e1_loss_histories.csv.gz, data/e1_baselines.json  (no W&B API key required)
Writes: figures/fig_train_loss.{png,pdf}
        figures/fig_seen_loss.{png,pdf}
        figures/fig_new_loss.{png,pdf}
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.cm as cm
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from icl_opt.plotting import OPT_LABELS, _setup_style

OPT_ORDER = ["sgd", "adam", "muon"]
PREDICT_ZERO_LOSS = (8.0 + 0.25) / 8.0  # (D + sigma^2) / D = 1.03125


def _load_histories(csv_gz_path: Path) -> dict[tuple[str, int, str], list[dict]]:
    """Load step-wise loss histories keyed by (optimizer, seed, num_tasks_label)."""
    grouped: dict[tuple[str, int, str], list[dict]] = defaultdict(list)
    with gzip.open(csv_gz_path, "rt", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            key = (row["optimizer"], int(row["seed"]), row["num_tasks"])
            grouped[key].append(
                {
                    "step": int(row["step"]),
                    "total_steps": int(row["total_steps"]),
                    "train_loss": float(row["train_loss"]) if row["train_loss"] else None,
                    "seen_loss": float(row["seen_loss"]) if row["seen_loss"] else None,
                    "new_loss": float(row["new_loss"]) if row["new_loss"] else None,
                }
            )
    for rows in grouped.values():
        rows.sort(key=lambda r: r["step"])
    return grouped


def _plot_loss_grid(
    grouped: dict[tuple[str, int, str], list[dict]],
    baselines: dict[str, dict[str, dict[str, float]]],
    metric_col: str,
    y_label: str,
    dmmse_key: str,
    out_stem: Path,
    y_lim: tuple[float, float],
    inf_fallback_col: str | None = None,
) -> None:
    """Render a 5-seed x 3-optimizer grid of loss trajectories with Ridge & dMMSE baselines."""
    norm = mcolors.Normalize(vmin=2.0, vmax=15.0)
    cmap = plt.get_cmap("viridis")

    fig, axes = plt.subplots(5, 3, figsize=(12.6, 11.4), sharex=True, sharey=True)

    for seed in range(5):
        seed_base = baselines.get(str(seed), {})
        # Seed-specific Ridge baseline on fresh tasks (exact theoretical level ~0.372)
        ridge_val = seed_base.get("inf", {}).get("new_ridge_loss")
        if ridge_val is None:
            for d in seed_base.values():
                if "new_ridge_loss" in d:
                    ridge_val = d["new_ridge_loss"]
                    break

        for col_idx, opt in enumerate(OPT_ORDER):
            ax = axes[seed, col_idx]

            # Gather all finite-M series present for this (opt, seed)
            finite_ms = sorted(
                int(m_lbl)
                for (o, s, m_lbl) in grouped
                if o == opt and s == seed and m_lbl != "inf"
            )

            # Predict-0 reference line (1.03125)
            ax.axhline(PREDICT_ZERO_LOSS, color="#777777", linestyle=":", linewidth=0.95, alpha=0.85, zorder=1)

            # Plot finite-M curves and their color-matched dMMSE(M) baselines
            for m in finite_ms:
                rows = grouped[(opt, seed, str(m))]
                pts = [(r["step"] / 1000.0, r[metric_col]) for r in rows if r[metric_col] is not None]
                if not pts:
                    continue
                xs, ys = zip(*pts)
                end_x = xs[-1]
                color = cmap(norm(math.log2(m)))

                # Exact dMMSE(M) baseline for this seed & pool size
                dmmse_v = seed_base.get(str(m), {}).get(dmmse_key)
                if dmmse_v is not None and y_lim[0] <= dmmse_v <= y_lim[1]:
                    # Ultra-light guide across curve duration + crisp horizontal tick at curve end
                    ax.plot([0.0, end_x], [dmmse_v, dmmse_v], color=color, ls=":", lw=0.65, alpha=0.26, zorder=1)
                    ax.plot(
                        [end_x + 12.0, end_x + 56.0],
                        [dmmse_v, dmmse_v],
                        color=color,
                        ls="-",
                        lw=1.7,
                        alpha=0.92,
                        solid_capstyle="butt",
                        zorder=5,
                    )

                ax.plot(xs, ys, color=color, linewidth=1.25, alpha=0.95, zorder=3)

            # Exact Ridge baseline (independent of M)
            if ridge_val is not None:
                ax.axhline(ridge_val, color="#d62728", linestyle="--", linewidth=1.2, alpha=0.88, zorder=6)

            # M = inf curve in dashed black
            inf_rows = grouped.get((opt, seed, "inf"), [])
            if inf_rows:
                use_col = metric_col
                pts_inf = [(r["step"] / 1000.0, r[use_col]) for r in inf_rows if r[use_col] is not None]
                if not pts_inf and inf_fallback_col is not None:
                    pts_inf = [
                        (r["step"] / 1000.0, r[inf_fallback_col])
                        for r in inf_rows
                        if r[inf_fallback_col] is not None
                    ]
                if pts_inf:
                    xs_i, ys_i = zip(*pts_inf)
                    ax.plot(xs_i, ys_i, color="#111111", linestyle="--", linewidth=1.35, alpha=0.92, zorder=7)

            ax.set_xlim(-25.0, 1080.0)
            ax.set_xticks([0, 200, 400, 600, 800, 1000])
            ax.set_ylim(*y_lim)
            if seed == 0:
                ax.set_title(OPT_LABELS[opt], fontsize=11.5, pad=6)
            if col_idx == 0:
                ax.set_ylabel(f"seed {seed}\n{y_label}", fontsize=9.8)
            if seed == 4:
                ax.set_xlabel("training step (thousands)", fontsize=9.8)

    # Top legend explaining reference baselines and M=inf
    dmmse_lbl = "dMMSE($M$) baseline (color-matched ticks & dotted)"
    inf_lbl = r"$M = \infty$" if inf_fallback_col is None else r"$M = \infty$ (new-task limit)"
    legend_handles = [
        Line2D([0], [0], color="#111111", ls="--", lw=1.4, label=inf_lbl),
        Line2D([0], [0], color="#d62728", ls="--", lw=1.3, label=r"Ridge baseline ($\approx 0.372$)"),
        Line2D([0], [0], color="#21918c", ls="-", lw=1.9, label=dmmse_lbl),
        Line2D([0], [0], color="#777777", ls=":", lw=1.1, label="Predict-0 (1.031)"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.465, 0.995),
        ncol=4,
        frameon=False,
        fontsize=9.2,
    )

    # Shared viridis colorbar on the right matching the reference layout
    fig.subplots_adjust(left=0.085, right=0.885, top=0.945, bottom=0.055, wspace=0.10, hspace=0.18)
    cbar_ax = fig.add_axes([0.905, 0.22, 0.020, 0.56])
    sm = cm.ScalarMappable(norm=norm, cmap=cmap)
    cbar = fig.colorbar(sm, cax=cbar_ax)
    cbar.set_label(r"$\log_2 M$  (dashed black: $M = \infty$)", fontsize=10.5, labelpad=8)
    cbar.set_ticks([2, 4, 6, 8, 10, 12, 14])

    for ext in ("png", "pdf"):
        fig.savefig(out_stem.with_suffix(f".{ext}"), dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"[loss] Saved -> {out_stem.with_suffix('.png')}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot 5x3 train, seen, and new loss grids with Ridge/dMMSE baselines.")
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--out-dir", type=str, default="figures")
    args = parser.parse_args()

    _setup_style()
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    grouped = _load_histories(data_dir / "e1_loss_histories.csv.gz")
    baselines = json.loads((data_dir / "e1_baselines.json").read_text(encoding="utf-8"))

    _plot_loss_grid(
        grouped,
        baselines,
        metric_col="train_loss",
        y_label="training loss",
        dmmse_key="seen_dmmse_loss",
        out_stem=out_dir / "fig_train_loss",
        y_lim=(0.05, 1.12),
    )
    _plot_loss_grid(
        grouped,
        baselines,
        metric_col="seen_loss",
        y_label="seen-task loss",
        dmmse_key="seen_dmmse_loss",
        out_stem=out_dir / "fig_seen_loss",
        y_lim=(0.05, 1.12),
        inf_fallback_col="new_loss",
    )
    _plot_loss_grid(
        grouped,
        baselines,
        metric_col="new_loss",
        y_label="new-task loss",
        dmmse_key="new_dmmse_loss",
        out_stem=out_dir / "fig_new_loss",
        y_lim=(0.32, 1.62),
    )


if __name__ == "__main__":
    main()
