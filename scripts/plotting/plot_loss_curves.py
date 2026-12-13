#!/usr/bin/env python3
"""Figures 5, 6, 7: 5x3 Loss-Curve Grids (Seeds 0-4 x Optimizers) matching Appendix H.

Matches Figures 5, 6, and 7 of the paper (Appendix H):
  - Figure 5 (fig5_train_loss): training loss, viridis log2(M) + dashed black M=inf + predict-0.
  - Figure 6 (fig6_seen_loss):  seen-task loss, viridis log2(M) + predict-0 (M=inf omitted).
  - Figure 7 (fig7_new_loss):   new-task loss, viridis log2(M) + dashed black M=inf + predict-0.

Reads:  data/e1_loss_histories.csv.gz  (no W&B API key required)
Writes: figures/fig5_train_loss.{png,pdf}
        figures/fig6_seen_loss.{png,pdf}
        figures/fig7_new_loss.{png,pdf}
"""

from __future__ import annotations

import argparse
import csv
import gzip
import math
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.cm as cm
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt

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
    metric_col: str,
    y_label: str,
    out_stem: Path,
    y_lim: tuple[float, float],
    y_ticks: list[float],
    include_inf: bool = True,
) -> None:
    """Render a 5-seed x 3-optimizer grid matching Appendix H of the paper."""
    norm = mcolors.Normalize(vmin=2.0, vmax=15.0)
    cmap = plt.get_cmap("viridis")

    fig, axes = plt.subplots(5, 3, figsize=(12.2, 11.2), sharex=True, sharey=True)

    for seed in range(5):
        for col_idx, opt in enumerate(OPT_ORDER):
            ax = axes[seed, col_idx]

            finite_ms = sorted(
                int(m_lbl)
                for (o, s, m_lbl) in grouped
                if o == opt and s == seed and m_lbl != "inf"
            )

            # Predict-0 reference level (1.031)
            ax.axhline(PREDICT_ZERO_LOSS, color="#777777", linestyle=":", linewidth=0.95, alpha=0.85, zorder=1)

            for m in finite_ms:
                rows = grouped[(opt, seed, str(m))]
                pts = [(r["step"] / 1000.0, r[metric_col]) for r in rows if r[metric_col] is not None]
                if not pts:
                    continue
                xs, ys = zip(*pts)
                ax.plot(xs, ys, color=cmap(norm(math.log2(m))), linewidth=1.2, alpha=0.95, zorder=3)

            if include_inf:
                inf_rows = grouped.get((opt, seed, "inf"), [])
                pts_inf = [(r["step"] / 1000.0, r[metric_col]) for r in inf_rows if r[metric_col] is not None]
                if pts_inf:
                    xs_i, ys_i = zip(*pts_inf)
                    ax.plot(xs_i, ys_i, color="#111111", linestyle="--", linewidth=1.25, alpha=0.9, zorder=5)

            ax.set_xlim(-45.0, 1050.0)
            ax.set_xticks([0, 200, 400, 600, 800, 1000])
            ax.set_ylim(*y_lim)
            ax.set_yticks(y_ticks)
            if seed == 0:
                ax.set_title(OPT_LABELS[opt], fontsize=11.0, pad=6)
            if col_idx == 0:
                ax.set_ylabel(f"seed {seed}\n{y_label}", fontsize=9.5)
            if seed == 4:
                ax.set_xlabel("training step (thousands)", fontsize=9.5)

    fig.subplots_adjust(left=0.085, right=0.895, top=0.96, bottom=0.055, wspace=0.10, hspace=0.18)
    cbar_ax = fig.add_axes([0.915, 0.22, 0.018, 0.56])
    sm = cm.ScalarMappable(norm=norm, cmap=cmap)
    cbar = fig.colorbar(sm, cax=cbar_ax)
    cbar_lbl = r"$\log_2 M$ (dashed black: $M = \infty$)" if include_inf else r"$\log_2 M$"
    cbar.set_label(cbar_lbl, fontsize=10.0, labelpad=8)
    cbar.set_ticks([2, 4, 6, 8, 10, 12, 14])

    for ext in ("png", "pdf"):
        fig.savefig(out_stem.with_suffix(f".{ext}"), dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"[loss] Saved -> {out_stem.with_suffix('.png')}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Figures 5, 6, and 7 (Appendix H loss curves).")
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--out-dir", type=str, default="figures")
    args = parser.parse_args()

    _setup_style()
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    grouped = _load_histories(data_dir / "e1_loss_histories.csv.gz")

    _plot_loss_grid(
        grouped,
        metric_col="train_loss",
        y_label="training loss",
        out_stem=out_dir / "fig5_train_loss",
        y_lim=(0.05, 1.13),
        y_ticks=[0.2, 0.4, 0.6, 0.8, 1.0],
        include_inf=True,
    )
    _plot_loss_grid(
        grouped,
        metric_col="seen_loss",
        y_label="seen-task loss",
        out_stem=out_dir / "fig6_seen_loss",
        y_lim=(0.05, 1.13),
        y_ticks=[0.2, 0.4, 0.6, 0.8, 1.0],
        include_inf=False,
    )
    _plot_loss_grid(
        grouped,
        metric_col="new_loss",
        y_label="new-task loss",
        out_stem=out_dir / "fig7_new_loss",
        y_lim=(0.33, 1.63),
        y_ticks=[0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6],
        include_inf=True,
    )


if __name__ == "__main__":
    main()
