#!/usr/bin/env python3
"""Figure 1: SGD saddle-point plateau and escape-time scaling t_escape ~ M^alpha (seed 0).

Reads:  data/sgd_histories_seed0.csv  (no W&B API key required)
Writes: figures/fig1_sgd_escape.{png,pdf}
        figures/escape_steps.csv
"""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from icl_opt.plotting import _setup_style

FRACS = [
    (0.10, "o", "#1b9e77", "10% of the way down"),
    (0.25, "s", "#d95f02", "25% of the way down"),
    (0.50, "^", "#7570b3", "50% of the way down"),
]


def _escape_step(steps: np.ndarray, losses: np.ndarray, frac: float) -> tuple[float, bool]:
    thr = losses[0] - frac * (losses[0] - losses.min())
    hits = np.flatnonzero(losses <= thr)
    if len(hits) == 0:
        return float("nan"), False
    i = int(hits[0])
    if i == 0:
        return 0.0, True
    t = steps[i - 1] + (losses[i - 1] - thr) / (losses[i - 1] - losses[i]) * (steps[i] - steps[i - 1])
    return float(t), (i == 1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Figure 1: SGD plateau and escape step vs pool size M.")
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--out-dir", type=str, default="figures")
    args = parser.parse_args()

    _setup_style()
    in_csv = Path(args.data_dir) / "sgd_histories_seed0.csv"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    by_m: dict[int, list[tuple[float, float]]] = defaultdict(list)
    with in_csv.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["num_tasks"] == "inf" or not row.get("seen_loss"):
                continue
            by_m[int(row["num_tasks"])].append((float(row["step"]), float(row["seen_loss"])))

    ms = sorted(by_m)
    escape_rows: list[dict] = []
    for m in ms:
        pts = sorted(by_m[m], key=lambda t: t[0])
        st = np.asarray([p[0] for p in pts], dtype=float)
        lo = np.asarray([p[1] for p in pts], dtype=float)
        for frac, _, _, _ in FRACS:
            t_esc, first_iv = _escape_step(st, lo, frac)
            escape_rows.append({"M": m, "frac": frac, "escape_step": t_esc, "within_first_10k": first_iv})

    with (out_dir / "escape_steps.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["M", "frac", "escape_step", "within_first_10k"])
        w.writeheader()
        w.writerows(escape_rows)

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.8))

    # Panel A: SGD seen-task loss trajectories across pool sizes
    ax = axes[0]
    cmap = plt.get_cmap("viridis")
    for idx, m in enumerate(ms):
        pts = [(s / 1000.0, l) for s, l in sorted(by_m[m]) if s <= 300_000]
        xs, ys = zip(*pts)
        ax.plot(xs, ys, color=cmap(idx / max(len(ms) - 1, 1)), linewidth=1.6, label=f"$M={m}$")
    ax.axhline(1.03125, color="black", linestyle=":", linewidth=1.1)
    ax.text(296, 1.045, "predict-0 level (1.031)", ha="right", va="bottom", fontsize=8.5)
    ax.set_xlim(0, 300)
    ax.set_xlabel("Training step (K)")
    ax.set_ylabel("Seen-task loss")
    ax.set_title("(A) SGD+Mom: seen-task loss by pool size (seed 0)")
    ax.legend(ncol=2, fontsize=7.6, frameon=False, loc="center right", bbox_to_anchor=(1.0, 0.62))

    # Panel B: Escape step vs pool size M (log-log)
    ax = axes[1]
    for frac, mk, col, lab in FRACS:
        sub = [r for r in escape_rows if r["frac"] == frac and math.isfinite(r["escape_step"])]
        good = [r for r in sub if not r["within_first_10k"]]
        bnd = [r for r in sub if r["within_first_10k"]]
        if good:
            ax.plot(
                [r["M"] for r in good],
                [r["escape_step"] / 1000.0 for r in good],
                marker=mk,
                color=col,
                linewidth=1.9,
                markersize=5.5,
                label=f"SGD, {lab}",
            )
        if bnd:
            ax.scatter(
                [r["M"] for r in bnd],
                [10.0] * len(bnd),
                marker=mk,
                facecolors="none",
                edgecolors=col,
                s=44,
                linewidths=1.4,
            )

    fit_pts = [
        r for r in escape_rows if r["frac"] == 0.10 and not r["within_first_10k"] and r["escape_step"] > 0
    ]
    if len(fit_pts) >= 3:
        lx = np.log(np.asarray([r["M"] for r in fit_pts], dtype=float))
        ly = np.log(np.asarray([r["escape_step"] for r in fit_pts], dtype=float))
        slope, intercept = np.polyfit(lx, ly, 1)
        xx = np.geomspace(min(r["M"] for r in fit_pts), max(r["M"] for r in fit_pts), 60)
        ax.plot(xx, np.exp(intercept) * (xx**slope) / 1000.0, "k--", lw=1.3, label=rf"fit (10%): $t \propto M^{{{slope:.2f}}}$")
        m0 = float(min(r["M"] for r in fit_pts))
        ax.plot(
            xx,
            np.exp(intercept) * (m0**slope) * ((xx / m0) ** 0.5) / 1000.0,
            color="gray",
            linestyle=":",
            lw=1.3,
            label=r"$\sqrt{M}$ reference",
        )

    ax.axhspan(0, 10, color="#bbbbbb", alpha=0.22)
    ax.text(4.5, 6.0, "Adam & Muon: every $M$ escapes\nbefore the first eval (10K)", fontsize=8.5, color="#555555")
    ax.text(
        0.97,
        0.96,
        r"SGD, $M = \infty$: no escape by 500K" + "\n(off the chart)",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=8.5,
    )
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_ylim(3, 700)
    ax.set_xlabel(r"Number of training tasks $M$")
    ax.set_ylabel("Escape step (K)")
    ax.set_title("(B) Steps to leave the predict-0 plateau")
    ax.legend(fontsize=8.0, frameon=False, loc="upper left")

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"fig1_sgd_escape.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"[fig1] Saved -> {out_dir / 'fig1_sgd_escape.png'}")


if __name__ == "__main__":
    main()
