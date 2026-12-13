#!/usr/bin/env python3
"""Figure 1: SGD saddle-point plateau and escape-time scaling t_escape ~ M^alpha (seed 0).

Matches Figure 1 of the paper.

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

FRACS = [
    (0.10, "o", "#1f77b4", "10% of the way down"),
    (0.25, "s", "#ff7f0e", "25% of the way down"),
    (0.50, "^", "#2ca02c", "50% of the way down"),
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

    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.5,
            "legend.fontsize": 7.4,
            "xtick.labelsize": 8.8,
            "ytick.labelsize": 8.8,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "figure.dpi": 220,
        }
    )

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

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.9))

    # --- Panel (A): SGD seen-task loss trajectories across pool sizes ---
    ax = axes[0]
    cmap = plt.get_cmap("viridis")
    for idx, m in enumerate(ms):
        pts = [(s / 1000.0, l) for s, l in sorted(by_m[m]) if s <= 300_000]
        xs, ys = zip(*pts)
        ax.plot(xs, ys, color=cmap(idx / max(len(ms) - 1, 1)), linewidth=1.4, label=f"M={m}")
    ax.axhline(1.03125, color="black", linestyle=":", linewidth=1.0)
    ax.text(297, 1.055, "predict-0 level", ha="right", va="bottom", fontsize=8.0, color="#222222")
    ax.set_xlim(0, 300)
    ax.set_xticks([0, 50, 100, 150, 200, 250, 300])
    ax.set_ylim(0.05, 1.18)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel("training step (K)")
    ax.set_ylabel("seen-task loss")
    ax.set_title("(A) SGD: loss on training tasks, seed 0")
    ax.legend(
        ncol=2,
        fontsize=7.2,
        frameon=True,
        facecolor="white",
        edgecolor="#cccccc",
        framealpha=0.92,
        loc="center right",
        bbox_to_anchor=(0.985, 0.56),
        handlelength=1.4,
        columnspacing=0.9,
    )

    # --- Panel (B): Escape step vs pool size M (log-log) ---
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
                linewidth=1.6,
                markersize=4.5,
                label=f"SGD, {lab}",
            )
        if bnd:
            ax.scatter(
                [r["M"] for r in bnd],
                [10.0] * len(bnd),
                marker=mk,
                facecolors="white",
                edgecolors=col,
                s=28,
                linewidths=1.2,
                zorder=5,
            )

    fit_pts = [
        r for r in escape_rows if r["frac"] == 0.10 and not r["within_first_10k"] and r["escape_step"] > 0
    ]
    if len(fit_pts) >= 3:
        lx = np.log(np.asarray([r["M"] for r in fit_pts], dtype=float))
        ly = np.log(np.asarray([r["escape_step"] for r in fit_pts], dtype=float))
        slope, intercept = np.polyfit(lx, ly, 1)
        xx = np.geomspace(min(r["M"] for r in fit_pts), max(r["M"] for r in fit_pts), 60)
        ax.plot(
            xx,
            np.exp(intercept) * (xx**slope) / 1000.0,
            "k--",
            lw=1.2,
            label=rf"fit (10%): $t \propto M^{{{slope:.2f}}}$",
        )
        m0 = float(min(r["M"] for r in fit_pts))
        ax.plot(
            xx,
            np.exp(intercept) * (m0**slope) * ((xx / m0) ** 0.5) / 1000.0,
            color="#666666",
            linestyle=":",
            lw=1.2,
            label=r"$\sqrt{M}$ reference",
        )

    ax.axhspan(0, 10, color="#cccccc", alpha=0.35, zorder=0)
    ax.text(
        2**2.1,
        5.8,
        "Adam & Muon: every M escapes\nbefore the first eval (10K)",
        fontsize=7.6,
        color="#444444",
        va="center",
    )
    ax.text(
        0.975,
        0.965,
        r"SGD, $M = \infty$: no escape by 500K" + "\n(off the chart)",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=7.6,
        color="#222222",
    )
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlim(2**1.4, 2**15.8)
    ax.set_xticks([2**2, 2**4, 2**6, 2**8, 2**10, 2**12, 2**14])
    ax.set_ylim(4.0, 480.0)
    ax.set_xlabel("number of training tasks M")
    ax.set_ylabel("escape step (K)")
    ax.set_title("(B) Steps to leave the predict-0 plateau")
    ax.legend(fontsize=7.3, frameon=False, loc="upper left")

    fig.text(
        0.5,
        -0.015,
        "Escape = first step where seen-task loss has fallen the given fraction of the way from its step-0 (predict-0) "
        "value to its best value; linear interpolation between evals every 10K steps. Open markers: escaped within the "
        "first 10K, so step is only bounded.",
        ha="center",
        fontsize=7.3,
        color="#333333",
    )

    fig.tight_layout(rect=(0.0, 0.02, 1.0, 1.0))
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"fig1_sgd_escape.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"[fig1] Saved -> {out_dir / 'fig1_sgd_escape.png'}")


if __name__ == "__main__":
    main()
