"""Escape from the predict-0 plateau vs. number of training tasks M (seed 0).

Reads escape/histories.csv (from scripts/pull_histories.py) and writes:
    escape/escape_steps.csv           escape step per optimizer x M x threshold
    escape/fig_escape_vs_M.{png,pdf}  (A) SGD seen-task loss curves, (B) escape step vs M

Escape at threshold f = first step where seen-task loss has fallen a fraction f of the way
from its step-0 (~predict-0) value to its best value, linearly interpolated between evals.
Runs that cross within the first eval interval are flagged (step is only an upper bound).
Only evals at steps <= --max-step (default 500K) are used; later steps of 1M runs are ignored.

    python scripts/plot_escape.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

DIR = Path("escape")
FRACS = {0.1: ("o", "#1b9e77", "10% of the way down"),
         0.25: ("s", "#d95f02", "25% of the way down"),
         0.5: ("^", "#7570b3", "50% of the way down")}


def load(max_step: int | None) -> pd.DataFrame:
    h = pd.read_csv(DIR / "histories.csv").dropna(subset=["step", "seen_loss"])
    if max_step is not None:
        h = h[h["step"] <= max_step]
    h["created"] = pd.to_datetime(h["created"])
    # Some M values have duplicate finished runs from an earlier launch: keep the latest.
    h = h[h["created"] == h.groupby("run_name")["created"].transform("max")]
    h = h[h["num_tasks"].astype(str) != "inf"].copy()
    h["M"] = h["num_tasks"].astype(int)
    return h


def escape_step(s: pd.DataFrame, frac: float) -> tuple[float, bool]:
    s = s.sort_values("step")
    st, loss = s["step"].to_numpy(float), s["seen_loss"].to_numpy(float)
    thr = loss[0] - frac * (loss[0] - loss.min())
    hit = np.flatnonzero(loss <= thr)
    if len(hit) == 0:
        return float("nan"), False
    i = int(hit[0])
    if i == 0:
        return 0.0, True
    t = st[i - 1] + (loss[i - 1] - thr) / (loss[i - 1] - loss[i]) * (st[i] - st[i - 1])
    return float(t), i == 1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-step", type=int, default=500_000, help="Ignore evals after this step (0 = use all).")
    args = ap.parse_args()
    h = load(args.max_step or None)
    rows = []
    for (opt, m), s in h.groupby(["optimizer", "M"]):
        for f in FRACS:
            t, first = escape_step(s, f)
            rows.append({"opt": opt, "M": m, "frac": f, "t": t, "first_interval": first})
    r = pd.DataFrame(rows)
    r.to_csv(DIR / "escape_steps.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))

    ax = axes[0]
    s = h[h["optimizer"] == "sgd"]
    ms = sorted(s["M"].unique())
    for c, m in zip(plt.cm.viridis(np.linspace(0, 0.95, len(ms))), ms):
        q = s[(s["M"] == m) & (s["step"] <= 300_000)].sort_values("step")
        ax.plot(q["step"] / 1000, q["seen_loss"], color=c, lw=1.6, label=f"M={m}")
    ax.axhline(1.03, color="k", ls=":", lw=1)
    ax.text(298, 1.045, "predict-0 level", ha="right", va="bottom", fontsize=9)
    ax.set_xlabel("training step (K)"); ax.set_ylabel("seen-task loss"); ax.set_xlim(0, 300)
    ax.set_title("(A) SGD: loss on training tasks, seed 0")
    ax.legend(ncol=2, fontsize=8, frameon=False, loc="center right", bbox_to_anchor=(1.0, 0.62))

    ax = axes[1]
    for f, (mk, col, lab) in FRACS.items():
        q = r[(r["opt"] == "sgd") & (r["frac"] == f)]
        good, bnd = q[~q["first_interval"]], q[q["first_interval"]]
        ax.plot(good["M"], good["t"] / 1000, mk + "-", color=col, lw=1.8, ms=6, label=f"SGD, {lab}")
        ax.scatter(bnd["M"], np.full(len(bnd), 10), marker=mk, facecolors="none", edgecolors=col, s=40)
    q = r[(r["opt"] == "sgd") & (r["frac"] == 0.1) & (~r["first_interval"]) & (r["t"] > 0)]
    b, a = np.polyfit(np.log(q["M"]), np.log(q["t"]), 1)
    xx = np.logspace(np.log10(q["M"].min()), np.log10(q["M"].max()), 50)
    ax.plot(xx, np.exp(a) * xx**b / 1000, "k--", lw=1.2, label=f"fit (10%): t ∝ M^{b:.2f}")
    m0 = q["M"].min()
    ax.plot(xx, np.exp(a) * m0**b * (xx / m0) ** 0.5 / 1000, color="gray", ls=":", lw=1.2, label="√M reference")
    ax.axhspan(0, 10, color="#bbbbbb", alpha=0.25)
    ax.text(4.5, 6.2, "Adam & Muon: every M escapes\nbefore the first eval (10K)", fontsize=9, color="#555555")
    ax.text(0.98, 0.97, "SGD, M = ∞: no escape by 500K\n(off the chart)", transform=ax.transAxes,
            ha="right", va="top", fontsize=9)
    ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.set_ylim(3, 700)
    ax.set_xlabel("number of training tasks M"); ax.set_ylabel("escape step (K)")
    ax.set_title("(B) Steps to leave the predict-0 plateau")
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    fig.text(0.5, -0.02, "Escape = first step where seen-task loss has fallen the given fraction of the way from its "
             "step-0 (≈predict-0) value to its best value; linear interpolation between evals every 10K steps. "
             "Open markers: escaped within the first 10K, so step is only bounded.", ha="center", fontsize=8, wrap=True)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(DIR / f"fig_escape_vs_M.{ext}", dpi=150, bbox_inches="tight")
    print(f"SGD escape ~ M^{b:.2f} (10% threshold, M >= {m0}); wrote {DIR}/escape_steps.csv and fig_escape_vs_M.png")


if __name__ == "__main__":
    main()
