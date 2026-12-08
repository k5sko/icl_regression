"""Q1 threshold read-out (Algorithm 1) at two training budgets, from W&B training curves.

Reads escape/histories.csv (from scripts/pull_histories.py; evals every 10K steps) and,
for each optimizer, compares two readings of the same run (default 250K vs 500K steps):
    s(M)   = new-task Delta_ridge(high) - Delta_ridge(low)   > 0: more training -> toward dMMSE
    M*     = where s goes from > 0 to <= 0 (interpolated in log2 M; last crossing, as in
             icl_opt.metrics.estimate_m_star)
    M_1/2  = first M where seen-task d_rel falls to 1/2, at each budget (icl_opt.metrics.estimate_m_half)

Writes to thresholds/:
    thresholds_<low>k_<high>k.csv   per optimizer x M readings
    thresholds_<low>k_<high>k.json  M* (all crossings) and M_1/2 at both budgets
    fig_thresholds_<low>k_<high>k.{png,pdf}

    python scripts/plot_thresholds.py                 # 250K vs 500K
    python scripts/plot_thresholds.py --low 500000 --high 1000000
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from icl_opt.metrics import estimate_m_half  # noqa: E402

COLORS = {"sgd": "#7f7f7f", "adam": "#1f77b4", "muon": "#d62728"}
OPTS = ["sgd", "adam", "muon"]


def load(path: Path) -> pd.DataFrame:
    h = pd.read_csv(path).dropna(subset=["step"])
    h["created"] = pd.to_datetime(h["created"])
    h = h[h["created"] == h.groupby("run_name")["created"].transform("max")]  # latest of duplicate runs
    h = h[h["num_tasks"].astype(str) != "inf"].copy()
    h["M"] = h["num_tasks"].astype(int)
    h["step"] = h["step"].astype(int)
    return h


def crossings(log2m: np.ndarray, s: np.ndarray) -> list[float]:
    out = []
    for i in range(len(s) - 1):
        if s[i] > 0 and s[i + 1] <= 0:
            out.append(float(log2m[i] + s[i] / (s[i] - s[i + 1]) * (log2m[i + 1] - log2m[i])))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--histories", default="escape/histories.csv")
    ap.add_argument("--low", type=int, default=250_000)
    ap.add_argument("--high", type=int, default=500_000)
    ap.add_argument("--out", default="thresholds")
    args = ap.parse_args()
    lo, hi = args.low, args.high
    tag = f"{lo // 1000}k_{hi // 1000}k"
    out = Path(args.out)
    out.mkdir(exist_ok=True)

    h = load(Path(args.histories))
    rows = []
    for (opt, m), s in h.groupby(["optimizer", "M"]):
        s = s.set_index("step")
        if lo in s.index and hi in s.index:
            rows.append({"optimizer": opt, "M": m, "log2M": float(np.log2(m)),
                         "new_dr_low": s.loc[lo, "new_delta_ridge"], "new_dr_high": s.loc[hi, "new_delta_ridge"],
                         "s": s.loc[hi, "new_delta_ridge"] - s.loc[lo, "new_delta_ridge"],
                         "drel_low": s.loc[lo, "seen_d_rel"], "drel_high": s.loc[hi, "seen_d_rel"],
                         "seen_loss_low": s.loc[lo, "seen_loss"], "seen_loss_high": s.loc[hi, "seen_loss"]})
    t = pd.DataFrame(rows).sort_values(["optimizer", "M"])
    t.to_csv(out / f"thresholds_{tag}.csv", index=False)

    res: dict[str, dict] = {}
    opts = [o for o in OPTS if o in set(t["optimizer"])]
    for o in opts:
        q = t[t["optimizer"] == o]
        cr = crossings(q["log2M"].to_numpy(), q["s"].to_numpy())
        mh = {b: estimate_m_half(q["M"].tolist(), q[f"drel_{b}"].tolist()) for b in ("low", "high")}
        res[o] = {"log2_m_star_crossings": cr, "log2_m_star": cr[-1] if cr else None,
                  "log2_m_half_low": mh["low"].get("log2_m_half"), "log2_m_half_high": mh["high"].get("log2_m_half"),
                  "grid_log2M": [float(x) for x in q["log2M"]]}
    res["_budgets"] = {"low": lo, "high": hi, "seed": 0}
    (out / f"thresholds_{tag}.json").write_text(json.dumps(res, indent=2))

    fig, axes = plt.subplots(2, len(opts), figsize=(5.2 * len(opts), 8.4), sharex=True)
    axes = np.atleast_2d(axes)
    for j, o in enumerate(opts):
        q = t[t["optimizer"] == o]
        r = res[o]
        # Row 1: s(M), symlog so both small and large differences show
        ax = axes[0, j]
        ax.axhline(0, color="k", lw=0.8)
        ax.plot(q["log2M"], q["s"], "o-", color=COLORS[o], ms=5)
        for c in r["log2_m_star_crossings"]:
            ax.axvline(c, color=COLORS[o], ls=":", lw=1.2)
        if r["log2_m_star"] is not None:
            ax.axvline(r["log2_m_star"], color=COLORS[o], ls="--", lw=1.6,
                       label=f"M* ≈ 2^{r['log2_m_star']:.1f}" + (f" (last of {len(r['log2_m_star_crossings'])})"
                                                                  if len(r["log2_m_star_crossings"]) > 1 else ""))
        ax.set_yscale("symlog", linthresh=1e-3)
        ax.set_title(f"{o}: Δridge({hi // 1000}K) − Δridge({lo // 1000}K), new tasks")
        if j == 0:
            ax.set_ylabel("s(M)   (> 0: toward dMMSE)")
        ax.text(0.02, 0.97, "toward dMMSE ↑\ntoward ridge ↓", transform=ax.transAxes, va="top", fontsize=8, color="#555")
        if ax.get_legend_handles_labels()[0]:
            ax.legend(frameon=False, fontsize=8, loc="lower left")
        # Row 2: d_rel at both budgets
        ax = axes[1, j]
        ax.axhline(0.5, color="k", lw=0.8, ls=":")
        ax.plot(q["log2M"], q["drel_low"], "o--", color=COLORS[o], alpha=0.5, ms=4, label=f"{lo // 1000}K")
        ax.plot(q["log2M"], q["drel_high"], "o-", color=COLORS[o], ms=5, label=f"{hi // 1000}K")
        for key, ls, lab in (("log2_m_half_low", "--", lo), ("log2_m_half_high", "-", hi)):
            if r[key] is not None:
                ax.axvline(r[key], color=COLORS[o], ls=ls, lw=1.2, alpha=0.6 if ls == "--" else 1.0)
        mh_lo, mh_hi = r["log2_m_half_low"], r["log2_m_half_high"]
        txt = "M½ ≈ " + ", ".join(f"2^{v:.2f} ({b // 1000}K)" for v, b in ((mh_lo, lo), (mh_hi, hi)) if v is not None)
        ax.set_title(f"{o}: seen-task d_rel\n{txt}", fontsize=10)
        ax.set_ylim(-0.03, 1.03)
        ax.set_xlabel("log₂ M")
        if j == 0:
            ax.set_ylabel("d_rel   (0 = ridge, 1 = dMMSE)")
        ax.legend(frameon=False, fontsize=8, loc="upper right")
    fig.suptitle(f"Q1 thresholds at {lo // 1000}K vs {hi // 1000}K steps, seed 0"
                 + ("   (SGD flagged: not tuned; still converging at large M)" if "sgd" in opts else ""), y=1.0)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"fig_thresholds_{tag}.{ext}", dpi=150, bbox_inches="tight")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
