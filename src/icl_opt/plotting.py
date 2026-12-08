"""Publication-ready NeurIPS-style plotting and Markdown summary matching the revised CS 182 proposal."""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from icl_opt.metrics import estimate_m_half, estimate_m_star, extract_snapshot_at_step, is_off_line

OPT_COLORS = {"sgd": "#1f77b4", "adam": "#ff7f0e", "muon": "#2ca02c"}
OPT_LABELS = {"sgd": "SGD+Mom", "adam": "Adam", "muon": "Muon"}
OPT_MARKERS = {"sgd": "o", "adam": "s", "muon": "^"}


def _setup_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 8.5,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "figure.dpi": 180,
        }
    )


def load_all_summaries(runs_dir: Path) -> list[dict]:
    summaries: list[dict] = []
    for path in sorted(runs_dir.glob("*/summary.json")):
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        if data.get("status") == "completed":
            data["_run_dir"] = str(path.parent)
            summaries.append(data)
    return summaries


def load_metrics_history(run_dir: Path) -> list[dict]:
    path = run_dir / "metrics.jsonl"
    if not path.exists():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _e1_finite_summaries(summaries: list[dict]) -> list[dict]:
    return [s for s in summaries if s["run_id"].startswith("e1_") and s.get("num_tasks") is not None]


def _reading(rec: dict | None) -> dict | None:
    if rec is None:
        return None
    keys = ["new_delta_ridge", "seen_d_rel", "seen_delta_ridge", "seen_delta_dmmse", "seen_delta_r_d"]
    return {k: (float(rec[k]) if rec.get(k) is not None else None) for k in keys} | {"step": int(rec["step"])}


def build_threshold_tables(
    summaries: list[dict],
    low_step: int = 250_000,
    high_step: int = 500_000,
) -> tuple[dict, dict]:
    """Per-(opt, seed) readings {M: reading} at two training budgets, from each run's metrics.jsonl.

    Any run that reached a step contributes its eval at that step, so with a constant learning rate
    and fixed warmup a 1M-step run and a 500K-step run give the same kind of reading at 250K/500K.
    If several runs share (opt, seed, M), the longest is used. Falls back to the summary's
    mid_*/final_* snapshot when a run directory has no metrics.jsonl and the step matches.
    """
    by_low: dict[tuple[str, int], dict[int, dict]] = defaultdict(dict)
    by_high: dict[tuple[str, int], dict[int, dict]] = defaultdict(dict)
    chosen: dict[tuple[str, int, int], int] = {}
    for s in sorted(_e1_finite_summaries(summaries), key=lambda s: int(s["total_steps"])):
        key = (s["optimizer"], int(s["seed"]), int(s["num_tasks"]))
        if chosen.get(key, -1) > int(s["total_steps"]):
            continue
        chosen[key] = int(s["total_steps"])
        hist = load_metrics_history(Path(s["_run_dir"])) if s.get("_run_dir") else []
        for step, table in ((low_step, by_low), (high_step, by_high)):
            rec = extract_snapshot_at_step(hist, step) if hist else None
            if rec is None:
                for prefix in ("mid_", "final_"):
                    if s.get(f"{prefix}step") is not None and int(s[f"{prefix}step"]) == step:
                        rec = {"step": step, **{k[len(prefix):]: v for k, v in s.items() if k.startswith(prefix)}}
                        break
            r = _reading(rec)
            if r is not None and r.get("new_delta_ridge") is not None:
                table[(key[0], key[1])][key[2]] = r
    return by_low, by_high


def compute_thresholds_by_optimizer_and_seed(
    summaries: list[dict],
    tuned: dict | None = None,
    low_step: int = 250_000,
    high_step: int = 500_000,
    off_line_frac: float = 0.5,
) -> dict[str, dict]:
    """M* (low_step -> high_step), M_{1/2} at both budgets, per seed, plus the optional Raventós check."""
    by_low, by_high = build_threshold_tables(summaries, low_step, high_step)
    keys = set(by_low) | set(by_high)
    optimizers = sorted({opt for opt, _ in keys})

    def _m_half(table: dict[int, dict]) -> dict | None:
        ms = sorted(m for m, r in table.items() if r.get("seen_d_rel") is not None)
        if len(ms) < 2:
            return None
        return estimate_m_half(
            ms,
            [table[m]["seen_d_rel"] for m in ms],
            far_from_both_flags=[
                is_off_line(
                    table[m].get("seen_delta_ridge"),
                    table[m].get("seen_delta_dmmse"),
                    table[m].get("seen_delta_r_d"),
                    max_frac=off_line_frac,
                )
                for m in ms
            ],
        )

    results: dict[str, dict] = {}
    for opt in optimizers:
        seeds = sorted({seed for o, seed in keys if o == opt})
        m_star_per_seed: dict[int, dict] = {}
        m_half_low_per_seed: dict[int, dict] = {}
        m_half_high_per_seed: dict[int, dict] = {}
        for seed in seeds:
            lo, hi = by_low.get((opt, seed), {}), by_high.get((opt, seed), {})
            common = sorted(set(lo) & set(hi))
            if len(common) >= 2:
                m_star_per_seed[seed] = estimate_m_star(
                    common,
                    [lo[m]["new_delta_ridge"] for m in common],
                    [hi[m]["new_delta_ridge"] for m in common],
                )
            for table, out in ((lo, m_half_low_per_seed), (hi, m_half_high_per_seed)):
                mh = _m_half(table)
                if mh is not None:
                    out[seed] = mh

        def _agg(per_seed: dict[int, dict], key: str) -> tuple[float | None, float | None, float | None]:
            vals = [v[key] for v in per_seed.values() if v.get(key) is not None]
            if not vals:
                return None, None, None
            return float(np.mean(vals)), float(np.min(vals)), float(np.max(vals))

        ms_mean, ms_min, ms_max = _agg(m_star_per_seed, "log2_m_star")
        ml_mean, ml_min, ml_max = _agg(m_half_low_per_seed, "log2_m_half")
        mh_mean, mh_min, mh_max = _agg(m_half_high_per_seed, "log2_m_half")
        results[opt] = {
            "threshold_flagged": bool((tuned or {}).get(opt, {}).get("threshold_flagged", False)),
            "pilot_delta_ridge": (tuned or {}).get(opt, {}).get("pilot_delta_ridge"),
            "m_star_per_seed": m_star_per_seed,
            "m_half_low_per_seed": m_half_low_per_seed,
            "m_half_high_per_seed": m_half_high_per_seed,
            "log2_m_star_mean": ms_mean,
            "log2_m_star_min": ms_min,
            "log2_m_star_max": ms_max,
            "log2_m_half_low_mean": ml_mean,
            "log2_m_half_low_min": ml_min,
            "log2_m_half_low_max": ml_max,
            "log2_m_half_high_mean": mh_mean,
            "log2_m_half_high_min": mh_min,
            "log2_m_half_high_max": mh_max,
        }

    results["_budgets"] = {"low_step": low_step, "high_step": high_step, "off_line_frac": off_line_frac}

    # Optional Raventós et al. [2] replication check (Adam, triangle LR, BS 256 vs 512): unchanged
    rav = [s for s in summaries if s["run_id"].startswith("ravcheck_") and s.get("num_tasks") is not None]
    if rav:
        r256 = {int(s["num_tasks"]): s["final_new_delta_ridge"] for s in rav if int(s["batch_size"]) == 256}
        r512 = {int(s["num_tasks"]): s["final_new_delta_ridge"] for s in rav if int(s["batch_size"]) == 512}
        common = sorted(set(r256) & set(r512))
        if len(common) >= 2:
            results["_raventos_check_adam"] = estimate_m_star(
                common,
                [r256[m] for m in common],
                [r512[m] for m in common],
            )

    return results


def _k(step: int) -> str:
    return f"{step // 1_000_000}M" if step % 1_000_000 == 0 else f"{step // 1000}K"


def plot_q1_thresholds(
    summaries: list[dict],
    thresholds: dict[str, dict],
    out_dir: Path,
    low_step: int = 250_000,
    high_step: int = 500_000,
) -> None:
    """Figure 1: M* crossover (low vs high budget), d_rel & M_{1/2} at both budgets, seed spread."""
    _setup_style()
    by_low, by_high = build_threshold_tables(summaries, low_step, high_step)
    optimizers = [o for o in ["sgd", "adam", "muon"] if o in thresholds]
    if not optimizers:
        return
    lo_l, hi_l = _k(low_step), _k(high_step)

    def _series(table: dict, opt: str, fn) -> tuple[list[float], list[float], list[float], list[float], bool]:
        by_m: dict[int, list[float]] = defaultdict(list)
        for (o, _), m_map in table.items():
            if o != opt:
                continue
            for m, v in fn(m_map).items():
                if v is not None and not math.isnan(v):
                    by_m[m].append(float(v))
        ms = sorted(by_m)
        return ([math.log2(m) for m in ms], [float(np.mean(by_m[m])) for m in ms],
                [float(np.min(by_m[m])) for m in ms], [float(np.max(by_m[m])) for m in ms],
                any(len(by_m[m]) > 1 for m in ms))

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.3))

    # Panel A: s(M) = Delta_ridge(high) - Delta_ridge(low) on new tasks, per seed then averaged
    ax = axes[0]
    for opt in optimizers:
        diff_tables = {}
        for key in set(by_low) & set(by_high):
            if key[0] == opt:
                lo, hi = by_low[key], by_high[key]
                diff_tables[key] = {m: hi[m]["new_delta_ridge"] - lo[m]["new_delta_ridge"] for m in set(lo) & set(hi)}
        xs, means, lows, highs, spread = _series(diff_tables, opt, lambda mm: mm)
        if not xs:
            continue
        ax.plot(xs, means, marker=OPT_MARKERS[opt], markersize=4, color=OPT_COLORS[opt], label=OPT_LABELS[opt])
        if spread:
            ax.fill_between(xs, lows, highs, color=OPT_COLORS[opt], alpha=0.14)
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set_yscale("symlog", linthresh=1e-3)
    ax.set_xlabel(r"Task diversity $\log_2 M$")
    ax.set_ylabel(rf"$\Delta_{{\mathrm{{ridge}}}}^{{\mathrm{{new}}}}$({hi_l}) $-$ ({lo_l})  ($>0$: toward dMMSE)")
    ax.set_title(rf"(A) Crossover $M^*$ ({lo_l} vs {hi_l} steps, BS 256)")
    if ax.get_legend_handles_labels()[0]:
        ax.legend(frameon=False)

    # Panel B: seen-task d_rel at low (dashed) and high (solid) budgets
    ax = axes[1]
    for opt in optimizers:
        for table, ls, suf, alpha in ((by_low, "--", lo_l, 0.6), (by_high, "-", hi_l, 1.0)):
            xs, means, lows, highs, spread = _series(table, opt, lambda mm: {m: r.get("seen_d_rel") for m, r in mm.items()})
            if not xs:
                continue
            ax.plot(xs, means, linestyle=ls, marker=OPT_MARKERS[opt], markersize=4, color=OPT_COLORS[opt],
                    alpha=alpha, label=f"{OPT_LABELS[opt]} {suf}")
            if spread:
                ax.fill_between(xs, lows, highs, color=OPT_COLORS[opt], alpha=0.12)
    ax.axhline(0.5, color="black", linestyle=":", linewidth=1.0, label=r"$d_{\mathrm{rel}} = 1/2$")
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlabel(r"Task diversity $\log_2 M$")
    ax.set_ylabel(r"Relative distance $d_{\mathrm{rel}}$ (0=ridge, 1=dMMSE)")
    ax.set_title(rf"(B) Relative distance & $M_{{1/2}}$ ({lo_l} vs {hi_l})")
    if ax.get_legend_handles_labels()[0]:
        ax.legend(frameon=False, fontsize=7.5)

    # Panel C: per-seed thresholds
    ax = axes[2]
    for i, opt in enumerate(optimizers):
        info = thresholds.get(opt, {})
        color = OPT_COLORS[opt]
        groups = [
            ("m_star_per_seed", "log2_m_star", -0.18, dict(color=color, marker="o"), "-", r"$M^*$"),
            ("m_half_low_per_seed", "log2_m_half", 0.0,
             dict(facecolors="none", edgecolors=color, marker="D", linewidths=1.5), "--", rf"$M_{{1/2}}$ ({lo_l})"),
            ("m_half_high_per_seed", "log2_m_half", 0.18, dict(color=color, marker="^", alpha=0.75), ":",
             rf"$M_{{1/2}}$ ({hi_l})"),
        ]
        for per_key, val_key, dx, style, ls, lab in groups:
            pts = [v[val_key] for v in info.get(per_key, {}).values() if v.get(val_key) is not None]
            if pts:
                ax.scatter([i + dx] * len(pts), pts, s=42, label=lab if i == 0 else None, **style)
                ax.plot([i + dx, i + dx], [min(pts), max(pts)], color=color, linestyle=ls, linewidth=1.8)
    labels = [f"{OPT_LABELS[o]}*" if thresholds.get(o, {}).get("threshold_flagged") else OPT_LABELS[o] for o in optimizers]
    ax.set_xticks(np.arange(len(optimizers)), labels)
    ax.set_ylabel(r"Threshold $\log_2 M$")
    ax.set_title(r"(C) $M^*$ & $M_{1/2}$ across seeds (*=flagged)")
    if ax.get_legend_handles_labels()[0]:
        ax.legend(frameon=False)

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"fig1_q1_thresholds.{ext}", bbox_inches="tight")
    plt.close(fig)


def plot_q1_speed_controls(summaries: list[dict], out_dir: Path, max_step: int | None = 500_000) -> None:
    """Figure 2: Speed-invariant trajectory plots (phase portrait, d_rel vs new-task loss, transient ridge depth).

    Only evals at steps <= max_step are used (None = whole run).
    """

    def _hist(s: dict) -> list[dict]:
        h = load_metrics_history(Path(s["_run_dir"])) if s.get("_run_dir") else []
        return [r for r in h if max_step is None or int(r["step"]) <= max_step]

    _setup_style()
    e1 = [
        s
        for s in summaries
        if s["run_id"].startswith("e1_") and s.get("num_tasks") is not None
    ]
    if not e1:
        return

    optimizers = [o for o in ["sgd", "adam", "muon"] if any(s["optimizer"] == o for s in e1)]
    avail_ms = sorted({int(s["num_tasks"]) for s in e1})
    target_m = min(avail_ms, key=lambda m: abs(math.log2(m) - 9.0))

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.3))

    # Panel A: Phase portrait (Delta_ridge^seen vs Delta_dMMSE^seen) at target_m (seed 0)
    ax = axes[0]
    for opt in optimizers:
        matches = [s for s in e1 if s["optimizer"] == opt and int(s["num_tasks"]) == target_m and int(s["seed"]) == 0]
        if not matches:
            continue
        # Prefer longest run if both 500K and 1M exist
        run_s = max(matches, key=lambda x: int(x["total_steps"]))
        hist = _hist(run_s)
        pts = [(h["seen_delta_ridge"], h["seen_delta_dmmse"]) for h in hist if "seen_delta_ridge" in h and h["step"] > 0]
        if not pts:
            continue
        xs, ys = zip(*pts)
        ax.plot(xs, ys, color=OPT_COLORS[opt], marker=OPT_MARKERS[opt], markersize=3, alpha=0.85, label=OPT_LABELS[opt])
        ax.scatter([xs[-1]], [ys[-1]], color=OPT_COLORS[opt], s=60, zorder=5)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"Seen-task $\Delta_{\mathrm{ridge}}$")
    ax.set_ylabel(r"Seen-task $\Delta_{\mathrm{dMMSE}}$")
    ax.set_title(rf"(A) Phase portrait ($M={target_m}$, seed 0)")
    if ax.get_legend_handles_labels()[0]:
        ax.legend(frameon=False)

    # Panel B: d_rel vs new-task loss over training checkpoints (proposal trajectory comparison)
    ax = axes[1]
    for opt in optimizers:
        matches = [s for s in e1 if s["optimizer"] == opt and int(s["num_tasks"]) == target_m and int(s["seed"]) == 0]
        if not matches:
            continue
        run_s = max(matches, key=lambda x: int(x["total_steps"]))
        hist = _hist(run_s)
        pts = [(h["new_loss"], h["seen_d_rel"]) for h in hist if "seen_d_rel" in h and h["step"] > 0]
        if not pts:
            continue
        xs, ys = zip(*pts)
        ax.plot(xs, ys, color=OPT_COLORS[opt], marker=OPT_MARKERS[opt], markersize=3, label=OPT_LABELS[opt])
        ax.scatter([xs[-1]], [ys[-1]], color=OPT_COLORS[opt], s=60, zorder=5)
    ax.invert_xaxis()
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlabel(r"New-task loss (lower $\to$)")
    ax.set_ylabel(r"Relative distance $d_{\mathrm{rel}}$")
    ax.set_title(rf"(B) $d_{{\mathrm{{rel}}}}$ vs new-task loss ($M={target_m}$)")
    if ax.get_legend_handles_labels()[0]:
        ax.legend(frameon=False)

    # Panel C: Speed-invariant transient ridge depth min_t Delta_ridge^new(t) vs log2(M)
    ax = axes[2]
    for opt in optimizers:
        color = OPT_COLORS[opt]
        by_m: dict[int, list[float]] = defaultdict(list)
        for s in e1:
            if s["optimizer"] != opt:
                continue
            vals = [float(r["new_delta_ridge"]) for r in _hist(s) if r.get("new_delta_ridge") is not None]
            if vals:
                by_m[int(s["num_tasks"])].append(min(vals))
            elif "min_new_delta_ridge" in s and (max_step is None or int(s["total_steps"]) <= max_step):
                by_m[int(s["num_tasks"])].append(float(s["min_new_delta_ridge"]))
        if not by_m:
            continue
        ms = sorted(by_m.keys())
        xs = [math.log2(m) for m in ms]
        means = [float(np.mean(by_m[m])) for m in ms]
        lows = [float(np.min(by_m[m])) for m in ms]
        highs = [float(np.max(by_m[m])) for m in ms]
        ax.plot(xs, means, color=color, marker=OPT_MARKERS[opt], markersize=4.5, label=OPT_LABELS[opt])
        if any(len(by_m[m]) > 1 for m in ms):
            ax.fill_between(xs, lows, highs, color=color, alpha=0.16)
    ax.set_yscale("log")
    ax.set_xlabel(r"Task diversity $\log_2 M$")
    ax.set_ylabel(r"Best-ever $\min_t \Delta_{\mathrm{ridge}}^{\mathrm{new}}(t)$")
    ax.set_title("(C) Speed-invariant transient ridge depth")
    if ax.get_legend_handles_labels()[0]:
        ax.legend(frameon=False)

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"fig2_q1_speed_controls.{ext}", bbox_inches="tight")
    plt.close(fig)


def plot_q2_ood(ood_records: list[dict], out_dir: Path) -> None:
    """Figure 3: Q2 OOD probes using relative squared gap to ridge (gap / E[ridge^2])."""
    if not ood_records:
        return
    _setup_style()
    optimizers = [o for o in ["sgd", "adam", "muon"] if any(r["optimizer"] == o for r in ood_records)]

    final_by_os: dict[tuple[str, int], dict] = {}
    for r in ood_records:
        key = (r["optimizer"], int(r["seed"]))
        if key not in final_by_os or r["step"] > final_by_os[key]["step"]:
            final_by_os[key] = r

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.3))

    # Panel A: Query scaling (final checkpoints, squared gap / E[ridge^2] on query x_K)
    ax = axes[0]
    for opt in optimizers:
        by_scale: dict[float, list[float]] = defaultdict(list)
        for (o, _), rec in final_by_os.items():
            if o != opt:
                continue
            for p in rec["probes"].values():
                if p["shift_type"] == "query_scale" and abs(p["noise_var"] - 0.25) < 1e-6:
                    by_scale[p["shift_param"]].append(p["rel_ridge_err_last"])
        if not by_scale:
            continue
        xs = sorted(by_scale.keys())
        means = [float(np.mean(by_scale[x])) for x in xs]
        lows = [float(np.min(by_scale[x])) for x in xs]
        highs = [float(np.max(by_scale[x])) for x in xs]
        ax.plot(xs, means, color=OPT_COLORS[opt], marker=OPT_MARKERS[opt], label=OPT_LABELS[opt])
        if any(len(by_scale[x]) > 1 for x in xs):
            ax.fill_between(xs, lows, highs, color=OPT_COLORS[opt], alpha=0.16)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("Query scale factor $c$")
    ax.set_ylabel(r"$\mathbb{E}[(f-\hat{y}_r)^2] / \mathbb{E}[\hat{y}_r^2]$ on $x_K$")
    ax.set_title(r"(A) Query scaling ($M=\infty$, final)")
    if ax.get_legend_handles_labels()[0]:
        ax.legend(frameon=False)

    # Panel B: All-input scaling (final checkpoints, squared gap / E[ridge^2])
    ax = axes[1]
    for opt in optimizers:
        by_scale = defaultdict(list)
        for (o, _), rec in final_by_os.items():
            if o != opt:
                continue
            for p in rec["probes"].values():
                if p["shift_type"] == "input_scale" and abs(p["noise_var"] - 0.25) < 1e-6:
                    by_scale[p["shift_param"]].append(p["rel_ridge_err_all"])
        if not by_scale:
            continue
        xs = sorted(by_scale.keys())
        means = [float(np.mean(by_scale[x])) for x in xs]
        lows = [float(np.min(by_scale[x])) for x in xs]
        highs = [float(np.max(by_scale[x])) for x in xs]
        ax.plot(xs, means, color=OPT_COLORS[opt], marker=OPT_MARKERS[opt], label=OPT_LABELS[opt])
        if any(len(by_scale[x]) > 1 for x in xs):
            ax.fill_between(xs, lows, highs, color=OPT_COLORS[opt], alpha=0.16)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Input scale factor $c$")
    ax.set_ylabel(r"$\mathbb{E}[(f-\hat{y}_r)^2] / \mathbb{E}[\hat{y}_r^2]$")
    ax.set_title(r"(B) All-input scaling ($M=\infty$, final)")
    if ax.get_legend_handles_labels()[0]:
        ax.legend(frameon=False)

    # Panel C: Skewed covariance relative error vs ID Delta_ridge across training checkpoints
    ax = axes[2]
    for opt in optimizers:
        by_seed: dict[int, list[tuple[float, float]]] = defaultdict(list)
        for rec in ood_records:
            if rec["optimizer"] != opt or rec["step"] == 0:
                continue
            skew = rec["probes"].get("skewed_cov_p2_nv0.25")
            if skew is not None:
                by_seed[int(rec["seed"])].append((rec["id_delta_ridge"], skew["rel_ridge_err_all"]))
        for idx, (seed, pts) in enumerate(sorted(by_seed.items())):
            pts.sort(key=lambda t: -t[0])
            xs, ys = zip(*pts)
            ax.plot(
                xs,
                ys,
                color=OPT_COLORS[opt],
                marker=OPT_MARKERS[opt],
                markersize=3.5,
                alpha=0.85 if idx == 0 else 0.40,
                label=OPT_LABELS[opt] if idx == 0 else None,
            )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.invert_xaxis()
    ax.set_xlabel(r"In-distribution $\Delta_{\mathrm{ridge}}$ (better $\to$)")
    ax.set_ylabel(r"Skewed-cov rel. error $\mathbb{E}[(f-\hat{y}_r)^2]/\mathbb{E}[\hat{y}_r^2]$")
    ax.set_title("(C) Skewed covariance at matched ID loss")
    if ax.get_legend_handles_labels()[0]:
        ax.legend(frameon=False)

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"fig3_q2_ood.{ext}", bbox_inches="tight")
    plt.close(fig)


def plot_mechanistic_diagnostics(diag_records: list[dict], out_dir: Path) -> None:
    """Figure 4: Layer-wise hidden eRank (Ruan [10]), weight stable rank (Liu [9]), head asymmetry (Dragutinović [8])."""
    if not diag_records:
        return
    _setup_style()

    final_by_os: dict[tuple[str, int], dict] = {}
    for r in diag_records:
        key = (r["optimizer"], int(r["seed"]))
        if key not in final_by_os or r["step"] > final_by_os[key]["step"]:
            final_by_os[key] = r

    optimizers = [o for o in ["sgd", "adam", "muon"] if any(k[0] == o for k in final_by_os)]
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.0))

    ax = axes[0]
    for opt in optimizers:
        arrs = [rec["activations"]["layer_hidden_erank"] for (o, _), rec in final_by_os.items() if o == opt]
        if not arrs:
            continue
        mat = np.asarray(arrs)
        layers = np.arange(1, mat.shape[1] + 1)
        ax.plot(layers, mat.mean(axis=0), color=OPT_COLORS[opt], marker=OPT_MARKERS[opt], label=OPT_LABELS[opt])
        if mat.shape[0] > 1:
            ax.fill_between(layers, mat.min(axis=0), mat.max(axis=0), color=OPT_COLORS[opt], alpha=0.16)
    ax.set_xlabel("Transformer layer")
    ax.set_ylabel("Hidden-state effective rank (eRank)")
    ax.set_title("(A) Hidden-state eRank (Ruan [10])")
    if ax.get_legend_handles_labels()[0]:
        ax.legend(frameon=False)

    ax = axes[1]
    xs = np.arange(len(optimizers))
    for i, opt in enumerate(optimizers):
        sr = [rec["weights"]["mean_stable_rank"] for (o, _), rec in final_by_os.items() if o == opt]
        if sr:
            ax.bar(i, float(np.mean(sr)), width=0.55, color=OPT_COLORS[opt], alpha=0.75)
            ax.scatter([i] * len(sr), sr, color="black", s=25, zorder=5)
    ax.set_xticks(xs, [OPT_LABELS[o] for o in optimizers])
    ax.set_ylabel("Mean hidden-weight stable rank")
    ax.set_title("(B) Weight stable rank (Liu [9])")

    ax = axes[2]
    for opt in optimizers:
        arrs = [rec["activations"]["layer_head_asymmetry"] for (o, _), rec in final_by_os.items() if o == opt]
        if not arrs:
            continue
        mat = np.asarray(arrs)
        layers = np.arange(1, mat.shape[1] + 1)
        ax.plot(layers, mat.mean(axis=0), color=OPT_COLORS[opt], marker=OPT_MARKERS[opt], label=OPT_LABELS[opt])
        if mat.shape[0] > 1:
            ax.fill_between(layers, mat.min(axis=0), mat.max(axis=0), color=OPT_COLORS[opt], alpha=0.16)
    ax.axhline(0.5, color="black", linestyle=":", linewidth=1.0, label="Symmetric (0.5)")
    ax.set_ylim(0.45, 1.02)
    ax.set_xlabel("Transformer layer")
    ax.set_ylabel("Dominant-head share max(h0, h1)/(h0+h1)")
    ax.set_title("(C) Head asymmetry (Dragutinović [8])")
    if ax.get_legend_handles_labels()[0]:
        ax.legend(frameon=False)

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"fig4_mechanistic.{ext}", bbox_inches="tight")
    plt.close(fig)


def write_markdown_report(
    thresholds: dict[str, dict],
    ood_records: list[dict],
    diag_records: list[dict],
    out_path: Path,
) -> None:
    """Write a concise results report matching the revised proposal's criteria."""
    budgets = thresholds.get("_budgets", {})
    lo_l, hi_l = _k(int(budgets.get("low_step", 250_000))), _k(int(budgets.get("high_step", 500_000)))
    lines = ["# CS 182 In-Context Regression Optimizer Study — Results Summary", ""]
    lines.append(f"## Q1: Task-Diversity Thresholds ($M^*$ {lo_l}→{hi_l}, $M_{{1/2}}$ at {lo_l} and {hi_l})")
    lines.append("")
    lines.append(
        f"| Optimizer | Pilot $\\Delta_{{\\mathrm{{ridge}}}}$ | $\\log_2 M^*$ ({lo_l}→{hi_l}) | "
        f"$\\log_2 M_{{1/2}}$ ({lo_l}) | $\\log_2 M_{{1/2}}$ ({hi_l}) | Notes |"
    )
    lines.append("|---|---:|---:|---:|---:|---|")

    def _fmt(mean_v: float | None, min_v: float | None, max_v: float | None) -> str:
        if mean_v is None:
            return "n/a"
        return f"{mean_v:.2f} [{min_v:.2f}, {max_v:.2f}]"

    opt_keys = [k for k in thresholds if not k.startswith("_")]
    for opt in opt_keys:
        info = thresholds[opt]
        pdr = info.get("pilot_delta_ridge")
        pdr_str = f"{pdr:.4f}" if pdr is not None else "n/a"
        ms = _fmt(info["log2_m_star_mean"], info["log2_m_star_min"], info["log2_m_star_max"])
        mh5 = _fmt(info["log2_m_half_low_mean"], info["log2_m_half_low_min"], info["log2_m_half_low_max"])
        mh1 = _fmt(info["log2_m_half_high_mean"], info["log2_m_half_high_min"], info["log2_m_half_high_max"])
        note = "FLAGGED (pilot $\\Delta_{\\mathrm{ridge}} \\ge 0.03$)" if info.get("threshold_flagged") else "ok"
        lines.append(f"| {OPT_LABELS.get(opt, opt)} | {pdr_str} | {ms} | {mh5} | {mh1} | {note} |")

    if "_raventos_check_adam" in thresholds:
        rc = thresholds["_raventos_check_adam"]
        val = f"{rc['log2_m_star']:.2f}" if rc.get("log2_m_star") is not None else rc.get("status", "n/a")
        lines.extend(
            [
                "",
                f"**Raventós et al. [2] replication check (Adam, triangle LR, BS 256 vs 512, seed 0):** "
                f"$\\log_2 M^* = {val}$ (Raventós reports $\\approx 11.5$).",
            ]
        )

    if len(opt_keys) >= 2:
        lines.append("")
        lines.append("### Descriptive Seed-Spread Separation Check (Null Hypothesis Criterion)")
        for metric_key, label in [
            ("log2_m_star", f"M* ({lo_l}→{hi_l})"),
            ("log2_m_half_low", f"M_{{1/2}} ({lo_l})"),
            ("log2_m_half_high", f"M_{{1/2}} ({hi_l})"),
        ]:
            for i in range(len(opt_keys)):
                for j in range(i + 1, len(opt_keys)):
                    a, b = opt_keys[i], opt_keys[j]
                    a_lo, a_hi = thresholds[a][f"{metric_key}_min"], thresholds[a][f"{metric_key}_max"]
                    b_lo, b_hi = thresholds[b][f"{metric_key}_min"], thresholds[b][f"{metric_key}_max"]
                    if None in (a_lo, a_hi, b_lo, b_hi):
                        continue
                    separated = (a_hi < b_lo) or (b_hi < a_lo)
                    lines.append(
                        f"- **{label}** ({a} vs {b}): "
                        f"{'EXCEEDS seed spread' if separated else 'overlaps seed spread'} "
                        f"([{a_lo:.2f}, {a_hi:.2f}] vs [{b_lo:.2f}, {b_hi:.2f}])"
                    )

    if ood_records:
        lines.extend(
            [
                "",
                "## Q2: Out-of-Distribution Probes ($M=\\infty$, Final EMA Checkpoints)",
                "",
                "Metric: $\\mathbb{E}[(f_\\theta - \\hat{y}_{\\mathrm{ridge}})^2] / \\mathbb{E}[\\hat{y}_{\\mathrm{ridge}}^2]$.",
                "",
            ]
        )
        final_by_os: dict[tuple[str, int], dict] = {}
        for r in ood_records:
            k = (r["optimizer"], int(r["seed"]))
            if k not in final_by_os or r["step"] > final_by_os[k]["step"]:
                final_by_os[k] = r
        lines.append(
            "| Optimizer | ID $\\Delta_{\\mathrm{ridge}}$ | Skewed Cov ($1/i^2$) | "
            "Query Scale 16x | Input Scale 3x |"
        )
        lines.append("|---|---:|---:|---:|---:|")
        for opt in sorted({k[0] for k in final_by_os}):
            recs = [v for (o, _), v in final_by_os.items() if o == opt]
            id_v = np.mean([r["id_delta_ridge"] for r in recs])
            sk_v = np.mean([r["probes"]["skewed_cov_p2_nv0.25"]["rel_ridge_err_all"] for r in recs])
            qs_v = np.mean([r["probes"]["query_scale_16_nv0.25"]["rel_ridge_err_last"] for r in recs])
            is_v = np.mean([r["probes"]["input_scale_3_nv0.25"]["rel_ridge_err_all"] for r in recs])
            lines.append(f"| {OPT_LABELS.get(opt, opt)} | {id_v:.4e} | {sk_v:.4e} | {qs_v:.4e} | {is_v:.4e} |")

    if diag_records:
        lines.extend(["", "## Bonus Mechanistic Probes ($M=\\infty$, Final EMA Checkpoints)", ""])
        final_by_os = {}
        for r in diag_records:
            k = (r["optimizer"], int(r["seed"]))
            if k not in final_by_os or r["step"] > final_by_os[k]["step"]:
                final_by_os[k] = r
        lines.append(
            "| Optimizer | Mean Hidden eRank | Mean Weight Stable Rank | Mean Spec Norm | Readout Cap | Mean Head Asymmetry |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|")
        for opt in sorted({k[0] for k in final_by_os}):
            recs = [v for (o, _), v in final_by_os.items() if o == opt]
            er = np.mean([r["activations"]["mean_hidden_erank"] for r in recs])
            sr = np.mean([r["weights"]["mean_stable_rank"] for r in recs])
            sn = np.mean([r["weights"]["mean_spectral_norm"] for r in recs])
            rc = np.mean([r["weights"]["readout_output_cap"] for r in recs])
            ha = np.mean([r["activations"]["mean_head_asymmetry"] for r in recs])
            lines.append(f"| {OPT_LABELS.get(opt, opt)} | {er:.2f} | {sr:.2f} | {sn:.2f} | {rc:.2f} | {ha:.3f} |")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def generate_all_outputs(
    exp_dir: Path,
    low_step: int = 250_000,
    high_step: int = 500_000,
    off_line_frac: float = 0.5,
) -> dict:
    """Load experiment outputs, generate all 4 figures, thresholds.json, and report.md."""
    runs_dir = exp_dir / "runs"
    plots_dir = exp_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    summaries = load_all_summaries(runs_dir)
    tuned_path = exp_dir / "tuned_lrs.json"
    tuned = json.loads(tuned_path.read_text(encoding="utf-8")) if tuned_path.exists() else None
    thresholds = compute_thresholds_by_optimizer_and_seed(
        summaries, tuned=tuned, low_step=low_step, high_step=high_step, off_line_frac=off_line_frac
    )
    with (exp_dir / "thresholds.json").open("w", encoding="utf-8") as f:
        json.dump(thresholds, f, indent=2)

    ood_path = exp_dir / "ood_results.json"
    ood_records = json.loads(ood_path.read_text(encoding="utf-8")) if ood_path.exists() else []

    diag_path = exp_dir / "diagnostics_results.json"
    diag_records = json.loads(diag_path.read_text(encoding="utf-8")) if diag_path.exists() else []

    plot_q1_thresholds(summaries, thresholds, plots_dir, low_step=low_step, high_step=high_step)
    plot_q1_speed_controls(summaries, plots_dir, max_step=high_step)
    plot_q2_ood(ood_records, plots_dir)
    plot_mechanistic_diagnostics(diag_records, plots_dir)
    write_markdown_report(thresholds, ood_records, diag_records, exp_dir / "report.md")
    return thresholds


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate all plots and report from an experiment dir.")
    parser.add_argument("--exp-dir", type=str, required=True)
    parser.add_argument("--mstar-steps", type=int, nargs=2, default=[250_000, 500_000], metavar=("LOW", "HIGH"),
                        help="Two training budgets compared for M* (and where M_{1/2} is read).")
    parser.add_argument("--off-line-frac", type=float, default=0.5,
                        help="Set aside runs whose squared distance from the ridge-dMMSE line exceeds this "
                        "fraction of the line's squared length.")
    args = parser.parse_args()
    thresholds = generate_all_outputs(
        Path(args.exp_dir), low_step=args.mstar_steps[0], high_step=args.mstar_steps[1], off_line_frac=args.off_line_frac
    )
    print(json.dumps(thresholds, indent=2))


if __name__ == "__main__":
    main()
