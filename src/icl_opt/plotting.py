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

from icl_opt.metrics import estimate_m_half, estimate_m_star, is_far_from_both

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


def _extract_e1_tables(summaries: list[dict]) -> tuple[dict, dict, dict]:
    """Build per-(opt, seed) lookup dicts for 500K readings, 1M readings, and long (500K->1M) runs."""
    e1 = [
        s
        for s in summaries
        if s["run_id"].startswith("e1_") and s.get("num_tasks") is not None
    ]
    max_steps = max((int(s["total_steps"]) for s in e1), default=0)
    # Identify 1M-step runs (those whose total_steps == max_steps and have a mid_step reading)
    by_500k: dict[tuple[str, int], dict[int, dict]] = defaultdict(dict)
    by_1m: dict[tuple[str, int], dict[int, dict]] = defaultdict(dict)
    long_runs: dict[tuple[str, int], dict[int, dict]] = defaultdict(dict)

    for s in e1:
        opt = s["optimizer"]
        seed = int(s["seed"])
        m = int(s["num_tasks"])
        is_long = (int(s["total_steps"]) == max_steps) and (s.get("mid_new_delta_ridge") is not None) and (
            max_steps > 0
        )
        if is_long and any(int(x["total_steps"]) < max_steps for x in e1):
            long_runs[(opt, seed)][m] = s
            by_500k[(opt, seed)][m] = {
                "new_delta_ridge": s["mid_new_delta_ridge"],
                "seen_d_rel": s.get("mid_seen_d_rel"),
                "seen_delta_ridge": s.get("mid_seen_delta_ridge"),
                "seen_delta_dmmse": s.get("mid_seen_delta_dmmse"),
                "source": s,
            }
            by_1m[(opt, seed)][m] = {
                "new_delta_ridge": s["final_new_delta_ridge"],
                "seen_d_rel": s.get("final_seen_d_rel"),
                "seen_delta_ridge": s.get("final_seen_delta_ridge"),
                "seen_delta_dmmse": s.get("final_seen_delta_dmmse"),
                "source": s,
            }
        else:
            # Handle case where all E1 runs have same length or this is a 500K-only run
            if s.get("mid_new_delta_ridge") is not None and int(s["total_steps"]) == max_steps:
                long_runs[(opt, seed)][m] = s
                by_1m[(opt, seed)][m] = {
                    "new_delta_ridge": s["final_new_delta_ridge"],
                    "seen_d_rel": s.get("final_seen_d_rel"),
                    "seen_delta_ridge": s.get("final_seen_delta_ridge"),
                    "seen_delta_dmmse": s.get("final_seen_delta_dmmse"),
                    "source": s,
                }
            if m not in by_500k[(opt, seed)]:
                by_500k[(opt, seed)][m] = {
                    "new_delta_ridge": s["final_new_delta_ridge"],
                    "seen_d_rel": s.get("final_seen_d_rel"),
                    "seen_delta_ridge": s.get("final_seen_delta_ridge"),
                    "seen_delta_dmmse": s.get("final_seen_delta_dmmse"),
                    "source": s,
                }

    return by_500k, by_1m, long_runs


def compute_thresholds_by_optimizer_and_seed(
    summaries: list[dict],
    tuned: dict | None = None,
    off_line_threshold: float = 0.05,
) -> dict[str, dict]:
    """Compute M* (500K->1M), M_{1/2} at 500K, M_{1/2} at 1M, and optional Raventós check."""
    by_500k, by_1m, long_runs = _extract_e1_tables(summaries)
    optimizers = sorted({opt for opt, _ in (set(by_500k.keys()) | set(long_runs.keys()))})

    results: dict[str, dict] = {}
    for opt in optimizers:
        seeds = sorted({seed for o, seed in (set(by_500k.keys()) | set(long_runs.keys())) if o == opt})
        m_star_per_seed: dict[int, dict] = {}
        m_half_500k_per_seed: dict[int, dict] = {}
        m_half_1m_per_seed: dict[int, dict] = {}

        for seed in seeds:
            lr_map = long_runs.get((opt, seed), {})
            ms_long = sorted(lr_map.keys())
            if len(ms_long) >= 2:
                m_star_per_seed[seed] = estimate_m_star(
                    ms_long,
                    [lr_map[m]["mid_new_delta_ridge"] for m in ms_long],
                    [lr_map[m]["final_new_delta_ridge"] for m in ms_long],
                )

            map_500k = by_500k.get((opt, seed), {})
            ms_500k = sorted(map_500k.keys())
            if len(ms_500k) >= 2:
                m_half_500k_per_seed[seed] = estimate_m_half(
                    ms_500k,
                    [float(map_500k[m].get("seen_d_rel", float("nan"))) for m in ms_500k],
                    far_from_both_flags=[
                        is_far_from_both(
                            map_500k[m].get("seen_delta_ridge"),
                            map_500k[m].get("seen_delta_dmmse"),
                            threshold=off_line_threshold,
                        )
                        for m in ms_500k
                    ],
                )

            map_1m = by_1m.get((opt, seed), {})
            ms_1m = sorted(map_1m.keys())
            if len(ms_1m) >= 2:
                m_half_1m_per_seed[seed] = estimate_m_half(
                    ms_1m,
                    [float(map_1m[m].get("seen_d_rel", float("nan"))) for m in ms_1m],
                    far_from_both_flags=[
                        is_far_from_both(
                            map_1m[m].get("seen_delta_ridge"),
                            map_1m[m].get("seen_delta_dmmse"),
                            threshold=off_line_threshold,
                        )
                        for m in ms_1m
                    ],
                )

        def _agg(per_seed: dict[int, dict], key: str) -> tuple[float | None, float | None, float | None]:
            vals = [v[key] for v in per_seed.values() if v.get(key) is not None]
            if not vals:
                return None, None, None
            return float(np.mean(vals)), float(np.min(vals)), float(np.max(vals))

        ms_mean, ms_min, ms_max = _agg(m_star_per_seed, "log2_m_star")
        mh5_mean, mh5_min, mh5_max = _agg(m_half_500k_per_seed, "log2_m_half")
        mh1_mean, mh1_min, mh1_max = _agg(m_half_1m_per_seed, "log2_m_half")
        flagged = bool((tuned or {}).get(opt, {}).get("threshold_flagged", False))
        pilot_dr = (tuned or {}).get(opt, {}).get("pilot_delta_ridge")

        results[opt] = {
            "threshold_flagged": flagged,
            "pilot_delta_ridge": pilot_dr,
            "m_star_per_seed": m_star_per_seed,
            "m_half_500k_per_seed": m_half_500k_per_seed,
            "m_half_1m_per_seed": m_half_1m_per_seed,
            "log2_m_star_mean": ms_mean,
            "log2_m_star_min": ms_min,
            "log2_m_star_max": ms_max,
            "log2_m_half_500k_mean": mh5_mean,
            "log2_m_half_500k_min": mh5_min,
            "log2_m_half_500k_max": mh5_max,
            "log2_m_half_1m_mean": mh1_mean,
            "log2_m_half_1m_min": mh1_min,
            "log2_m_half_1m_max": mh1_max,
        }

    # Optional Raventós et al. [2] replication check (Adam, triangle LR, BS 256 vs 512)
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


def plot_q1_thresholds(summaries: list[dict], thresholds: dict[str, dict], out_dir: Path) -> None:
    """Figure 1: M* crossover (500K vs 1M), d_rel & M_{1/2} (500K & 1M), and seed-spread comparison."""
    _setup_style()
    by_500k, by_1m, long_runs = _extract_e1_tables(summaries)
    optimizers = [o for o in ["sgd", "adam", "muon"] if o in thresholds]
    if not optimizers:
        return

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.3))

    # Panel A: New-task Delta_ridge at 500K (solid) vs 1M (dashed) across M* grid
    ax = axes[0]
    for opt in optimizers:
        color = OPT_COLORS[opt]
        for label_suf, ls, alpha, key in [
            ("500K", "-", 1.0, "mid_new_delta_ridge"),
            ("1M", "--", 0.78, "final_new_delta_ridge"),
        ]:
            by_m: dict[int, list[float]] = defaultdict(list)
            for (o, _), lr_map in long_runs.items():
                if o != opt:
                    continue
                for m, s in lr_map.items():
                    if s.get(key) is not None:
                        by_m[m].append(float(s[key]))
            if not by_m:
                continue
            ms = sorted(by_m.keys())
            xs = [math.log2(m) for m in ms]
            means = [float(np.mean(by_m[m])) for m in ms]
            lows = [float(np.min(by_m[m])) for m in ms]
            highs = [float(np.max(by_m[m])) for m in ms]
            ax.plot(
                xs,
                means,
                linestyle=ls,
                marker=OPT_MARKERS[opt],
                markersize=4,
                color=color,
                alpha=alpha,
                label=f"{OPT_LABELS[opt]} {label_suf}",
            )
            if any(len(by_m[m]) > 1 for m in ms):
                ax.fill_between(xs, lows, highs, color=color, alpha=0.12)
    ax.set_yscale("log")
    ax.set_xlabel(r"Task diversity $\log_2 M$")
    ax.set_ylabel(r"New-task $\Delta_{\mathrm{ridge}}$ (log)")
    ax.set_title(r"(A) Crossover $M^*$ (500K vs 1M steps, BS 256)")
    if ax.get_legend_handles_labels()[0]:
        ax.legend(ncol=1, frameon=False)

    # Panel B: Seen-task d_rel vs log2(M) at 500K (solid) and 1M (dashed)
    ax = axes[1]
    for opt in optimizers:
        color = OPT_COLORS[opt]
        for table, ls, suf in [(by_500k, "-", "500K"), (by_1m, "--", "1M")]:
            by_m = defaultdict(list)
            for (o, _), m_map in table.items():
                if o != opt:
                    continue
                for m, rec in m_map.items():
                    val = rec.get("seen_d_rel")
                    if val is not None and not math.isnan(val):
                        by_m[m].append(float(val))
            if not by_m:
                continue
            ms = sorted(by_m.keys())
            xs = [math.log2(m) for m in ms]
            means = [float(np.mean(by_m[m])) for m in ms]
            lows = [float(np.min(by_m[m])) for m in ms]
            highs = [float(np.max(by_m[m])) for m in ms]
            ax.plot(
                xs,
                means,
                linestyle=ls,
                marker=OPT_MARKERS[opt],
                markersize=4,
                color=color,
                label=f"{OPT_LABELS[opt]} {suf}",
            )
            if any(len(by_m[m]) > 1 for m in ms):
                ax.fill_between(xs, lows, highs, color=color, alpha=0.14)
    ax.axhline(0.5, color="black", linestyle=":", linewidth=1.0, label=r"$d_{\mathrm{rel}} = 1/2$")
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlabel(r"Task diversity $\log_2 M$")
    ax.set_ylabel(r"Relative distance $d_{\mathrm{rel}}$ (0=ridge, 1=dMMSE)")
    ax.set_title(r"(B) Relative distance & $M_{1/2}$ (500K vs 1M)")
    if ax.get_legend_handles_labels()[0]:
        ax.legend(frameon=False, fontsize=7.5)

    # Panel C: Seed-level comparison of M*, M_{1/2}(500K), and M_{1/2}(1M)
    ax = axes[2]
    x_positions = np.arange(len(optimizers))
    for i, opt in enumerate(optimizers):
        info = thresholds.get(opt, {})
        color = OPT_COLORS[opt]
        ms_pts = [v["log2_m_star"] for v in info.get("m_star_per_seed", {}).values() if v.get("log2_m_star") is not None]
        mh5_pts = [
            v["log2_m_half"] for v in info.get("m_half_500k_per_seed", {}).values() if v.get("log2_m_half") is not None
        ]
        mh1_pts = [
            v["log2_m_half"] for v in info.get("m_half_1m_per_seed", {}).values() if v.get("log2_m_half") is not None
        ]
        if ms_pts:
            ax.scatter([i - 0.18] * len(ms_pts), ms_pts, color=color, marker="o", s=42, label=r"$M^*$" if i == 0 else None)
            ax.plot([i - 0.18, i - 0.18], [min(ms_pts), max(ms_pts)], color=color, linewidth=2.0)
        if mh5_pts:
            ax.scatter(
                [i] * len(mh5_pts),
                mh5_pts,
                facecolors="none",
                edgecolors=color,
                marker="D",
                s=42,
                linewidths=1.5,
                label=r"$M_{1/2}$ (500K)" if i == 0 else None,
            )
            ax.plot([i, i], [min(mh5_pts), max(mh5_pts)], color=color, linestyle="--", linewidth=1.8)
        if mh1_pts:
            ax.scatter(
                [i + 0.18] * len(mh1_pts),
                mh1_pts,
                color=color,
                marker="^",
                s=42,
                alpha=0.75,
                label=r"$M_{1/2}$ (1M)" if i == 0 else None,
            )
            ax.plot([i + 0.18, i + 0.18], [min(mh1_pts), max(mh1_pts)], color=color, linestyle=":", linewidth=1.8)

    labels = [
        f"{OPT_LABELS[o]}*" if thresholds.get(o, {}).get("threshold_flagged") else OPT_LABELS[o]
        for o in optimizers
    ]
    ax.set_xticks(x_positions, labels)
    ax.set_ylabel(r"Threshold $\log_2 M$")
    ax.set_title(r"(C) $M^*$ & $M_{1/2}$ across seeds (*=flagged)")
    if ax.get_legend_handles_labels()[0]:
        ax.legend(frameon=False)

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"fig1_q1_thresholds.{ext}", bbox_inches="tight")
    plt.close(fig)


def plot_q1_speed_controls(summaries: list[dict], out_dir: Path) -> None:
    """Figure 2: Speed-invariant trajectory plots (phase portrait, d_rel vs new-task loss, transient ridge depth)."""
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
        hist = load_metrics_history(Path(run_s["_run_dir"]))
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
        hist = load_metrics_history(Path(run_s["_run_dir"]))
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
            if s["optimizer"] == opt and "min_new_delta_ridge" in s:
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


def _fmt_scale_tick(val: float) -> str:
    """Format shift scale values cleanly (e.g., 1/16, 1/3, 1, 4, 16)."""
    for denom in (16, 8, 4, 3, 2):
        if abs(val - 1.0 / denom) < 1e-3:
            return f"1/{denom}"
    if abs(val - round(val)) < 1e-3:
        return str(int(round(val)))
    return f"{val:g}"


def _fmt_clean_decimal(val: float, _pos: int = 0) -> str:
    """Format log-axis ticks cleanly as plain decimals (e.g. 0.01, 0.1, 1) instead of 3x10^-2."""
    if val <= 0:
        return "0"
    if val >= 1.0 and abs(val - round(val)) < 1e-6:
        return str(int(round(val)))
    if val >= 0.001:
        return f"{val:.4f}".rstrip("0").rstrip(".")
    exp = int(round(math.log10(val)))
    return rf"$10^{{{exp}}}$"


def _apply_clean_log_y(ax: plt.Axes, lo: float, hi: float, candidates: list[float] | None = None) -> None:
    """Set log y-axis with uncluttered human-readable decimal ticks (no noisy minor labels)."""
    import matplotlib.ticker as mticker

    if candidates is None:
        if hi / max(lo, 1e-12) < 3.5:
            candidates = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2, 1.5, 2.0]
        else:
            candidates = [0.001, 0.002, 0.005, 0.01, 0.02, 0.03, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0, 2.0, 5.0, 10.0]
    ax.set_yscale("log")
    ax.set_ylim(lo, hi)
    ticks = [t for t in candidates if lo * 1.001 <= t <= hi * 0.999]
    if len(ticks) < 3:
        ticks = [t for t in [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 0.7, 0.8, 0.9, 1.0, 3.0, 10.0] if lo <= t <= hi]
    if ticks:
        ax.set_yticks(ticks)
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(_fmt_clean_decimal))
    ax.yaxis.set_minor_formatter(mticker.NullFormatter())
    ax.yaxis.set_minor_locator(mticker.NullLocator())


def _apply_clean_log_x_id(ax: plt.Axes, lo_better: float, hi_worse: float) -> None:
    """Set inverted log x-axis for in-distribution Delta_ridge (better -> right) with crisp ticks."""
    import matplotlib.ticker as mticker

    ax.set_xscale("log")
    ax.set_xlim(hi_worse, lo_better)
    candidates = [1.0, 0.3, 0.1, 0.03, 0.01, 0.003, 0.001]
    ticks = [t for t in candidates if lo_better * 1.02 <= t <= hi_worse * 0.98]
    if ticks:
        ax.set_xticks(ticks)
        ax.xaxis.set_major_formatter(mticker.FuncFormatter(_fmt_clean_decimal))
    ax.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax.xaxis.set_minor_locator(mticker.NullLocator())


def _build_ood_series(
    ood_records: list[dict],
    extra_ood_records: list[dict] | None = None,
) -> list[dict]:
    """Group M=inf and optional finite-M SGD OOD records into ordered styled series."""
    has_extra = bool(extra_ood_records)
    series: list[dict] = []

    def _add(
        key: str,
        label: str,
        short_label: str,
        records: list[dict],
        color: str,
        marker: str,
        linestyle: str = "-",
        hollow: bool = False,
        is_trapped: bool = False,
    ) -> None:
        if not records:
            return
        series.append(
            {
                "key": key,
                "label": label,
                "short_label": short_label,
                "records": records,
                "color": color,
                "marker": marker,
                "linestyle": linestyle,
                "hollow": hollow,
                "is_trapped": is_trapped,
            }
        )

    sgd_inf = [r for r in ood_records if r.get("optimizer") == "sgd"]
    adam_inf = [r for r in ood_records if r.get("optimizer") == "adam"]
    muon_inf = [r for r in ood_records if r.get("optimizer") == "muon"]

    # Detect whether M=inf SGD stayed trapped near the predict-zero saddle
    sgd_trapped = False
    if sgd_inf:
        ids = [float(r["id_delta_ridge"]) for r in sgd_inf if int(r["step"]) > 0]
        if ids and min(ids) > 0.35 and (max(ids) / max(min(ids), 1e-12) < 1.35):
            sgd_trapped = True

    if sgd_inf:
        _add(
            key="sgd_inf",
            label="SGD+Mom ($M=\\infty$, trapped)" if (has_extra and sgd_trapped) else ("SGD+Mom ($M=\\infty$, 500K)" if has_extra else OPT_LABELS["sgd"]),
            short_label="SGD+Mom\n($M=\\infty$)",
            records=sgd_inf,
            color="#6c85a3" if has_extra else OPT_COLORS["sgd"],
            marker="o",
            linestyle="--" if (has_extra and sgd_trapped) else "-",
            hollow=bool(has_extra and sgd_trapped),
            is_trapped=sgd_trapped,
        )

    if extra_ood_records:
        m_vals = sorted({int(r["num_tasks"]) for r in extra_ood_records if r.get("num_tasks") is not None})
        max_step = max(int(r["step"]) for r in extra_ood_records)
        m_tag = str(m_vals[0]) if len(m_vals) == 1 else "finite"
        step_tag = f"{max_step // 1_000_000}M" if max_step >= 1_000_000 and max_step % 1_000_000 == 0 else f"{max_step // 1000}K"
        _add(
            key="sgd_finite",
            label=f"SGD+Mom ($M={m_tag}$, {step_tag})",
            short_label=f"SGD+Mom\n($M={m_tag}$)",
            records=extra_ood_records,
            color=OPT_COLORS["sgd"],
            marker="o",
            linestyle="-",
            hollow=False,
            is_trapped=False,
        )

    if adam_inf:
        _add(
            key="adam",
            label="Adam ($M=\\infty$, 500K)" if has_extra else OPT_LABELS["adam"],
            short_label="Adam\n($M=\\infty$)" if has_extra else OPT_LABELS["adam"],
            records=adam_inf,
            color=OPT_COLORS["adam"],
            marker=OPT_MARKERS["adam"],
        )

    if muon_inf:
        _add(
            key="muon",
            label="Muon ($M=\\infty$, 500K)" if has_extra else OPT_LABELS["muon"],
            short_label="Muon\n($M=\\infty$)" if has_extra else OPT_LABELS["muon"],
            records=muon_inf,
            color=OPT_COLORS["muon"],
            marker=OPT_MARKERS["muon"],
        )

    return series


def _plot_ood_vs_id_panel(
    ax: plt.Axes,
    series_list: list[dict],
    probe_key: str,
    metric_field: str,
    title: str,
    ylabel: str,
    y_candidates: list[float] | None = None,
) -> None:
    """Plot OOD relative error vs in-distribution Delta_ridge across training checkpoints.

    Uses step-wise medians across seeds (matching Row 1) with faint per-seed trajectories
    and a bold star at the final checkpoint.
    """
    all_x: list[float] = []
    all_y: list[float] = []

    for ser in series_list:
        color = ser["color"]
        marker = ser["marker"]
        hollow = ser["hollow"]
        by_seed: dict[int, list[tuple[int, float, float]]] = defaultdict(list)
        by_step: dict[int, list[tuple[float, float]]] = defaultdict(list)

        for rec in ser["records"]:
            if int(rec["step"]) <= 0:
                continue
            probe = rec.get("probes", {}).get(probe_key)
            if probe is None:
                continue
            id_dr = float(rec["id_delta_ridge"])
            ood_val = float(probe[metric_field])
            if id_dr <= 0 or ood_val <= 0 or math.isnan(id_dr) or math.isnan(ood_val):
                continue
            step = int(rec["step"])
            by_seed[int(rec["seed"])].append((step, id_dr, ood_val))
            by_step[step].append((id_dr, ood_val))

        if not by_step:
            continue

        if ser["is_trapped"]:
            final_step = max(by_step.keys())
            final_pts = by_step[final_step]
            xs_f = [p[0] for p in final_pts]
            ys_f = [p[1] for p in final_pts]
            med_x = float(np.median(xs_f))
            med_y = float(np.median(ys_f))
            all_x.append(med_x)
            all_y.append(med_y)
            ax.scatter(
                [med_x],
                [med_y],
                facecolors="white" if hollow else color,
                edgecolors=color,
                marker="*",
                s=130,
                linewidths=1.4,
                zorder=7,
                label=ser["label"],
            )
            continue

        # Faint per-seed trajectories sorted by training step
        for seed in sorted(by_seed):
            pts = sorted(by_seed[seed], key=lambda t: t[0])
            xs = [t[1] for t in pts]
            ys = [t[2] for t in pts]
            all_x.extend(xs)
            all_y.extend(ys)
            if len(pts) > 1:
                ax.plot(xs, ys, color=color, linewidth=0.95, alpha=0.22, zorder=2)
            # Show individual final-checkpoint seed dots for sparse (e.g. 2-ckpt) series
            if len(pts) <= 3:
                ax.scatter([xs[-1]], [ys[-1]], color=color, marker=marker, s=22, alpha=0.45, zorder=3)

        # Bold step-wise median trajectory across seeds (matches Row 1 final medians exactly!)
        steps_sorted = sorted(by_step.keys())
        med_xs = [float(np.median([p[0] for p in by_step[s]])) for s in steps_sorted]
        med_ys = [float(np.median([p[1] for p in by_step[s]])) for s in steps_sorted]
        all_x.extend(med_xs)
        all_y.extend(med_ys)

        ax.plot(
            med_xs,
            med_ys,
            color=color,
            marker=marker,
            markersize=4.0 if len(steps_sorted) > 3 else 5.2,
            linewidth=2.2,
            markeredgecolor="white",
            markeredgewidth=0.4,
            alpha=0.95,
            label=ser["label"],
            zorder=4,
        )
        # Highlight final checkpoint with a bold star
        ax.scatter(
            [med_xs[-1]],
            [med_ys[-1]],
            color=color,
            marker="*",
            s=140,
            edgecolors="white",
            linewidths=0.85,
            zorder=7,
        )

    ax.axhline(1.0, color="#666666", linestyle=":", linewidth=1.0, alpha=0.7, zorder=1)
    if all_x:
        _apply_clean_log_x_id(ax, min(all_x) * 0.72, max(max(all_x) * 1.45, 1.05))
    if all_y:
        lo_y = min(all_y) * 0.72
        hi_y = max(max(all_y) * 1.32, 1.25)
        _apply_clean_log_y(ax, lo_y, hi_y, candidates=y_candidates)
    ax.set_xlabel(r"In-distribution $\Delta_{\mathrm{ridge}}$ (better $\to$)")
    if ylabel:
        ax.set_ylabel(ylabel)
    ax.set_title(title)


def plot_q1_threshold_summary(
    thresholds: dict[str, dict],
    out_dir: Path,
    stage3_plan: dict[str, dict] | None = None,
) -> None:
    """Figure 1b (1x2): Clean 5-seed M* and M_{1/2} comparison with mean ± SD error bars and seed dots."""
    optimizers = [o for o in ["sgd", "adam", "muon"] if o in thresholds]
    if not optimizers:
        return
    _setup_style()

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.8))
    x_pos = np.arange(len(optimizers))
    rng = np.random.default_rng(42)

    # --- Panel A: Crossover threshold log2(M*) (500K -> 1M) ---
    ax = axes[0]
    y_vals_a: list[float] = []
    has_censored = False

    for i, opt in enumerate(optimizers):
        info = thresholds[opt]
        color = OPT_COLORS[opt]
        per_seed = info.get("m_star_per_seed", {})
        crossed = [
            float(v["log2_m_star"])
            for _, v in sorted(per_seed.items(), key=lambda kv: int(kv[0]))
            if v.get("log2_m_star") is not None
        ]
        n_above = sum(1 for v in per_seed.values() if v.get("status") == "above_grid_max")
        n_total = len(per_seed)

        # Infer upper grid bound from stage3_plan if available
        grid_max_log2: float | None = None
        if stage3_plan and opt in stage3_plan and stage3_plan[opt].get("long_1m_ms"):
            grid_max_log2 = math.log2(max(stage3_plan[opt]["long_1m_ms"]))
        elif opt == "muon":
            grid_max_log2 = 15.0
        elif opt in ("adam", "sgd"):
            grid_max_log2 = 12.0

        if crossed:
            mean_v = float(np.mean(crossed))
            sd_v = float(np.std(crossed, ddof=1)) if len(crossed) > 1 else 0.0
            y_vals_a.extend(crossed)
            y_vals_a.extend([mean_v - sd_v, mean_v + sd_v])

            # Translucent bar + mean ± SD error bar
            ax.bar(
                i,
                mean_v,
                width=0.48,
                color=color,
                alpha=0.22,
                edgecolor=color,
                linewidth=1.4,
                zorder=2,
            )
            ax.errorbar(
                i,
                mean_v,
                yerr=sd_v,
                fmt="none",
                ecolor=color,
                elinewidth=2.0,
                capsize=6,
                capthick=1.8,
                zorder=5,
            )
            jitter = rng.uniform(-0.11, 0.11, size=len(crossed))
            ax.scatter(
                i + jitter,
                crossed,
                color=color,
                marker=OPT_MARKERS[opt],
                s=48,
                edgecolors="white",
                linewidths=0.7,
                zorder=6,
                label="Observed seed" if i == 0 else None,
            )

            # Right-censored seeds (above grid max) shown honestly at the grid ceiling
            top_y = max(max(crossed), mean_v + sd_v)
            if n_above > 0 and grid_max_log2 is not None:
                has_censored = True
                y_vals_a.append(grid_max_log2)
                c_jitter = np.linspace(-0.07, 0.07, n_above) if n_above > 1 else np.array([0.0])
                ax.scatter(
                    i + c_jitter,
                    [grid_max_log2] * n_above,
                    facecolors="white",
                    edgecolors=color,
                    marker="^",
                    s=64,
                    linewidths=1.6,
                    zorder=6,
                )
                top_y = max(top_y, grid_max_log2)

            sub_txt = f"n={len(crossed)}/{n_total}"
            if n_above > 0 and grid_max_log2 is not None:
                sub_txt += f" (+{n_above} > {int(round(grid_max_log2))})"
            ax.annotate(
                f"{mean_v:.2f} ± {sd_v:.2f}\n({sub_txt})",
                xy=(i, top_y),
                xytext=(0, 8),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.2,
                fontweight="bold",
                color=color,
            )

    rav = thresholds.get("_raventos_check_adam", {})
    if rav.get("log2_m_star") is not None:
        rav_v = float(rav["log2_m_star"])
        ax.axhline(rav_v, color="#555555", linestyle="--", linewidth=1.1, alpha=0.8, zorder=1)
        ax.text(
            len(optimizers) - 0.52,
            rav_v + 0.12,
            f"Raventós check (Adam): {rav_v:.2f}",
            ha="right",
            va="bottom",
            fontsize=7.8,
            color="#444444",
        )

    ax.set_xticks(
        x_pos,
        [f"{OPT_LABELS[o]}*" if thresholds[o].get("threshold_flagged") else OPT_LABELS[o] for o in optimizers],
    )
    ax.set_xlim(-0.55, len(optimizers) - 0.45)
    if y_vals_a:
        lo_a = math.floor(min(y_vals_a) - 0.8)
        hi_a = math.ceil(max(y_vals_a) + 1.4)
        ax.set_ylim(lo_a, hi_a)
    ax.set_ylabel(r"Crossover threshold $\log_2 M^*$ (mean $\pm$ SD)")
    ax.set_title(r"(A) Crossover $M^*$ (500K $\to$ 1M steps, 5 seeds)")

    # Secondary right axis showing raw task count M = 2^y
    ax_r = ax.twinx()
    ax_r.set_ylim(ax.get_ylim())
    ax_r.spines["top"].set_visible(False)
    ax_r.grid(False)
    r_ticks = [t for t in range(int(math.ceil(ax.get_ylim()[0])), int(math.floor(ax.get_ylim()[1])) + 1) if t % 1 == 0]
    ax_r.set_yticks(r_ticks)
    ax_r.set_yticklabels([f"{2**t:,}" if 2**t < 1024 else f"{2**t // 1024}K" for t in r_ticks], fontsize=8.2)
    ax_r.set_ylabel(r"Task count $M$", fontsize=9.2, color="#444444")

    if has_censored:
        from matplotlib.lines import Line2D

        leg_handles = [
            Line2D([0], [0], marker="o", color="none", markerfacecolor="#444444", markeredgecolor="white", markersize=7, label="Crossed seed"),
            Line2D([0], [0], marker="^", color="none", markerfacecolor="white", markeredgecolor="#444444", markeredgewidth=1.4, markersize=7, label="Right-censored (> grid max)"),
        ]
        ax.legend(handles=leg_handles, loc="upper left", frameon=False, fontsize=8.0)

    # --- Panel B: Half-transition threshold log2(M_{1/2}) (500K) ---
    ax = axes[1]
    y_vals_b: list[float] = []

    for i, opt in enumerate(optimizers):
        info = thresholds[opt]
        color = OPT_COLORS[opt]
        per_seed = info.get("m_half_500k_per_seed", {})
        vals = [
            float(v["log2_m_half"])
            for _, v in sorted(per_seed.items(), key=lambda kv: int(kv[0]))
            if v.get("log2_m_half") is not None
        ]
        if not vals:
            continue
        mean_v = float(np.mean(vals))
        sd_v = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        y_vals_b.extend(vals)
        y_vals_b.extend([mean_v - sd_v, mean_v + sd_v])

        ax.bar(
            i,
            mean_v,
            width=0.48,
            color=color,
            alpha=0.22,
            edgecolor=color,
            linewidth=1.4,
            zorder=2,
        )
        ax.errorbar(
            i,
            mean_v,
            yerr=sd_v,
            fmt="none",
            ecolor=color,
            elinewidth=2.0,
            capsize=6,
            capthick=1.8,
            zorder=5,
        )
        jitter = rng.uniform(-0.11, 0.11, size=len(vals))
        ax.scatter(
            i + jitter,
            vals,
            color=color,
            marker=OPT_MARKERS[opt],
            s=48,
            edgecolors="white",
            linewidths=0.7,
            zorder=6,
        )
        top_y = max(max(vals), mean_v + sd_v)
        ax.annotate(
            f"{mean_v:.2f} ± {sd_v:.2f}\n(M ≈ {2**mean_v:.0f}, n={len(vals)}/{len(per_seed)})",
            xy=(i, top_y),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
            color=color,
        )

    ax.set_xticks(
        x_pos,
        [f"{OPT_LABELS[o]}*" if thresholds[o].get("threshold_flagged") else OPT_LABELS[o] for o in optimizers],
    )
    ax.set_xlim(-0.55, len(optimizers) - 0.45)
    if y_vals_b:
        lo_b = min(y_vals_b) - 0.45
        hi_b = max(y_vals_b) + 0.55
        ax.set_ylim(lo_b, hi_b)
    ax.set_ylabel(r"Half-transition threshold $\log_2 M_{1/2}$ (mean $\pm$ SD)")
    ax.set_title(r"(B) Relative-distance $M_{1/2}$ (500K steps, 5 seeds)")

    # Secondary right axis showing raw task count M = 2^y
    ax_r2 = ax.twinx()
    ax_r2.set_ylim(ax.get_ylim())
    ax_r2.spines["top"].set_visible(False)
    ax_r2.grid(False)
    r2_ticks = [t for t in [6.5, 7.0, 7.5, 8.0, 8.5] if ax.get_ylim()[0] <= t <= ax.get_ylim()[1]]
    ax_r2.set_yticks(r2_ticks)
    ax_r2.set_yticklabels([f"{2**t:.0f}" for t in r2_ticks], fontsize=8.2)
    ax_r2.set_ylabel(r"Task count $M$", fontsize=9.2, color="#444444")

    fig.text(
        0.5,
        -0.02,
        r"*SGD+Mom is flagged on $M=\infty$ pilot ($\Delta_{\mathrm{ridge}}=0.647$, trapped at saddle) "
        r"but converges cleanly to Ridge at all finite $M$ shown here.",
        ha="center",
        fontsize=8.2,
        color="#555555",
    )

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"fig1b_q1_thresholds_bars.{ext}", bbox_inches="tight", dpi=220)
    plt.close(fig)


def plot_q2_ood(
    ood_records: list[dict],
    out_dir: Path,
    query_traj_scale: float = 4.0,
    input_traj_scale: float = 3.0,
    extra_ood_records: list[dict] | None = None,
) -> None:
    """Figure 3/4 (2x3): Q2 OOD probes — Row 1 final sweeps (median + min-max), Row 2 OOD vs ID Delta_ridge."""
    series_list = _build_ood_series(ood_records, extra_ood_records)
    if not series_list:
        return
    _setup_style()

    def _final_by_seed(records: list[dict]) -> list[dict]:
        by_s: dict[int, dict] = {}
        for r in records:
            s = int(r["seed"])
            if s not in by_s or int(r["step"]) > int(by_s[s]["step"]):
                by_s[s] = r
        return [by_s[s] for s in sorted(by_s)]

    fig, axes = plt.subplots(2, 3, figsize=(15.4, 8.6))
    y_lbl_row1 = r"Rel. error vs. Ridge  $\mathbb{E}[(f-\hat{y}_r)^2]/\mathbb{E}[\hat{y}_r^2]$"
    y_lbl_row2 = r"Rel. error vs. Ridge"

    # --- Row 1, Panel A: Query scaling (final checkpoints, 5-seed median + min-max) ---
    ax = axes[0, 0]
    all_q_scales: set[float] = set()
    all_q_vals: list[float] = []
    for ser in series_list:
        by_scale: dict[float, list[float]] = defaultdict(list)
        for rec in _final_by_seed(ser["records"]):
            for p in rec["probes"].values():
                if p["shift_type"] == "query_scale" and abs(p["noise_var"] - 0.25) < 1e-6:
                    by_scale[float(p["shift_param"])].append(float(p["rel_ridge_err_last"]))
        if not by_scale:
            continue
        xs = sorted(by_scale.keys())
        all_q_scales.update(xs)
        meds = [float(np.median(by_scale[x])) for x in xs]
        lows = [float(np.min(by_scale[x])) for x in xs]
        highs = [float(np.max(by_scale[x])) for x in xs]
        all_q_vals.extend(lows + highs)
        if not ser["is_trapped"] and any(len(by_scale[x]) > 1 for x in xs):
            ax.fill_between(xs, lows, highs, color=ser["color"], alpha=0.14, zorder=2)
        ax.plot(
            xs,
            meds,
            color=ser["color"],
            linestyle=ser["linestyle"],
            marker=ser["marker"],
            markersize=5.2,
            linewidth=2.1,
            markerfacecolor="white" if ser["hollow"] else ser["color"],
            markeredgecolor=ser["color"] if ser["hollow"] else "white",
            markeredgewidth=1.3 if ser["hollow"] else 0.45,
            label=ser["label"],
            zorder=4 if not ser["is_trapped"] else 3,
        )
    ax.axvline(1.0, color="#666666", linestyle=":", linewidth=1.0, alpha=0.8)
    ax.axhline(1.0, color="#666666", linestyle=":", linewidth=1.0, alpha=0.7)
    ax.set_xscale("log", base=2)
    if all_q_vals:
        _apply_clean_log_y(
            ax,
            min(all_q_vals) * 0.65,
            max(max(all_q_vals) * 1.45, 1.55),
            candidates=[0.002, 0.005, 0.01, 0.03, 0.1, 0.3, 1.0],
        )
    if all_q_scales:
        q_ticks = sorted(all_q_scales)
        ax.set_xticks(q_ticks)
        ax.set_xticklabels([_fmt_scale_tick(t) for t in q_ticks])
    ax.minorticks_off()
    ax.text(1.0 / 16.0, 1.17, "predict-0 (1.0)", fontsize=7.6, color="#555555", va="bottom", ha="left")
    ax.set_xlabel(r"Query scale factor $c$ ($x_K \mapsto c x_K$)")
    ax.set_ylabel(y_lbl_row1)
    ax.set_title(r"(A) Query scaling ($x_K$ only, final ckpt)")

    # --- Row 1, Panel B: All-input scaling (final checkpoints, 5-seed median + min-max) ---
    ax = axes[0, 1]
    all_i_scales: set[float] = set()
    all_i_vals: list[float] = []
    for ser in series_list:
        by_scale = defaultdict(list)
        for rec in _final_by_seed(ser["records"]):
            for p in rec["probes"].values():
                if p["shift_type"] == "input_scale" and abs(p["noise_var"] - 0.25) < 1e-6:
                    by_scale[float(p["shift_param"])].append(float(p["rel_ridge_err_all"]))
        if not by_scale:
            continue
        xs = sorted(by_scale.keys())
        all_i_scales.update(xs)
        meds = [float(np.median(by_scale[x])) for x in xs]
        lows = [float(np.min(by_scale[x])) for x in xs]
        highs = [float(np.max(by_scale[x])) for x in xs]
        all_i_vals.extend(lows + highs)
        if not ser["is_trapped"] and any(len(by_scale[x]) > 1 for x in xs):
            ax.fill_between(xs, lows, highs, color=ser["color"], alpha=0.14, zorder=2)
        ax.plot(
            xs,
            meds,
            color=ser["color"],
            linestyle=ser["linestyle"],
            marker=ser["marker"],
            markersize=5.2,
            linewidth=2.1,
            markerfacecolor="white" if ser["hollow"] else ser["color"],
            markeredgecolor=ser["color"] if ser["hollow"] else "white",
            markeredgewidth=1.3 if ser["hollow"] else 0.45,
            label=ser["label"],
            zorder=4 if not ser["is_trapped"] else 3,
        )
    ax.axvline(1.0, color="#666666", linestyle=":", linewidth=1.0, alpha=0.8)
    ax.axhline(1.0, color="#666666", linestyle=":", linewidth=1.0, alpha=0.7)
    ax.set_xscale("log")
    if all_i_vals:
        _apply_clean_log_y(
            ax,
            min(all_i_vals) * 0.65,
            max(max(all_i_vals) * 1.45, 1.55),
            candidates=[0.002, 0.005, 0.01, 0.03, 0.1, 0.3, 1.0],
        )
    if all_i_scales:
        i_ticks = sorted(all_i_scales)
        ax.set_xticks(i_ticks)
        ax.set_xticklabels([_fmt_scale_tick(t) for t in i_ticks])
    ax.minorticks_off()
    ax.set_xlabel(r"Input scale factor $c$ ($x_k \mapsto c x_k$)")
    ax.set_title(r"(B) All-input scaling (all $x_k$, final ckpt)")

    # --- Row 1, Panel C: Skewed covariance (final checkpoints, median + min-max bracket + 5 seed dots) ---
    ax = axes[0, 2]
    x_pos = np.arange(len(series_list))
    rng = np.random.default_rng(7)
    skew_vals_all: list[float] = []
    for i, ser in enumerate(series_list):
        vals = [
            float(rec["probes"]["skewed_cov_p2_nv0.25"]["rel_ridge_err_all"])
            for rec in _final_by_seed(ser["records"])
            if "skewed_cov_p2_nv0.25" in rec.get("probes", {})
        ]
        if not vals:
            continue
        skew_vals_all.extend(vals)
        med_v = float(np.median(vals))
        lo_v, hi_v = float(np.min(vals)), float(np.max(vals))
        color = ser["color"]

        # Vertical min-max seed range bar with horizontal endcaps (matches Fig 3 style)
        if hi_v > lo_v * 1.01:
            ax.vlines(i, lo_v, hi_v, color=color, linewidth=2.2, alpha=0.85, zorder=3)
            ax.hlines([lo_v, hi_v], i - 0.13, i + 0.13, color=color, linewidth=1.7, alpha=0.85, zorder=3)

        # Individual seed markers (gently jittered)
        if not ser["is_trapped"] and len(vals) > 1:
            jitter = rng.uniform(-0.14, 0.14, size=len(vals))
            ax.scatter(
                i + jitter,
                vals,
                color=color,
                marker=ser["marker"],
                s=30,
                alpha=0.45,
                zorder=4,
            )

        # Bold median marker
        ax.scatter(
            [i],
            [med_v],
            facecolors="white" if ser["hollow"] else color,
            edgecolors=color if ser["hollow"] else "white",
            marker="o",
            s=78,
            linewidths=1.8 if ser["hollow"] else 1.0,
            zorder=5,
        )

        # Clean numeric median label above the top endcap
        lbl_txt = f"{med_v:.2f}" if med_v >= 0.995 else f"{med_v:.3f}"
        ax.annotate(
            lbl_txt,
            xy=(i, hi_v),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.6,
            fontweight="bold",
            color=color,
        )

    ax.axhline(1.0, color="#666666", linestyle=":", linewidth=1.0, alpha=0.7, zorder=1)
    if skew_vals_all:
        _apply_clean_log_y(
            ax,
            min(skew_vals_all) * 0.58,
            max(max(skew_vals_all) * 2.15, 2.0),
            candidates=[0.01, 0.03, 0.1, 0.3, 1.0],
        )
    ax.set_xlim(-0.55, len(series_list) - 0.45)
    ax.set_xticks(x_pos, [ser["short_label"] for ser in series_list], fontsize=8.6)
    ax.set_title(r"(C) Skewed covariance ($\lambda_i \propto 1/i^2$, final ckpt)")

    # --- Row 2: OOD error vs ID Delta_ridge across training checkpoints for ALL 3 probes ---
    q_key = f"query_scale_{query_traj_scale:.5g}_nv0.25"
    i_key = f"input_scale_{input_traj_scale:.5g}_nv0.25"
    q_lbl = _fmt_scale_tick(query_traj_scale)
    i_lbl = _fmt_scale_tick(input_traj_scale)

    _plot_ood_vs_id_panel(
        axes[1, 0],
        series_list,
        probe_key=q_key,
        metric_field="rel_ridge_err_last",
        title=rf"(D) Query scale ($c={q_lbl}$) vs. ID error",
        ylabel=f"{y_lbl_row2} (on $x_K$)",
        y_candidates=[0.1, 0.2, 0.3, 0.5, 1.0],
    )
    _plot_ood_vs_id_panel(
        axes[1, 1],
        series_list,
        probe_key=i_key,
        metric_field="rel_ridge_err_all",
        title=rf"(E) Input scale ($c={i_lbl}$) vs. ID error",
        ylabel="",
        y_candidates=[0.1, 0.2, 0.3, 0.5, 1.0],
    )
    _plot_ood_vs_id_panel(
        axes[1, 2],
        series_list,
        probe_key="skewed_cov_p2_nv0.25",
        metric_field="rel_ridge_err_all",
        title=r"(F) Skewed covariance vs. ID error",
        ylabel="",
        y_candidates=[0.01, 0.03, 0.1, 0.3, 1.0],
    )

    # Single shared legend at top of figure
    handles, labels = axes[0, 0].get_legend_handles_labels()
    if handles:
        from matplotlib.lines import Line2D

        star_handle = Line2D(
            [0],
            [0],
            marker="*",
            color="none",
            markerfacecolor="#444444",
            markeredgecolor="white",
            markersize=10,
            label="Final ckpt (Row 2)",
        )
        fig.legend(
            handles + [star_handle],
            labels + ["Final ckpt (Row 2)"],
            loc="upper center",
            bbox_to_anchor=(0.5, 1.01),
            ncol=len(handles) + 1,
            frameon=False,
            fontsize=9.3,
        )

    fig.text(
        0.5,
        -0.012,
        "Bold lines / circles = 5-seed median; shaded bands / vertical bars = min–max across 5 seeds; "
        "Row 2 faint lines = individual seeds (SGD M=4096 shows 500K → 1M).",
        ha="center",
        fontsize=8.3,
        color="#555555",
    )

    fig.tight_layout(rect=(0.0, 0.01, 1.0, 0.955))
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"fig3_q2_ood.{ext}", bbox_inches="tight", dpi=220)
    plt.close(fig)

    # Companion figure: OOD error vs ID Delta_ridge across key query & input scales
    plot_q2_ood_vs_id_scales(ood_records, out_dir, extra_ood_records=extra_ood_records)


def plot_q2_ood_vs_id_scales(
    ood_records: list[dict],
    out_dir: Path,
    extra_ood_records: list[dict] | None = None,
) -> None:
    """Figure 3b: OOD error vs ID Delta_ridge across multiple query-scale and input-scale strengths."""
    series_list = _build_ood_series(ood_records, extra_ood_records)
    if not series_list:
        return
    _setup_style()

    available_probes: set[str] = set()
    for r in ood_records:
        available_probes.update(r.get("probes", {}).keys())

    q_scales = [s for s in [1 / 16, 1 / 4, 4.0, 16.0] if f"query_scale_{s:.5g}_nv0.25" in available_probes]
    i_scales = [s for s in [1 / 3, 1 / 2, 2.0, 3.0] if f"input_scale_{s:.5g}_nv0.25" in available_probes]
    if not q_scales or not i_scales:
        return

    ncols = max(len(q_scales), len(i_scales))
    fig, axes = plt.subplots(2, ncols, figsize=(4.1 * ncols, 7.8))
    if ncols == 1:
        axes = axes.reshape(2, 1)

    for col in range(ncols):
        if col < len(q_scales):
            qs = q_scales[col]
            _plot_ood_vs_id_panel(
                axes[0, col],
                series_list,
                probe_key=f"query_scale_{qs:.5g}_nv0.25",
                metric_field="rel_ridge_err_last",
                title=rf"Query scale $c = {_fmt_scale_tick(qs)}$",
                ylabel="Rel. error on $x_K$" if col == 0 else "",
            )
        else:
            axes[0, col].axis("off")

        if col < len(i_scales):
            ins = i_scales[col]
            _plot_ood_vs_id_panel(
                axes[1, col],
                series_list,
                probe_key=f"input_scale_{ins:.5g}_nv0.25",
                metric_field="rel_ridge_err_all",
                title=rf"Input scale $c = {_fmt_scale_tick(ins)}$",
                ylabel="Rel. error (all pos.)" if col == 0 else "",
            )
        else:
            axes[1, col].axis("off")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    if handles:
        fig.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 1.02),
            ncol=len(handles),
            frameon=False,
            fontsize=9.3,
        )

    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"fig3b_q2_ood_vs_id_scales.{ext}", bbox_inches="tight", dpi=220)
    plt.close(fig)


def write_markdown_report(
    thresholds: dict[str, dict],
    ood_records: list[dict],
    out_path: Path,
    extra_ood_records: list[dict] | None = None,
) -> None:
    """Write a concise results report matching the revised proposal's criteria."""
    lines = ["# CS 182 In-Context Regression Optimizer Study — Results Summary", ""]
    lines.append("## Q1: Task-Diversity Thresholds ($M^*$, $M_{1/2}$ at 500K, and $M_{1/2}$ at 1M)")
    lines.append("")
    lines.append(
        "| Optimizer | Pilot $\\Delta_{\\mathrm{ridge}}$ | $\\log_2 M^*$ (500K→1M) | "
        "$\\log_2 M_{1/2}$ (500K) | $\\log_2 M_{1/2}$ (1M) | Notes |"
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
        mh5 = _fmt(info["log2_m_half_500k_mean"], info["log2_m_half_500k_min"], info["log2_m_half_500k_max"])
        mh1 = _fmt(info["log2_m_half_1m_mean"], info["log2_m_half_1m_min"], info["log2_m_half_1m_max"])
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
            ("log2_m_star", "M* (500K→1M)"),
            ("log2_m_half_500k", "M_{1/2} (500K)"),
            ("log2_m_half_1m", "M_{1/2} (1M)"),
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
                "## Q2: Out-of-Distribution Probes (Final EMA Checkpoints, 5-Seed Median)",
                "",
                "Metric: $\\mathbb{E}[(f_\\theta - \\hat{y}_{\\mathrm{ridge}})^2] / \\mathbb{E}[\\hat{y}_{\\mathrm{ridge}}^2]$.",
                "",
            ]
        )
        lines.append(
            "| Optimizer | ID $\\Delta_{\\mathrm{ridge}}$ | Skewed Cov ($1/i^2$) | "
            "Query Scale 4x | Query Scale 16x | Input Scale 3x |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|")
        for ser in _build_ood_series(ood_records, extra_ood_records):
            by_s: dict[int, dict] = {}
            for r in ser["records"]:
                s = int(r["seed"])
                if s not in by_s or int(r["step"]) > int(by_s[s]["step"]):
                    by_s[s] = r
            recs = list(by_s.values())
            id_v = float(np.median([r["id_delta_ridge"] for r in recs]))
            sk_v = float(np.median([r["probes"]["skewed_cov_p2_nv0.25"]["rel_ridge_err_all"] for r in recs]))
            q4_v = float(np.median([r["probes"]["query_scale_4_nv0.25"]["rel_ridge_err_last"] for r in recs]))
            q16_v = float(np.median([r["probes"]["query_scale_16_nv0.25"]["rel_ridge_err_last"] for r in recs]))
            is_v = float(np.median([r["probes"]["input_scale_3_nv0.25"]["rel_ridge_err_all"] for r in recs]))
            lines.append(f"| {ser['label']} | {id_v:.4e} | {sk_v:.4e} | {q4_v:.4e} | {q16_v:.4e} | {is_v:.4e} |")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _find_escape_step(history: list[dict], threshold: float = 0.50) -> float | None:
    """Linearly interpolate the first training step where new_delta_ridge drops below threshold."""
    pts = [(float(h["step"]), float(h["new_delta_ridge"])) for h in history if "new_delta_ridge" in h]
    if len(pts) < 2:
        return None
    for i in range(len(pts) - 1):
        s0, y0 = pts[i]
        s1, y1 = pts[i + 1]
        if y0 >= threshold and y1 <= threshold:
            frac = (y0 - threshold) / (y0 - y1) if (y0 - y1) > 0 else 0.0
            return float(s0 + frac * (s1 - s0))
    return None


def plot_saddle_escape_scaling(summaries: list[dict], out_dir: Path, escape_threshold: float = 0.50) -> dict:
    """Figure 5: Saddle-point escape time vs task diversity M (t_escape ~ M^alpha for SGD)."""
    _setup_style()
    e1 = [s for s in summaries if s["run_id"].startswith("e1_")]
    if not e1:
        return {}

    optimizers = [o for o in ["sgd", "adam", "muon"] if any(s["optimizer"] == o for s in e1)]
    if not optimizers:
        return {}

    escape_data: dict[str, dict[int, list[float]]] = {o: defaultdict(list) for o in optimizers}
    for s in e1:
        m = s.get("num_tasks")
        if m is None or int(m) < 256:
            continue
        hist = load_metrics_history(Path(s["_run_dir"]))
        t_esc = _find_escape_step(hist, threshold=escape_threshold)
        if t_esc is not None and t_esc > 0:
            escape_data[s["optimizer"]][int(m)].append(t_esc)

    if not any(escape_data[o] for o in optimizers):
        return {}

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    fit_summary: dict[str, dict] = {}

    # Panel A: Log-log scaling of t_escape vs M across optimizers
    ax = axes[0]
    for opt in optimizers:
        by_m = escape_data[opt]
        if not by_m:
            continue
        ms = sorted(by_m.keys())
        means = [float(np.mean(by_m[m])) for m in ms]
        lows = [float(np.min(by_m[m])) for m in ms]
        highs = [float(np.max(by_m[m])) for m in ms]
        color = OPT_COLORS[opt]
        label = OPT_LABELS[opt]

        if len(ms) >= 3:
            lx = np.log2(np.asarray(ms, dtype=np.float64))
            ly = np.log2(np.asarray(means, dtype=np.float64))
            slope, intercept = np.polyfit(lx, ly, 1)
            pred = slope * lx + intercept
            ss_res = float(np.sum((ly - pred) ** 2))
            ss_tot = float(np.sum((ly - np.mean(ly)) ** 2))
            r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
            fit_summary[opt] = {"exponent_alpha": float(slope), "r2": float(r2), "ms": ms, "mean_escape_steps": means}
            label = rf"{OPT_LABELS[opt]} ($\propto M^{{{slope:.2f}}},\, R^2={r2:.2f}$)"
            xs_fit = np.geomspace(min(ms), max(ms), 50)
            ys_fit = 2.0 ** (slope * np.log2(xs_fit) + intercept)
            ax.plot(xs_fit, ys_fit, linestyle="--", color=color, alpha=0.65, linewidth=1.3)

        ax.plot(ms, means, color=color, marker=OPT_MARKERS[opt], markersize=5.5, linestyle="none", label=label)
        if any(len(by_m[m]) > 1 for m in ms):
            ax.vlines(ms, lows, highs, color=color, alpha=0.5, linewidth=1.6)

    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel(r"Task diversity $M$")
    ax.set_ylabel(rf"Saddle-escape step $t_{{\mathrm{{escape}}}}$ ($\Delta_{{\mathrm{{ridge}}}} < {escape_threshold}$)")
    ax.set_title(r"(A) Saddle-escape scaling law $t_{\mathrm{escape}}(M)$")
    if ax.get_legend_handles_labels()[0]:
        ax.legend(frameon=False, fontsize=8)

    # Panel B: SGD learning curves across M (showing lengthening plateaus + M=inf trapped at 0.65)
    ax = axes[1]
    target_ms = [512, 2048, 8192, 32768, None]
    cmap = plt.get_cmap("viridis")
    sgd_s0 = [s for s in e1 if s["optimizer"] == "sgd" and int(s["seed"]) == 0]
    plotted = 0
    for idx, tm in enumerate(target_ms):
        matches = [s for s in sgd_s0 if s.get("num_tasks") == tm]
        if not matches:
            continue
        run_s = max(matches, key=lambda x: int(x["total_steps"]))
        hist = load_metrics_history(Path(run_s["_run_dir"]))
        pts = [(h["step"], h["new_delta_ridge"]) for h in hist if "new_delta_ridge" in h and h["step"] <= 500_000]
        if not pts:
            continue
        xs, ys = zip(*pts)
        color = "crimson" if tm is None else cmap(idx / max(len(target_ms) - 2, 1))
        ls = "--" if tm is None else "-"
        lbl = r"$M = \infty$ (trapped)" if tm is None else rf"$M = 2^{{{int(round(math.log2(tm)))}}}$ ({tm})"
        ax.plot(xs, ys, color=color, linestyle=ls, linewidth=1.8, label=lbl)
        plotted += 1
    if plotted:
        ax.axhline(escape_threshold, color="gray", linestyle=":", linewidth=1.0)
        ax.set_yscale("log")
        ax.set_xlabel("Training step")
        ax.set_ylabel(r"New-task $\Delta_{\mathrm{ridge}}$ (log)")
        ax.set_title("(B) SGD saddle plateaus grow with $M$ (seed 0)")
        ax.legend(frameon=False, fontsize=8)

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"fig5_saddle_escape.{ext}", bbox_inches="tight")
    plt.close(fig)
    return fit_summary


def generate_all_outputs(exp_dir: Path, off_line_threshold: float = 0.05) -> dict:
    """Load experiment outputs, generate figures, thresholds.json, and report.md."""
    runs_dir = exp_dir / "runs"
    plots_dir = exp_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    summaries = load_all_summaries(runs_dir)
    tuned_path = exp_dir / "tuned_lrs.json"
    tuned = json.loads(tuned_path.read_text(encoding="utf-8")) if tuned_path.exists() else None
    thresholds = compute_thresholds_by_optimizer_and_seed(
        summaries, tuned=tuned, off_line_threshold=off_line_threshold
    )
    with (exp_dir / "thresholds.json").open("w", encoding="utf-8") as f:
        json.dump(thresholds, f, indent=2)

    ood_path = exp_dir / "ood_results.json"
    ood_records = json.loads(ood_path.read_text(encoding="utf-8")) if ood_path.exists() else []

    stage3_plan_path = exp_dir / "stage3_plan.json"
    stage3_plan = json.loads(stage3_plan_path.read_text(encoding="utf-8")) if stage3_plan_path.exists() else None

    plot_q1_thresholds(summaries, thresholds, plots_dir)
    plot_q1_threshold_summary(thresholds, plots_dir, stage3_plan=stage3_plan)
    plot_q1_speed_controls(summaries, plots_dir)
    plot_q2_ood(ood_records, plots_dir)
    saddle_fits = plot_saddle_escape_scaling(summaries, plots_dir)
    if saddle_fits:
        thresholds["_saddle_escape_scaling"] = saddle_fits
        with (exp_dir / "thresholds.json").open("w", encoding="utf-8") as f:
            json.dump(thresholds, f, indent=2)
    write_markdown_report(thresholds, ood_records, exp_dir / "report.md")
    return thresholds


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate all plots and report from an experiment dir.")
    parser.add_argument("--exp-dir", type=str, required=True)
    parser.add_argument("--off-line-threshold", type=float, default=0.05)
    args = parser.parse_args()
    thresholds = generate_all_outputs(Path(args.exp_dir), off_line_threshold=args.off_line_threshold)
    print(json.dumps(thresholds, indent=2))


if __name__ == "__main__":
    main()
