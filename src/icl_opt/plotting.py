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


def generate_all_outputs(exp_dir: Path, off_line_threshold: float = 0.05) -> dict:
    """Load experiment outputs, generate all 4 figures, thresholds.json, and report.md."""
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

    diag_path = exp_dir / "diagnostics_results.json"
    diag_records = json.loads(diag_path.read_text(encoding="utf-8")) if diag_path.exists() else []

    plot_q1_thresholds(summaries, thresholds, plots_dir)
    plot_q1_speed_controls(summaries, plots_dir)
    plot_q2_ood(ood_records, plots_dir)
    plot_mechanistic_diagnostics(diag_records, plots_dir)
    write_markdown_report(thresholds, ood_records, diag_records, exp_dir / "report.md")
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
