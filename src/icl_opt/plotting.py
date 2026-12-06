"""Publication-ready NeurIPS-style plotting and Markdown summary generation."""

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

from icl_opt.metrics import estimate_m_half, estimate_m_star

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


def compute_thresholds_by_optimizer_and_seed(summaries: list[dict]) -> dict[str, dict]:
    """Compute M* and M_{1/2} per optimizer and per seed, plus seed spread checks."""
    # Group E1 runs (exclude pilot runs and step-doubling runs)
    e1 = [
        s
        for s in summaries
        if not s["run_id"].startswith("pilot_")
        and "_stepcheck_" not in s["run_id"]
        and s.get("num_tasks") is not None
    ]

    by_opt_seed_bs: dict[tuple[str, int, int], dict[int, dict]] = defaultdict(dict)
    optimizers = sorted({s["optimizer"] for s in e1})
    for s in e1:
        by_opt_seed_bs[(s["optimizer"], int(s["seed"]), int(s["batch_size"]))][int(s["num_tasks"])] = s

    results: dict[str, dict] = {}
    for opt in optimizers:
        seeds = sorted({int(s["seed"]) for s in e1 if s["optimizer"] == opt})
        m_star_per_seed: dict[int, dict] = {}
        m_half_per_seed: dict[int, dict] = {}
        for seed in seeds:
            d256 = by_opt_seed_bs.get((opt, seed, 256), {})
            d512 = by_opt_seed_bs.get((opt, seed, 512), {})

            common_m = sorted(set(d256.keys()) & set(d512.keys()))
            if len(common_m) >= 2:
                m_star_per_seed[seed] = estimate_m_star(
                    common_m,
                    [d256[m]["final_new_delta_ridge"] for m in common_m],
                    [d512[m]["final_new_delta_ridge"] for m in common_m],
                )

            all_m_256 = sorted(d256.keys())
            if len(all_m_256) >= 2:
                m_half_per_seed[seed] = estimate_m_half(
                    all_m_256,
                    [d256[m].get("final_seen_d_rel", float("nan")) for m in all_m_256],
                )

        ms_vals = [v["log2_m_star"] for v in m_star_per_seed.values() if v.get("log2_m_star") is not None]
        mh_vals = [v["log2_m_half"] for v in m_half_per_seed.values() if v.get("log2_m_half") is not None]
        results[opt] = {
            "m_star_per_seed": m_star_per_seed,
            "m_half_per_seed": m_half_per_seed,
            "log2_m_star_mean": float(np.mean(ms_vals)) if ms_vals else None,
            "log2_m_star_min": float(np.min(ms_vals)) if ms_vals else None,
            "log2_m_star_max": float(np.max(ms_vals)) if ms_vals else None,
            "log2_m_half_mean": float(np.mean(mh_vals)) if mh_vals else None,
            "log2_m_half_min": float(np.min(mh_vals)) if mh_vals else None,
            "log2_m_half_max": float(np.max(mh_vals)) if mh_vals else None,
        }
    return results


def plot_q1_thresholds(summaries: list[dict], thresholds: dict[str, dict], out_dir: Path) -> None:
    """Figure 1: M* crossover, d_rel / M_{1/2}, and seed-spread threshold comparison."""
    _setup_style()
    e1 = [
        s
        for s in summaries
        if not s["run_id"].startswith("pilot_")
        and "_stepcheck_" not in s["run_id"]
        and s.get("num_tasks") is not None
    ]
    if not e1:
        return

    optimizers = [o for o in ["sgd", "adam", "muon"] if any(s["optimizer"] == o for s in e1)]
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.2))

    # Panel A: Delta_ridge on new tasks vs log2(M) for BS=256 and BS=512
    ax = axes[0]
    for opt in optimizers:
        color = OPT_COLORS[opt]
        for bs, ls, alpha in [(256, "-", 1.0), (512, "--", 0.75)]:
            by_m: dict[int, list[float]] = defaultdict(list)
            for s in e1:
                if s["optimizer"] == opt and int(s["batch_size"]) == bs:
                    by_m[int(s["num_tasks"])].append(float(s["final_new_delta_ridge"]))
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
                label=f"{OPT_LABELS[opt]} BS={bs}",
            )
            if any(len(by_m[m]) > 1 for m in ms):
                ax.fill_between(xs, lows, highs, color=color, alpha=0.12)
    ax.set_yscale("log")
    ax.set_xlabel(r"Task diversity $\log_2 M$")
    ax.set_ylabel(r"New-task $\Delta_{\mathrm{ridge}}$ (log)")
    ax.set_title(r"(A) Crossover $M^*$ (BS 256 vs 512)")
    ax.legend(ncol=1, frameon=False)

    # Panel B: End-of-training d_rel vs log2(M) at BS=256
    ax = axes[1]
    for opt in optimizers:
        color = OPT_COLORS[opt]
        by_m = defaultdict(list)
        for s in e1:
            if s["optimizer"] == opt and int(s["batch_size"]) == 256 and "final_seen_d_rel" in s:
                val = s["final_seen_d_rel"]
                if val is not None and not math.isnan(val):
                    by_m[int(s["num_tasks"])].append(float(val))
        if not by_m:
            continue
        ms = sorted(by_m.keys())
        xs = [math.log2(m) for m in ms]
        means = [float(np.mean(by_m[m])) for m in ms]
        lows = [float(np.min(by_m[m])) for m in ms]
        highs = [float(np.max(by_m[m])) for m in ms]
        ax.plot(xs, means, marker=OPT_MARKERS[opt], markersize=4.5, color=color, label=OPT_LABELS[opt])
        if any(len(by_m[m]) > 1 for m in ms):
            ax.fill_between(xs, lows, highs, color=color, alpha=0.18)
    ax.axhline(0.5, color="black", linestyle=":", linewidth=1.0, label=r"$d_{\mathrm{rel}} = 1/2$")
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlabel(r"Task diversity $\log_2 M$")
    ax.set_ylabel(r"Relative distance $d_{\mathrm{rel}}$ (0=ridge, 1=dMMSE)")
    ax.set_title(r"(B) Relative distance & $M_{1/2}$ (BS 256)")
    ax.legend(frameon=False)

    # Panel C: Seed-level comparison of M* and M_{1/2}
    ax = axes[2]
    x_positions = np.arange(len(optimizers))
    for i, opt in enumerate(optimizers):
        info = thresholds.get(opt, {})
        color = OPT_COLORS[opt]
        ms_pts = [v["log2_m_star"] for v in info.get("m_star_per_seed", {}).values() if v.get("log2_m_star") is not None]
        mh_pts = [v["log2_m_half"] for v in info.get("m_half_per_seed", {}).values() if v.get("log2_m_half") is not None]
        if ms_pts:
            ax.scatter([i - 0.12] * len(ms_pts), ms_pts, color=color, marker="o", s=45, label=r"$M^*$" if i == 0 else None)
            ax.plot([i - 0.12, i - 0.12], [min(ms_pts), max(ms_pts)], color=color, linewidth=2.0)
        if mh_pts:
            ax.scatter(
                [i + 0.12] * len(mh_pts),
                mh_pts,
                facecolors="none",
                edgecolors=color,
                marker="D",
                s=45,
                linewidths=1.5,
                label=r"$M_{1/2}$" if i == 0 else None,
            )
            ax.plot([i + 0.12, i + 0.12], [min(mh_pts), max(mh_pts)], color=color, linestyle="--", linewidth=1.8)
    ax.set_xticks(x_positions, [OPT_LABELS[o] for o in optimizers])
    ax.set_ylabel(r"Threshold $\log_2 M$")
    ax.set_title(r"(C) $M^*$ vs $M_{1/2}$ (individual seeds)")
    if ax.get_legend_handles_labels()[0]:
        ax.legend(frameon=False)

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"fig1_q1_thresholds.{ext}", bbox_inches="tight")
    plt.close(fig)


def plot_q1_speed_controls(summaries: list[dict], out_dir: Path) -> None:
    """Figure 2: Speed-invariant trajectory plots (phase portrait, d_rel vs train loss, transient ridge depth)."""
    _setup_style()
    e1 = [
        s
        for s in summaries
        if not s["run_id"].startswith("pilot_")
        and "_stepcheck_" not in s["run_id"]
        and s.get("num_tasks") is not None
        and int(s["batch_size"]) == 256
    ]
    if not e1:
        return

    optimizers = [o for o in ["sgd", "adam", "muon"] if any(s["optimizer"] == o for s in e1)]
    # Pick a representative intermediate M (closest to 2^8 = 256 or median M available)
    avail_ms = sorted({int(s["num_tasks"]) for s in e1})
    target_m = min(avail_ms, key=lambda m: abs(math.log2(m) - 8.0))

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.2))

    # Panel A: Phase portrait (Delta_ridge^seen vs Delta_dMMSE^seen) at target_m (seed 0)
    ax = axes[0]
    for opt in optimizers:
        matches = [s for s in e1 if s["optimizer"] == opt and int(s["num_tasks"]) == target_m and int(s["seed"]) == 0]
        if not matches:
            continue
        hist = load_metrics_history(Path(matches[0]["_run_dir"]))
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
    ax.legend(frameon=False)

    # Panel B: d_rel vs strictly decreasing train_loss (speed-normalized curve)
    ax = axes[1]
    for opt in optimizers:
        matches = [s for s in e1 if s["optimizer"] == opt and int(s["num_tasks"]) == target_m and int(s["seed"]) == 0]
        if not matches:
            continue
        hist = load_metrics_history(Path(matches[0]["_run_dir"]))
        pts = [(h["train_loss"], h["seen_d_rel"]) for h in hist if "seen_d_rel" in h and h["step"] > 0]
        if not pts:
            continue
        xs, ys = zip(*pts)
        ax.plot(xs, ys, color=OPT_COLORS[opt], marker=OPT_MARKERS[opt], markersize=3, label=OPT_LABELS[opt])
    ax.invert_xaxis()
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlabel("Training loss (decreasing left to right)")
    ax.set_ylabel(r"Relative distance $d_{\mathrm{rel}}$")
    ax.set_title(rf"(B) $d_{{\mathrm{{rel}}}}$ vs train loss ($M={target_m}$)")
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
    ax.legend(frameon=False)

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"fig2_q1_speed_controls.{ext}", bbox_inches="tight")
    plt.close(fig)


def plot_q2_ood(ood_records: list[dict], out_dir: Path) -> None:
    """Figure 3: Q2 OOD probes (query scale, input scale, skewed cov vs ID Delta_ridge)."""
    if not ood_records:
        return
    _setup_style()
    optimizers = [o for o in ["sgd", "adam", "muon"] if any(r["optimizer"] == o for r in ood_records)]

    # Identify final checkpoint per (optimizer, seed)
    final_by_os: dict[tuple[str, int], dict] = {}
    for r in ood_records:
        key = (r["optimizer"], int(r["seed"]))
        if key not in final_by_os or r["step"] > final_by_os[key]["step"]:
            final_by_os[key] = r

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.2))

    # Panel A: Query scaling (final checkpoints, scale-normalized last-query Delta_ridge)
    ax = axes[0]
    for opt in optimizers:
        by_scale: dict[float, list[float]] = defaultdict(list)
        for (o, _), rec in final_by_os.items():
            if o != opt:
                continue
            for p in rec["probes"].values():
                if p["shift_type"] == "query_scale" and abs(p["noise_var"] - 0.25) < 1e-6:
                    by_scale[p["shift_param"]].append(p["delta_ridge_last_scaled"])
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
    ax.set_ylabel(r"Scale-norm. $\Delta_{\mathrm{ridge}}$ on $x_K$")
    ax.set_title("(A) Query scaling ($M=\\infty$, final)")
    ax.legend(frameon=False)

    # Panel B: Input scaling (final checkpoints, scale-normalized all-prefix Delta_ridge)
    ax = axes[1]
    for opt in optimizers:
        by_scale = defaultdict(list)
        for (o, _), rec in final_by_os.items():
            if o != opt:
                continue
            for p in rec["probes"].values():
                if p["shift_type"] == "input_scale" and abs(p["noise_var"] - 0.25) < 1e-6:
                    by_scale[p["shift_param"]].append(p["delta_ridge_all_scaled"])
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
    ax.set_ylabel(r"Scale-norm. $\Delta_{\mathrm{ridge}}$")
    ax.set_title("(B) All-input scaling ($M=\\infty$, final)")
    ax.legend(frameon=False)

    # Panel C: Skewed covariance OOD error vs ID Delta_ridge across training checkpoints
    ax = axes[2]
    for opt in optimizers:
        by_seed: dict[int, list[tuple[float, float]]] = defaultdict(list)
        for rec in ood_records:
            if rec["optimizer"] != opt or rec["step"] == 0:
                continue
            skew = rec["probes"].get("skewed_cov_p2_nv0.25")
            if skew is not None:
                by_seed[int(rec["seed"])].append((rec["id_delta_ridge"], skew["delta_ridge_all"]))
        for idx, (seed, pts) in enumerate(sorted(by_seed.items())):
            pts.sort(key=lambda t: -t[0])
            xs, ys = zip(*pts)
            ax.plot(
                xs,
                ys,
                color=OPT_COLORS[opt],
                marker=OPT_MARKERS[opt],
                markersize=3.5,
                alpha=0.85 if idx == 0 else 0.45,
                label=OPT_LABELS[opt] if idx == 0 else None,
            )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.invert_xaxis()
    ax.set_xlabel(r"In-distribution $\Delta_{\mathrm{ridge}}$ (better $\to$)")
    ax.set_ylabel(r"Skewed-covariance $\Delta_{\mathrm{ridge}}$")
    ax.set_title("(C) Skewed covariance at matched ID loss")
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

    # Use final checkpoint per (optimizer, seed)
    final_by_os: dict[tuple[str, int], dict] = {}
    for r in diag_records:
        key = (r["optimizer"], int(r["seed"]))
        if key not in final_by_os or r["step"] > final_by_os[key]["step"]:
            final_by_os[key] = r

    optimizers = [o for o in ["sgd", "adam", "muon"] if any(k[0] == o for k in final_by_os)]
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.0))

    # Panel A: Layer-wise hidden-state effective rank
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
    ax.legend(frameon=False)

    # Panel B: Mean weight stable rank and spectral norm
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

    # Panel C: Per-head contribution asymmetry across layers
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
    """Write a concise, machine-generated results report with seed-spread checks."""
    lines = ["# CS 182 In-Context Regression Optimizer Study — Results Summary", ""]
    lines.append("## Q1: Task-Diversity Thresholds ($M^*$ and $M_{1/2}$)")
    lines.append("")
    lines.append("| Optimizer | $\\log_2 M^*$ (mean [min, max]) | $\\log_2 M_{1/2}$ (mean [min, max]) |")
    lines.append("|---|---:|---:|")

    def _fmt(mean_v: float | None, min_v: float | None, max_v: float | None) -> str:
        if mean_v is None:
            return "n/a"
        return f"{mean_v:.2f} [{min_v:.2f}, {max_v:.2f}]"

    for opt, info in thresholds.items():
        ms = _fmt(info["log2_m_star_mean"], info["log2_m_star_min"], info["log2_m_star_max"])
        mh = _fmt(info["log2_m_half_mean"], info["log2_m_half_min"], info["log2_m_half_max"])
        lines.append(f"| {OPT_LABELS.get(opt, opt)} | {ms} | {mh} |")

    # Pairwise non-overlapping seed spread test
    opts = list(thresholds.keys())
    if len(opts) >= 2:
        lines.append("")
        lines.append("### Exploratory Seed-Spread Separation Check")
        for metric_key, label in [("log2_m_star", "M*"), ("log2_m_half", "M_{1/2}")]:
            for i in range(len(opts)):
                for j in range(i + 1, len(opts)):
                    a, b = opts[i], opts[j]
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
        lines.extend(["", "## Q2: Out-of-Distribution Probes ($M=\\infty$, Final Checkpoints)", ""])
        final_by_os: dict[tuple[str, int], dict] = {}
        for r in ood_records:
            k = (r["optimizer"], int(r["seed"]))
            if k not in final_by_os or r["step"] > final_by_os[k]["step"]:
                final_by_os[k] = r
        lines.append("| Optimizer | ID $\\Delta_{\\mathrm{ridge}}$ | Skewed Cov ($1/i^2$) | Query Scale 16x (scaled) | Input Scale 3x (scaled) |")
        lines.append("|---|---:|---:|---:|---:|")
        for opt in sorted({k[0] for k in final_by_os}):
            recs = [v for (o, _), v in final_by_os.items() if o == opt]
            id_v = np.mean([r["id_delta_ridge"] for r in recs])
            sk_v = np.mean([r["probes"]["skewed_cov_p2_nv0.25"]["delta_ridge_all"] for r in recs])
            qs_v = np.mean([r["probes"]["query_scale_16_nv0.25"]["delta_ridge_last_scaled"] for r in recs])
            is_v = np.mean([r["probes"]["input_scale_3_nv0.25"]["delta_ridge_all_scaled"] for r in recs])
            lines.append(f"| {OPT_LABELS.get(opt, opt)} | {id_v:.4e} | {sk_v:.4e} | {qs_v:.4e} | {is_v:.4e} |")

    if diag_records:
        lines.extend(["", "## Bonus Mechanistic Probes ($M=\\infty$, Final Checkpoints)", ""])
        final_by_os = {}
        for r in diag_records:
            k = (r["optimizer"], int(r["seed"]))
            if k not in final_by_os or r["step"] > final_by_os[k]["step"]:
                final_by_os[k] = r
        lines.append("| Optimizer | Mean Hidden eRank | Mean Weight Stable Rank | Mean Spec Norm | Readout Cap | Mean Head Asymmetry |")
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


def generate_all_outputs(exp_dir: Path) -> dict:
    """Load experiment outputs, generate all 4 figures, thresholds.json, and report.md."""
    runs_dir = exp_dir / "runs"
    plots_dir = exp_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    summaries = load_all_summaries(runs_dir)
    thresholds = compute_thresholds_by_optimizer_and_seed(summaries)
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
    args = parser.parse_args()
    thresholds = generate_all_outputs(Path(args.exp_dir))
    print(json.dumps(thresholds, indent=2))


if __name__ == "__main__":
    main()
