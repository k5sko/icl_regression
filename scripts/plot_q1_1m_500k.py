#!/usr/bin/env python3
"""Fetch clean E1 run summaries from W&B (SGD 0.01, Adam 1e-3, Muon 1e-3) and render clean M_{1/2} & M* (1M - 500K) plots."""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

from icl_opt.plotting import OPT_COLORS, OPT_LABELS, OPT_MARKERS, _setup_style

CLEAN_LRS = {"sgd": 0.01, "adam": 0.001, "muon": 0.001}


def fetch_e1_summaries_from_wandb(
    entity: str,
    project: str,
    cache_path: Path,
    muon_lr: float = 0.001,
    muon_aux_lr: float | None = None,
) -> list[dict]:
    """Pull completed E1 run summaries from W&B, filtering to clean tuned LRs."""
    import wandb

    clean_lrs = {"sgd": 0.01, "adam": 0.001, "muon": float(muon_lr)}
    api = wandb.Api()
    print(f"Fetching E1 run summaries from {entity}/{project} (target LRs={clean_lrs}, muon_aux_lr={muon_aux_lr}) ...", flush=True)
    runs = api.runs(f"{entity}/{project}", per_page=200)

    dedup: dict[tuple[str, int, int, int], tuple[str, dict]] = {}
    skipped_other_lr = 0
    for run in runs:
        name = run.name or ""
        if not name.startswith("e1_"):
            continue
        summ = dict(run.summary)
        if summ.get("status") != "completed":
            continue
        opt = summ.get("optimizer") or run.config.get("optim", {}).get("name")
        lr = summ.get("lr") if summ.get("lr") is not None else run.config.get("optim", {}).get("lr")
        if opt not in clean_lrs or lr is None:
            continue
        if abs(float(lr) - clean_lrs[opt]) > 1e-6:
            skipped_other_lr += 1
            continue
        if opt == "muon" and muon_aux_lr is not None:
            aux_lr = summ.get("aux_lr") if summ.get("aux_lr") is not None else run.config.get("optim", {}).get("aux_lr")
            if aux_lr is None or abs(float(aux_lr) - float(muon_aux_lr)) > 1e-6:
                skipped_other_lr += 1
                continue

        num_tasks = summ.get("num_tasks")
        if num_tasks is None:
            num_tasks = run.config.get("task", {}).get("num_tasks")
        if num_tasks is None:
            continue  # skip M=inf for finite-M grid curves

        batch_size = int(summ.get("batch_size") or run.config.get("batch_size") or 256)
        if batch_size != 256:
            continue

        seed = int(summ.get("seed") if summ.get("seed") is not None else run.config.get("seed", 0))
        total_steps = int(summ.get("total_steps") or run.config.get("total_steps") or 0)
        rec = {
            "run_id": summ.get("run_id", name),
            "optimizer": opt,
            "lr": float(lr),
            "seed": seed,
            "num_tasks": int(num_tasks),
            "batch_size": batch_size,
            "total_steps": total_steps,
            "final_new_delta_ridge": summ.get("final_new_delta_ridge"),
            "mid_new_delta_ridge": summ.get("mid_new_delta_ridge"),
            "final_seen_d_rel": summ.get("final_seen_d_rel"),
            "mid_seen_d_rel": summ.get("mid_seen_d_rel"),
            "final_seen_delta_ridge": summ.get("final_seen_delta_ridge"),
            "mid_seen_delta_ridge": summ.get("mid_seen_delta_ridge"),
            "final_seen_delta_dmmse": summ.get("final_seen_delta_dmmse"),
            "mid_seen_delta_dmmse": summ.get("mid_seen_delta_dmmse"),
            "min_new_delta_ridge": summ.get("min_new_delta_ridge"),
        }
        key = (opt, seed, int(num_tasks), total_steps)
        created = str(getattr(run, "created_at", ""))
        if key not in dedup or created > dedup[key][0]:
            dedup[key] = (created, rec)

    records = [v[1] for v in dedup.values()]
    records.sort(key=lambda r: (r["optimizer"], r["seed"], r["num_tasks"], r["total_steps"]))
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(records, indent=2), encoding="utf-8")
    print(
        f"Cached {len(records)} clean E1 runs -> {cache_path} "
        f"(excluded {skipped_other_lr} runs with non-target LR/aux_lr)",
        flush=True,
    )
    return records


def _fmt_symlog_tick(val: float, _pos: int) -> str:
    if abs(val) < 1e-12:
        return "0"
    sign = "+" if val > 0 else "−"
    av = abs(val)
    if av >= 0.099:
        return f"{sign}{av:g}"
    exp = int(round(math.log10(av)))
    if abs(av - 10**exp) / (10**exp) < 1e-2:
        return rf"${sign}10^{{{exp}}}$"
    return f"{sign}{av:g}"


def plot_mhalf_and_mstar_1m_500k(
    records: list[dict],
    thresholds: dict[str, dict],
    out_dir: Path,
) -> None:
    """Clean 2-panel Q1 figure: (A) d_rel at 500K (M_{1/2}) and (B) Delta_ridge^new: 1M - 500K (M*)."""
    if not records:
        raise SystemExit("No E1 run summaries available to plot.")

    _setup_style()
    optimizers = [o for o in ["sgd", "adam", "muon"] if any(r["optimizer"] == o for r in records)]

    # Build lookup tables:
    # - 500K seen_d_rel: prefer 1M run's mid_seen_d_rel if both exist, else 500K run's final_seen_d_rel
    # - 1M - 500K new_delta_ridge: only from 1M runs (total_steps >= 900_000) with both mid and final
    drel_500k: dict[tuple[str, int], dict[int, float]] = defaultdict(dict)
    diff_1m_500k: dict[tuple[str, int], dict[int, float]] = defaultdict(dict)

    # Sort so 1M runs overwrite 500K runs if both exist for the same (opt, seed, M)
    for r in sorted(records, key=lambda x: int(x["total_steps"])):
        opt = r["optimizer"]
        seed = int(r["seed"])
        m = int(r["num_tasks"])
        steps = int(r["total_steps"])

        if steps >= 900_000:
            if r.get("mid_seen_d_rel") is not None and not math.isnan(float(r["mid_seen_d_rel"])):
                drel_500k[(opt, seed)][m] = float(r["mid_seen_d_rel"])
            if r.get("final_new_delta_ridge") is not None and r.get("mid_new_delta_ridge") is not None:
                v1m = float(r["final_new_delta_ridge"])
                v500 = float(r["mid_new_delta_ridge"])
                if not (math.isnan(v1m) or math.isnan(v500)):
                    diff_1m_500k[(opt, seed)][m] = v1m - v500
        elif steps >= 400_000:
            if m not in drel_500k[(opt, seed)] and r.get("final_seen_d_rel") is not None:
                val = float(r["final_seen_d_rel"])
                if not math.isnan(val):
                    drel_500k[(opt, seed)][m] = val

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.7))

    # =========================================================================
    # Panel (A): d_rel at 500K steps vs pool size log2(M)  [M_{1/2}]
    # =========================================================================
    ax = axes[0]
    for opt in optimizers:
        color = OPT_COLORS[opt]
        by_m: dict[int, list[float]] = defaultdict(list)
        for (o, _), m_map in drel_500k.items():
            if o != opt:
                continue
            for m, val in m_map.items():
                by_m[m].append(val)
        if not by_m:
            continue
        ms = sorted(by_m)
        xs = [math.log2(m) for m in ms]
        means = [float(np.mean(by_m[m])) for m in ms]
        lows = [float(np.min(by_m[m])) for m in ms]
        highs = [float(np.max(by_m[m])) for m in ms]

        # Soft min-max seed band
        if any(len(by_m[m]) > 1 for m in ms):
            ax.fill_between(xs, lows, highs, color=color, alpha=0.14, zorder=2)

        # Individual seed points (subtle)
        for x_val, m in zip(xs, ms):
            if len(by_m[m]) > 1:
                ax.scatter(
                    [x_val] * len(by_m[m]),
                    by_m[m],
                    color=color,
                    s=14,
                    alpha=0.28,
                    edgecolors="none",
                    zorder=3,
                )

        ax.plot(
            xs,
            means,
            color=color,
            marker=OPT_MARKERS[opt],
            markersize=5.2,
            linewidth=2.2,
            markeredgecolor="white",
            markeredgewidth=0.5,
            label=OPT_LABELS[opt],
            zorder=4,
        )

        # Vertical guide from M_{1/2} crossing down to x-axis
        mh = thresholds.get(opt, {}).get("log2_m_half_500k_mean")
        if mh is not None:
            mh = float(mh)
            ax.plot([mh, mh], [-0.03, 0.50], color=color, linestyle=":", linewidth=1.35, alpha=0.75, zorder=1)
            ax.scatter([mh], [-0.03], color=color, marker="^", s=46, clip_on=False, zorder=5)

    ax.axhline(0.5, color="#555555", linestyle="--", linewidth=1.1, alpha=0.85, zorder=1)
    ax.text(2.15, 0.525, r"$d_{\mathrm{rel}} = 0.5$ ($M_{1/2}$)", fontsize=8.3, color="#444444")
    ax.text(2.15, 0.89, "Memorization\n(dMMSE)", fontsize=8.0, color="#666666", va="top")
    ax.text(14.8, 0.08, "Generalization\n(Ridge)", fontsize=8.0, color="#666666", ha="right", va="bottom")

    # Compact summary callout box for M_{1/2}
    mh_lines = []
    for opt in optimizers:
        info = thresholds.get(opt, {})
        vals = [
            float(v["log2_m_half"])
            for v in info.get("m_half_500k_per_seed", {}).values()
            if v.get("log2_m_half") is not None
        ]
        if vals:
            mh_lines.append(f"{OPT_LABELS[opt]}: {np.mean(vals):.2f} ± {np.std(vals, ddof=1):.2f}")
    if mh_lines:
        ax.text(
            0.97,
            0.95,
            r"$\log_2 M_{1/2}$ (5 seeds)" + "\n" + "\n".join(mh_lines),
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=8.0,
            bbox={"boxstyle": "round,pad=0.38", "facecolor": "white", "edgecolor": "#dddddd", "alpha": 0.92},
        )

    ax.set_xlim(1.6, 15.4)
    ax.set_ylim(-0.04, 1.05)
    ax.set_xticks([2, 4, 6, 8, 10, 12, 14])
    ax.set_xlabel(r"Task pool size $\log_2 M$")
    ax.set_ylabel(r"Seen-task $d_{\mathrm{rel}}$ at 500K steps")
    ax.set_title(r"(A) $M_{1/2}$: Muon stays dMMSE-like to higher $M$")

    # =========================================================================
    # Panel (B): Delta_ridge^new (1M - 500K) vs pool size log2(M)  [M*]
    # =========================================================================
    ax = axes[1]
    all_diffs: list[float] = []

    for opt in optimizers:
        color = OPT_COLORS[opt]
        by_m = defaultdict(list)
        for (o, _), m_map in diff_1m_500k.items():
            if o != opt:
                continue
            for m, val in m_map.items():
                by_m[m].append(val)
        if not by_m:
            continue
        ms = sorted(by_m)
        xs = [math.log2(m) for m in ms]
        means = [float(np.mean(by_m[m])) for m in ms]
        lows = [float(np.min(by_m[m])) for m in ms]
        highs = [float(np.max(by_m[m])) for m in ms]
        all_diffs.extend(lows + highs)

        if any(len(by_m[m]) > 1 for m in ms):
            ax.fill_between(xs, lows, highs, color=color, alpha=0.14, zorder=2)

        for x_val, m in zip(xs, ms):
            if len(by_m[m]) > 1:
                ax.scatter(
                    [x_val] * len(by_m[m]),
                    by_m[m],
                    color=color,
                    s=16,
                    alpha=0.32,
                    edgecolors="none",
                    zorder=3,
                )

        ax.plot(
            xs,
            means,
            color=color,
            marker=OPT_MARKERS[opt],
            markersize=5.4,
            linewidth=2.2,
            markeredgecolor="white",
            markeredgewidth=0.5,
            label=OPT_LABELS[opt],
            zorder=4,
        )

    # Choose clean symlog scaling based on actual data range
    max_abs = max((abs(v) for v in all_diffs), default=0.05)
    linthresh = 1e-3
    ax.set_yscale("symlog", linthresh=linthresh, linscale=0.65)
    y_bound = max(0.03, min(0.15, max_abs * 1.6))
    ax.set_ylim(-y_bound, y_bound)

    # Subtle shading for + (overfitting/forgetting) vs - (ridge improvement)
    ax.axhspan(0, y_bound, color="#d95f02", alpha=0.035, zorder=0)
    ax.axhspan(-y_bound, 0, color="#1b9e77", alpha=0.035, zorder=0)
    ax.axhline(0.0, color="#444444", linestyle="--", linewidth=1.15, alpha=0.9, zorder=1)

    # Vertical guide lines at M* (from 0 down to bottom spine)
    y_bot = -y_bound
    for opt in optimizers:
        ms_mean = thresholds.get(opt, {}).get("log2_m_star_mean")
        if ms_mean is not None:
            ms_mean = float(ms_mean)
            color = OPT_COLORS[opt]
            ax.plot([ms_mean, ms_mean], [y_bot, 0.0], color=color, linestyle=":", linewidth=1.35, alpha=0.75, zorder=1)
            ax.scatter([ms_mean], [y_bot], color=color, marker="^", s=46, clip_on=False, zorder=5)

    # Clean y ticks (no unlabeled clutter)
    tick_candidates = [-0.1, -0.01, -0.001, 0.0, 0.001, 0.01, 0.1]
    yticks = [t for t in tick_candidates if abs(t) <= y_bound * 1.01]
    ax.set_yticks(yticks)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(_fmt_symlog_tick))
    ax.minorticks_off()

    # Clear sign explanations in corners
    ax.text(
        9.1,
        y_bound * 0.72,
        "1M worse than 500K\n(transient ridge / memorization)",
        fontsize=7.8,
        color="#8a4500",
        va="top",
    )
    ax.text(
        9.1,
        -y_bound * 0.72,
        "1M better than 500K\n(persistent ridge generalization)",
        fontsize=7.8,
        color="#11664d",
        va="bottom",
    )

    # Compact summary callout box for M*
    ms_lines = []
    for opt in optimizers:
        info = thresholds.get(opt, {})
        per_seed = info.get("m_star_per_seed", {})
        vals = [float(v["log2_m_star"]) for v in per_seed.values() if v.get("log2_m_star") is not None]
        n_above = sum(1 for v in per_seed.values() if v.get("status") == "above_grid_max")
        if vals:
            sd = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            suf = f" (+{n_above} censored)" if n_above else ""
            ms_lines.append(f"{OPT_LABELS[opt]}: {np.mean(vals):.2f} ± {sd:.2f}{suf}")
    if ms_lines:
        ax.text(
            0.97,
            0.95,
            r"$\log_2 M^*$ (1M vs 500K)" + "\n" + "\n".join(ms_lines),
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=8.0,
            bbox={"boxstyle": "round,pad=0.38", "facecolor": "white", "edgecolor": "#dddddd", "alpha": 0.92},
        )

    ax.set_xlim(8.75, 15.35)
    ax.set_xticks([9, 10, 11, 12, 13, 14, 15])
    ax.set_xlabel(r"Task pool size $\log_2 M$")
    ax.set_ylabel(r"$\Delta_{\mathrm{ridge}}^{\mathrm{new}}(1\mathrm{M}) - \Delta_{\mathrm{ridge}}^{\mathrm{new}}(500\mathrm{K})$")
    ax.set_title(r"(B) $M^*$: Muon crosses $\sim 4$ doublings later (1M $-$ 500K)")

    # Single shared legend at top
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 1.03),
            ncol=len(handles),
            frameon=False,
            fontsize=9.8,
        )

    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"fig1_q1_1m_500k.{ext}", bbox_inches="tight", dpi=220)
    plt.close(fig)
    print(f"Saved clean 1M-500K plot -> {out_dir / 'fig1_q1_1m_500k.png'}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch clean E1 summaries from W&B and plot M_{1/2} & M* (1M - 500K).")
    parser.add_argument("--refresh", action="store_true", help="Re-fetch E1 run summaries from W&B even if cached.")
    parser.add_argument("--entity", type=str, default="cs182-proj")
    parser.add_argument("--project", type=str, default="icl_regression")
    parser.add_argument("--cache", type=str, default="results/merged/e1_summaries.json")
    parser.add_argument("--thresholds", type=str, default="results/merged/thresholds.json")
    parser.add_argument("--out-dir", type=str, default="results/merged/plots")
    parser.add_argument("--muon-lr", type=float, default=0.001, help="Muon LR to filter when fetching from W&B.")
    parser.add_argument("--muon-aux-lr", type=float, default=None, help="Optional Muon aux_lr to filter when fetching from W&B.")
    args = parser.parse_args()

    cache_path = Path(args.cache)
    if args.refresh or not cache_path.exists():
        records = fetch_e1_summaries_from_wandb(
            args.entity,
            args.project,
            cache_path,
            muon_lr=args.muon_lr,
            muon_aux_lr=args.muon_aux_lr,
        )
    else:
        records = json.loads(cache_path.read_text(encoding="utf-8"))

    thresh_path = Path(args.thresholds)
    thresholds = json.loads(thresh_path.read_text(encoding="utf-8")) if thresh_path.exists() else {}

    plot_mhalf_and_mstar_1m_500k(records, thresholds, Path(args.out_dir))


if __name__ == "__main__":
    main()
