"""Recreate E2 (OOD probes) locally for every finished M=inf run, all seeds.

Pipeline Stage 4 (icl_opt.eval_ood) only sees checkpoints on the training machine.
This script pulls the M=inf model artifacts from W&B, runs the same evaluation, and
writes both the pipeline's own outputs and seed-spread tables/figures.

Run from the repo root with the venv active (needs `wandb login`):
    python scripts/run_e2.py                       # discover, download, evaluate all seeds
    python scripts/run_e2.py --optimizers adam muon --seeds 0 1 2
    python scripts/run_e2.py --no-download         # re-evaluate what's already in e2/runs/

Outputs in --out (default e2/):
    ood_results.json        every checkpoint x every probe (pipeline Stage 4 format)
    plots/fig3_q2_ood.*     the pipeline's own E2 figure (plotting.plot_q2_ood)
    e2_final.csv            final checkpoint, one row per optimizer x seed x probe
    e2_seed_spread.csv      final checkpoint: mean/min/max across seeds + whether the
                            Adam-vs-Muon gap exceeds the seed spread (ranges don't overlap)
    e2_trajectory.csv       every checkpoint: ID Delta_ridge + each probe's error
    fig_e2_all_seeds.*      final checkpoints with seed range, and error vs ID Delta_ridge per seed
"""

from __future__ import annotations

import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from icl_opt.eval_ood import evaluate_runs_ood  # noqa: E402
from icl_opt.plotting import plot_q2_ood  # noqa: E402

PATH = "cs182-proj/icl_regression"
NAME_RE = re.compile(r"^e1_(sgd|adam|muon)_M_inf_bs256_500k_s(\d+)$")
COLORS = {"sgd": "#7f7f7f", "adam": "#1f77b4", "muon": "#d62728"}
NV = "nv0.25"
QUERY = [1 / 16, 1 / 8, 1 / 4, 1 / 2, 1, 2, 4, 8, 16]
INPUT = [1 / 3, 1 / 2, 1, 2, 3]


def probe_key(shift: str, param: float) -> str:
    if shift == "skewed_cov":
        return f"skewed_cov_p{param:.2g}_{NV}"
    if shift == "id":
        return f"id_{NV}"
    return f"{shift}_{param:.5g}_{NV}"


def metric_for(name: str) -> str:
    # Query-scale probes shift only x_K, so they are read at the last position.
    return "rel_ridge_err_last" if name.startswith("query_scale") else "rel_ridge_err_all"


def discover(optimizers: list[str], seeds: list[int] | None) -> list[str]:
    import wandb

    api = wandb.Api(timeout=60)
    names = set()
    for r in api.runs(PATH, filters={"state": "finished"}, per_page=500):
        m = NAME_RE.match(r.name)
        if m and m.group(1) in optimizers and (seeds is None or int(m.group(2)) in seeds):
            names.add(r.name)
    return sorted(names, key=lambda n: (NAME_RE.match(n).group(1), int(NAME_RE.match(n).group(2))))


def download(run_names: list[str], runs_dir: Path) -> list[str]:
    import wandb

    api = wandb.Api(timeout=60)
    ok = []
    for rid in run_names:
        dest = runs_dir / rid / "checkpoints"
        if dest.exists() and any(dest.glob("step_*.pt")):
            print(f"[skip] {rid} already downloaded", flush=True)
            ok.append(rid)
            continue
        try:
            art = api.artifact(f"{PATH}/model-{rid}:latest")
            print(f"[download] {art.name} ({art.size / 1e6:.1f} MB)", flush=True)
            art.download(root=str(dest))
            ok.append(rid)
        except Exception as exc:  # a run with no uploaded checkpoints shouldn't stop the rest
            print(f"[warn] {rid}: no checkpoints downloaded ({exc})", flush=True)
    return ok


def final_by_run(records: list[dict]) -> dict[tuple[str, int], dict]:
    out: dict[tuple[str, int], dict] = {}
    for r in records:
        k = (r["optimizer"], int(r["seed"]))
        if k not in out or r["step"] > out[k]["step"]:
            out[k] = r
    return out


def write_tables(records: list[dict], out: Path) -> None:
    finals = final_by_run(records)
    names = [n for n in records[0]["probes"] if n.endswith(NV)]

    with (out / "e2_final.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["optimizer", "seed", "step", "id_delta_ridge", "probe", "shift_type", "shift_param", "error"])
        for (opt, seed), r in sorted(finals.items()):
            for n in names:
                p = r["probes"][n]
                w.writerow([opt, seed, r["step"], r["id_delta_ridge"], n, p["shift_type"], p["shift_param"],
                            p[metric_for(n)]])

    with (out / "e2_trajectory.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["optimizer", "seed", "step", "id_delta_ridge"] + names)
        for r in sorted(records, key=lambda r: (r["optimizer"], r["seed"], r["step"])):
            w.writerow([r["optimizer"], r["seed"], r["step"], r["id_delta_ridge"]]
                       + [r["probes"][n][metric_for(n)] for n in names])

    by = defaultdict(list)
    for (opt, _), r in finals.items():
        by[(opt, "id_delta_ridge")].append(r["id_delta_ridge"])
        for n in names:
            by[(opt, n)].append(r["probes"][n][metric_for(n)])
    opts = sorted({o for o, _ in finals})
    with (out / "e2_seed_spread.csv").open("w", newline="") as f:
        w = csv.writer(f)
        header = ["quantity"]
        for o in opts:
            header += [f"{o}_n", f"{o}_mean", f"{o}_min", f"{o}_max"]
        header += ["adam_muon_ranges_separate"]
        w.writerow(header)
        for q in ["id_delta_ridge"] + names:
            row = [q]
            for o in opts:
                v = by[(o, q)]
                row += [len(v), float(np.mean(v)), float(np.min(v)), float(np.max(v))]
            a, m = by.get(("adam", q)), by.get(("muon", q))
            sep = ""
            if a and m and len(a) > 1 and len(m) > 1:
                sep = str(max(a) < min(m) or max(m) < min(a))
            w.writerow(row + [sep])


def plot(records: list[dict], out: Path) -> None:
    finals = final_by_run(records)
    opts = [o for o in ["sgd", "adam", "muon"] if any(k[0] == o for k in finals)]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))

    def final_curve(ax, shift, params, title, xlabel):
        for o in opts:
            vals = np.array([[r["probes"][probe_key(shift, p)][metric_for(probe_key(shift, p))] for p in params]
                             for (oo, _), r in finals.items() if oo == o])
            n = len(vals)
            ax.plot(params, vals.mean(0), marker="o", color=COLORS[o], label=f"{o} (n={n} seeds)")
            if n > 1:
                ax.fill_between(params, vals.min(0), vals.max(0), color=COLORS[o], alpha=0.18)
        ax.set_xscale("log", base=2); ax.set_yscale("log")
        ax.set_xlabel(xlabel); ax.set_ylabel("sq. gap to ridge / E[ridge²]")
        ax.set_title(title); ax.legend(frameon=False, fontsize=8)

    final_curve(axes[0, 0], "query_scale", QUERY, "query scaling: final checkpoint", "query scale c (x_K only)")
    final_curve(axes[0, 1], "input_scale", INPUT, "input scaling: final checkpoint", "input scale c (all x)")

    ax = axes[0, 2]
    for i, o in enumerate(opts):
        for j, (key, lab) in enumerate([(probe_key("id", 1), "in-dist."), (probe_key("skewed_cov", 2.0), "skewed cov")]):
            v = [r["probes"][key]["rel_ridge_err_all"] for (oo, _), r in finals.items() if oo == o]
            x = i + (j - 0.5) * 0.35
            ax.bar(x, np.mean(v), 0.33, color=COLORS[o], alpha=0.45 if j == 0 else 0.9,
                   label=lab if i == len(opts) - 1 else None)
            ax.scatter(np.full(len(v), x), v, color="k", s=10, zorder=3)
    ax.set_xticks(range(len(opts))); ax.set_xticklabels(opts); ax.set_yscale("log")
    ax.set_ylabel("sq. gap to ridge / E[ridge²]")
    ax.set_title("in-distribution vs skewed cov (dots = seeds)"); ax.legend(frameon=False, fontsize=8)

    traj = [("query ×16", probe_key("query_scale", 16.0)), ("inputs ×3", probe_key("input_scale", 3.0)),
            ("skewed cov", probe_key("skewed_cov", 2.0))]
    for ax, (title, key) in zip(axes[1], traj):
        for o in opts:
            seeds = sorted({int(r["seed"]) for r in records if r["optimizer"] == o})
            for k, s in enumerate(seeds):
                pts = sorted(((r["step"], r["id_delta_ridge"], r["probes"][key][metric_for(key)])
                              for r in records if r["optimizer"] == o and int(r["seed"]) == s and r["step"] > 0))
                if pts:
                    ax.plot([p[1] for p in pts], [p[2] for p in pts], color=COLORS[o], lw=1.2, alpha=0.75,
                            marker=".", ms=3, label=o if k == 0 else None)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.invert_xaxis()
        ax.set_xlabel("in-distribution Δ_ridge (training →)"); ax.set_ylabel("sq. gap to ridge / E[ridge²]")
        ax.set_title(f"{title} vs ID Δ_ridge, one line per seed"); ax.legend(frameon=False, fontsize=8)

    fig.suptitle("E2 OOD probes, M = ∞, all seeds (EMA weights, σ² = 0.25). Shaded = min–max across seeds")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"fig_e2_all_seeds.{ext}", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="e2")
    ap.add_argument("--optimizers", nargs="+", default=["sgd", "adam", "muon"])
    ap.add_argument("--seeds", nargs="+", type=int, default=None, help="Default: every finished seed")
    ap.add_argument("--no-download", action="store_true")
    ap.add_argument("--n-eval", type=int, default=2048)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    out = Path(args.out)
    runs_dir = out / "runs"  # git-ignored
    (out / "plots").mkdir(parents=True, exist_ok=True)

    if args.no_download:
        names = sorted(p.name for p in runs_dir.glob("e1_*_M_inf_*") if NAME_RE.match(p.name)
                       and NAME_RE.match(p.name).group(1) in args.optimizers
                       and (args.seeds is None or int(NAME_RE.match(p.name).group(2)) in args.seeds))
    else:
        names = discover(args.optimizers, args.seeds)
        print(f"Found {len(names)} finished M=inf runs: {names}", flush=True)
        names = download(names, runs_dir)

    run_dirs = [runs_dir / n for n in names if (runs_dir / n / "checkpoints").exists()]
    print(f"Evaluating {len(run_dirs)} runs (~22 checkpoints each)...", flush=True)
    records = evaluate_runs_ood(run_dirs, out / "ood_results.json", device_str=args.device, n_eval=args.n_eval)
    write_tables(records, out)
    plot(records, out)
    plot_q2_ood(records, out / "plots")
    print(f"Done: {len(records)} checkpoints. Wrote {out}/ood_results.json, e2_final.csv, e2_seed_spread.csv, "
          f"e2_trajectory.csv, fig_e2_all_seeds.png, plots/fig3_q2_ood.png", flush=True)


if __name__ == "__main__":
    main()
