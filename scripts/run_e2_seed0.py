"""Run E2 (OOD probes) on the finished seed-0 M=inf runs.

Usage (from the repo root, with `wandb login` done once):
    uv run python scripts/run_e2_seed0.py --download --out e2_seed0
or, if the checkpoints are already on disk laid out as <runs-dir>/<run_id>/checkpoints/step_*.pt:
    uv run python scripts/run_e2_seed0.py --runs-dir path/to/runs --out e2_seed0

Outputs in --out:
    ood_results.json   every checkpoint x every probe (same format as pipeline stage 4)
    e2_final.csv       final (500K) checkpoint, one row per optimizer x probe
    e2_trajectory.csv  every checkpoint, ID Delta_ridge + each probe's relative error
    fig_e2_seed0.png/.pdf
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from icl_opt.eval_ood import evaluate_runs_ood  # noqa: E402

RUN_IDS = [
    "e1_sgd_M_inf_bs256_500k_s0",
    "e1_adam_M_inf_bs256_500k_s0",
    "e1_muon_M_inf_bs256_500k_s0",
]
COLORS = {"sgd": "#7f7f7f", "adam": "#1f77b4", "muon": "#d62728"}
NV = "nv0.25"


def download(runs_dir: Path, entity: str, project: str) -> None:
    import wandb

    api = wandb.Api()
    for rid in RUN_IDS:
        dest = runs_dir / rid / "checkpoints"
        if dest.exists() and any(dest.glob("step_*.pt")):
            print(f"[skip] {rid} already downloaded")
            continue
        art = api.artifact(f"{entity}/{project}/model-{rid}:latest")
        print(f"[download] {art.name} ({art.size / 1e6:.1f} MB)")
        art.download(root=str(dest))


def probe_key(shift: str, param: float) -> str:
    if shift == "skewed_cov":
        return f"skewed_cov_p{param:.2g}_{NV}"
    return f"{shift}_{param:.5g}_{NV}"


def write_tables(records: list[dict], out: Path) -> None:
    final: dict[str, dict] = {}
    for r in records:
        if r["optimizer"] not in final or r["step"] > final[r["optimizer"]]["step"]:
            final[r["optimizer"]] = r

    with (out / "e2_final.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["optimizer", "step", "id_delta_ridge", "probe", "shift_type", "shift_param",
                    "rel_ridge_err_all", "rel_ridge_err_last", "delta_ridge_all", "loss_all"])
        for opt, r in sorted(final.items()):
            for name, p in r["probes"].items():
                if not name.endswith(NV):
                    continue
                w.writerow([opt, r["step"], r["id_delta_ridge"], name, p["shift_type"], p["shift_param"],
                            p["rel_ridge_err_all"], p["rel_ridge_err_last"], p["delta_ridge_all"], p["loss_all"]])

    names = [n for n in records[0]["probes"] if n.endswith(NV)]
    with (out / "e2_trajectory.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["optimizer", "step", "id_delta_ridge"] + [f"{n}:rel_err" for n in names])
        for r in sorted(records, key=lambda r: (r["optimizer"], r["step"])):
            # query-scale probes use the last position (only x_K is shifted); others use all positions
            vals = [r["probes"][n]["rel_ridge_err_last" if n.startswith("query") else "rel_ridge_err_all"]
                    for n in names]
            w.writerow([r["optimizer"], r["step"], r["id_delta_ridge"]] + vals)


def plot(records: list[dict], out: Path) -> None:
    by_opt: dict[str, list[dict]] = {}
    for r in records:
        by_opt.setdefault(r["optimizer"], []).append(r)
    for v in by_opt.values():
        v.sort(key=lambda r: r["step"])

    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
    # Row 1: final checkpoint vs shift size
    panels = [("query_scale", [1/16, 1/8, 1/4, 1/2, 1, 2, 4, 8, 16], "rel_ridge_err_last", "Query scale c (x_K only)"),
              ("input_scale", [1/3, 1/2, 1, 2, 3], "rel_ridge_err_all", "Input scale c (all x)")]
    for ax, (shift, params, metric, xlabel) in zip(axes[0, :2], panels):
        for opt, recs in by_opt.items():
            fr = recs[-1]
            ys = [fr["probes"][probe_key(shift, p)][metric] for p in params]
            ax.plot(params, ys, marker="o", color=COLORS.get(opt), label=f"{opt} (step {fr['step']//1000}K)")
        ax.set_xscale("log", base=2); ax.set_yscale("log")
        ax.set_xlabel(xlabel); ax.set_ylabel("sq. gap to ridge / E[ridge²]"); ax.legend(frameon=False)
        ax.set_title(f"{shift}: final checkpoint")
    ax = axes[0, 2]
    opts = list(by_opt)
    vals = [by_opt[o][-1]["probes"][probe_key("skewed_cov", 2.0)]["rel_ridge_err_all"] for o in opts]
    idv = [by_opt[o][-1]["probes"][f"id_{NV}"]["rel_ridge_err_all"] for o in opts]
    xs = range(len(opts))
    ax.bar([x - 0.2 for x in xs], idv, 0.4, label="in-distribution", color="#bbbbbb")
    ax.bar([x + 0.2 for x in xs], vals, 0.4, label="skewed cov (1/i²)", color=[COLORS.get(o) for o in opts])
    ax.set_xticks(list(xs)); ax.set_xticklabels(opts); ax.set_yscale("log"); ax.legend(frameon=False)
    ax.set_ylabel("sq. gap to ridge / E[ridge²]"); ax.set_title("skewed covariance: final checkpoint")

    # Row 2: OOD error vs ID Delta_ridge over training (matched-ID-loss comparison, proposal Q2)
    traj = [("query_scale 16x", probe_key("query_scale", 16.0), "rel_ridge_err_last"),
            ("input_scale 3x", probe_key("input_scale", 3.0), "rel_ridge_err_all"),
            ("skewed cov", probe_key("skewed_cov", 2.0), "rel_ridge_err_all")]
    for ax, (title, key, metric) in zip(axes[1], traj):
        for opt, recs in by_opt.items():
            pts = [(r["id_delta_ridge"], r["probes"][key][metric]) for r in recs if r["step"] > 0]
            if pts:
                ax.plot(*zip(*pts), marker=".", color=COLORS.get(opt), label=opt)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.invert_xaxis()
        ax.set_xlabel("in-distribution Δ_ridge (training →)"); ax.set_ylabel("sq. gap to ridge / E[ridge²]")
        ax.set_title(f"{title} vs ID Δ_ridge through training"); ax.legend(frameon=False)

    fig.suptitle("E2 OOD probes, seed 0, M = ∞ (EMA weights, σ² = 0.25)")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"fig_e2_seed0.{ext}", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", default="e2_seed0/runs")
    ap.add_argument("--out", default="e2_seed0")
    ap.add_argument("--download", action="store_true", help="Fetch the 3 M=inf seed-0 artifacts from W&B first")
    ap.add_argument("--entity", default="cs182-proj")
    ap.add_argument("--project", default="icl_regression")
    ap.add_argument("--n-eval", type=int, default=2048)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    runs_dir, out = Path(args.runs_dir), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.download:
        download(runs_dir, args.entity, args.project)

    run_dirs = [runs_dir / rid for rid in RUN_IDS if (runs_dir / rid / "checkpoints").exists()]
    missing = [rid for rid in RUN_IDS if runs_dir / rid not in run_dirs]
    if missing:
        print(f"[warn] no checkpoints for: {missing}")
    records = evaluate_runs_ood(run_dirs, out / "ood_results.json", device_str=args.device, n_eval=args.n_eval)
    print(f"Evaluated {len(records)} checkpoints from {len(run_dirs)} runs")
    write_tables(records, out)
    plot(records, out)
    print(f"Wrote {out}/ood_results.json, e2_final.csv, e2_trajectory.csv, fig_e2_seed0.png")


if __name__ == "__main__":
    main()
