#!/usr/bin/env python3
"""Download/merge results-main (SGD+Muon) + results-adam_lr1e3 (clean Adam 1e-3) and render clean Q2 & mechanistic plots."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from icl_opt.plotting import (
    plot_mechanistic_diagnostics,
    plot_q1_threshold_summary,
    plot_q2_ood,
    write_markdown_report,
)


def download_artifacts(
    entity: str,
    project: str,
    main_dir: Path,
    adam_dir: Path,
    muon_dir: Path | None = None,
    muon_artifact: str = "results-muon_clean:latest",
) -> None:
    import wandb

    api = wandb.Api()
    targets = [
        ("results-main:latest", main_dir),
        ("results-adam_lr1e3:latest", adam_dir),
    ]
    if muon_dir is not None:
        targets.append((muon_artifact, muon_dir))
    for art_name, target_dir in targets:
        full = f"{entity}/{project}/{art_name}"
        print(f"Downloading {full} -> {target_dir} ...", flush=True)
        target_dir.mkdir(parents=True, exist_ok=True)
        api.artifact(full).download(root=str(target_dir))


def _load_json(path: Path, default):
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def merge_and_plot(
    main_dir: Path,
    adam_dir: Path,
    out_dir: Path,
    muon_dir: Path | None = None,
    query_traj_scale: float = 4.0,
    input_traj_scale: float = 3.0,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    plots_dir = out_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    use_clean_muon = muon_dir is not None and (muon_dir / "thresholds.json").exists()
    exclude_from_main = {"adam", "muon"} if use_clean_muon else {"adam"}

    # 1. Merge OOD records: SGD (+ Muon unless muon_dir given) from main, clean Adam from adam_dir
    main_ood = _load_json(main_dir / "ood_results.json", [])
    adam_ood = _load_json(adam_dir / "ood_results.json", [])
    muon_ood = _load_json(muon_dir / "ood_results.json", []) if use_clean_muon else []
    merged_ood = (
        [r for r in main_ood if r.get("optimizer") not in exclude_from_main]
        + [r for r in adam_ood if r.get("optimizer") == "adam"]
        + ([r for r in muon_ood if r.get("optimizer") == "muon"] if use_clean_muon else [])
    )
    (out_dir / "ood_results.json").write_text(json.dumps(merged_ood, indent=2), encoding="utf-8")

    # 2. Merge mechanistic diagnostics
    main_diag = _load_json(main_dir / "diagnostics_results.json", [])
    adam_diag = _load_json(adam_dir / "diagnostics_results.json", [])
    muon_diag = _load_json(muon_dir / "diagnostics_results.json", []) if use_clean_muon else []
    merged_diag = (
        [r for r in main_diag if r.get("optimizer") not in exclude_from_main]
        + [r for r in adam_diag if r.get("optimizer") == "adam"]
        + ([r for r in muon_diag if r.get("optimizer") == "muon"] if use_clean_muon else [])
    )
    (out_dir / "diagnostics_results.json").write_text(json.dumps(merged_diag, indent=2), encoding="utf-8")

    # 3. Merge thresholds.json, tuned_lrs.json, stage3_plan.json
    main_thresh = _load_json(main_dir / "thresholds.json", {})
    adam_thresh = _load_json(adam_dir / "thresholds.json", {})
    muon_thresh = _load_json(muon_dir / "thresholds.json", {}) if use_clean_muon else {}
    merged_thresh = {
        k: v for k, v in main_thresh.items() if k not in exclude_from_main and k != "_raventos_check_adam"
    }
    if "adam" in adam_thresh:
        merged_thresh["adam"] = adam_thresh["adam"]
    if "_raventos_check_adam" in adam_thresh:
        merged_thresh["_raventos_check_adam"] = adam_thresh["_raventos_check_adam"]
    if use_clean_muon and "muon" in muon_thresh:
        merged_thresh["muon"] = muon_thresh["muon"]
    (out_dir / "thresholds.json").write_text(json.dumps(merged_thresh, indent=2), encoding="utf-8")

    main_tuned = _load_json(main_dir / "tuned_lrs.json", {})
    adam_tuned = _load_json(adam_dir / "tuned_lrs.json", {})
    muon_tuned = _load_json(muon_dir / "tuned_lrs.json", {}) if use_clean_muon else {}
    merged_tuned = {k: v for k, v in main_tuned.items() if k not in exclude_from_main}
    if "adam" in adam_tuned:
        merged_tuned["adam"] = adam_tuned["adam"]
    if use_clean_muon and "muon" in muon_tuned:
        merged_tuned["muon"] = muon_tuned["muon"]
    (out_dir / "tuned_lrs.json").write_text(json.dumps(merged_tuned, indent=2), encoding="utf-8")

    main_plan = _load_json(main_dir / "stage3_plan.json", {})
    adam_plan = _load_json(adam_dir / "stage3_plan.json", {})
    muon_plan = _load_json(muon_dir / "stage3_plan.json", {}) if use_clean_muon else {}
    merged_plan = {k: v for k, v in main_plan.items() if k not in exclude_from_main and k != "raventos_check"}
    if "adam" in adam_plan:
        merged_plan["adam"] = adam_plan["adam"]
    if "raventos_check" in adam_plan:
        merged_plan["raventos_check"] = adam_plan["raventos_check"]
    if use_clean_muon and "muon" in muon_plan:
        merged_plan["muon"] = muon_plan["muon"]
    (out_dir / "stage3_plan.json").write_text(json.dumps(merged_plan, indent=2), encoding="utf-8")

    # 4. Generate cleaned Q1 threshold bars, Q2 + mechanistic plots, and merged Markdown report
    plot_q1_threshold_summary(merged_thresh, plots_dir, stage3_plan=merged_plan)
    plot_q2_ood(
        merged_ood,
        plots_dir,
        query_traj_scale=query_traj_scale,
        input_traj_scale=input_traj_scale,
    )
    plot_mechanistic_diagnostics(merged_diag, plots_dir)
    write_markdown_report(merged_thresh, merged_ood, merged_diag, out_dir / "report.md")

    opts_ood = sorted({r["optimizer"] for r in merged_ood})
    print(f"Merged OOD records: {len(merged_ood)} (optimizers={opts_ood})")
    print(f"Merged diagnostics: {len(merged_diag)}")
    print(f"Plots saved to:     {plots_dir}")
    print(f"Report saved to:    {out_dir / 'report.md'}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge SGD+Muon (main) with clean Adam (1e-3) and regenerate Q2 plots.")
    parser.add_argument(
        "--download",
        action="store_true",
        help="Force re-download of latest W&B results artifacts (also runs automatically if local files are missing).",
    )
    parser.add_argument("--no-download", action="store_true", help="Never download from W&B; only use local files.")
    parser.add_argument("--entity", type=str, default="cs182-proj")
    parser.add_argument("--project", type=str, default="icl_regression")
    parser.add_argument("--main-dir", type=str, default="results/main")
    parser.add_argument("--adam-dir", type=str, default="results/adam_lr1e3")
    parser.add_argument("--muon-dir", type=str, default=None, help="Optional clean Muon artifact dir (e.g. results/muon_clean).")
    parser.add_argument("--muon-artifact", type=str, default="results-muon_clean:latest")
    parser.add_argument("--out-dir", type=str, default="results/merged")
    parser.add_argument("--query-traj-scale", type=float, default=4.0)
    parser.add_argument("--input-traj-scale", type=float, default=3.0)
    args = parser.parse_args()

    main_dir = Path(args.main_dir)
    adam_dir = Path(args.adam_dir)
    muon_dir = Path(args.muon_dir) if args.muon_dir else None
    out_dir = Path(args.out_dir)

    missing_local = (
        not (main_dir / "ood_results.json").exists()
        or not (adam_dir / "ood_results.json").exists()
        or (muon_dir is not None and not (muon_dir / "ood_results.json").exists())
    )
    if args.download or (missing_local and not args.no_download):
        download_artifacts(args.entity, args.project, main_dir, adam_dir, muon_dir=muon_dir, muon_artifact=args.muon_artifact)

    if not (main_dir / "ood_results.json").exists() and not (adam_dir / "ood_results.json").exists():
        raise SystemExit(
            f"Error: no ood_results.json found in {main_dir} or {adam_dir}. "
            "Set WANDB_API_KEY (or run `wandb login`) and re-run."
        )

    merge_and_plot(
        main_dir=main_dir,
        adam_dir=adam_dir,
        out_dir=out_dir,
        muon_dir=muon_dir,
        query_traj_scale=args.query_traj_scale,
        input_traj_scale=args.input_traj_scale,
    )


if __name__ == "__main__":
    main()
