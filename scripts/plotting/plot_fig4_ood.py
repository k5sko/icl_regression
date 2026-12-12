#!/usr/bin/env python3
"""Figure 4: Q2 out-of-distribution probes at M=inf (5 seeds, EMA weights, sigma^2=0.25).

Reads:  data/ood_results.json, data/thresholds.json  (no W&B API key required)
Writes: figures/fig4_q2_ood.{png,pdf}             (2x3: final 500K sweeps + OOD vs ID Delta_ridge)
        figures/fig4b_q2_ood_all_scales.{png,pdf} (2x4: OOD vs ID Delta_ridge across all query & input scales)
        figures/summary_report.md                 (Consolidated Q1 + Q2 Markdown summary)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from icl_opt.plotting import plot_q2_ood, write_markdown_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Figure 4: Q2 OOD probes from local data/.")
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--out-dir", type=str, default="figures")
    parser.add_argument("--include-sgd", action="store_true", help="Include trapped SGD curve (all 1.0) on Q2 plots.")
    parser.add_argument("--query-traj-scale", type=float, default=4.0)
    parser.add_argument("--input-traj-scale", type=float, default=3.0)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_ood_records = json.loads((data_dir / "ood_results.json").read_text(encoding="utf-8"))
    ood_records = all_ood_records
    if not args.include_sgd:
        # Match paper Figure 4: omit SGD since it never leaves the predict-zero plateau at M=inf
        ood_records = [r for r in all_ood_records if r.get("optimizer") != "sgd"]

    plot_q2_ood(
        ood_records,
        out_dir,
        query_traj_scale=args.query_traj_scale,
        input_traj_scale=args.input_traj_scale,
    )

    # Rename library default fig3_q2_ood -> fig4_q2_ood to match paper numbering
    for ext in ("png", "pdf"):
        src_main = out_dir / f"fig3_q2_ood.{ext}"
        if src_main.exists():
            src_main.replace(out_dir / f"fig4_q2_ood.{ext}")
        src_sub = out_dir / f"fig3b_q2_ood_vs_id_scales.{ext}"
        if src_sub.exists():
            src_sub.replace(out_dir / f"fig4b_q2_ood_all_scales.{ext}")

    thresholds_path = data_dir / "thresholds.json"
    if thresholds_path.exists():
        thresholds = json.loads(thresholds_path.read_text(encoding="utf-8"))
        write_markdown_report(thresholds, all_ood_records, out_dir / "summary_report.md")

    print(f"[fig4] Saved -> {out_dir / 'fig4_q2_ood.png'}, {out_dir / 'fig4b_q2_ood_all_scales.png'}, and summary_report.md")


if __name__ == "__main__":
    main()
