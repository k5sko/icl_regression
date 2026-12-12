#!/usr/bin/env python3
"""Figure 4: Q2 out-of-distribution probes (5 seeds, EMA weights, sigma^2=0.25).

Includes SGD+Mom at M=inf (trapped baseline), SGD+Mom at its best 5-seed finite M
(M=4096, 1M steps), Adam at M=inf (500K), and Muon at M=inf (500K).

Reads:  data/ood_results.json, data/ood_sgd_finite_results.json, data/thresholds.json
Writes: figures/fig4_q2_ood.{png,pdf}             (2x3: final sweeps + OOD vs ID Delta_ridge)
        figures/fig4b_q2_ood_all_scales.{png,pdf} (2x4: OOD vs ID Delta_ridge across query & input scales)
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
    parser.add_argument("--omit-sgd-inf", action="store_true", help="Omit trapped SGD (M=inf) baseline.")
    parser.add_argument("--omit-sgd-finite", action="store_true", help="Omit best finite-M SGD (M=4096) curve.")
    parser.add_argument("--query-traj-scale", type=float, default=4.0)
    parser.add_argument("--input-traj-scale", type=float, default=3.0)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_ood_records = json.loads((data_dir / "ood_results.json").read_text(encoding="utf-8"))
    ood_records = all_ood_records
    if args.omit_sgd_inf:
        ood_records = [r for r in all_ood_records if r.get("optimizer") != "sgd"]

    extra_ood_records: list[dict] | None = None
    finite_path = data_dir / "ood_sgd_finite_results.json"
    if not args.omit_sgd_finite and finite_path.exists():
        extra_ood_records = json.loads(finite_path.read_text(encoding="utf-8"))

    plot_q2_ood(
        ood_records,
        out_dir,
        query_traj_scale=args.query_traj_scale,
        input_traj_scale=args.input_traj_scale,
        extra_ood_records=extra_ood_records,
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
        write_markdown_report(thresholds, all_ood_records, out_dir / "summary_report.md", extra_ood_records=extra_ood_records)

    print(f"[fig4] Saved -> {out_dir / 'fig4_q2_ood.png'}, {out_dir / 'fig4b_q2_ood_all_scales.png'}, and summary_report.md")


if __name__ == "__main__":
    main()
