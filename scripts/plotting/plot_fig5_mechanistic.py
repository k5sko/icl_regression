#!/usr/bin/env python3
"""Figure 5 (bonus mechanistic diagnostics) + consolidated Markdown summary report.

Reads:  data/diagnostics_results.json, data/thresholds.json, data/ood_results.json  (no W&B key required)
Writes: figures/fig5_mechanistic.{png,pdf}
        figures/summary_report.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from icl_opt.plotting import plot_mechanistic_diagnostics, write_markdown_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Figure 5 (mechanistic diagnostics) and write summary_report.md.")
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--out-dir", type=str, default="figures")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    diag_records = json.loads((data_dir / "diagnostics_results.json").read_text(encoding="utf-8"))
    thresholds = json.loads((data_dir / "thresholds.json").read_text(encoding="utf-8"))
    ood_records = json.loads((data_dir / "ood_results.json").read_text(encoding="utf-8"))

    plot_mechanistic_diagnostics(diag_records, out_dir)
    for ext in ("png", "pdf"):
        src = out_dir / f"fig4_mechanistic.{ext}"
        if src.exists():
            src.replace(out_dir / f"fig5_mechanistic.{ext}")

    write_markdown_report(thresholds, ood_records, diag_records, out_dir / "summary_report.md")
    print(f"[fig5] Saved -> {out_dir / 'fig5_mechanistic.png'} and {out_dir / 'summary_report.md'}")


if __name__ == "__main__":
    main()
