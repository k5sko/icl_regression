"""Pull training curves for every finished seed-0 E1 run from W&B.

Run from the repo root with the venv active (needs `wandb login`):
    python scripts/pull_histories.py
Writes escape/histories.csv incrementally (one row per run x eval step).
"""

from __future__ import annotations

import csv
import sys
import time
from pathlib import Path

import wandb

PATH = "cs182-proj/icl_regression"
KEYS = ["step", "seen_loss", "new_loss", "train_loss", "seen_delta_ridge", "new_delta_ridge",
        "seen_d_rel", "seen_ridge_loss", "seen_dmmse_loss", "new_ridge_loss"]
FIELDS = ["run_name", "run_id", "created", "optimizer", "num_tasks"] + KEYS


def main() -> None:
    out = Path("escape")
    out.mkdir(exist_ok=True)
    api = wandb.Api(timeout=60)
    print("Querying runs...", flush=True)
    runs = [r for r in api.runs(PATH, filters={"state": "finished"}, per_page=500)
            if r.name.startswith("e1_") and r.name.endswith("_s0")]
    print(f"Found {len(runs)} finished seed-0 E1 runs", flush=True)

    total = 0
    with (out / "histories.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for i, r in enumerate(runs, 1):
            t0 = time.time()
            parts = r.name.split("_")  # e1_<opt>_M_<m>_bs256_<steps>_s0
            opt, m = parts[1], parts[3]
            try:
                hist = r.history(keys=KEYS, samples=5000, pandas=False)
            except Exception as exc:  # keep going if one run fails
                print(f"[{i}/{len(runs)}] {r.name}: FAILED ({exc})", flush=True)
                continue
            for h in hist:
                w.writerow({"run_name": r.name, "run_id": r.id, "created": r.created_at,
                            "optimizer": opt, "num_tasks": m, **{k: h.get(k) for k in KEYS}})
            f.flush()
            total += len(hist)
            print(f"[{i}/{len(runs)}] {r.name:38s} {len(hist):4d} rows  ({time.time() - t0:.1f}s)", flush=True)
    print(f"Done: {total} rows -> escape/histories.csv", flush=True)
    sys.exit(0)


if __name__ == "__main__":
    main()
