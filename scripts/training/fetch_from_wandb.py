#!/usr/bin/env python3
"""Optional helper to re-populate data/ from Weights & Biases (requires WANDB_API_KEY).

End users reproducing the paper's figures do NOT need to run this script:
all compact final-LR metrics are already committed under data/ so ./reproduce_plots.sh
works completely offline with no W&B credentials.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import wandb

PROJ = "cs182-proj/icl_regression"
TARGET_SPECS = {
    "sgd": (0.01, None),
    "adam": (0.001, None),
    "muon": (0.0001, 0.0003),
}


def load_dotenv(path: Path = Path(".env")) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if "=" in line and not line.startswith("#"):
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def fetch_clean_e1_runs(out_path: Path) -> list[dict]:
    """Fetch 250K, 500K, and 1M eval snapshots for every clean E1 finite-M run."""
    load_dotenv()
    api = wandb.Api(timeout=60)

    dedup: dict[tuple[str, int, int, int], tuple[str, dict, object]] = {}
    for opt, (target_lr, target_aux) in TARGET_SPECS.items():
        flt: dict = {"group": f"e1_{opt}", "state": "finished", "config.optim.lr": target_lr}
        if target_aux is not None:
            flt["config.optim.aux_lr"] = target_aux
        runs = list(api.runs(PROJ, filters=flt, per_page=200))
        print(f"[fetch] {opt}: {len(runs)} finished runs matching clean LR", flush=True)

        for run in runs:
            summ = run.summary._json_dict if hasattr(run.summary, "_json_dict") else dict(run.summary)
            if summ.get("status") != "completed":
                continue
            c_opt = run.config.get("optim", {})
            lr = summ.get("lr") if summ.get("lr") is not None else c_opt.get("lr")
            aux_lr = summ.get("aux_lr") if summ.get("aux_lr") is not None else c_opt.get("aux_lr")
            if lr is None or abs(float(lr) - target_lr) > 1e-6:
                continue
            if target_aux is not None and (aux_lr is None or abs(float(aux_lr) - target_aux) > 1e-6):
                continue

            num_tasks = summ.get("num_tasks")
            if num_tasks is None:
                num_tasks = run.config.get("task", {}).get("num_tasks")
            if num_tasks is None:
                continue
            batch_size = int(summ.get("batch_size") or run.config.get("batch_size") or 256)
            if batch_size != 256:
                continue

            seed = int(summ.get("seed") if summ.get("seed") is not None else run.config.get("seed", 0))
            total_steps = int(summ.get("total_steps") or run.config.get("total_steps") or 0)

            rec: dict = {
                "run_id": summ.get("run_id", run.name),
                "optimizer": opt,
                "lr": float(lr),
                "aux_lr": float(aux_lr) if aux_lr is not None else None,
                "seed": seed,
                "num_tasks": int(num_tasks),
                "batch_size": batch_size,
                "total_steps": total_steps,
                "min_new_delta_ridge": summ.get("min_new_delta_ridge"),
            }
            # Populate known snapshots directly from summary (no extra API call for 500K runs)
            if total_steps >= 900_000:
                rec["new_delta_ridge_500k"] = summ.get("mid_new_delta_ridge")
                rec["new_delta_ridge_1m"] = summ.get("final_new_delta_ridge")
                rec["seen_d_rel_500k"] = summ.get("mid_seen_d_rel")
                rec["seen_d_rel_1m"] = summ.get("final_seen_d_rel")
                rec["seen_delta_ridge_500k"] = summ.get("mid_seen_delta_ridge")
                rec["seen_delta_dmmse_500k"] = summ.get("mid_seen_delta_dmmse")
            else:
                rec["new_delta_ridge_250k"] = summ.get("mid_new_delta_ridge")
                rec["new_delta_ridge_500k"] = summ.get("final_new_delta_ridge")
                rec["seen_d_rel_250k"] = summ.get("mid_seen_d_rel")
                rec["seen_d_rel_500k"] = summ.get("final_seen_d_rel")
                rec["seen_delta_ridge_500k"] = summ.get("final_seen_delta_ridge")
                rec["seen_delta_dmmse_500k"] = summ.get("final_seen_delta_dmmse")

            key = (opt, seed, int(num_tasks), total_steps)
            created = str(getattr(run, "created_at", ""))
            if key not in dedup or created > dedup[key][0]:
                dedup[key] = (created, rec, run)

    # For 1M runs, fetch the single 250K eval row from history so 250K-vs-500K plots work offline too
    long_items = [(rec, run) for _, rec, run in dedup.values() if rec["total_steps"] >= 900_000]
    print(f"[fetch] Pulling 250K snapshot for {len(long_items)} 1M-step runs ...", flush=True)
    for i, (rec, run) in enumerate(long_items, 1):
        best_row = None
        best_dist = 10**9
        for row in run.scan_history(keys=["step", "new_delta_ridge", "seen_d_rel"], page_size=500):
            st = row.get("step")
            if st is None:
                continue
            d = abs(int(st) - 250_000)
            if d < best_dist:
                best_dist = d
                best_row = row
        if best_row is not None and best_dist <= 10_000:
            rec["new_delta_ridge_250k"] = best_row.get("new_delta_ridge")
            rec["seen_d_rel_250k"] = best_row.get("seen_d_rel")
        if i % 20 == 0 or i == len(long_items):
            print(f"  [{i}/{len(long_items)}] fetched 250K snapshots", flush=True)

    records = [v[1] for v in dedup.values()]
    records.sort(key=lambda r: (r["optimizer"], r["seed"], r["num_tasks"], r["total_steps"]))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(records, indent=2), encoding="utf-8")
    print(f"[fetch] Saved {len(records)} clean E1 runs -> {out_path}", flush=True)
    return records


if __name__ == "__main__":
    fetch_clean_e1_runs(Path("data/e1_runs.json"))
