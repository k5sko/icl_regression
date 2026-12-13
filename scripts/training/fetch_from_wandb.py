#!/usr/bin/env python3
"""Optional helper to re-populate data/ from Weights & Biases (requires WANDB_API_KEY).

End users reproducing the paper's figures do NOT need to run this script:
all compact final-LR metrics are already committed under data/ so ./reproduce_plots.sh
works completely offline with no W&B credentials.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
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
    """Fetch 500K and 1M eval snapshots for every clean E1 finite-M run."""
    load_dotenv()
    api = wandb.Api(timeout=60)

    dedup: dict[tuple[str, int, int, int], tuple[str, dict]] = {}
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
            # Populate 500K and 1M snapshots directly from W&B run summaries
            if total_steps >= 900_000:
                rec["new_delta_ridge_500k"] = summ.get("mid_new_delta_ridge")
                rec["new_delta_ridge_1m"] = summ.get("final_new_delta_ridge")
                rec["seen_d_rel_500k"] = summ.get("mid_seen_d_rel")
                rec["seen_d_rel_1m"] = summ.get("final_seen_d_rel")
                rec["seen_delta_ridge_500k"] = summ.get("mid_seen_delta_ridge")
                rec["seen_delta_dmmse_500k"] = summ.get("mid_seen_delta_dmmse")
            else:
                rec["new_delta_ridge_500k"] = summ.get("final_new_delta_ridge")
                rec["seen_d_rel_500k"] = summ.get("final_seen_d_rel")
                rec["seen_delta_ridge_500k"] = summ.get("final_seen_delta_ridge")
                rec["seen_delta_dmmse_500k"] = summ.get("final_seen_delta_dmmse")

            key = (opt, seed, int(num_tasks), total_steps)
            created = str(getattr(run, "created_at", ""))
            if key not in dedup or created > dedup[key][0]:
                dedup[key] = (created, rec)

    records = [v[1] for v in dedup.values()]
    records.sort(key=lambda r: (r["optimizer"], r["seed"], r["num_tasks"], r["total_steps"]))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(records, indent=2), encoding="utf-8")
    print(f"[fetch] Saved {len(records)} clean E1 runs -> {out_path}", flush=True)
    return records


def fetch_clean_e1_histories(out_csv_gz: Path, out_baselines: Path) -> None:
    """Fetch full step-wise train/seen/new loss histories and exact Ridge/dMMSE baselines."""
    load_dotenv()
    api = wandb.Api(timeout=60)

    # Deduplicate by (opt, seed, m_label), preferring longest run (1M over 500K), then newest
    dedup: dict[tuple[str, int, str], tuple[int, str, dict, object]] = {}
    for opt, (target_lr, target_aux) in TARGET_SPECS.items():
        flt: dict = {"group": f"e1_{opt}", "state": "finished", "config.optim.lr": target_lr}
        if target_aux is not None:
            flt["config.optim.aux_lr"] = target_aux
        runs = list(api.runs(PROJ, filters=flt, per_page=200))
        print(f"[histories] {opt}: {len(runs)} finished runs matching clean LR", flush=True)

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

            batch_size = int(summ.get("batch_size") or run.config.get("batch_size") or 256)
            if batch_size != 256:
                continue

            num_tasks = summ.get("num_tasks")
            if num_tasks is None:
                num_tasks = run.config.get("task", {}).get("num_tasks")
            m_label = "inf" if num_tasks is None else str(int(num_tasks))

            seed = int(summ.get("seed") if summ.get("seed") is not None else run.config.get("seed", 0))
            total_steps = int(summ.get("total_steps") or run.config.get("total_steps") or 0)
            created = str(getattr(run, "created_at", ""))
            key = (opt, seed, m_label)
            meta = {"optimizer": opt, "seed": seed, "num_tasks": m_label, "total_steps": total_steps}
            if key not in dedup or (total_steps, created) > (dedup[key][0], dedup[key][1]):
                dedup[key] = (total_steps, created, meta, run)

    items = list(dedup.values())
    print(f"[histories] Pulling step histories for {len(items)} deduplicated runs ...", flush=True)

    hist_keys = [
        "step",
        "train_loss",
        "seen_loss",
        "new_loss",
        "seen_ridge_loss",
        "seen_dmmse_loss",
        "new_ridge_loss",
        "new_dmmse_loss",
    ]

    def _pull_one(item: tuple[int, str, dict, object]) -> tuple[list[dict], tuple[int, str], dict]:
        _, _, meta, run = item
        # W&B scan_history filters out rows missing any requested key; M=inf has no seen_* or new_dmmse_* keys
        req_keys = (
            ["step", "train_loss", "new_loss", "new_ridge_loss"]
            if meta["num_tasks"] == "inf"
            else hist_keys
        )
        rows_out: list[dict] = []
        base: dict[str, float] = {}
        for row in run.scan_history(keys=req_keys, page_size=500):
            st = row.get("step")
            if st is None:
                continue
            rows_out.append(
                {
                    "optimizer": meta["optimizer"],
                    "seed": meta["seed"],
                    "num_tasks": meta["num_tasks"],
                    "total_steps": meta["total_steps"],
                    "step": int(st),
                    "train_loss": "" if row.get("train_loss") is None else f"{float(row['train_loss']):.6g}",
                    "seen_loss": "" if row.get("seen_loss") is None else f"{float(row['seen_loss']):.6g}",
                    "new_loss": "" if row.get("new_loss") is None else f"{float(row['new_loss']):.6g}",
                }
            )
            if not base:
                for bk in ("seen_ridge_loss", "seen_dmmse_loss", "new_ridge_loss", "new_dmmse_loss"):
                    if row.get(bk) is not None:
                        base[bk] = float(row[bk])
        rows_out.sort(key=lambda r: r["step"])
        return rows_out, (meta["seed"], meta["num_tasks"]), base

    all_rows: list[dict] = []
    baselines: dict[str, dict[str, dict[str, float]]] = {}
    done = 0
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(_pull_one, it) for it in items]
        for fut in as_completed(futs):
            rows_out, (seed, m_label), base = fut.result()
            all_rows.extend(rows_out)
            if base:
                baselines.setdefault(str(seed), {}).setdefault(m_label, {}).update(base)
            done += 1
            if done % 30 == 0 or done == len(items):
                print(f"  [{done}/{len(items)}] pulled histories ({len(all_rows)} rows)", flush=True)

    # Fallback: W&B scan_history can return 0 rows on M=inf runs with lastHistoryStep=-1;
    # fill any missing M=inf trajectories from committed data/ood_results.json (22 steps, 0..500K).
    ood_path = out_csv_gz.parent / "ood_results.json"
    if ood_path.exists():
        have_inf = {(r["optimizer"], int(r["seed"])) for r in all_rows if r["num_tasks"] == "inf"}
        for rec in json.loads(ood_path.read_text(encoding="utf-8")):
            if (rec["optimizer"], int(rec["seed"])) in have_inf:
                continue
            loss_v = float(rec["probes"]["id_nv0.25"]["loss_all"])
            all_rows.append(
                {
                    "optimizer": rec["optimizer"],
                    "seed": int(rec["seed"]),
                    "num_tasks": "inf",
                    "total_steps": 500_000,
                    "step": int(rec["step"]),
                    "train_loss": f"{loss_v:.6g}",
                    "seen_loss": "",
                    "new_loss": f"{loss_v:.6g}",
                }
            )

    def _m_sort(m_str: str) -> int:
        return 10**9 if m_str == "inf" else int(m_str)

    all_rows.sort(key=lambda r: (r["optimizer"], int(r["seed"]), _m_sort(r["num_tasks"]), int(r["step"])))
    out_csv_gz.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["optimizer", "seed", "num_tasks", "total_steps", "step", "train_loss", "seen_loss", "new_loss"]
    with gzip.open(out_csv_gz, "wt", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(all_rows)

    # Sort baseline JSON keys cleanly
    sorted_base = {
        s: {m: baselines[s][m] for m in sorted(baselines[s], key=_m_sort)}
        for s in sorted(baselines, key=int)
    }
    out_baselines.write_text(json.dumps(sorted_base, indent=2) + "\n", encoding="utf-8")
    print(
        f"[histories] Saved {len(all_rows)} rows ({out_csv_gz.stat().st_size / 1024:.1f} KB) -> {out_csv_gz}\n"
        f"[histories] Saved baselines -> {out_baselines}",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fetch clean E1 metrics & loss histories from W&B into data/.")
    parser.add_argument("--runs-only", action="store_true", help="Only refresh data/e1_runs.json.")
    parser.add_argument("--histories-only", action="store_true", help="Only refresh loss histories & baselines.")
    args = parser.parse_args()
    if not args.histories_only:
        fetch_clean_e1_runs(Path("data/e1_runs.json"))
    if not args.runs_only:
        fetch_clean_e1_histories(Path("data/e1_loss_histories.csv.gz"), Path("data/e1_baselines.json"))
