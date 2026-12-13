#!/usr/bin/env python3
"""Evaluate saved model checkpoints offline to reproduce Q1 & Q2 tables from scratch.

Runs actual PyTorch forward passes on the exported fp32 EMA checkpoints in checkpoints/
(NO Weights & Biases API key and NO retraining required):
  - Q1 (247 finite-M checkpoints): recomputes new_delta_ridge, seen_d_rel, seen_delta_ridge,
    and seen_delta_dmmse at 500K & 1M steps on the exact deterministic held-out eval splits
    from src/icl_opt/train.py -> writes <out-data-dir>/e1_runs.json & thresholds.json.
  - Q2 (330 M=inf + 10 SGD M=4096 checkpoints): recomputes all OOD distribution-shift probes
    on the exact deterministic OOD suite from src/icl_opt/eval_ood.py -> writes
    <out-data-dir>/ood_results.json & ood_sgd_finite_results.json.

Auto-detects CUDA GPU (full 577-ckpt eval in ~1 min) or uses multi-core CPU parallelism.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch

from icl_opt.config import ModelConfig, TaskConfig
from icl_opt.data import generate_task_pool, sample_batch
from icl_opt.estimators import dmmse_predictions, ridge_predictions
from icl_opt.eval_ood import build_ood_suite, evaluate_checkpoint_ood
from icl_opt.metrics import compute_d_rel, estimate_m_half, estimate_m_star, is_far_from_both, normalized_mse
from icl_opt.model import InContextRegressionGPT2


# ---------------------------------------------------------------------------
# Q1: Finite-M evaluation (exact match to src/icl_opt/train.py::build_eval_splits)
# ---------------------------------------------------------------------------
@torch.no_grad()
def _build_q1_splits_for_seed_m(
    seed: int,
    num_tasks: int,
    dim: int = 8,
    n_examples: int = 16,
    noise_var: float = 0.25,
    n_eval: int = 2048,
) -> dict[str, torch.Tensor | float]:
    """Build exact held-out new-task and seen-task eval splits matching train.py."""
    cpu = torch.device("cpu")
    task_new = TaskConfig(dim=dim, n_examples=n_examples, noise_var=noise_var, num_tasks=None)
    task_seen = TaskConfig(dim=dim, n_examples=n_examples, noise_var=noise_var, num_tasks=num_tasks)

    gen_new = torch.Generator(device="cpu").manual_seed(900_001 + 1009 * seed)
    tokens_new, x_new, y_new, _ = sample_batch(n_eval, task_new, device=cpu, task_pool=None, generator=gen_new)
    ridge_new = ridge_predictions(x_new, y_new, noise_var)

    pool = generate_task_pool(num_tasks, dim, seed, device=cpu)
    gen_seen = torch.Generator(device="cpu").manual_seed(950_001 + 1009 * seed)
    tokens_seen, x_seen, y_seen, _ = sample_batch(n_eval, task_seen, device=cpu, task_pool=pool, generator=gen_seen)
    ridge_seen = ridge_predictions(x_seen, y_seen, noise_var)
    dmmse_seen = dmmse_predictions(x_seen, y_seen, pool, noise_var)
    delta_r_d = normalized_mse(ridge_seen, dmmse_seen, dim)

    return {
        "tokens_new": tokens_new,
        "ridge_new": ridge_new,
        "tokens_seen": tokens_seen,
        "ridge_seen": ridge_seen,
        "dmmse_seen": dmmse_seen,
        "delta_r_d": delta_r_d,
        "dim": dim,
    }


@torch.no_grad()
def _eval_one_q1_checkpoint(
    ckpt_path: Path,
    splits: dict,
    device: torch.device,
    batch_size: int = 512,
) -> dict[str, float]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = InContextRegressionGPT2(ModelConfig(**ckpt["config"]["model"])).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    dim = int(splits["dim"])

    def _pred(tokens: torch.Tensor) -> torch.Tensor:
        outs = []
        for i in range(0, tokens.shape[0], batch_size):
            outs.append(model(tokens[i : i + batch_size].to(device)))
        return torch.cat(outs, dim=0)

    preds_new = _pred(splits["tokens_new"])
    new_dr = normalized_mse(preds_new, splits["ridge_new"].to(device), dim)

    preds_seen = _pred(splits["tokens_seen"])
    seen_dr = normalized_mse(preds_seen, splits["ridge_seen"].to(device), dim)
    seen_dd = normalized_mse(preds_seen, splits["dmmse_seen"].to(device), dim)
    d_rel, _ = compute_d_rel(seen_dr, seen_dd, float(splits["delta_r_d"]))

    return {
        "new_delta_ridge": float(new_dr),
        "seen_d_rel": float(d_rel),
        "seen_delta_ridge": float(seen_dr),
        "seen_delta_dmmse": float(seen_dd),
    }


def _eval_q1_group_worker(args_tuple: tuple) -> list[dict]:
    """Evaluate all optimizer runs & checkpoints sharing one (seed, M) eval split."""
    seed, num_tasks, run_entries, ckpt_root_str, device_str, n_threads, n_eval = args_tuple
    if device_str == "cpu":
        torch.set_num_threads(n_threads)
    device = torch.device(device_str)
    ckpt_root = Path(ckpt_root_str)

    splits = _build_q1_splits_for_seed_m(seed=seed, num_tasks=num_tasks, n_eval=n_eval)
    records: list[dict] = []

    for entry in run_entries:
        run_dir = ckpt_root / entry["run_id"]
        rec: dict = {
            "run_id": entry["run_id"],
            "optimizer": entry["optimizer"],
            "lr": entry["lr"],
            "aux_lr": entry["aux_lr"],
            "seed": seed,
            "num_tasks": num_tasks,
            "batch_size": 256,
            "total_steps": entry["total_steps"],
        }
        p500 = run_dir / "step_0500000.pt"
        if p500.exists():
            m500 = _eval_one_q1_checkpoint(p500, splits, device=device)
            rec["new_delta_ridge_500k"] = m500["new_delta_ridge"]
            rec["seen_d_rel_500k"] = m500["seen_d_rel"]
            rec["seen_delta_ridge_500k"] = m500["seen_delta_ridge"]
            rec["seen_delta_dmmse_500k"] = m500["seen_delta_dmmse"]

        p1m = run_dir / "step_1000000.pt"
        if p1m.exists():
            m1m = _eval_one_q1_checkpoint(p1m, splits, device=device)
            rec["new_delta_ridge_1m"] = m1m["new_delta_ridge"]
            rec["seen_d_rel_1m"] = m1m["seen_d_rel"]

        records.append(rec)
    return records


def _compute_thresholds_from_e1_runs(e1_runs: list[dict], tuned: dict | None = None) -> dict:
    """Compute thresholds.json schema directly from checkpoint-evaluated e1_runs.json."""
    by_opt_seed: dict[tuple[str, int], dict[int, dict]] = defaultdict(dict)
    for r in sorted(e1_runs, key=lambda x: int(x["total_steps"])):
        by_opt_seed[(r["optimizer"], int(r["seed"]))][int(r["num_tasks"])] = r

    results: dict[str, dict] = {}
    for opt in ["sgd", "adam", "muon"]:
        seeds = sorted({s for o, s in by_opt_seed if o == opt})
        if not seeds:
            continue
        m_star_ps: dict[str, dict] = {}
        m_half_500_ps: dict[str, dict] = {}
        m_half_1m_ps: dict[str, dict] = {}

        for seed in seeds:
            mp = by_opt_seed[(opt, seed)]
            ms_all = sorted(mp)
            ms_long = sorted(
                m for m in ms_all if mp[m].get("new_delta_ridge_1m") is not None and mp[m].get("new_delta_ridge_500k") is not None
            )
            if len(ms_long) >= 2:
                m_star_ps[str(seed)] = estimate_m_star(
                    ms_long,
                    [mp[m]["new_delta_ridge_500k"] for m in ms_long],
                    [mp[m]["new_delta_ridge_1m"] for m in ms_long],
                )
            ms_500 = [m for m in ms_all if mp[m].get("seen_d_rel_500k") is not None]
            if len(ms_500) >= 2:
                m_half_500_ps[str(seed)] = estimate_m_half(
                    ms_500,
                    [float(mp[m]["seen_d_rel_500k"]) for m in ms_500],
                    far_from_both_flags=[
                        is_far_from_both(mp[m].get("seen_delta_ridge_500k"), mp[m].get("seen_delta_dmmse_500k"), threshold=0.05)
                        for m in ms_500
                    ],
                )
            ms_1m = [m for m in ms_all if mp[m].get("seen_d_rel_1m") is not None]
            if len(ms_1m) >= 2:
                m_half_1m_ps[str(seed)] = estimate_m_half(
                    ms_1m,
                    [float(mp[m]["seen_d_rel_1m"]) for m in ms_1m],
                )

        def _agg(d: dict[str, dict], k: str) -> tuple[float | None, float | None, float | None]:
            vs = [float(v[k]) for v in d.values() if v.get(k) is not None]
            return (float(np.mean(vs)), float(np.min(vs)), float(np.max(vs))) if vs else (None, None, None)

        ms_m, ms_lo, ms_hi = _agg(m_star_ps, "log2_m_star")
        mh5_m, mh5_lo, mh5_hi = _agg(m_half_500_ps, "log2_m_half")
        mh1_m, mh1_lo, mh1_hi = _agg(m_half_1m_ps, "log2_m_half")
        info = (tuned or {}).get(opt, {})
        results[opt] = {
            "threshold_flagged": bool(info.get("threshold_flagged", False)),
            "pilot_delta_ridge": info.get("pilot_delta_ridge"),
            "m_star_per_seed": m_star_ps,
            "m_half_500k_per_seed": m_half_500_ps,
            "m_half_1m_per_seed": m_half_1m_ps,
            "log2_m_star_mean": ms_m,
            "log2_m_star_min": ms_lo,
            "log2_m_star_max": ms_hi,
            "log2_m_half_500k_mean": mh5_m,
            "log2_m_half_500k_min": mh5_lo,
            "log2_m_half_500k_max": mh5_hi,
            "log2_m_half_1m_mean": mh1_m,
            "log2_m_half_1m_min": mh1_lo,
            "log2_m_half_1m_max": mh1_hi,
        }
    return results


# ---------------------------------------------------------------------------
# Q2: OOD evaluation (exact match to src/icl_opt/eval_ood.py)
# ---------------------------------------------------------------------------
_WORKER_OOD_SUITE: dict | None = None


def _init_q2_worker(n_eval: int, n_threads: int, device_str: str) -> None:
    global _WORKER_OOD_SUITE
    if device_str == "cpu":
        torch.set_num_threads(n_threads)
    _WORKER_OOD_SUITE = build_ood_suite(n_eval=n_eval, noise_vars=(0.25,))


def _eval_q2_one_worker(args_tuple: tuple) -> dict:
    ckpt_str, num_tasks, device_str = args_tuple
    assert _WORKER_OOD_SUITE is not None
    rec = evaluate_checkpoint_ood(Path(ckpt_str), _WORKER_OOD_SUITE, device=torch.device(device_str))
    if num_tasks is not None:
        rec["num_tasks"] = int(num_tasks)
    return rec


def _run_q1(
    manifest_runs: list[dict],
    ckpt_dir: Path,
    out_data_dir: Path,
    device_str: str,
    workers: int,
    n_eval: int,
    tuned: dict | None,
) -> list[dict]:
    finite_runs = [r for r in manifest_runs if r.get("num_tasks") is not None]
    by_sm: dict[tuple[int, int], list[dict]] = defaultdict(list)
    for r in finite_runs:
        by_sm[(int(r["seed"]), int(r["num_tasks"]))].append(r)

    n_ckpts = sum(len(r["files"]) for r in finite_runs)
    print(
        f"\n=== [Q1] Evaluating {n_ckpts} finite-M checkpoints across {len(by_sm)} (seed, M) splits "
        f"(n_eval={n_eval}, device={device_str}, workers={workers}) ===",
        flush=True,
    )
    t0 = time.perf_counter()
    n_threads = max(1, (os.cpu_count() or 4) // max(1, workers))
    tasks = [
        (seed, m, entries, str(ckpt_dir), device_str, n_threads, n_eval)
        for (seed, m), entries in sorted(by_sm.items(), key=lambda kv: (-kv[0][1], kv[0][0]))
    ]

    e1_runs: list[dict] = []
    if device_str != "cpu" or workers <= 1:
        for i, task in enumerate(tasks, 1):
            e1_runs.extend(_eval_q1_group_worker(task))
            if i % 10 == 0 or i == len(tasks):
                print(f"  [Q1] {i}/{len(tasks)} (seed, M) groups done ({time.perf_counter() - t0:.1f}s)", flush=True)
    else:
        done = 0
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_eval_q1_group_worker, t) for t in tasks]
            for fut in as_completed(futs):
                e1_runs.extend(fut.result())
                done += 1
                if done % 10 == 0 or done == len(tasks):
                    print(f"  [Q1] {done}/{len(tasks)} (seed, M) groups done ({time.perf_counter() - t0:.1f}s)", flush=True)

    e1_runs.sort(key=lambda r: (r["optimizer"], int(r["seed"]), int(r["num_tasks"]), int(r["total_steps"])))
    (out_data_dir / "e1_runs.json").write_text(json.dumps(e1_runs, indent=2) + "\n", encoding="utf-8")

    thresholds = _compute_thresholds_from_e1_runs(e1_runs, tuned=tuned)
    (out_data_dir / "thresholds.json").write_text(json.dumps(thresholds, indent=2) + "\n", encoding="utf-8")
    print(f"[Q1] Done in {time.perf_counter() - t0:.1f}s -> {out_data_dir / 'e1_runs.json'} & thresholds.json", flush=True)
    return e1_runs


def _run_q2(
    manifest_runs: list[dict],
    ckpt_dir: Path,
    out_data_dir: Path,
    device_str: str,
    workers: int,
    n_eval: int,
    final_only: bool,
) -> tuple[list[dict], list[dict]]:
    inf_runs = [r for r in manifest_runs if r.get("num_tasks") is None]
    sgd_4096_runs = [r for r in manifest_runs if r.get("optimizer") == "sgd" and r.get("num_tasks") == 4096]

    q2_tasks: list[tuple[str, int | None, str]] = []
    for r in inf_runs:
        files = sorted(r["files"])
        if final_only and files:
            files = [files[-1]]
        for f in files:
            q2_tasks.append((str(ckpt_dir / r["run_id"] / f), None, device_str))
    for r in sgd_4096_runs:
        files = sorted(r["files"])
        if final_only and files:
            files = [files[-1]]
        for f in files:
            q2_tasks.append((str(ckpt_dir / r["run_id"] / f), 4096, device_str))

    mode_lbl = "final-only" if final_only else "all trajectory"
    print(
        f"\n=== [Q2] Evaluating {len(q2_tasks)} OOD checkpoints ({mode_lbl}, n_eval={n_eval}, "
        f"device={device_str}, workers={workers}) ===",
        flush=True,
    )
    t0 = time.perf_counter()
    n_threads = max(1, (os.cpu_count() or 4) // max(1, workers))

    all_recs: list[dict] = []
    if device_str != "cpu" or workers <= 1:
        _init_q2_worker(n_eval, n_threads, device_str)
        for i, task in enumerate(q2_tasks, 1):
            all_recs.append(_eval_q2_one_worker(task))
            if i % 20 == 0 or i == len(q2_tasks):
                print(f"  [Q2] {i}/{len(q2_tasks)} checkpoints done ({time.perf_counter() - t0:.1f}s)", flush=True)
    else:
        done = 0
        with ProcessPoolExecutor(
            max_workers=workers, initializer=_init_q2_worker, initargs=(n_eval, n_threads, device_str)
        ) as ex:
            futs = [ex.submit(_eval_q2_one_worker, t) for t in q2_tasks]
            for fut in as_completed(futs):
                all_recs.append(fut.result())
                done += 1
                if done % 20 == 0 or done == len(q2_tasks):
                    print(f"  [Q2] {done}/{len(q2_tasks)} checkpoints done ({time.perf_counter() - t0:.1f}s)", flush=True)

    inf_out = [r for r in all_recs if r.get("num_tasks") is None]
    fin_out = [r for r in all_recs if r.get("num_tasks") is not None]
    inf_out.sort(key=lambda r: (r["optimizer"], int(r["seed"]), int(r["step"])))
    fin_out.sort(key=lambda r: (int(r["seed"]), int(r["step"])))

    (out_data_dir / "ood_results.json").write_text(json.dumps(inf_out, indent=2) + "\n", encoding="utf-8")
    (out_data_dir / "ood_sgd_finite_results.json").write_text(json.dumps(fin_out, indent=2) + "\n", encoding="utf-8")
    print(
        f"[Q2] Done in {time.perf_counter() - t0:.1f}s -> {len(inf_out)} M=inf + {len(fin_out)} SGD M=4096 records",
        flush=True,
    )
    return inf_out, fin_out


def _print_parity_report(out_data_dir: Path, ref_data_dir: Path, q1_n_eval: int, ood_n_eval: int) -> None:
    """Compare freshly evaluated checkpoint tables against committed reference data/."""
    note = ""
    if q1_n_eval != 2048 or ood_n_eval != 2048:
        note = f" (subset n_eval: Q1={q1_n_eval}, Q2={ood_n_eval} vs. 2048 reference)"
    print(f"\n=== Parity check: {out_data_dir}/ vs. {ref_data_dir}/{note} ===", flush=True)
    new_e1_p = out_data_dir / "e1_runs.json"
    ref_e1_p = ref_data_dir / "e1_runs.json"
    if new_e1_p.exists() and ref_e1_p.exists():
        new_map = {
            (r["optimizer"], int(r["seed"]), int(r["num_tasks"])): r
            for r in json.loads(new_e1_p.read_text(encoding="utf-8"))
        }
        ref_map = {}
        for r in sorted(json.loads(ref_e1_p.read_text(encoding="utf-8")), key=lambda x: int(x["total_steps"])):
            ref_map[(r["optimizer"], int(r["seed"]), int(r["num_tasks"]))] = r
        for field in ("new_delta_ridge_500k", "new_delta_ridge_1m", "seen_d_rel_500k"):
            diffs = [
                abs(float(new_map[k][field]) - float(ref_map[k][field]))
                for k in sorted(set(new_map) & set(ref_map))
                if new_map[k].get(field) is not None and ref_map[k].get(field) is not None
            ]
            if diffs:
                print(
                    f"  Q1 {field:22s}: n={len(diffs):3d} | max|diff|={max(diffs):.2e} | med|diff|={np.median(diffs):.2e}"
                )

    new_ood_p = out_data_dir / "ood_results.json"
    ref_ood_p = ref_data_dir / "ood_results.json"
    if new_ood_p.exists() and ref_ood_p.exists():
        new_om = {
            (r["optimizer"], int(r["seed"]), int(r["step"])): r
            for r in json.loads(new_ood_p.read_text(encoding="utf-8"))
        }
        ref_om = {
            (r["optimizer"], int(r["seed"]), int(r["step"])): r
            for r in json.loads(ref_ood_p.read_text(encoding="utf-8"))
        }
        common = sorted(set(new_om) & set(ref_om))
        if common:
            id_diffs = [abs(new_om[k]["id_delta_ridge"] - ref_om[k]["id_delta_ridge"]) for k in common]
            sk_diffs = [
                abs(
                    new_om[k]["probes"]["skewed_cov_p2_nv0.25"]["rel_ridge_err_all"]
                    - ref_om[k]["probes"]["skewed_cov_p2_nv0.25"]["rel_ridge_err_all"]
                )
                for k in common
            ]
            print(f"  Q2 id_delta_ridge        : n={len(common):3d} | max|diff|={max(id_diffs):.2e}")
            print(f"  Q2 skewed_cov rel_err    : n={len(common):3d} | max|diff|={max(sk_diffs):.2e}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate saved model checkpoints offline to reproduce Q1 & Q2.")
    parser.add_argument("--checkpoints-dir", type=str, default="checkpoints")
    parser.add_argument("--out-data-dir", type=str, default="data_from_checkpoints")
    parser.add_argument("--ref-data-dir", type=str, default="data", help="Source for non-ckpt logs & parity check.")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="Optional subset of seeds (e.g. --seeds 0).")
    parser.add_argument("--q1-n-eval", type=int, default=2048, help="Eval prompts per Q1 split (default: 2048 exact).")
    parser.add_argument("--ood-n-eval", type=int, default=2048, help="Eval prompts per Q2 OOD probe (default: 2048 exact).")
    parser.add_argument("--q1-only", action="store_true", help="Only evaluate Q1 finite-M checkpoints (247 ckpts).")
    parser.add_argument("--q2-only", action="store_true", help="Only evaluate Q2 OOD checkpoints.")
    parser.add_argument(
        "--q2-final-only",
        action="store_true",
        help="Evaluate only final Q2 checkpoints (20 ckpts instead of 340; fast CPU mode).",
    )
    parser.add_argument(
        "--quick-cpu",
        action="store_true",
        help="Fast ~1.5-min CPU verification preset: seed 0 full M-grid (75 Q1 ckpts) + 4 final Q2 ckpts @ n_eval=512.",
    )
    args = parser.parse_args()

    if args.quick_cpu:
        if args.seeds is None:
            args.seeds = [0]
        if args.q1_n_eval == 2048:
            args.q1_n_eval = 512
        if args.ood_n_eval == 2048:
            args.ood_n_eval = 512
        args.q2_final_only = True

    ckpt_dir = Path(args.checkpoints_dir)
    out_data_dir = Path(args.out_data_dir)
    ref_data_dir = Path(args.ref_data_dir)
    out_data_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = ckpt_dir / "manifest.json"
    if not manifest_path.exists():
        raise SystemExit(
            f"Missing {manifest_path}. Run ./reproduce_from_checkpoints.sh to download checkpoints first."
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_runs = manifest["runs"]
    if args.seeds is not None:
        seed_set = set(args.seeds)
        manifest_runs = [r for r in manifest_runs if int(r["seed"]) in seed_set]
        print(f"[eval] Restricting to seeds {sorted(seed_set)} ({len(manifest_runs)} runs)", flush=True)

    device_str = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device

    # Copy non-checkpoint logs & planning metadata so out_data_dir is 100% self-contained for all plotters
    copy_files = [
        "sgd_histories_seed0.csv",
        "e1_loss_histories.csv.gz",
        "e1_baselines.json",
        "stage3_plan.json",
        "tuned_lrs.json",
    ]
    if args.q1_only:
        copy_files += ["ood_results.json", "ood_sgd_finite_results.json"]
    if args.q2_only:
        copy_files += ["e1_runs.json", "thresholds.json"]
    for fname in copy_files:
        src = ref_data_dir / fname
        if src.exists():
            shutil.copy2(src, out_data_dir / fname)

    tuned_path = out_data_dir / "tuned_lrs.json"
    tuned = json.loads(tuned_path.read_text(encoding="utf-8")) if tuned_path.exists() else None

    if not args.q2_only:
        _run_q1(
            manifest_runs,
            ckpt_dir,
            out_data_dir,
            device_str=device_str,
            workers=args.workers,
            n_eval=args.q1_n_eval,
            tuned=tuned,
        )

    if not args.q1_only:
        _run_q2(
            manifest_runs,
            ckpt_dir,
            out_data_dir,
            device_str=device_str,
            workers=args.workers,
            n_eval=args.ood_n_eval,
            final_only=args.q2_final_only,
        )

    if ref_data_dir.exists() and out_data_dir.resolve() != ref_data_dir.resolve():
        _print_parity_report(out_data_dir, ref_data_dir, q1_n_eval=args.q1_n_eval, ood_n_eval=args.ood_n_eval)


if __name__ == "__main__":
    main()
