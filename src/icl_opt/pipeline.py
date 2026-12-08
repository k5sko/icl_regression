"""Fully automated, resumable, multi-GPU pipeline matching the revised CS 182 proposal.

Stages:
  0 (benchmark):      Quick GPU throughput & ETA benchmark.
  1 (pilot):          LR tuning at M=inf, BS=256 (Adam & SGD, then Muon reusing Adam's LR for aux params).
                      SGD stays in the comparison either way; flagged if Delta_ridge >= 0.03.
  2 (grid_seed0):     Seed-0 full grid (M in 2^2..2^8 & M=inf @ 500K; M in 2^9..2^15 @ 1M read at 500K & 1M).
                      Checks threshold bracketing and extends bracket if needed.
  3 (grid_multiseed): Seeds 2..5 (0-indexed 1..4) at M=inf and around each optimizer's M* and M_{1/2} windows,
                      plus optional 10-run Raventós et al. [2] replication check (Adam, triangle LR, BS 256/512).
  4 (eval_ood):       E2 OOD probes (squared gap to ridge / ridge mean squared prediction) on M=inf checkpoints.
  5 (diagnostics):    Mechanistic probes (weight spectra, readout cap, hidden eRank, head asymmetry).
  6 (plot):           Generate NeurIPS-style figures, thresholds.json, report.md, and W&B Results Artifact.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from queue import Queue

import numpy as np
import torch

from icl_opt.config import (
    ModelConfig,
    OptimizerConfig,
    OptimizerName,
    PipelineConfig,
    ScheduleName,
    TaskConfig,
    TrainConfig,
    default_full_m_grid,
    default_m_half_only_grid,
    default_m_star_grid,
    default_raventos_check_grid,
)
from icl_opt.diagnostics import evaluate_checkpoints_diagnostics
from icl_opt.eval_ood import evaluate_runs_ood
from icl_opt.metrics import estimate_m_half, estimate_m_star, is_far_from_both
from icl_opt.plotting import generate_all_outputs, load_all_summaries


def make_ood_checkpoint_steps(total_steps: int) -> list[int]:
    """Log-spaced + linear checkpoints for plotting Q2 OOD error vs ID Delta_ridge through training."""
    if total_steps <= 200:
        return sorted({0, max(1, total_steps // 4), max(1, total_steps // 2), total_steps})
    log_pts = np.geomspace(max(1000, total_steps // 500), total_steps, num=12)
    lin_pts = np.linspace(0, total_steps, num=11)
    steps = {0, total_steps}
    for v in np.concatenate([log_pts, lin_pts]):
        s = int(round(float(v) / 1000.0) * 1000)
        if 0 <= s <= total_steps:
            steps.add(s)
    return sorted(steps)


def detect_worker_slots(workers_per_gpu: int) -> list[tuple[int | None, int]]:
    """Return list of (gpu_index_or_None, slot_id) for parallel dispatch."""
    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if n_gpus == 0:
        return [(None, i) for i in range(max(1, workers_per_gpu))]
    slots: list[tuple[int | None, int]] = []
    slot_id = 0
    for _ in range(max(1, workers_per_gpu)):
        for g in range(n_gpus):
            slots.append((g, slot_id))
            slot_id += 1
    return slots


def _run_one_job(cfg: TrainConfig, job_dir: Path, gpu_idx: int | None) -> dict:
    """Launch a single isolated worker subprocess pinned to gpu_idx."""
    run_dir = Path(cfg.output_dir) / cfg.run_id
    summary_path = run_dir / "summary.json"
    if cfg.resume and summary_path.exists():
        with summary_path.open("r", encoding="utf-8") as f:
            existing = json.load(f)
        if existing.get("status") == "completed":
            return existing

    job_dir.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = job_dir / f"{cfg.run_id}.json"
    with cfg_path.open("w", encoding="utf-8") as f:
        json.dump(cfg.to_dict(), f, indent=2)

    env = os.environ.copy()
    if gpu_idx is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_idx)
    env.setdefault("OMP_NUM_THREADS", "2")
    env.setdefault("MKL_NUM_THREADS", "2")
    src_root = str(Path(__file__).resolve().parents[1])
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{src_root}:{existing_pp}" if existing_pp else src_root

    log_path = run_dir / "train.log"
    cmd = [sys.executable, "-m", "icl_opt.worker", "--config", str(cfg_path)]
    with log_path.open("w", encoding="utf-8") as lf:
        proc = subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT, check=False)

    if summary_path.exists():
        with summary_path.open("r", encoding="utf-8") as f:
            return json.load(f)

    return {
        "status": f"failed(rc={proc.returncode})",
        "run_id": cfg.run_id,
        "optimizer": cfg.optim.name,
        "log_path": str(log_path),
    }


def run_jobs_parallel(
    jobs: list[TrainConfig],
    exp_dir: Path,
    workers_per_gpu: int,
    stage_name: str,
) -> list[dict]:
    """Execute a list of TrainConfigs across all GPUs with longest-job-first scheduling."""
    if not jobs:
        return []

    slots = detect_worker_slots(workers_per_gpu)
    slot_queue: Queue[tuple[int | None, int]] = Queue()
    for s in slots:
        slot_queue.put(s)

    job_dir = exp_dir / "job_configs" / stage_name
    total = len(jobs)
    done = 0
    results: list[dict] = []
    t0 = time.perf_counter()
    print(f"\n=== [{stage_name}] Dispatching {total} jobs across {len(slots)} worker slot(s) ===", flush=True)

    def _wrapped(cfg: TrainConfig) -> dict:
        gpu_idx, slot_id = slot_queue.get()
        try:
            return _run_one_job(cfg, job_dir, gpu_idx)
        finally:
            slot_queue.put((gpu_idx, slot_id))

    ordered_jobs = sorted(
        jobs,
        key=lambda j: (-j.total_steps, -j.batch_size, 0 if j.optim.name == "muon" else 1),
    )

    with ThreadPoolExecutor(max_workers=len(slots)) as pool:
        future_map = {pool.submit(_wrapped, job): job for job in ordered_jobs}
        for fut in as_completed(future_map):
            res = fut.result()
            results.append(res)
            done += 1
            elapsed = time.perf_counter() - t0
            eta_min = (elapsed / done) * (total - done) / 60.0
            print(
                f"  [{stage_name}] {done}/{total} | {res.get('run_id')} | "
                f"status={res.get('status')} | new_dr={res.get('final_new_delta_ridge', float('nan')):.3e} | "
                f"ETA ~{eta_min:.1f}m",
                flush=True,
            )

    return results


def _fixed_warmup_steps(pcfg: PipelineConfig) -> int:
    """Shared warmup length so 500K and 1M runs share identical early trajectories."""
    return max(1, int(round(0.05 * pcfg.base_steps)))


def stage0_benchmark(pcfg: PipelineConfig, exp_dir: Path) -> dict:
    """Measure real steps/sec on this machine for SGD, Adam, Muon at BS=256 and print ETA."""
    bench_steps = 300
    jobs = [
        TrainConfig(
            run_id=f"bench_{opt}_bs256",
            output_dir=str(exp_dir / "benchmark"),
            seed=0,
            task=TaskConfig(num_tasks=None),
            model=ModelConfig(),
            optim=OptimizerConfig(
                name=opt,
                lr=1e-3,
                aux_lr=1e-3 if opt == "muon" else None,
                schedule=pcfg.schedule,
                warmup_steps=15,
                use_ema=pcfg.use_ema,
                ema_decay=pcfg.ema_decay,
            ),
            batch_size=256,
            total_steps=bench_steps,
            eval_every=bench_steps,
            eval_batches=2,
            save_checkpoints=False,
            save_best_checkpoint=False,
            log_wandb_artifacts=False,
            use_compile=pcfg.use_compile,
            wandb_project=None,
            resume=False,
        )
        for opt in pcfg.optimizers
    ]
    res = run_jobs_parallel(jobs, exp_dir, workers_per_gpu=pcfg.workers_per_gpu, stage_name="stage0_benchmark")
    n_slots = len(detect_worker_slots(pcfg.workers_per_gpu))
    mean_sps = float(np.mean([r.get("steps_per_sec", 0.0) for r in res if r.get("steps_per_sec", 0.0) > 0]))
    # Revised proposal workload: ~16 pilot + 51 seed-0 + ~95 seeds 1..4 focused + 10 Raventos check ~= 130M steps
    est_total_steps = (
        16 * pcfg.pilot_steps
        + (3 * 8 * pcfg.base_steps + 3 * 9 * pcfg.long_steps)
        + (len(pcfg.seeds) - 1) * (3 * (1 + 4) * pcfg.base_steps + 3 * 5 * pcfg.long_steps)
        + (10 * pcfg.base_steps if pcfg.run_raventos_check else 0)
    )
    est_hours = est_total_steps / max(mean_sps * n_slots * 3600.0, 1e-6)
    summary = {
        "n_gpus": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "worker_slots": n_slots,
        "mean_steps_per_sec_per_worker": mean_sps,
        "estimated_total_steps": est_total_steps,
        "estimated_total_hours": est_hours,
        "per_run": res,
    }
    with (exp_dir / "benchmark_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(
        f"[Benchmark] {n_slots} slots @ {mean_sps:.1f} steps/s each -> "
        f"~{est_hours:.1f}h estimated for ~{est_total_steps / 1e6:.1f}M total steps.",
        flush=True,
    )
    return summary


def _pick_best_pilot(records: list[dict], require_late_stability: bool = False) -> dict | None:
    valid = [
        r
        for r in records
        if r.get("status") == "completed"
        and r.get("final_new_delta_ridge") is not None
        and math.isfinite(float(r["final_new_delta_ridge"]))
    ]
    if not valid:
        return None
    if require_late_stability:
        stable = [
            r
            for r in valid
            if r.get("mid_new_delta_ridge") is None
            or float(r["final_new_delta_ridge"]) <= float(r["mid_new_delta_ridge"]) * 1.10
        ]
        if stable:
            valid = stable
    return min(valid, key=lambda r: float(r["final_new_delta_ridge"]))


def stage1_lr_pilot(pcfg: PipelineConfig, exp_dir: Path) -> dict:
    """Tune LR once at M=inf, BS=256. Muon reuses Adam's tuned LR for Adam-handled params.

    Per revised proposal:
      - SGD stays in the comparison either way; if pilot Delta_ridge >= 0.03, its thresholds
        are flagged as reflecting unfinished training.
    """
    tuned_path = exp_dir / "tuned_lrs.json"
    runs_dir = str(exp_dir / "runs")
    warmup = _fixed_warmup_steps(pcfg)

    # Pass 1: Adam and SGD (so Adam's tuned LR is known before launching Muon!)
    pass1_opts = [o for o in pcfg.optimizers if o != "muon"]
    pass1_jobs: list[TrainConfig] = []
    for opt in pass1_opts:
        lr_grid = pcfg.sgd_lr_grid if opt == "sgd" else pcfg.adam_lr_grid
        for lr in lr_grid:
            lr_tag = f"{lr:.0e}".replace("+", "")
            pass1_jobs.append(
                TrainConfig(
                    run_id=f"pilot_{opt}_lr{lr_tag}",
                    output_dir=runs_dir,
                    seed=pcfg.seeds[0],
                    task=TaskConfig(num_tasks=None),
                    model=ModelConfig(),
                    optim=OptimizerConfig(
                        name=opt,
                        lr=lr,
                        aux_lr=None,
                        momentum=0.9,
                        schedule=pcfg.schedule,
                        warmup_steps=warmup,
                        use_ema=pcfg.use_ema,
                        ema_decay=pcfg.ema_decay,
                    ),
                    batch_size=256,
                    total_steps=pcfg.pilot_steps,
                    eval_every=max(1, min(pcfg.eval_every, pcfg.pilot_steps // 5)),
                    eval_batches=pcfg.eval_batches,
                    save_checkpoints=True,
                    save_best_checkpoint=False,
                    log_wandb_artifacts=pcfg.log_wandb_artifacts,
                    use_compile=pcfg.use_compile,
                    wandb_project=pcfg.wandb_project,
                    wandb_entity=pcfg.wandb_entity,
                    wandb_group="stage1_pilot",
                    wandb_tags=["pilot", opt, pcfg.schedule],
                )
            )

    pass1_res = run_jobs_parallel(pass1_jobs, exp_dir, pcfg.workers_per_gpu, stage_name="stage1_pilot_adam_sgd")

    tuned: dict[str, dict] = {}
    for opt in pass1_opts:
        best = _pick_best_pilot([r for r in pass1_res if r.get("optimizer") == opt])
        if best is None:
            tuned[opt] = {"active": False, "reason": "all_pilot_runs_failed_or_diverged"}
            continue
        dr = float(best["final_new_delta_ridge"])
        flagged = dr >= pcfg.ridge_level_threshold
        tuned[opt] = {
            "active": True,
            "lr": float(best["lr"]),
            "aux_lr": None,
            "pilot_delta_ridge": dr,
            "reached_ridge_level": not flagged,
            "threshold_flagged": flagged,
            "pilot_run_id": best["run_id"],
        }
        if flagged:
            print(
                f"[Stage 1] NOTE: {opt} kept in comparison with flagged thresholds "
                f"(pilot Delta_ridge={dr:.4f} >= {pcfg.ridge_level_threshold}).",
                flush=True,
            )

    # Pass 2: Muon reuses Adam's tuned LR for its Adam-handled parameters (or explicit override)
    if "muon" in pcfg.optimizers:
        if pcfg.muon_aux_lr_override is not None:
            adam_lr = float(pcfg.muon_aux_lr_override)
        elif "adam" in tuned and tuned["adam"].get("active"):
            adam_lr = float(tuned["adam"]["lr"])
        else:
            adam_lr = 1e-3
        aux_tag = f"{adam_lr:.0e}".replace("+", "")
        muon_jobs: list[TrainConfig] = []
        for lr in pcfg.muon_lr_grid:
            lr_tag = f"{lr:.0e}".replace("+", "")
            muon_jobs.append(
                TrainConfig(
                    run_id=f"pilot_muon_lr{lr_tag}_aux{aux_tag}",
                    output_dir=runs_dir,
                    seed=pcfg.seeds[0],
                    task=TaskConfig(num_tasks=None),
                    model=ModelConfig(),
                    optim=OptimizerConfig(
                        name="muon",
                        lr=lr,
                        aux_lr=adam_lr,
                        momentum=0.95,
                        schedule=pcfg.schedule,
                        warmup_steps=warmup,
                        use_ema=pcfg.use_ema,
                        ema_decay=pcfg.ema_decay,
                    ),
                    batch_size=256,
                    total_steps=pcfg.pilot_steps,
                    eval_every=max(1, min(pcfg.eval_every, pcfg.pilot_steps // 5)),
                    eval_batches=pcfg.eval_batches,
                    save_checkpoints=True,
                    save_best_checkpoint=False,
                    log_wandb_artifacts=pcfg.log_wandb_artifacts,
                    use_compile=pcfg.use_compile,
                    wandb_project=pcfg.wandb_project,
                    wandb_entity=pcfg.wandb_entity,
                    wandb_group="stage1_pilot",
                    wandb_tags=["pilot", "muon", pcfg.schedule],
                )
            )
        pass2_res = run_jobs_parallel(muon_jobs, exp_dir, pcfg.workers_per_gpu, stage_name="stage1_pilot_muon")
        best_muon = _pick_best_pilot(pass2_res, require_late_stability=(pcfg.pilot_steps >= pcfg.long_steps))
        if best_muon is None:
            tuned["muon"] = {"active": False, "reason": "all_pilot_runs_failed_or_diverged"}
        else:
            dr = float(best_muon["final_new_delta_ridge"])
            flagged = dr >= pcfg.ridge_level_threshold
            tuned["muon"] = {
                "active": True,
                "lr": float(best_muon["lr"]),
                "aux_lr": adam_lr,
                "pilot_delta_ridge": dr,
                "reached_ridge_level": not flagged,
                "threshold_flagged": flagged,
                "pilot_run_id": best_muon["run_id"],
            }

    with tuned_path.open("w", encoding="utf-8") as f:
        json.dump(tuned, f, indent=2)
    print(f"[Stage 1] Tuned LRs saved -> {tuned_path}\n{json.dumps(tuned, indent=2)}", flush=True)
    return tuned


def _make_e1_job(
    pcfg: PipelineConfig,
    exp_dir: Path,
    opt: OptimizerName,
    lr: float,
    aux_lr: float | None,
    num_tasks: int | None,
    seed: int,
    total_steps: int,
    batch_size: int = 256,
    schedule: ScheduleName | None = None,
    use_ema: bool | None = None,
    run_prefix: str = "e1",
    extra_tags: list[str] | None = None,
) -> TrainConfig:
    sched = schedule or pcfg.schedule
    ema_flag = pcfg.use_ema if use_ema is None else use_ema
    m_label = "inf" if num_tasks is None else str(num_tasks)
    step_tag = f"{total_steps // 1000}k" if total_steps >= 1000 else f"{total_steps}"
    run_id = f"{run_prefix}_{opt}_M_{m_label}_bs{batch_size}_{step_tag}_s{seed}"
    is_inf = num_tasks is None

    if is_inf:
        ckpt_steps = make_ood_checkpoint_steps(total_steps)
    else:
        ckpt_set = {total_steps}
        if total_steps >= pcfg.long_steps:
            ckpt_set.add(pcfg.base_steps)
        if pcfg.finite_ckpt_every > 0:
            ckpt_set.update(range(pcfg.finite_ckpt_every, total_steps + 1, pcfg.finite_ckpt_every))
        ckpt_steps = sorted(ckpt_set)

    tags = [run_prefix, opt, f"M_{m_label}", f"bs{batch_size}", f"steps_{step_tag}", f"seed{seed}", sched]
    if extra_tags:
        tags.extend(extra_tags)

    return TrainConfig(
        run_id=run_id,
        output_dir=str(exp_dir / "runs"),
        seed=seed,
        task=TaskConfig(num_tasks=num_tasks),
        model=ModelConfig(),
        optim=OptimizerConfig(
            name=opt,
            lr=lr,
            aux_lr=aux_lr,
            momentum=0.95 if opt == "muon" else 0.9,
            schedule=sched,
            warmup_steps=_fixed_warmup_steps(pcfg) if sched == "constant_warmup" else None,
            use_ema=ema_flag,
            ema_decay=pcfg.ema_decay,
        ),
        batch_size=batch_size,
        total_steps=total_steps,
        eval_every=pcfg.eval_every,
        eval_batches=pcfg.eval_batches,
        save_checkpoints=True,
        save_best_checkpoint=True,
        checkpoint_steps=ckpt_steps,
        log_wandb_artifacts=pcfg.log_wandb_artifacts,
        use_compile=pcfg.use_compile,
        wandb_project=pcfg.wandb_project,
        wandb_entity=pcfg.wandb_entity,
        wandb_group=f"{run_prefix}_{opt}",
        wandb_tags=tags,
    )


def stage2_grid_seed0(pcfg: PipelineConfig, exp_dir: Path, tuned: dict) -> list[dict]:
    """Seed 0 runs the entire grid: M in 2^2..2^8 & M=inf @ 500K; M in 2^9..2^15 @ 1M (read at 500K & 1M)."""
    m_half_only = default_m_half_only_grid()
    m_star_grid = default_m_star_grid()
    seed0 = pcfg.seeds[0]
    jobs: list[TrainConfig] = []

    for opt, info in tuned.items():
        if not info.get("active"):
            continue
        lr = float(info["lr"])
        aux_lr = info.get("aux_lr")
        # M = inf baseline at 500K steps (with dense checkpoints for E2)
        jobs.append(_make_e1_job(pcfg, exp_dir, opt, lr, aux_lr, None, seed0, total_steps=pcfg.base_steps))
        # M_{1/2}-only lower grid (2^2 .. 2^8) at 500K steps
        for m in m_half_only:
            jobs.append(_make_e1_job(pcfg, exp_dir, opt, lr, aux_lr, m, seed0, total_steps=pcfg.base_steps))
        # M* grid (2^9 .. 2^15) at 1M steps (provides both 500K and 1M readings from same run!)
        for m in m_star_grid:
            jobs.append(_make_e1_job(pcfg, exp_dir, opt, lr, aux_lr, m, seed0, total_steps=pcfg.long_steps))

    results = run_jobs_parallel(jobs, exp_dir, pcfg.workers_per_gpu, stage_name="stage2_grid_seed0")

    # Auto-check bracketing of M* on seed 0: if any optimizer's M* falls off the edge of 2^9..2^15,
    # automatically run 1 extra bracket point (2^8 @ 1M or 2^16 @ 1M) on seed 0!
    summaries = load_all_summaries(exp_dir / "runs")
    ext_jobs: list[TrainConfig] = []
    for opt, info in tuned.items():
        if not info.get("active"):
            continue
        long_runs = {
            int(s["num_tasks"]): s
            for s in summaries
            if s["run_id"].startswith("e1_")
            and s["optimizer"] == opt
            and int(s["seed"]) == seed0
            and s.get("num_tasks") is not None
            and s.get("mid_new_delta_ridge") is not None
            and int(s["total_steps"]) >= pcfg.long_steps
        }
        if len(long_runs) < 2:
            continue
        ms = sorted(long_runs)
        m_star = estimate_m_star(
            ms,
            [long_runs[m]["mid_new_delta_ridge"] for m in ms],
            [long_runs[m]["final_new_delta_ridge"] for m in ms],
        )
        if m_star["status"] == "below_grid_min" and ms[0] > 4:
            extra_m = max(4, ms[0] // 2)
            print(f"[Stage 2] {opt} M* below {ms[0]}; adding bracket run M={extra_m} @ 1M steps.", flush=True)
            ext_jobs.append(
                _make_e1_job(
                    pcfg, exp_dir, opt, float(info["lr"]), info.get("aux_lr"), extra_m, seed0, pcfg.long_steps
                )
            )
        elif m_star["status"] == "above_grid_max":
            extra_m = ms[-1] * 2
            print(f"[Stage 2] {opt} M* above {ms[-1]}; adding bracket run M={extra_m} @ 1M steps.", flush=True)
            ext_jobs.append(
                _make_e1_job(
                    pcfg, exp_dir, opt, float(info["lr"]), info.get("aux_lr"), extra_m, seed0, pcfg.long_steps
                )
            )

    if ext_jobs:
        results.extend(run_jobs_parallel(ext_jobs, exp_dir, pcfg.workers_per_gpu, stage_name="stage2_bracket_ext"))
    return results


def _select_seed0_threshold_windows(
    summaries: list[dict],
    opt: str,
    seed0: int,
    pcfg: PipelineConfig,
) -> tuple[list[int], list[int], dict]:
    """Select (short_500k_ms, long_1m_ms) around each optimizer's seed-0 M* and M_{1/2}."""
    e1_seed0 = [
        s
        for s in summaries
        if s["run_id"].startswith("e1_")
        and s["optimizer"] == opt
        and int(s["seed"]) == seed0
        and s.get("num_tasks") is not None
    ]
    # Prefer long (1M) run if both 500K and 1M exist for the same M
    by_m_long: dict[int, dict] = {}
    by_m_500k: dict[int, dict] = {}
    for s in e1_seed0:
        m = int(s["num_tasks"])
        if int(s["total_steps"]) >= pcfg.long_steps and s.get("mid_new_delta_ridge") is not None:
            by_m_long[m] = s
            by_m_500k[m] = {
                "seen_d_rel": s.get("mid_seen_d_rel"),
                "seen_delta_ridge": s.get("mid_seen_delta_ridge"),
                "seen_delta_dmmse": s.get("mid_seen_delta_dmmse"),
            }
        elif m not in by_m_500k:
            by_m_500k[m] = {
                "seen_d_rel": s.get("final_seen_d_rel"),
                "seen_delta_ridge": s.get("final_seen_delta_ridge"),
                "seen_delta_dmmse": s.get("final_seen_delta_dmmse"),
            }

    long_ms = sorted(by_m_long)
    all_ms = sorted(by_m_500k)
    m_star_info = (
        estimate_m_star(
            long_ms,
            [by_m_long[m]["mid_new_delta_ridge"] for m in long_ms],
            [by_m_long[m]["final_new_delta_ridge"] for m in long_ms],
        )
        if len(long_ms) >= 2
        else {"log2_m_star": None, "status": "insufficient_points"}
    )
    m_half_info = (
        estimate_m_half(
            all_ms,
            [float(by_m_500k[m].get("seen_d_rel", float("nan"))) for m in all_ms],
            far_from_both_flags=[
                is_far_from_both(
                    by_m_500k[m].get("seen_delta_ridge"),
                    by_m_500k[m].get("seen_delta_dmmse"),
                    threshold=pcfg.off_line_threshold,
                )
                for m in all_ms
            ],
        )
        if len(all_ms) >= 2
        else {"log2_m_half": None, "status": "insufficient_points"}
    )

    def _window(grid: list[int], target_log2: float | None, radius: int) -> list[int]:
        if not grid:
            return []
        if target_log2 is None:
            return grid
        center_idx = int(np.argmin([abs(math.log2(m) - target_log2) for m in grid]))
        lo = max(0, center_idx - radius)
        hi = min(len(grid), center_idx + radius + 1)
        return grid[lo:hi]

    long_window = set(_window(long_ms, m_star_info.get("log2_m_star"), pcfg.focus_radius))
    half_window = set(_window(all_ms, m_half_info.get("log2_m_half"), pcfg.focus_radius))

    # Any M in half_window that is already in long_window runs to 1M (gives 500K + 1M in one run!)
    short_500k_ms = sorted(half_window - long_window)
    long_1m_ms = sorted(long_window)
    diag = {"seed0_m_star": m_star_info, "seed0_m_half_500k": m_half_info}
    return short_500k_ms, long_1m_ms, diag


def stage3_grid_multiseed(pcfg: PipelineConfig, exp_dir: Path, tuned: dict) -> list[dict]:
    """Run seeds 2..5 (0-indexed 1..4) at M=inf + threshold windows, plus optional Raventós check."""
    seed0 = pcfg.seeds[0]
    extra_seeds = pcfg.seeds[1:]
    summaries = load_all_summaries(exp_dir / "runs")
    m_half_only = default_m_half_only_grid()
    m_star_grid = default_m_star_grid()

    jobs: list[TrainConfig] = []
    stage3_plan: dict[str, dict] = {}

    for opt, info in tuned.items():
        if not info.get("active"):
            continue
        lr = float(info["lr"])
        aux_lr = info.get("aux_lr")

        if pcfg.full_multiseed:
            short_ms = m_half_only
            long_ms = m_star_grid
            diag = {"mode": "full_multiseed"}
        else:
            short_ms, long_ms, diag = _select_seed0_threshold_windows(summaries, opt, seed0, pcfg)

        stage3_plan[opt] = {"short_500k_ms": short_ms, "long_1m_ms": long_ms, **diag}

        for seed in extra_seeds:
            # Always run M=inf at 500K with dense checkpoints for E2 OOD
            jobs.append(_make_e1_job(pcfg, exp_dir, opt, lr, aux_lr, None, seed, total_steps=pcfg.base_steps))
            for m in short_ms:
                jobs.append(_make_e1_job(pcfg, exp_dir, opt, lr, aux_lr, m, seed, total_steps=pcfg.base_steps))
            for m in long_ms:
                jobs.append(_make_e1_job(pcfg, exp_dir, opt, lr, aux_lr, m, seed, total_steps=pcfg.long_steps))

    # Optional replication check against Raventós et al. [2]:
    # Adam under decaying triangle schedule, BS=256 and BS=512, 5 M values around 2^11.5, seed 0
    if pcfg.run_raventos_check and "adam" in tuned and tuned["adam"].get("active"):
        rav_ms = default_raventos_check_grid()
        adam_lr = float(tuned["adam"]["lr"])
        stage3_plan["raventos_check"] = {"optimizer": "adam", "lr": adam_lr, "ms": rav_ms, "batch_sizes": [256, 512]}
        for m in rav_ms:
            for bs in (256, 512):
                jobs.append(
                    _make_e1_job(
                        pcfg,
                        exp_dir,
                        "adam",
                        adam_lr,
                        None,
                        m,
                        seed=seed0,
                        total_steps=pcfg.base_steps,
                        batch_size=bs,
                        schedule="one_cycle_triangle",
                        use_ema=False,
                        run_prefix="ravcheck",
                        extra_tags=["raventos_check"],
                    )
                )

    with (exp_dir / "stage3_plan.json").open("w", encoding="utf-8") as f:
        json.dump(stage3_plan, f, indent=2)

    return run_jobs_parallel(jobs, exp_dir, pcfg.workers_per_gpu, stage_name="stage3_grid_multiseed")


def stage4_eval_ood(pcfg: PipelineConfig, exp_dir: Path) -> list[dict]:
    """Run E2 OOD probes on all saved M=inf checkpoints."""
    runs_dir = exp_dir / "runs"
    run_dirs = sorted(runs_dir.glob("e1_*_M_inf_*"))
    out_path = exp_dir / "ood_results.json"
    print(f"\n=== [stage4_eval_ood] Evaluating {len(run_dirs)} M=inf run(s) ===", flush=True)
    return evaluate_runs_ood(run_dirs, out_path, n_eval=pcfg.ood_n_eval)


def stage5_diagnostics(pcfg: PipelineConfig, exp_dir: Path) -> list[dict]:
    """Run mechanistic diagnostics on final M=inf checkpoints."""
    runs_dir = exp_dir / "runs"
    ckpts: list[Path] = []
    for run_dir in sorted(runs_dir.glob("e1_*_M_inf_*")):
        found = sorted((run_dir / "checkpoints").glob("step_*.pt"))
        if found:
            ckpts.append(found[-1])
    out_path = exp_dir / "diagnostics_results.json"
    print(f"\n=== [stage5_diagnostics] Analyzing {len(ckpts)} final M=inf checkpoint(s) ===", flush=True)
    return evaluate_checkpoints_diagnostics(ckpts, out_path, n_eval=pcfg.diag_n_eval)


def stage6_plot_and_sync(pcfg: PipelineConfig, exp_dir: Path) -> dict:
    """Generate plots + report.md, upload plots & results artifact to W&B, optionally sync to S3."""
    print(f"\n=== [stage6_plot] Generating figures and report in {exp_dir} ===", flush=True)
    thresholds = generate_all_outputs(exp_dir, off_line_threshold=pcfg.off_line_threshold)

    if pcfg.wandb_project and os.environ.get("WANDB_MODE", "") != "disabled":
        try:
            import wandb

            wb = wandb.init(
                project=pcfg.wandb_project,
                entity=pcfg.wandb_entity,
                group="summary",
                name=f"summary_{exp_dir.name}",
                reinit=True,
                settings=wandb.Settings(silent=True),
            )
            images = {}
            for png in sorted((exp_dir / "plots").glob("*.png")):
                images[png.stem] = wandb.Image(str(png))
            if images:
                wb.log(images)
            if pcfg.log_wandb_artifacts:
                res_art = wandb.Artifact(name=f"results-{exp_dir.name}", type="results")
                for fname in [
                    "report.md",
                    "thresholds.json",
                    "tuned_lrs.json",
                    "ood_results.json",
                    "diagnostics_results.json",
                    "benchmark_summary.json",
                    "stage3_plan.json",
                ]:
                    fpath = exp_dir / fname
                    if fpath.exists():
                        res_art.add_file(str(fpath))
                if (exp_dir / "plots").exists():
                    res_art.add_dir(str(exp_dir / "plots"), name="plots")
                wb.log_artifact(res_art, aliases=["latest"])
            wb.finish()
        except Exception as exc:
            print(f"[stage6] W&B summary upload skipped ({exc}).", flush=True)

    if pcfg.s3_uri:
        print(f"[stage6] Syncing {exp_dir} -> {pcfg.s3_uri}", flush=True)
        subprocess.run(["aws", "s3", "sync", str(exp_dir), pcfg.s3_uri], check=False)

    return thresholds


def run_pipeline(pcfg: PipelineConfig, stages: list[int]) -> None:
    exp_dir = Path(pcfg.exp_dir)
    exp_dir.mkdir(parents=True, exist_ok=True)
    with (exp_dir / "pipeline_config.json").open("w", encoding="utf-8") as f:
        json.dump(pcfg.__dict__, f, indent=2)

    if 0 in stages:
        stage0_benchmark(pcfg, exp_dir)

    tuned_path = exp_dir / "tuned_lrs.json"
    if 1 in stages:
        tuned = stage1_lr_pilot(pcfg, exp_dir)
    elif tuned_path.exists():
        tuned = json.loads(tuned_path.read_text(encoding="utf-8"))
    else:
        tuned = {
            opt: {
                "active": True,
                "lr": 1e-3 if opt == "adam" else 1e-2,
                "aux_lr": 1e-3 if opt == "muon" else None,
                "threshold_flagged": False,
            }
            for opt in pcfg.optimizers
        }

    if 2 in stages:
        stage2_grid_seed0(pcfg, exp_dir, tuned)
    if 3 in stages:
        stage3_grid_multiseed(pcfg, exp_dir, tuned)
    if 4 in stages:
        stage4_eval_ood(pcfg, exp_dir)
    if 5 in stages:
        stage5_diagnostics(pcfg, exp_dir)
    if 6 in stages:
        stage6_plot_and_sync(pcfg, exp_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="Automated CS 182 ICL Optimizer Experiment Pipeline.")
    parser.add_argument("--exp-dir", type=str, default="experiments/main")
    parser.add_argument(
        "--schedule",
        type=str,
        choices=["constant_warmup", "one_cycle_triangle"],
        default="constant_warmup",
    )
    parser.add_argument("--base-steps", type=int, default=500_000, help="Base budget (500K) for M=inf & M<=2^8.")
    parser.add_argument("--long-steps", type=int, default=1_000_000, help="2x budget (1M) for M* grid (M>=2^9).")
    parser.add_argument("--pilot-steps", type=int, default=500_000, help="Steps for Stage 1 M=inf LR tuning pilot.")
    parser.add_argument("--eval-every", type=int, default=10_000)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--optimizers", type=str, nargs="+", default=["sgd", "adam", "muon"])
    parser.add_argument(
        "--muon-aux-lr",
        type=float,
        default=None,
        help="Optional override for Muon's auxiliary Adam LR in Stage 1 (default: reuse Adam's tuned LR or 1e-3).",
    )
    parser.add_argument(
        "--muon-lr-grid",
        type=float,
        nargs="+",
        default=None,
        help="Optional override for Stage 1 Muon LR grid (e.g. 1e-4 3e-4 5e-4 1e-3).",
    )
    parser.add_argument("--no-ema", action="store_true", help="Disable EMA weight evaluation.")
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--workers-per-gpu", type=int, default=6)
    parser.add_argument(
        "--full-multiseed",
        action="store_true",
        help="Run all seeds on the entire 17-point M grid instead of focusing seeds 2..5 around thresholds.",
    )
    parser.add_argument(
        "--no-raventos-check",
        action="store_true",
        help="Skip optional 10-run Raventós et al. [2] replication check (Adam, triangle LR, BS 256 & 512).",
    )
    parser.add_argument(
        "--finite-ckpt-every",
        type=int,
        default=0,
        help="Optional periodic checkpoint interval for finite-M runs (0 = best_ridge + 500K/final only).",
    )
    parser.add_argument("--no-wandb-artifacts", action="store_true", help="Disable W&B Model Artifact uploads.")
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--wandb-project", type=str, default="icl_regression")
    parser.add_argument("--wandb-entity", type=str, default="cs182-proj")
    parser.add_argument("--no-wandb", action="store_true")
    parser.add_argument("--s3-uri", type=str, default=None, help="Optional s3://bucket/prefix sync at finish.")
    parser.add_argument(
        "--stages",
        type=int,
        nargs="+",
        default=[0, 1, 2, 3, 4, 5, 6],
        help="Subset of stages 0..6 to execute.",
    )
    args = parser.parse_args()

    pcfg = PipelineConfig(
        exp_dir=args.exp_dir,
        schedule=args.schedule,  # type: ignore[arg-type]
        base_steps=args.base_steps,
        long_steps=args.long_steps,
        pilot_steps=args.pilot_steps,
        eval_every=args.eval_every,
        seeds=args.seeds,
        optimizers=args.optimizers,  # type: ignore[arg-type]
        muon_aux_lr_override=args.muon_aux_lr,
        **({"muon_lr_grid": args.muon_lr_grid} if args.muon_lr_grid else {}),
        use_ema=not args.no_ema,
        ema_decay=args.ema_decay,
        workers_per_gpu=args.workers_per_gpu,
        full_multiseed=args.full_multiseed,
        run_raventos_check=not args.no_raventos_check,
        finite_ckpt_every=args.finite_ckpt_every,
        log_wandb_artifacts=not args.no_wandb_artifacts,
        use_compile=not args.no_compile,
        wandb_project=None if args.no_wandb else args.wandb_project,
        wandb_entity=args.wandb_entity,
        s3_uri=args.s3_uri,
    )
    run_pipeline(pcfg, stages=args.stages)


if __name__ == "__main__":
    main()
