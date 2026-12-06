"""Fully automated, resumable, multi-GPU end-to-end experiment pipeline.

Stages:
  0 (benchmark):     Quick GPU throughput & ETA benchmark.
  1 (pilot):         Per-optimizer LR tuning at M=inf, BS=256 (incl. Muon aux Adam LR coordinate sweep).
  2 (grid_seed0):    Seed-0 full E1 grid (M in 2^2..2^15 at BS=256, 2^9..2^15 at BS=512, M=inf).
  3 (grid_multiseed):Auto-focused (or full) seeds 1..2 + 1-seed step-doubling check near M*.
  4 (eval_ood):      E2 OOD probes on all M=inf checkpoints across training.
  5 (diagnostics):   Mechanistic probes (weight spectra, hidden eRank, head asymmetry).
  6 (plot):          Generate NeurIPS-style figures, thresholds.json, report.md, optional S3/W&B upload.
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
    default_m_star_grid,
)
from icl_opt.diagnostics import evaluate_checkpoints_diagnostics
from icl_opt.eval_ood import evaluate_runs_ood
from icl_opt.metrics import estimate_m_half, estimate_m_star
from icl_opt.plotting import generate_all_outputs, load_all_summaries


def make_ood_checkpoint_steps(total_steps: int) -> list[int]:
    """Log-spaced + linear checkpoints for plotting Q2 OOD error vs ID Delta_ridge through training."""
    if total_steps <= 200:
        return sorted({0, max(1, total_steps // 4), max(1, total_steps // 2), total_steps})
    log_pts = np.geomspace(max(1000, total_steps // 500), total_steps, num=12)
    lin_pts = np.linspace(0, total_steps, num=11)
    steps = {0, total_steps}
    for v in np.concatenate([log_pts, lin_pts]):
        # Snap to nearest 1000 steps for cleanliness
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
    # Ensure src/ is importable if running without editable install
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
    """Execute a list of TrainConfigs across all GPUs with worker packing."""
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

    with ThreadPoolExecutor(max_workers=len(slots)) as pool:
        future_map = {pool.submit(_wrapped, job): job for job in jobs}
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


def stage0_benchmark(pcfg: PipelineConfig, exp_dir: Path) -> dict:
    """Measure real steps/sec on this machine for Adam, Muon, SGD and print 24h sizing ETA."""
    bench_steps = 300
    jobs = [
        TrainConfig(
            run_id=f"bench_{opt}_bs{bs}",
            output_dir=str(exp_dir / "benchmark"),
            seed=0,
            task=TaskConfig(num_tasks=None),
            model=ModelConfig(),
            optim=OptimizerConfig(name=opt, lr=1e-3, aux_lr=1e-3, schedule=pcfg.schedule),
            batch_size=bs,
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
        for bs in (256, 512)
    ]
    res = run_jobs_parallel(jobs, exp_dir, workers_per_gpu=pcfg.workers_per_gpu, stage_name="stage0_benchmark")
    n_slots = len(detect_worker_slots(pcfg.workers_per_gpu))
    # Estimate total full-run hours assuming ~160 focused 500K-step runs (or 234 full)
    mean_sps = float(np.mean([r.get("steps_per_sec", 0.0) for r in res if r.get("steps_per_sec", 0.0) > 0]))
    est_runs = 234 if pcfg.full_3seed else 155
    est_hours = (est_runs * pcfg.total_steps) / max(mean_sps * n_slots * 3600.0, 1e-6)
    summary = {
        "n_gpus": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "worker_slots": n_slots,
        "mean_steps_per_sec_per_worker": mean_sps,
        "estimated_runs": est_runs,
        "estimated_total_hours": est_hours,
        "per_run": res,
    }
    with (exp_dir / "benchmark_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(
        f"[Benchmark] {n_slots} slots @ {mean_sps:.1f} steps/s each -> "
        f"~{est_hours:.1f}h estimated for {est_runs} runs of {pcfg.total_steps} steps.",
        flush=True,
    )
    return summary


def stage1_lr_pilot(pcfg: PipelineConfig, exp_dir: Path) -> dict:
    """Coordinate-search LR tuning at M=inf, BS=256 for each optimizer."""
    tuned_path = exp_dir / "tuned_lrs.json"
    runs_dir = str(exp_dir / "runs")

    # Pass 1: sweep primary LR for SGD, Adam, and Muon (with default aux_lr=1e-3)
    jobs: list[TrainConfig] = []
    for opt in pcfg.optimizers:
        lr_grid = (
            pcfg.sgd_lr_grid
            if opt == "sgd"
            else pcfg.adam_lr_grid
            if opt == "adam"
            else pcfg.muon_lr_grid
        )
        for lr in lr_grid:
            aux_lr = 1e-3 if opt == "muon" else None
            lr_tag = f"{lr:.0e}".replace("+", "")
            jobs.append(
                TrainConfig(
                    run_id=f"pilot_{opt}_lr{lr_tag}" + ("_aux1e-03" if opt == "muon" else ""),
                    output_dir=runs_dir,
                    seed=0,
                    task=TaskConfig(num_tasks=None),
                    model=ModelConfig(),
                    optim=OptimizerConfig(
                        name=opt,
                        lr=lr,
                        aux_lr=aux_lr,
                        momentum=0.95 if opt == "muon" else 0.9,
                        schedule=pcfg.schedule,
                    ),
                    batch_size=256,
                    total_steps=pcfg.pilot_steps,
                    eval_every=max(1, pcfg.pilot_steps // 10),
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

    pass1_res = run_jobs_parallel(jobs, exp_dir, pcfg.workers_per_gpu, stage_name="stage1_pilot_pass1")

    def _pick_best(records: list[dict]) -> dict | None:
        valid = [
            r
            for r in records
            if r.get("status") == "completed"
            and r.get("final_new_delta_ridge") is not None
            and math.isfinite(float(r["final_new_delta_ridge"]))
        ]
        if not valid:
            return None
        return min(valid, key=lambda r: float(r["final_new_delta_ridge"]))

    tuned: dict[str, dict] = {}
    for opt in pcfg.optimizers:
        opt_recs = [r for r in pass1_res if r.get("optimizer") == opt]
        best = _pick_best(opt_recs)
        if best is None:
            tuned[opt] = {"active": False, "reason": "all_pilot_runs_failed_or_diverged"}
            continue
        tuned[opt] = {
            "active": True,
            "lr": float(best["lr"]),
            "aux_lr": best.get("aux_lr"),
            "pilot_delta_ridge": float(best["final_new_delta_ridge"]),
            "pilot_run_id": best["run_id"],
        }

    # Pass 2 for Muon: coordinate sweep over aux_lr at the best Muon matrix LR (Wen et al., 2026)
    if "muon" in tuned and tuned["muon"].get("active"):
        best_muon_lr = tuned["muon"]["lr"]
        lr_tag = f"{best_muon_lr:.0e}".replace("+", "")
        aux_jobs: list[TrainConfig] = []
        for aux_lr in pcfg.muon_aux_lr_grid:
            aux_tag = f"{aux_lr:.0e}".replace("+", "")
            aux_jobs.append(
                TrainConfig(
                    run_id=f"pilot_muon_lr{lr_tag}_aux{aux_tag}",
                    output_dir=runs_dir,
                    seed=0,
                    task=TaskConfig(num_tasks=None),
                    model=ModelConfig(),
                    optim=OptimizerConfig(
                        name="muon",
                        lr=best_muon_lr,
                        aux_lr=aux_lr,
                        momentum=0.95,
                        schedule=pcfg.schedule,
                    ),
                    batch_size=256,
                    total_steps=pcfg.pilot_steps,
                    eval_every=max(1, pcfg.pilot_steps // 10),
                    eval_batches=pcfg.eval_batches,
                    save_checkpoints=True,
                    save_best_checkpoint=False,
                    log_wandb_artifacts=pcfg.log_wandb_artifacts,
                    use_compile=pcfg.use_compile,
                    wandb_project=pcfg.wandb_project,
                    wandb_entity=pcfg.wandb_entity,
                    wandb_group="stage1_pilot",
                    wandb_tags=["pilot", "muon", "aux_sweep", pcfg.schedule],
                )
            )
        pass2_res = run_jobs_parallel(aux_jobs, exp_dir, pcfg.workers_per_gpu, stage_name="stage1_pilot_muon_aux")
        best_muon = _pick_best(pass2_res)
        if best_muon is not None:
            tuned["muon"].update(
                {
                    "aux_lr": float(best_muon["aux_lr"]),
                    "pilot_delta_ridge": float(best_muon["final_new_delta_ridge"]),
                    "pilot_run_id": best_muon["run_id"],
                }
            )

    # Proposal rule: drop SGD only if it cannot reach ridge-level loss in tuning pilot
    if "sgd" in tuned and tuned["sgd"].get("active"):
        if tuned["sgd"]["pilot_delta_ridge"] > pcfg.sgd_ridge_gap_threshold:
            tuned["sgd"]["active"] = False
            tuned["sgd"]["reason"] = (
                f"pilot_delta_ridge={tuned['sgd']['pilot_delta_ridge']:.4f} "
                f"> threshold={pcfg.sgd_ridge_gap_threshold}"
            )
            print(f"[Stage 1] Dropping SGD: {tuned['sgd']['reason']}", flush=True)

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
    batch_size: int,
    seed: int,
    total_steps: int | None = None,
    tag_suffix: str = "",
) -> TrainConfig:
    steps = total_steps or pcfg.total_steps
    m_label = "inf" if num_tasks is None else str(num_tasks)
    run_id = f"e1_{opt}_M_{m_label}_bs{batch_size}_s{seed}{tag_suffix}"
    is_inf = num_tasks is None
    if is_inf:
        ckpt_steps = make_ood_checkpoint_steps(steps)
    elif pcfg.finite_ckpt_every > 0:
        ckpt_steps = sorted(set(range(pcfg.finite_ckpt_every, steps + 1, pcfg.finite_ckpt_every)) | {steps})
    else:
        ckpt_steps = []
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
            schedule=pcfg.schedule,
        ),
        batch_size=batch_size,
        total_steps=steps,
        eval_every=pcfg.eval_every,
        eval_batches=pcfg.eval_batches,
        save_checkpoints=True,
        save_best_checkpoint=True,
        checkpoint_steps=ckpt_steps,
        log_wandb_artifacts=pcfg.log_wandb_artifacts,
        use_compile=pcfg.use_compile,
        wandb_project=pcfg.wandb_project,
        wandb_entity=pcfg.wandb_entity,
        wandb_group=f"e1_{opt}",
        wandb_tags=["e1", opt, f"M_{m_label}", f"bs{batch_size}", f"seed{seed}", pcfg.schedule],
    )


def stage2_grid_seed0(pcfg: PipelineConfig, exp_dir: Path, tuned: dict) -> list[dict]:
    """Run seed 0 across full M_{1/2} + M* grids + M=inf for every active optimizer."""
    full_m = default_full_m_grid()
    m_star_grid = default_m_star_grid()
    seed0 = pcfg.seeds[0]
    jobs: list[TrainConfig] = []

    for opt, info in tuned.items():
        if not info.get("active"):
            continue
        lr = float(info["lr"])
        aux_lr = info.get("aux_lr")
        # M = inf baseline at BS=256 (with dense checkpoints for E2)
        jobs.append(_make_e1_job(pcfg, exp_dir, opt, lr, aux_lr, None, 256, seed0))
        # BS=256 across 2^2..2^15
        for m in full_m:
            jobs.append(_make_e1_job(pcfg, exp_dir, opt, lr, aux_lr, m, 256, seed0))
        # BS=512 across M* grid (2^9..2^15)
        for m in m_star_grid:
            jobs.append(_make_e1_job(pcfg, exp_dir, opt, lr, aux_lr, m, 512, seed0))

    return run_jobs_parallel(jobs, exp_dir, pcfg.workers_per_gpu, stage_name="stage2_grid_seed0")


def _select_focused_m_sets(
    summaries: list[dict],
    opt: str,
    seed0: int,
    focus_radius: int,
) -> tuple[list[int], list[int], list[int]]:
    """Select focused M subsets for seeds 1..2 based on seed-0 detected M* and M_{1/2}."""
    full_m = default_full_m_grid()
    m_star_grid = default_m_star_grid()

    d256 = {
        int(s["num_tasks"]): s
        for s in summaries
        if s["optimizer"] == opt
        and int(s["seed"]) == seed0
        and int(s["batch_size"]) == 256
        and s.get("num_tasks") is not None
        and not s["run_id"].startswith("pilot_")
        and "_stepcheck_" not in s["run_id"]
    }
    d512 = {
        int(s["num_tasks"]): s
        for s in summaries
        if s["optimizer"] == opt
        and int(s["seed"]) == seed0
        and int(s["batch_size"]) == 512
        and s.get("num_tasks") is not None
        and not s["run_id"].startswith("pilot_")
        and "_stepcheck_" not in s["run_id"]
    }

    common_star = sorted(set(d256) & set(d512))
    m_star_info = (
        estimate_m_star(
            common_star,
            [d256[m]["final_new_delta_ridge"] for m in common_star],
            [d512[m]["final_new_delta_ridge"] for m in common_star],
        )
        if len(common_star) >= 2
        else {"log2_m_star": None}
    )

    all_256 = sorted(d256)
    m_half_info = (
        estimate_m_half(
            all_256,
            [d256[m].get("final_seen_d_rel", float("nan")) for m in all_256],
        )
        if len(all_256) >= 2
        else {"log2_m_half": None}
    )

    def _window(grid: list[int], target_log2: float | None, radius: int) -> list[int]:
        if target_log2 is None:
            return grid
        center_idx = int(np.argmin([abs(math.log2(m) - target_log2) for m in grid]))
        lo = max(0, center_idx - radius)
        hi = min(len(grid), center_idx + radius + 1)
        return grid[lo:hi]

    # Anchors keep curve endpoints clean even in focused mode
    mid_idx = min(4, len(full_m) - 1)
    anchors_256 = {full_m[0], full_m[mid_idx], m_star_grid[0], m_star_grid[-1]}
    star_window = _window(m_star_grid, m_star_info.get("log2_m_star"), focus_radius)
    half_window = _window(full_m, m_half_info.get("log2_m_half"), focus_radius)

    bs512_ms = sorted(set(star_window) | {m_star_grid[0], m_star_grid[-1]})
    bs256_ms = sorted(anchors_256 | set(half_window) | set(bs512_ms))
    stepcheck_ms = _window(m_star_grid, m_star_info.get("log2_m_star"), 1)
    return bs256_ms, bs512_ms, stepcheck_ms


def stage3_grid_multiseed(pcfg: PipelineConfig, exp_dir: Path, tuned: dict) -> list[dict]:
    """Run remaining seeds (focused or full) plus 1-seed step-doubling check near M*."""
    seed0 = pcfg.seeds[0]
    extra_seeds = pcfg.seeds[1:]
    summaries = load_all_summaries(exp_dir / "runs")
    full_m = default_full_m_grid()
    m_star_grid = default_m_star_grid()

    jobs: list[TrainConfig] = []
    focus_plan: dict[str, dict] = {}

    for opt, info in tuned.items():
        if not info.get("active"):
            continue
        lr = float(info["lr"])
        aux_lr = info.get("aux_lr")

        if pcfg.full_3seed:
            bs256_ms = full_m
            bs512_ms = m_star_grid
            _, _, stepcheck_ms = _select_focused_m_sets(summaries, opt, seed0, pcfg.focus_radius)
        else:
            bs256_ms, bs512_ms, stepcheck_ms = _select_focused_m_sets(
                summaries, opt, seed0, pcfg.focus_radius
            )

        focus_plan[opt] = {
            "bs256_ms": bs256_ms,
            "bs512_ms": bs512_ms,
            "stepcheck_ms": stepcheck_ms,
        }

        for seed in extra_seeds:
            jobs.append(_make_e1_job(pcfg, exp_dir, opt, lr, aux_lr, None, 256, seed))
            for m in bs256_ms:
                jobs.append(_make_e1_job(pcfg, exp_dir, opt, lr, aux_lr, m, 256, seed))
            for m in bs512_ms:
                jobs.append(_make_e1_job(pcfg, exp_dir, opt, lr, aux_lr, m, 512, seed))

        # 1-seed batch-vs-step doubling sanity check: BS=256 for 2x steps near M*
        if pcfg.run_step_doubling_check:
            for m in stepcheck_ms:
                jobs.append(
                    _make_e1_job(
                        pcfg,
                        exp_dir,
                        opt,
                        lr,
                        aux_lr,
                        m,
                        batch_size=256,
                        seed=seed0,
                        total_steps=2 * pcfg.total_steps,
                        tag_suffix="_stepcheck_2x",
                    )
                )

    with (exp_dir / "stage3_plan.json").open("w", encoding="utf-8") as f:
        json.dump(focus_plan, f, indent=2)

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
    """Generate plots + report.md, upload plots to W&B if active, and optionally sync to S3."""
    print(f"\n=== [stage6_plot] Generating figures and report in {exp_dir} ===", flush=True)
    thresholds = generate_all_outputs(exp_dir)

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
            opt: {"active": True, "lr": 1e-3 if opt == "adam" else 1e-2, "aux_lr": 1e-3 if opt == "muon" else None}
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
    parser.add_argument("--total-steps", type=int, default=500_000)
    parser.add_argument("--pilot-steps", type=int, default=100_000)
    parser.add_argument("--eval-every", type=int, default=10_000)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--optimizers", type=str, nargs="+", default=["sgd", "adam", "muon"])
    parser.add_argument("--workers-per-gpu", type=int, default=4)
    parser.add_argument("--full-3seed", action="store_true", help="Run all 3 seeds on all 26 cells (234 runs).")
    parser.add_argument("--no-step-check", action="store_true", help="Skip 1M-step batch-vs-step sanity check.")
    parser.add_argument(
        "--finite-ckpt-every",
        type=int,
        default=0,
        help="Optional periodic checkpoint interval for finite-M runs (0 = best_ridge + final only).",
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
        total_steps=args.total_steps,
        pilot_steps=args.pilot_steps,
        eval_every=args.eval_every,
        seeds=args.seeds,
        optimizers=args.optimizers,  # type: ignore[arg-type]
        workers_per_gpu=args.workers_per_gpu,
        full_3seed=args.full_3seed,
        run_step_doubling_check=not args.no_step_check,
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
