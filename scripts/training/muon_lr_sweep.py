#!/usr/bin/env python3
"""1M-step lower-LR stability sweep for Muon (testing both muon_lr and aux_lr on M=inf & M=8192).

Why this exists:
  In the main run, Muon used lr=1e-3 (the bottom edge of the old grid) AND inherited
  aux_lr=3e-3 from the unstable Adam pilot. Over 500K->1M steps with constant LR and WD=0,
  that caused late-stage instability even at M=8192 and M=32768 (creating a spurious
  M* = 14.63 crossover where 1M > 500K).

This sweep tests lower (muon_lr, aux_lr) pairs over full 1M steps on M=inf and M=8192
(canary finite-M where old Muon degraded 4.7x), prints a 1M-stability table, writes
tuned_lrs.json for the best 1M-stable config, and can optionally launch Stages 2..6
automatically (--then-run-full).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from icl_opt.config import ModelConfig, OptimizerConfig, PipelineConfig, TaskConfig, TrainConfig
from icl_opt.pipeline import _fixed_warmup_steps, run_jobs_parallel, run_pipeline
from icl_opt.plotting import load_metrics_history


def _fmt_lr(val: float) -> str:
    return f"{val:.1e}".replace("+", "").replace(".0e", "e")


def _late_spike_ratio(run_dir: Path, mid_step: int = 500_000) -> float:
    """Max new_delta_ridge for step >= mid_step divided by new_delta_ridge at mid_step."""
    hist = load_metrics_history(run_dir)
    if not hist:
        return float("nan")
    mid_pt = min(hist, key=lambda h: abs(int(h["step"]) - mid_step))
    mid_dr = float(mid_pt.get("new_delta_ridge", float("nan")))
    if not (math.isfinite(mid_dr) and mid_dr > 0):
        return float("nan")
    late = [float(h["new_delta_ridge"]) for h in hist if int(h["step"]) >= mid_step and "new_delta_ridge" in h]
    return max(late) / mid_dr if late else float("nan")


def main() -> None:
    parser = argparse.ArgumentParser(description="1M-step Muon lower-LR stability sweep (+ optional full rerun).")
    parser.add_argument("--exp-dir", type=str, default="experiments/muon_clean")
    parser.add_argument(
        "--muon-lrs",
        type=float,
        nargs="+",
        default=[1e-4, 3e-4, 5e-4, 1e-3],
        help="Muon 2D-matrix learning rates to sweep.",
    )
    parser.add_argument(
        "--aux-lrs",
        type=float,
        nargs="+",
        default=[3e-4, 1e-3],
        help="Auxiliary Adam learning rates (non-2D params) to sweep.",
    )
    parser.add_argument(
        "--canary-ms",
        type=int,
        nargs="+",
        default=[8192],
        help="Finite M canary value(s) to run alongside M=inf (0 to skip finite M).",
    )
    parser.add_argument("--steps", type=int, default=1_000_000)
    parser.add_argument("--base-steps", type=int, default=500_000)
    parser.add_argument("--eval-every", type=int, default=10_000)
    parser.add_argument("--workers-per-gpu", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--wandb-project", type=str, default="icl_regression")
    parser.add_argument("--wandb-entity", type=str, default="cs182-proj")
    parser.add_argument("--no-wandb", action="store_true")
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument(
        "--then-run-full",
        action="store_true",
        help="After picking the best 1M-stable (lr, aux_lr), immediately run Stages 2..6 for Muon.",
    )
    args = parser.parse_args()

    exp_dir = Path(args.exp_dir)
    sweep_dir = exp_dir / "muon_sweep_runs"
    sweep_dir.mkdir(parents=True, exist_ok=True)

    pcfg = PipelineConfig(
        exp_dir=str(exp_dir),
        base_steps=args.base_steps,
        long_steps=args.steps,
        eval_every=args.eval_every,
        optimizers=["muon"],
        workers_per_gpu=args.workers_per_gpu,
        use_compile=not args.no_compile,
        run_raventos_check=False,
        wandb_project=None if args.no_wandb else args.wandb_project,
        wandb_entity=args.wandb_entity,
    )
    warmup = _fixed_warmup_steps(pcfg)

    task_ms: list[int | None] = [None] + [m for m in args.canary_ms if m > 0]
    jobs: list[TrainConfig] = []
    for aux_lr in args.aux_lrs:
        for lr in args.muon_lrs:
            for m in task_ms:
                m_tag = "inf" if m is None else str(m)
                run_id = f"muon_sweep_lr{_fmt_lr(lr)}_aux{_fmt_lr(aux_lr)}_M_{m_tag}_s{args.seed}"
                jobs.append(
                    TrainConfig(
                        run_id=run_id,
                        output_dir=str(sweep_dir),
                        seed=args.seed,
                        task=TaskConfig(num_tasks=m),
                        model=ModelConfig(),
                        optim=OptimizerConfig(
                            name="muon",
                            lr=lr,
                            aux_lr=aux_lr,
                            momentum=0.95,
                            schedule="constant_warmup",
                            warmup_steps=warmup,
                            use_ema=True,
                            ema_decay=0.999,
                        ),
                        batch_size=256,
                        total_steps=args.steps,
                        eval_every=args.eval_every,
                        eval_batches=8,
                        save_checkpoints=False,
                        save_best_checkpoint=False,
                        log_wandb_artifacts=False,
                        use_compile=not args.no_compile,
                        wandb_project=None if args.no_wandb else args.wandb_project,
                        wandb_entity=args.wandb_entity,
                        wandb_group="muon_lr_sweep",
                        wandb_tags=["muon_lr_sweep", "muon", f"M_{m_tag}"],
                    )
                )

    results = run_jobs_parallel(jobs, exp_dir, args.workers_per_gpu, stage_name="muon_lr_sweep")

    # Group results by (lr, aux_lr)
    by_pair: dict[tuple[float, float], dict[str, dict]] = {}
    for res in results:
        if res.get("status") != "completed":
            continue
        pair = (float(res["lr"]), float(res["aux_lr"]))
        m_key = "inf" if res.get("num_tasks") is None else str(int(res["num_tasks"]))
        res["late_spike_ratio"] = _late_spike_ratio(sweep_dir / res["run_id"], mid_step=args.base_steps)
        by_pair.setdefault(pair, {})[m_key] = res

    canary_key = str(args.canary_ms[0]) if (args.canary_ms and args.canary_ms[0] > 0) else None
    c_lbl = f"M={canary_key}" if canary_key else "canary"

    print("\n================ MUON 1M-STEP LOWER-LR SWEEP ================")
    header = (
        f"{'muon_lr':>8} {'aux_lr':>8} | "
        f"{'inf@500K':>9} {'inf@1M':>9} {'inf(1M-500K)':>12} {'inf_spk':>7} | "
        f"{c_lbl+'@500K':>11} {c_lbl+'@1M':>9} {c_lbl+'(1M-500K)':>14} {'c_spk':>7} | {'stable?'}"
    )
    print(header)
    print("-" * len(header))

    candidates: list[dict] = []
    for aux_lr in sorted(args.aux_lrs):
        for lr in sorted(args.muon_lrs):
            entry = by_pair.get((lr, aux_lr), {})
            inf_r = entry.get("inf")
            c8_r = entry.get(canary_key) if canary_key else None
            if inf_r is None:
                continue

            i500 = float(inf_r.get("mid_new_delta_ridge", float("nan")))
            i1m = float(inf_r.get("final_new_delta_ridge", float("nan")))
            idiff = i1m - i500
            ispk = float(inf_r.get("late_spike_ratio", float("nan")))

            c500 = float(c8_r.get("mid_new_delta_ridge", float("nan"))) if c8_r else float("nan")
            c1m = float(c8_r.get("final_new_delta_ridge", float("nan"))) if c8_r else float("nan")
            cdiff = c1m - c500 if c8_r else float("nan")
            cspk = float(c8_r.get("late_spike_ratio", float("nan"))) if c8_r else float("nan")

            inf_ok = math.isfinite(i1m) and (i1m <= i500 * 1.05) and (ispk <= 1.25)
            c8_ok = (c8_r is None) or (math.isfinite(c1m) and (c1m <= c500 * 1.05) and (cspk <= 1.25))
            is_stable = inf_ok and c8_ok

            print(
                f"{lr:>8.1e} {aux_lr:>8.1e} | "
                f"{i500:>9.5f} {i1m:>9.5f} {idiff:>+12.5f} {ispk:>7.2f} | "
                f"{c500:>11.5f} {c1m:>9.5f} {cdiff:>+14.5f} {cspk:>7.2f} | "
                f"{'YES' if is_stable else 'NO (drifts)'}"
            )
            candidates.append(
                {
                    "lr": lr,
                    "aux_lr": aux_lr,
                    "inf_500k": i500,
                    "inf_1m": i1m,
                    "inf_diff": idiff,
                    "inf_late_spike_ratio": ispk,
                    "m8192_500k": c500,
                    "m8192_1m": c1m,
                    "m8192_diff": cdiff,
                    "m8192_late_spike_ratio": cspk,
                    "stable_1m": is_stable,
                    "pilot_run_id": inf_r["run_id"],
                }
            )

    (exp_dir / "muon_sweep_summary.json").write_text(json.dumps(candidates, indent=2), encoding="utf-8")

    # Prefer strictly 1M-stable configs (no drift at M=inf or M=8192); break ties by lowest M=inf 1M Delta_ridge
    stable_pool = [c for c in candidates if c["stable_1m"]]
    pool = stable_pool if stable_pool else candidates
    if not pool:
        raise SystemExit("All Muon sweep runs failed!")

    best = min(pool, key=lambda c: c["inf_1m"])
    tuned = {
        "muon": {
            "active": True,
            "lr": best["lr"],
            "aux_lr": best["aux_lr"],
            "pilot_delta_ridge": best["inf_500k"],
            "pilot_delta_ridge_1m": best["inf_1m"],
            "reached_ridge_level": best["inf_500k"] < pcfg.ridge_level_threshold,
            "threshold_flagged": best["inf_500k"] >= pcfg.ridge_level_threshold,
            "stable_1m": best["stable_1m"],
            "pilot_run_id": best["pilot_run_id"],
        }
    }
    tuned_path = exp_dir / "tuned_lrs.json"
    tuned_path.write_text(json.dumps(tuned, indent=2), encoding="utf-8")
    print(f"\nSelected best 1M-stable Muon config -> {tuned_path}:")
    print(json.dumps(tuned, indent=2), flush=True)

    if args.then_run_full:
        print("\n--then-run-full set: launching Stages 2, 3, 4, 5, 6 for clean Muon ...", flush=True)
        run_pipeline(pcfg, stages=[2, 3, 4, 5, 6])


if __name__ == "__main__":
    main()
