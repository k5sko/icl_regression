"""Single-run training loop with on-device data generation, precomputed closed-form evals, and W&B."""

from __future__ import annotations

import argparse
import copy
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

import torch

from icl_opt.config import ModelConfig, OptimizerConfig, TaskConfig, TrainConfig
from icl_opt.data import generate_task_pool, sample_batch
from icl_opt.estimators import dmmse_predictions, ridge_predictions
from icl_opt.metrics import compute_d_rel, normalized_mse, summarize_trajectory
from icl_opt.model import InContextRegressionGPT2
from icl_opt.optimizers import build_optimizer, lr_multiplier, set_optimizer_lr_scale


def resolve_device(device_str: str) -> torch.device:
    if device_str == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_str)


@dataclass
class PrecomputedEvalSplit:
    """Fixed held-out evaluation split with precomputed closed-form baselines."""

    tokens: torch.Tensor  # (N_eval, 2K, D+1)
    y: torch.Tensor  # (N_eval, K)
    ridge_preds: torch.Tensor  # (N_eval, K)
    dmmse_preds: torch.Tensor | None  # (N_eval, K) or None when M = inf
    delta_r_d: float | None  # Delta(ridge, dMMSE) on this split
    ridge_loss: float
    dmmse_loss: float | None


@torch.no_grad()
def build_eval_splits(
    cfg: TrainConfig,
    device: torch.device,
    task_pool: torch.Tensor | None,
) -> tuple[PrecomputedEvalSplit, PrecomputedEvalSplit | None]:
    """Construct deterministic held-out new-task and seen-task eval splits."""
    n_eval = cfg.eval_batches * cfg.eval_batch_size
    dim = cfg.task.dim

    # Deterministic eval RNGs independent of optimizer and batch size
    gen_new = torch.Generator(device="cpu").manual_seed(900_001 + 1009 * cfg.seed)
    tokens_new, x_new, y_new, _ = sample_batch(
        n_eval, cfg.task, device=torch.device("cpu"), task_pool=None, generator=gen_new
    )
    ridge_new = ridge_predictions(x_new, y_new, cfg.task.noise_var)
    dmmse_new = (
        dmmse_predictions(x_new, y_new, task_pool.cpu(), cfg.task.noise_var)
        if task_pool is not None
        else None
    )
    delta_rd_new = normalized_mse(ridge_new, dmmse_new, dim) if dmmse_new is not None else None
    eval_new = PrecomputedEvalSplit(
        tokens=tokens_new.to(device),
        y=y_new.to(device),
        ridge_preds=ridge_new.to(device),
        dmmse_preds=dmmse_new.to(device) if dmmse_new is not None else None,
        delta_r_d=delta_rd_new,
        ridge_loss=normalized_mse(ridge_new, y_new, dim),
        dmmse_loss=normalized_mse(dmmse_new, y_new, dim) if dmmse_new is not None else None,
    )

    eval_seen: PrecomputedEvalSplit | None = None
    if task_pool is not None:
        gen_seen = torch.Generator(device="cpu").manual_seed(950_001 + 1009 * cfg.seed)
        tokens_seen, x_seen, y_seen, _ = sample_batch(
            n_eval, cfg.task, device=torch.device("cpu"), task_pool=task_pool.cpu(), generator=gen_seen
        )
        ridge_seen = ridge_predictions(x_seen, y_seen, cfg.task.noise_var)
        dmmse_seen = dmmse_predictions(x_seen, y_seen, task_pool.cpu(), cfg.task.noise_var)
        eval_seen = PrecomputedEvalSplit(
            tokens=tokens_seen.to(device),
            y=y_seen.to(device),
            ridge_preds=ridge_seen.to(device),
            dmmse_preds=dmmse_seen.to(device),
            delta_r_d=normalized_mse(ridge_seen, dmmse_seen, dim),
            ridge_loss=normalized_mse(ridge_seen, y_seen, dim),
            dmmse_loss=normalized_mse(dmmse_seen, y_seen, dim),
        )

    return eval_new, eval_seen


@torch.no_grad()
def evaluate_model(
    model: torch.nn.Module,
    eval_new: PrecomputedEvalSplit,
    eval_seen: PrecomputedEvalSplit | None,
    dim: int,
    batch_size: int = 512,
) -> dict[str, float]:
    """Evaluate model against exact Ridge and dMMSE on precomputed splits."""
    model.eval()

    def _predict_all(tokens: torch.Tensor) -> torch.Tensor:
        outs = []
        for i in range(0, tokens.shape[0], batch_size):
            outs.append(model(tokens[i : i + batch_size]))
        return torch.cat(outs, dim=0)

    preds_new = _predict_all(eval_new.tokens)
    metrics: dict[str, float] = {
        "new_loss": normalized_mse(preds_new, eval_new.y, dim),
        "new_delta_ridge": normalized_mse(preds_new, eval_new.ridge_preds, dim),
        "new_ridge_loss": eval_new.ridge_loss,
    }
    if eval_new.dmmse_preds is not None:
        metrics["new_delta_dmmse"] = normalized_mse(preds_new, eval_new.dmmse_preds, dim)
        assert eval_new.dmmse_loss is not None
        metrics["new_dmmse_loss"] = eval_new.dmmse_loss

    if eval_seen is not None:
        preds_seen = _predict_all(eval_seen.tokens)
        d_ridge = normalized_mse(preds_seen, eval_seen.ridge_preds, dim)
        assert eval_seen.dmmse_preds is not None and eval_seen.delta_r_d is not None
        d_dmmse = normalized_mse(preds_seen, eval_seen.dmmse_preds, dim)
        d_rel_mse, d_rel_rmse = compute_d_rel(d_ridge, d_dmmse, eval_seen.delta_r_d)
        metrics.update(
            {
                "seen_loss": normalized_mse(preds_seen, eval_seen.y, dim),
                "seen_delta_ridge": d_ridge,
                "seen_delta_dmmse": d_dmmse,
                "seen_delta_r_d": eval_seen.delta_r_d,
                "seen_d_rel": d_rel_mse,
                "seen_d_rel_rmse": d_rel_rmse,
                "seen_ridge_loss": eval_seen.ridge_loss,
                "seen_dmmse_loss": float(eval_seen.dmmse_loss or 0.0),
            }
        )

    model.train()
    return metrics


def _save_checkpoint(
    path: Path,
    model: InContextRegressionGPT2,
    step: int,
    cfg: TrainConfig,
    eval_metrics: dict[str, float],
    ema_model: InContextRegressionGPT2 | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".pt.tmp")
    eval_state = ema_model.state_dict() if ema_model is not None else model.state_dict()
    payload = {
        "step": step,
        # Primary state_dict matches the evaluated weights (EMA when use_ema=True)
        "model_state_dict": eval_state,
        "uses_ema": ema_model is not None,
        "config": cfg.to_dict(),
        "eval_metrics": eval_metrics,
    }
    if ema_model is not None:
        payload["raw_model_state_dict"] = model.state_dict()
    torch.save(payload, tmp_path)
    tmp_path.replace(path)


@torch.no_grad()
def _clip_grads_fast(params: list[torch.Tensor], max_norm: float) -> None:
    """Zero-sync foreach L2 gradient clipping (avoids generator overhead and host sync)."""
    grads = [p.grad for p in params if p.grad is not None]
    if not grads:
        return
    norms = torch._foreach_norm(grads)
    total_norm = torch.linalg.vector_norm(torch.stack(norms))
    clip_coef = (max_norm / (total_norm + 1e-6)).clamp_max(1.0)
    torch._foreach_mul_(grads, clip_coef)


@torch.no_grad()
def _update_ema(
    ema_params: list[torch.Tensor],
    raw_params: list[torch.Tensor],
    decay: float,
    step_num: int,
) -> None:
    """Update EMA weights in one fast foreach kernel with early-step warmup ramp."""
    # Ramp effective decay during early steps so EMA does not lag initialization
    eff_decay = min(decay, (1.0 + step_num) / (10.0 + step_num))
    torch._foreach_lerp_(ema_params, raw_params, 1.0 - eff_decay)


def run_training(cfg: TrainConfig) -> dict:
    """Execute a complete training run, returning the final summary dict."""
    run_dir = Path(cfg.output_dir) / cfg.run_id
    summary_path = run_dir / "summary.json"
    metrics_path = run_dir / "metrics.jsonl"

    if cfg.resume and summary_path.exists():
        with summary_path.open("r", encoding="utf-8") as f:
            existing = json.load(f)
        if existing.get("status") == "completed":
            return existing

    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / "config.json").open("w", encoding="utf-8") as f:
        json.dump(cfg.to_dict(), f, indent=2)

    device = resolve_device(cfg.device)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    # Shared initial model weights across optimizers for the same seed
    torch.manual_seed(10_000 + cfg.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(10_000 + cfg.seed)

    base_model = InContextRegressionGPT2(cfg.model).to(device)
    ema_model: InContextRegressionGPT2 | None = None
    ema_params: list[torch.Tensor] = []
    raw_params: list[torch.Tensor] = list(base_model.parameters())
    if cfg.optim.use_ema:
        ema_model = copy.deepcopy(base_model).to(device)
        for p in ema_model.parameters():
            p.requires_grad_(False)
        ema_params = list(ema_model.parameters())
    eval_model: InContextRegressionGPT2 = ema_model if ema_model is not None else base_model

    # Shared task pool across optimizers for the same (seed, M)
    task_pool: torch.Tensor | None = None
    if not cfg.task.is_infinite:
        assert cfg.task.num_tasks is not None
        task_pool = generate_task_pool(cfg.task.num_tasks, cfg.task.dim, cfg.seed, device=device)

    eval_new, eval_seen = build_eval_splits(cfg, device, task_pool)

    # Compile forward+backward with CUDA graphs (reduce-overhead): ~2.5x faster on tiny transformers
    model_exec: torch.nn.Module = base_model
    use_cudagraph_mark = False
    if cfg.use_compile and device.type == "cuda" and hasattr(torch, "compile"):
        try:
            model_exec = torch.compile(base_model, mode="reduce-overhead")
            use_cudagraph_mark = hasattr(torch, "compiler") and hasattr(torch.compiler, "cudagraph_mark_step_begin")
        except Exception:
            model_exec = base_model

    optimizer = build_optimizer(base_model, cfg.optim)
    base_lrs = [float(g["lr"]) for g in optimizer.param_groups]

    # Shared training data stream across optimizers for the same (seed, M, batch_size)
    data_gen = torch.Generator(device=device)
    data_gen.manual_seed(200_003 + 7919 * cfg.seed + 31 * cfg.batch_size)

    # Optional W&B logging
    wb_run = None
    if cfg.wandb_project and os.environ.get("WANDB_MODE", "") != "disabled":
        try:
            import wandb

            wb_run = wandb.init(
                project=cfg.wandb_project,
                entity=cfg.wandb_entity,
                group=cfg.wandb_group,
                name=cfg.run_id,
                tags=cfg.wandb_tags,
                config=cfg.to_dict(),
                reinit=True,
                settings=wandb.Settings(silent=True),
            )
        except Exception as exc:
            print(f"[{cfg.run_id}] W&B init failed ({exc}); continuing with local logging only.")
            wb_run = None

    ckpt_dir = run_dir / "checkpoints"
    ckpt_steps_set = set(cfg.checkpoint_steps)
    if cfg.save_checkpoints:
        ckpt_steps_set.add(cfg.total_steps)

    history: list[dict] = []
    dim = float(cfg.task.dim)
    grad_clip = cfg.optim.grad_clip
    t_start = time.perf_counter()

    # Step-0 initial evaluation
    init_eval = evaluate_model(eval_model, eval_new, eval_seen, cfg.task.dim)
    init_record = {"step": 0, "lr_scale": 0.0, "train_loss": init_eval["new_loss"], **init_eval}
    history.append(init_record)
    best_new_delta_ridge = float(init_eval["new_delta_ridge"])
    if 0 in ckpt_steps_set:
        _save_checkpoint(ckpt_dir / "step_0000000.pt", base_model, 0, cfg, init_eval, ema_model=ema_model)
    if cfg.save_best_checkpoint:
        _save_checkpoint(ckpt_dir / "best_ridge.pt", base_model, 0, cfg, init_eval, ema_model=ema_model)

    with metrics_path.open("w", encoding="utf-8") as mf:
        mf.write(json.dumps(init_record) + "\n")
        if wb_run is not None:
            wb_run.log(init_record, step=0)

        running_loss_t = torch.zeros((), device=device, dtype=torch.float32)
        running_count = 0
        nan_check_every = min(1000, max(1, cfg.eval_every))
        diverged = False

        base_model.train()
        for step in range(cfg.total_steps):
            scale = lr_multiplier(step, cfg.total_steps, cfg.optim)
            set_optimizer_lr_scale(optimizer, base_lrs, scale)

            tokens, _, y, _ = sample_batch(
                cfg.batch_size,
                cfg.task,
                device=device,
                task_pool=task_pool,
                generator=data_gen,
            )

            optimizer.zero_grad(set_to_none=True)
            if use_cudagraph_mark:
                torch.compiler.cudagraph_mark_step_begin()
            preds = model_exec(tokens)
            loss = (preds - y).square().mean() / dim
            loss.backward()

            if grad_clip > 0.0:
                _clip_grads_fast(raw_params, grad_clip)

            optimizer.step()
            step_num = step + 1
            if ema_model is not None:
                _update_ema(ema_params, raw_params, cfg.optim.ema_decay, step_num)

            # Accumulate on-device to avoid a CPU-GPU sync on every training step
            running_loss_t.add_(loss.detach())
            running_count += 1

            need_eval = (
                (step_num % cfg.eval_every == 0)
                or (step_num == cfg.total_steps)
                or (step_num in ckpt_steps_set)
            )
            if (step_num % nan_check_every == 0) or need_eval:
                acc_val = float(running_loss_t.item())
                avg_loss = acc_val / max(running_count, 1)
                if not (avg_loss == avg_loss) or avg_loss > 1e6:
                    diverged = True
                    break

            if need_eval:
                eval_metrics = evaluate_model(eval_model, eval_new, eval_seen, cfg.task.dim)
                elapsed = time.perf_counter() - t_start
                record = {
                    "step": step_num,
                    "elapsed_sec": elapsed,
                    "steps_per_sec": step_num / max(elapsed, 1e-6),
                    "lr_scale": scale,
                    "train_loss": avg_loss,
                    **eval_metrics,
                }
                history.append(record)
                mf.write(json.dumps(record) + "\n")
                mf.flush()
                if wb_run is not None:
                    wb_run.log(record, step=step_num)

                if step_num in ckpt_steps_set:
                    ckpt_path = ckpt_dir / f"step_{step_num:07d}.pt"
                    _save_checkpoint(ckpt_path, base_model, step_num, cfg, eval_metrics, ema_model=ema_model)

                if cfg.save_best_checkpoint and eval_metrics["new_delta_ridge"] < best_new_delta_ridge:
                    best_new_delta_ridge = float(eval_metrics["new_delta_ridge"])
                    _save_checkpoint(ckpt_dir / "best_ridge.pt", base_model, step_num, cfg, eval_metrics, ema_model=ema_model)

                running_loss_t.zero_()
                running_count = 0

    elapsed_total = time.perf_counter() - t_start
    mid_step = cfg.total_steps // 2 if cfg.total_steps >= 2 else None
    traj_summary = summarize_trajectory(history, mid_step=mid_step)
    summary = {
        "status": "diverged" if diverged else "completed",
        "run_id": cfg.run_id,
        "optimizer": cfg.optim.name,
        "lr": cfg.optim.lr,
        "aux_lr": cfg.optim.aux_lr,
        "schedule": cfg.optim.schedule,
        "use_ema": cfg.optim.use_ema,
        "ema_decay": cfg.optim.ema_decay if cfg.optim.use_ema else None,
        "seed": cfg.seed,
        "num_tasks": cfg.task.num_tasks,
        "task_label": cfg.task.task_label,
        "batch_size": cfg.batch_size,
        "total_steps": cfg.total_steps,
        "elapsed_sec": elapsed_total,
        "steps_per_sec": (history[-1]["step"] / max(elapsed_total, 1e-6)) if history else 0.0,
        "param_counts": base_model.count_parameters(),
        **traj_summary,
    }

    if wb_run is not None:
        wb_run.summary.update(summary)
        if not diverged and cfg.log_wandb_artifacts and ckpt_dir.exists():
            ckpt_files = sorted(ckpt_dir.glob("*.pt"))
            if ckpt_files:
                try:
                    import wandb

                    art_name = f"model-{cfg.run_id}"
                    artifact = wandb.Artifact(
                        name=art_name,
                        type="model",
                        metadata={
                            "run_id": cfg.run_id,
                            "optimizer": cfg.optim.name,
                            "lr": cfg.optim.lr,
                            "aux_lr": cfg.optim.aux_lr,
                            "schedule": cfg.optim.schedule,
                            "num_tasks": cfg.task.num_tasks,
                            "task_label": cfg.task.task_label,
                            "batch_size": cfg.batch_size,
                            "seed": cfg.seed,
                            "total_steps": cfg.total_steps,
                            "final_new_delta_ridge": summary.get("final_new_delta_ridge"),
                            "min_new_delta_ridge": summary.get("min_new_delta_ridge"),
                            "t_crit_step": summary.get("t_crit_step"),
                            "final_seen_d_rel": summary.get("final_seen_d_rel"),
                            "num_checkpoints": len(ckpt_files),
                        },
                    )
                    artifact.add_dir(str(ckpt_dir))
                    artifact.add_file(str(run_dir / "config.json"))
                    wb_run.log_artifact(
                        artifact,
                        aliases=["latest", cfg.optim.name, f"M_{cfg.task.task_label}"],
                    )
                    summary["wandb_artifact"] = f"{art_name}:latest"
                except Exception as exc:
                    print(f"[{cfg.run_id}] W&B artifact upload failed ({exc}); local checkpoints preserved.")
        wb_run.finish()

    tmp_summary = summary_path.with_suffix(".json.tmp")
    with tmp_summary.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    tmp_summary.replace(summary_path)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a single in-context regression Transformer.")
    parser.add_argument("--run-id", type=str, required=True)
    parser.add_argument("--output-dir", type=str, default="runs")
    parser.add_argument("--optimizer", type=str, choices=["sgd", "adam", "muon"], default="adam")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--aux-lr", type=float, default=None)
    parser.add_argument(
        "--schedule",
        type=str,
        choices=["constant_warmup", "one_cycle_triangle"],
        default="constant_warmup",
    )
    parser.add_argument("--num-tasks", type=int, default=0, help="0 or negative means M=infinity.")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--total-steps", type=int, default=500_000)
    parser.add_argument("--eval-every", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-ema", action="store_true", help="Evaluate raw weights instead of EMA.")
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--no-checkpoints", action="store_true", help="Disable saving model checkpoints.")
    parser.add_argument("--no-wandb-artifacts", action="store_true", help="Disable uploading checkpoints to W&B.")
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--wandb-project", type=str, default=None)
    parser.add_argument("--wandb-entity", type=str, default=None)
    parser.add_argument("--wandb-group", type=str, default=None)
    args = parser.parse_args()

    cfg = TrainConfig(
        run_id=args.run_id,
        output_dir=args.output_dir,
        seed=args.seed,
        task=TaskConfig(num_tasks=args.num_tasks if args.num_tasks > 0 else None),
        model=ModelConfig(),
        optim=OptimizerConfig(
            name=args.optimizer,
            lr=args.lr,
            aux_lr=args.aux_lr,
            momentum=0.95 if args.optimizer == "muon" else 0.9,
            schedule=args.schedule,
            use_ema=not args.no_ema,
            ema_decay=args.ema_decay,
        ),
        batch_size=args.batch_size,
        total_steps=args.total_steps,
        eval_every=args.eval_every,
        save_checkpoints=not args.no_checkpoints,
        save_best_checkpoint=not args.no_checkpoints,
        log_wandb_artifacts=not args.no_wandb_artifacts,
        use_compile=not args.no_compile,
        device=args.device,
        wandb_project=args.wandb_project,
        wandb_entity=args.wandb_entity,
        wandb_group=args.wandb_group,
    )
    summary = run_training(cfg)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
