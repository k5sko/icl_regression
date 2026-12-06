"""Isolated subprocess worker for executing a single TrainConfig JSON file."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from icl_opt.config import ModelConfig, OptimizerConfig, TaskConfig, TrainConfig
from icl_opt.train import run_training


def load_train_config(path: Path) -> TrainConfig:
    with path.open("r", encoding="utf-8") as f:
        raw = json.load(f)
    return TrainConfig(
        run_id=raw["run_id"],
        output_dir=raw["output_dir"],
        seed=raw["seed"],
        task=TaskConfig(**raw["task"]),
        model=ModelConfig(**raw["model"]),
        optim=OptimizerConfig(**raw["optim"]),
        batch_size=raw["batch_size"],
        total_steps=raw["total_steps"],
        eval_every=raw["eval_every"],
        eval_batches=raw.get("eval_batches", 8),
        eval_batch_size=raw.get("eval_batch_size", 256),
        save_checkpoints=raw.get("save_checkpoints", True),
        save_best_checkpoint=raw.get("save_best_checkpoint", True),
        checkpoint_steps=raw.get("checkpoint_steps", []),
        log_wandb_artifacts=raw.get("log_wandb_artifacts", True),
        use_compile=raw.get("use_compile", True),
        device=raw.get("device", "auto"),
        wandb_project=raw.get("wandb_project"),
        wandb_entity=raw.get("wandb_entity"),
        wandb_group=raw.get("wandb_group"),
        wandb_tags=raw.get("wandb_tags", []),
        resume=raw.get("resume", True),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a single training job from JSON config.")
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()
    cfg = load_train_config(Path(args.config))
    summary = run_training(cfg)
    print(
        f"[DONE] {cfg.run_id} | status={summary['status']} | "
        f"new_delta_ridge={summary.get('final_new_delta_ridge', float('nan')):.4e} | "
        f"steps/s={summary.get('steps_per_sec', 0.0):.1f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
