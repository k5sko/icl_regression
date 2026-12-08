"""Configuration dataclasses matching the revised CS 182 proposal."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Literal

OptimizerName = Literal["sgd", "adam", "muon"]
ScheduleName = Literal["constant_warmup", "one_cycle_triangle"]


@dataclass
class TaskConfig:
    """Raventós et al. (2023) in-context linear regression testbed."""

    dim: int = 8  # D
    n_examples: int = 16  # K
    noise_var: float = 0.25  # sigma^2
    # num_tasks = None or <= 0 means M = infinity (fresh task per sequence)
    num_tasks: int | None = None

    @property
    def noise_std(self) -> float:
        return self.noise_var**0.5

    @property
    def is_infinite(self) -> bool:
        return self.num_tasks is None or self.num_tasks <= 0

    @property
    def task_label(self) -> str:
        return "inf" if self.is_infinite else str(self.num_tasks)


@dataclass
class ModelConfig:
    """4-layer GPT-2 of width 64 with 2 heads (Raventós et al. small PT)."""

    input_dim: int = 9  # D + 1 (last coordinate holds y_k on target tokens)
    n_layers: int = 4
    d_model: int = 64
    n_heads: int = 2
    mlp_ratio: int = 4
    max_seq_len: int = 32  # 2 * K
    dropout: float = 0.0
    bias: bool = True


@dataclass
class OptimizerConfig:
    """Optimizer, LR schedule, and EMA configuration (weight decay = 0 throughout)."""

    name: OptimizerName = "adam"
    lr: float = 1e-3
    # Auxiliary Adam LR used by Muon for non-2D/non-hidden parameters.
    # Per revised proposal, Muon's Adam-handled params reuse Adam's tuned LR.
    aux_lr: float | None = None
    momentum: float = 0.9  # SGD momentum (0.9) or Muon momentum (0.95)
    nesterov: bool = True
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    adam_eps: float = 1e-8
    muon_ns_steps: int = 5
    muon_aspect_scale: bool = True
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    schedule: ScheduleName = "constant_warmup"
    warmup_frac: float = 0.05  # Fallback warmup fraction when warmup_steps is None
    warmup_steps: int | None = None  # Fixed warmup steps so 500K & 1M runs share identical early trajectories
    # Exponential Moving Average (EMA) of weights for evaluation under constant LR
    use_ema: bool = True
    ema_decay: float = 0.999


@dataclass
class TrainConfig:
    """Single training run configuration."""

    run_id: str = "debug"
    output_dir: str = "runs"
    seed: int = 0
    task: TaskConfig = field(default_factory=TaskConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    optim: OptimizerConfig = field(default_factory=OptimizerConfig)
    batch_size: int = 256
    total_steps: int = 500_000
    eval_every: int = 10_000
    eval_batches: int = 8  # 8 * 256 = 2048 eval prompts per eval split
    eval_batch_size: int = 256
    save_checkpoints: bool = True
    save_best_checkpoint: bool = True
    # Optional explicit steps at which to save checkpoints (e.g. 500K on 1M runs, dense on M=inf)
    checkpoint_steps: list[int] = field(default_factory=list)
    log_wandb_artifacts: bool = True
    use_compile: bool = True
    device: str = "auto"
    wandb_project: str | None = None
    wandb_entity: str | None = None
    wandb_group: str | None = None
    wandb_tags: list[str] = field(default_factory=list)
    resume: bool = True

    def to_dict(self) -> dict:
        return asdict(self)


def default_m_half_only_grid() -> list[int]:
    """M in {2^2, 2^3, ..., 2^8}, trained to 500K steps."""
    return [2**p for p in range(2, 9)]


def default_m_star_grid() -> list[int]:
    """M in {2^9, 2^10, 2^10.5, 2^11, 2^11.5, 2^12, 2^12.5, 2^13, 2^15}, trained to 1M steps."""
    exponents = [9.0, 10.0, 10.5, 11.0, 11.5, 12.0, 12.5, 13.0, 15.0]
    return [int(round(2.0**p)) for p in exponents]


def default_full_m_grid() -> list[int]:
    """Contiguous M grid from 2^2 to 2^15."""
    return default_m_half_only_grid() + default_m_star_grid()


def default_raventos_check_grid() -> list[int]:
    """Five M values around 2^11.5 for optional Raventós et al. (2023) replication check."""
    exponents = [10.5, 11.0, 11.5, 12.0, 12.5]
    return [int(round(2.0**p)) for p in exponents]


@dataclass
class PipelineConfig:
    """Configuration for the full automated end-to-end experiment pipeline."""

    exp_dir: str = "experiments/main"
    schedule: ScheduleName = "constant_warmup"
    # Base budget (500K) for M=inf and M in 2^2..2^8; M* grid runs to 2x (1M steps)
    base_steps: int = 500_000
    long_steps: int = 1_000_000
    pilot_steps: int = 500_000
    eval_every: int = 10_000
    eval_batches: int = 8
    ood_n_eval: int = 2048
    diag_n_eval: int = 1024
    # 5 seeds per revised proposal: seed 0 runs the full grid; seeds 1..4 run at M=inf + threshold windows
    seeds: list[int] = field(default_factory=lambda: [0, 1, 2, 3, 4])
    optimizers: list[OptimizerName] = field(default_factory=lambda: ["sgd", "adam", "muon"])
    use_ema: bool = True
    ema_decay: float = 0.999
    # LR grids tuned once at M=inf, BS=256 in Stage 1 (Muon reuses Adam's best LR for aux params)
    sgd_lr_grid: list[float] = field(default_factory=lambda: [3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0])
    adam_lr_grid: list[float] = field(default_factory=lambda: [1e-4, 3e-4, 1e-3, 3e-3, 1e-2])
    muon_lr_grid: list[float] = field(default_factory=lambda: [1e-3, 3e-3, 1e-2, 3e-2, 1e-1])
    # Per revised proposal: SGD stays in comparison either way; flag thresholds if pilot Delta_ridge >= 0.03
    ridge_level_threshold: float = 0.03
    # Off-line filter used by Stage 3 when picking seed windows: min(Delta_ridge, Delta_dMMSE) > threshold
    off_line_threshold: float = 0.05
    # Stage 6 analysis budgets: M* compares new-task Delta_ridge at mstar_low_step vs mstar_high_step, read
    # from each run's eval history; evals after mstar_high_step are ignored (training lengths are unchanged).
    mstar_low_step: int = 250_000
    mstar_high_step: int = 500_000
    # Stage 6 off-line filter for M_{1/2}: set aside runs whose squared distance from the ridge-dMMSE line
    # exceeds this fraction of the line's squared length (models between ridge and dMMSE ~0; predict-zero >> 1)
    off_line_frac: float = 0.5
    # If True, run all seeds on the entire 17-point grid; if False (proposal default), seeds 1..4 focus on thresholds + M=inf
    full_multiseed: bool = False
    # Number of neighboring M grid points on each side of detected M* and M_{1/2} for seeds 1..4
    focus_radius: int = 2
    # Optional Raventós et al. (2023) replication check: Adam, decaying triangle LR, BS 256 & 512, 5 Ms around 2^11.5, 1 seed
    run_raventos_check: bool = True
    # Optional periodic checkpoint interval for finite-M runs (0 = best_ridge + 500K/final only)
    finite_ckpt_every: int = 0
    log_wandb_artifacts: bool = True
    workers_per_gpu: int = 6
    use_compile: bool = True
    wandb_project: str | None = "icl_regression"
    wandb_entity: str | None = "cs182-proj"
    s3_uri: str | None = None
