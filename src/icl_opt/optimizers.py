"""SGD+momentum, Adam (WD=0), and Muon (Newton-Schulz + auxiliary Adam), plus LR schedules."""

from __future__ import annotations

import torch
from torch.optim import Optimizer

from icl_opt.config import OptimizerConfig
from icl_opt.model import InContextRegressionGPT2


def zeropower_via_newtonschulz5(grad: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Approximate the nearest semi-orthogonal matrix UV^T via quintic Newton-Schulz.

    Uses Keller Jordan's tuned coefficients (3.4445, -4.7750, 2.0315).
    Runs in bfloat16 on CUDA GPUs with bf16 support for speed, float32 on CPU.
    """
    if grad.ndim != 2:
        raise ValueError(f"Expected 2D matrix for Newton-Schulz, got shape {tuple(grad.shape)}")

    a, b, c = 3.4445, -4.7750, 2.0315
    use_bf16 = grad.is_cuda and torch.cuda.is_bf16_supported()
    x = grad.to(torch.bfloat16 if use_bf16 else torch.float32)

    transposed = x.size(0) > x.size(1)
    if transposed:
        x = x.T

    x = x / (x.norm() + 1e-7)
    for _ in range(steps):
        a_mat = x @ x.T
        b_mat = b * a_mat + c * (a_mat @ a_mat)
        x = a * x + b_mat @ x

    if transposed:
        x = x.T
    return x.to(grad.dtype)


class MuonWithAuxAdam(Optimizer):
    """Hybrid optimizer: Muon on 2D hidden matrices, standard Adam on all other params.

    Matches Jordan (2024) / Wen et al. (2026) / Liu et al. (2026):
      - Muon group: Nesterov momentum -> 5-step Newton-Schulz orthogonalization ->
        aspect-ratio RMS scaling max(1, d_out / d_in)^0.5.
      - Aux group: bias-corrected Adam with independently configurable learning rate.
      - Weight decay defaults to 0.0 (matching Raventós et al. baseline).
    """

    def __init__(
        self,
        muon_params: list[torch.nn.Parameter],
        aux_params: list[torch.nn.Parameter],
        lr: float = 1e-2,
        aux_lr: float = 1e-3,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        aspect_scale: bool = True,
        adam_betas: tuple[float, float] = (0.9, 0.999),
        adam_eps: float = 1e-8,
        weight_decay: float = 0.0,
    ) -> None:
        param_groups = [
            {
                "params": muon_params,
                "lr": lr,
                "use_muon": True,
                "momentum": momentum,
                "nesterov": nesterov,
                "ns_steps": ns_steps,
                "aspect_scale": aspect_scale,
                "weight_decay": weight_decay,
            },
            {
                "params": aux_params,
                "lr": aux_lr,
                "use_muon": False,
                "betas": adam_betas,
                "eps": adam_eps,
                "weight_decay": weight_decay,
            },
        ]
        super().__init__(param_groups, defaults={})

    @torch.no_grad()
    def step(self, closure=None):  # type: ignore[override]
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            wd = group["weight_decay"]

            if group["use_muon"]:
                beta = group["momentum"]
                nesterov = group["nesterov"]
                ns_steps = group["ns_steps"]
                aspect_scale = group["aspect_scale"]

                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    state = self.state[p]
                    if "momentum_buffer" not in state:
                        state["momentum_buffer"] = torch.zeros_like(g)
                    buf = state["momentum_buffer"]
                    buf.lerp_(g, 1.0 - beta)
                    update = g.lerp(buf, beta) if nesterov else buf
                    update = zeropower_via_newtonschulz5(update, steps=ns_steps)
                    if aspect_scale:
                        scale = max(1.0, p.size(0) / p.size(1)) ** 0.5
                        update = update * scale
                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(update, alpha=-lr)
            else:
                beta1, beta2 = group["betas"]
                eps = group["eps"]

                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    state = self.state[p]
                    if "step" not in state:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(g)
                        state["exp_avg_sq"] = torch.zeros_like(g)
                    state["step"] += 1
                    step_t = state["step"]
                    m = state["exp_avg"]
                    v = state["exp_avg_sq"]

                    m.lerp_(g, 1.0 - beta1)
                    v.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)

                    bc1 = 1.0 - beta1**step_t
                    bc2 = 1.0 - beta2**step_t
                    denom = (v / bc2).sqrt().add_(eps)
                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.addcdiv_(m / bc1, denom, value=-lr)

        return loss


def build_optimizer(model: InContextRegressionGPT2, cfg: OptimizerConfig) -> Optimizer:
    """Instantiate SGD+momentum, Adam, or MuonWithAuxAdam with weight_decay=0."""
    if cfg.name == "sgd":
        return torch.optim.SGD(
            model.parameters(),
            lr=cfg.lr,
            momentum=cfg.momentum,
            nesterov=cfg.nesterov,
            weight_decay=cfg.weight_decay,
        )

    if cfg.name == "adam":
        return torch.optim.Adam(
            model.parameters(),
            lr=cfg.lr,
            betas=(cfg.adam_beta1, cfg.adam_beta2),
            eps=cfg.adam_eps,
            weight_decay=cfg.weight_decay,
        )

    if cfg.name == "muon":
        muon_named = model.hidden_matrix_parameters()
        muon_ids = {id(p) for _, p in muon_named}
        muon_params = [p for _, p in muon_named]
        aux_params = [p for p in model.parameters() if p.requires_grad and id(p) not in muon_ids]
        aux_lr = cfg.aux_lr if cfg.aux_lr is not None else 1e-3
        muon_mom = cfg.momentum if cfg.momentum != 0.9 else 0.95
        return MuonWithAuxAdam(
            muon_params=muon_params,
            aux_params=aux_params,
            lr=cfg.lr,
            aux_lr=aux_lr,
            momentum=muon_mom,
            nesterov=cfg.nesterov,
            ns_steps=cfg.muon_ns_steps,
            aspect_scale=cfg.muon_aspect_scale,
            adam_betas=(cfg.adam_beta1, cfg.adam_beta2),
            adam_eps=cfg.adam_eps,
            weight_decay=cfg.weight_decay,
        )

    raise ValueError(f"Unsupported optimizer: {cfg.name}")


def lr_multiplier(step: int, total_steps: int, cfg: OptimizerConfig) -> float:
    """Compute multiplicative LR factor in [0, 1] for 0-indexed step."""
    if total_steps <= 1:
        return 1.0

    if cfg.schedule == "constant_warmup":
        warmup_steps = max(1, int(round(cfg.warmup_frac * total_steps)))
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        return 1.0

    if cfg.schedule == "one_cycle_triangle":
        # Exact Raventós et al. (2023) schedule: 50% linear warmup, 50% linear decay to 0
        peak_step = max(1, total_steps // 2)
        if step < peak_step:
            return float(step + 1) / float(peak_step)
        decay_steps = max(1, total_steps - peak_step)
        remaining = max(0, total_steps - 1 - step)
        return float(remaining) / float(decay_steps)

    raise ValueError(f"Unknown LR schedule: {cfg.schedule}")


def set_optimizer_lr_scale(
    optimizer: Optimizer,
    base_lrs: list[float],
    scale: float,
) -> None:
    """Apply LR schedule multiplier across all parameter groups."""
    for group, base_lr in zip(optimizer.param_groups, base_lrs, strict=True):
        group["lr"] = base_lr * scale
