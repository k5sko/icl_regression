"""SGD+momentum, Adam (WD=0), and fast batched Muon (Newton-Schulz + fused Aux Adam), plus LR schedules."""

from __future__ import annotations

from collections import defaultdict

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
    return zeropower_via_newtonschulz5_batched(grad.unsqueeze(0), steps=steps).squeeze(0)


def zeropower_via_newtonschulz5_batched(grads: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Batched quintic Newton-Schulz over a stack of same-shape 2D matrices (N, rows, cols).

    Mathematically identical to calling zeropower_via_newtonschulz5 independently on each
    matrix, while collapsing 24 per-matrix Python loops into 3 batched CUDA bmm calls.
    """
    if grads.ndim != 3:
        raise ValueError(f"Expected 3D tensor (N, rows, cols), got shape {tuple(grads.shape)}")

    a, b, c = 3.4445, -4.7750, 2.0315
    use_bf16 = grads.is_cuda and torch.cuda.is_bf16_supported()
    x = grads.to(torch.bfloat16 if use_bf16 else torch.float32)

    transposed = x.size(1) > x.size(2)
    if transposed:
        x = x.transpose(1, 2)

    # Independent Frobenius normalization per matrix in the batch
    norms = x.flatten(1).norm(dim=1).view(-1, 1, 1) + 1e-7
    x = x / norms

    for _ in range(steps):
        a_mat = torch.bmm(x, x.transpose(1, 2))
        b_mat = b * a_mat + c * torch.bmm(a_mat, a_mat)
        x = a * x + torch.bmm(b_mat, x)

    if transposed:
        x = x.transpose(1, 2)
    return x.to(grads.dtype)


class MuonWithAuxAdam(Optimizer):
    """High-throughput hybrid optimizer: shape-batched Muon on 2D hidden matrices + fused Adam elsewhere.

    Matches Jordan (2024) / Wen et al. (2026) / Liu et al. (2026):
      - Muon group: Nesterov momentum -> 5-step batched Newton-Schulz orthogonalization ->
        aspect-ratio RMS scaling max(1, d_out / d_in)^0.5.
      - Aux group: delegated to PyTorch's native fused/foreach Adam with independent LR.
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

        # Bucket 2D Muon parameters by (rows, cols) for batched Newton-Schulz
        buckets: dict[tuple[int, int], list[torch.nn.Parameter]] = defaultdict(list)
        for p in muon_params:
            if p.ndim != 2:
                raise ValueError(f"Muon requires 2D parameters, got shape {tuple(p.shape)}")
            buckets[(p.size(0), p.size(1))].append(p)
        self._shape_buckets: list[tuple[tuple[int, int], list[torch.nn.Parameter]]] = list(buckets.items())
        self._bucket_bufs: dict[tuple[int, int], torch.Tensor] = {}

        # Native fused/foreach Adam for all non-matrix parameters
        self._aux_adam: torch.optim.Adam | None = None
        if aux_params:
            use_fused = all(p.is_cuda for p in aux_params)
            self._aux_adam = torch.optim.Adam(
                aux_params,
                lr=aux_lr,
                betas=adam_betas,
                eps=adam_eps,
                weight_decay=weight_decay,
                fused=use_fused,
            )

    @torch.no_grad()
    def step(self, closure=None):  # type: ignore[override]
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        muon_group = self.param_groups[0]
        aux_group = self.param_groups[1]

        # 1. Batched Muon updates per 2D matrix shape
        lr = float(muon_group["lr"])
        wd = float(muon_group["weight_decay"])
        beta = float(muon_group["momentum"])
        nesterov = bool(muon_group["nesterov"])
        ns_steps = int(muon_group["ns_steps"])
        aspect_scale = bool(muon_group["aspect_scale"])

        for shape, plist in self._shape_buckets:
            active_params = [p for p in plist if p.grad is not None]
            if not active_params:
                continue
            g_stack = torch.stack([p.grad for p in active_params], dim=0)  # (N, r, c)

            # Fast path when all params in bucket have grads (standard training)
            if len(active_params) == len(plist):
                buf = self._bucket_bufs.get(shape)
                if buf is None or buf.device != g_stack.device or buf.dtype != g_stack.dtype:
                    buf = torch.zeros_like(g_stack)
                    self._bucket_bufs[shape] = buf
                buf.lerp_(g_stack, 1.0 - beta)
                upd = g_stack.lerp(buf, beta) if nesterov else buf
            else:
                upd = g_stack

            upd = zeropower_via_newtonschulz5_batched(upd, steps=ns_steps)
            if aspect_scale:
                scale = max(1.0, shape[0] / shape[1]) ** 0.5
                if scale != 1.0:
                    upd = upd * scale

            if wd != 0.0:
                torch._foreach_mul_(active_params, 1.0 - lr * wd)
            torch._foreach_add_(active_params, list(upd.unbind(0)), alpha=-lr)

        # 2. Fused / foreach Adam update for all non-hidden-matrix parameters
        if self._aux_adam is not None:
            self._aux_adam.param_groups[0]["lr"] = float(aux_group["lr"])
            self._aux_adam.step()

        return loss


def build_optimizer(model: InContextRegressionGPT2, cfg: OptimizerConfig) -> Optimizer:
    """Instantiate SGD+momentum, fused Adam, or batched MuonWithAuxAdam with weight_decay=0."""
    params = [p for p in model.parameters() if p.requires_grad]
    all_cuda = bool(params) and all(p.is_cuda for p in params)

    if cfg.name == "sgd":
        return torch.optim.SGD(
            params,
            lr=cfg.lr,
            momentum=cfg.momentum,
            nesterov=cfg.nesterov,
            weight_decay=cfg.weight_decay,
            foreach=True,
        )

    if cfg.name == "adam":
        return torch.optim.Adam(
            params,
            lr=cfg.lr,
            betas=(cfg.adam_beta1, cfg.adam_beta2),
            eps=cfg.adam_eps,
            weight_decay=cfg.weight_decay,
            fused=all_cuda,
        )

    if cfg.name == "muon":
        muon_named = model.hidden_matrix_parameters()
        muon_ids = {id(p) for _, p in muon_named}
        muon_params = [p for _, p in muon_named]
        aux_params = [p for p in params if id(p) not in muon_ids]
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
        warmup_steps = (
            max(1, int(cfg.warmup_steps))
            if cfg.warmup_steps is not None
            else max(1, int(round(cfg.warmup_frac * total_steps)))
        )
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
