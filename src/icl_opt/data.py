"""Synthetic task pool and on-the-fly prompt generation (in-distribution & OOD)."""

from __future__ import annotations

import math
from typing import Literal

import torch

from icl_opt.config import TaskConfig


def generate_task_pool(
    num_tasks: int,
    dim: int,
    seed: int,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Sample M fixed task vectors w^(i) ~ N(0, I_D) deterministically.

    Crucially, task pools are *nested* across M for a given seed (Carroll et al.,
    2025): the first M1 vectors of a pool of size M2 >= M1 are identical, and
    different optimizers with the same seed share the exact same task pool.
    """
    gen = torch.Generator(device="cpu")
    # Derive deterministic pool seed independent of optimizer choice
    gen.manual_seed(100_003 + 7919 * seed)
    w = torch.randn((num_tasks, dim), generator=gen, dtype=dtype)
    return w.to(device)


def build_prompt_tokens(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Interleave (x_1, y_1, ..., x_K, y_K) into shape (B, 2K, D+1).

    Even positions 2k carry [x_k, 0]; odd positions 2k+1 carry [0, ..., 0, y_k].
    Predictions for y_k are read out at even positions 2k so the causal mask
    exposes exactly S_k = (x_1, y_1, ..., x_{k-1}, y_{k-1}, x_k).
    """
    bsz, k_len, dim = x.shape
    tokens = x.new_zeros((bsz, 2 * k_len, dim + 1))
    tokens[:, 0::2, :dim] = x
    tokens[:, 1::2, dim] = y
    return tokens


@torch.no_grad()
def sample_batch(
    batch_size: int,
    task_cfg: TaskConfig,
    device: torch.device,
    task_pool: torch.Tensor | None = None,
    generator: torch.Generator | None = None,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample a minibatch of in-context linear regression prompts on-device.

    Returns:
        tokens: (B, 2K, D+1) interleaved transformer input
        x:      (B, K, D) regression inputs ~ N(0, I_D)
        y:      (B, K) noisy targets y_k = w^T x_k + eps_k
        w:      (B, D) latent task vectors
    """
    dim = task_cfg.dim
    k_len = task_cfg.n_examples

    if task_pool is None:
        w = torch.randn((batch_size, dim), device=device, dtype=dtype, generator=generator)
    else:
        num_tasks = task_pool.shape[0]
        idx = torch.randint(0, num_tasks, (batch_size,), device=device, generator=generator)
        w = task_pool[idx]

    x = torch.randn((batch_size, k_len, dim), device=device, dtype=dtype, generator=generator)
    eps = torch.randn((batch_size, k_len), device=device, dtype=dtype, generator=generator) * task_cfg.noise_std
    y = torch.einsum("bkd,bd->bk", x, w) + eps
    tokens = build_prompt_tokens(x, y)
    return tokens, x, y, w


@torch.no_grad()
def sample_ood_batch(
    batch_size: int,
    dim: int,
    n_examples: int,
    shift_type: Literal["id", "query_scale", "input_scale", "skewed_cov"],
    shift_param: float = 1.0,
    noise_var: float = 0.25,
    device: torch.device = torch.device("cpu"),
    generator: torch.Generator | None = None,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate out-of-distribution linear regression prompts (Garg et al., 2022).

    Shifts:
      - "id":          standard x_k ~ N(0, I_D)
      - "query_scale": in-context x_{1..K-1} ~ N(0, I_D), final query x_K scaled by shift_param
      - "input_scale": all x_{1..K} scaled by shift_param
      - "skewed_cov":  x_k ~ N(0, Sigma) where Sigma has random orthogonal eigenbasis and
                       eigenvalues proportional to 1 / i^p (p=shift_param, default 2.0),
                       normalized so tr(Sigma) = D => E[||x||^2] = D (Garg et al. Sec 3.2).
    """
    noise_std = math.sqrt(max(noise_var, 0.0))
    w = torch.randn((batch_size, dim), device=device, dtype=dtype, generator=generator)
    x = torch.randn((batch_size, n_examples, dim), device=device, dtype=dtype, generator=generator)

    if shift_type == "id":
        pass
    elif shift_type == "query_scale":
        x[:, -1, :] = x[:, -1, :] * shift_param
    elif shift_type == "input_scale":
        x = x * shift_param
    elif shift_type == "skewed_cov":
        # Sample a random orthogonal eigenbasis Q per prompt (or per batch):
        # Garg et al. sample a random eigenbasis for Sigma. Doing it per-prompt
        # eliminates variance from a single unlucky rotation.
        power = shift_param  # 2.0 => lambda_i proportional to 1 / i^2
        eigvals = torch.arange(1, dim + 1, device=device, dtype=dtype).pow(-power)
        # Normalize so E[||x||^2] = sum(eigvals) = D
        eigvals = eigvals * (dim / eigvals.sum())
        sqrt_eigvals = eigvals.sqrt()

        # Random orthogonal matrices via QR decomposition (batched on CPU if needed)
        a = torch.randn((batch_size, dim, dim), device=device, dtype=dtype, generator=generator)
        q, r = torch.linalg.qr(a)
        # Enforce Haar measure sign convention
        diag_sign = torch.sign(torch.diagonal(r, dim1=-2, dim2=-1))
        diag_sign = torch.where(diag_sign == 0, torch.ones_like(diag_sign), diag_sign)
        q = q * diag_sign.unsqueeze(-2)
        # x_skew = (x * sqrt_eigvals) @ Q^T  => Cov(x_skew) = Q diag(eigvals) Q^T
        x = torch.einsum("bkd,d,bmd->bkm", x, sqrt_eigvals, q)
    else:
        raise ValueError(f"Unknown shift_type: {shift_type}")

    if noise_std > 0.0:
        eps = torch.randn((batch_size, n_examples), device=device, dtype=dtype, generator=generator) * noise_std
    else:
        eps = torch.zeros((batch_size, n_examples), device=device, dtype=dtype)

    y = torch.einsum("bkd,bd->bk", x, w) + eps
    tokens = build_prompt_tokens(x, y)
    return tokens, x, y, w
