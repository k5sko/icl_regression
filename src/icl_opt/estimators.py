"""Exact closed-form Bayes-optimal estimators: Ridge regression and dMMSE."""

from __future__ import annotations

import torch


@torch.no_grad()
def ridge_predictions(
    x: torch.Tensor,
    y: torch.Tensor,
    noise_var: float,
    min_reg: float = 1e-6,
) -> torch.Tensor:
    """Compute exact causal Ridge regression predictions for every prefix k=1..K.

    For prior w ~ N(0, I_D) and observation noise N(0, sigma^2), the Bayes-optimal
    estimator given S_k = (x_1, y_1, ..., x_{k-1}, y_{k-1}, x_k) is:
        k = 1:   w_hat = 0,  y_hat_1 = 0
        k >= 2:  w_hat = (X_{1:k-1}^T X_{1:k-1} + sigma^2 I_D)^{-1} X_{1:k-1}^T y_{1:k-1}
                 y_hat_k = w_hat^T x_k

    Args:
        x: (B, K, D) inputs
        y: (B, K) targets
        noise_var: sigma^2 (uses min_reg when noise_var == 0 for min-norm limit)

    Returns:
        y_hat: (B, K) predictions
    """
    bsz, k_len, dim = x.shape
    reg = max(float(noise_var), min_reg)
    # Use float64 internally for numerical exactness, especially on skewed covariance
    x64 = x.to(torch.float64)
    y64 = y.to(torch.float64)

    eye = torch.eye(dim, device=x.device, dtype=torch.float64).unsqueeze(0)
    preds = torch.zeros((bsz, k_len), device=x.device, dtype=torch.float64)

    # Maintain running Gram matrix G_k = sum_{j<k} x_j x_j^T and rhs b_k = sum_{j<k} x_j y_j
    gram = torch.zeros((bsz, dim, dim), device=x.device, dtype=torch.float64)
    rhs = torch.zeros((bsz, dim, 1), device=x.device, dtype=torch.float64)

    for k in range(1, k_len):
        xk_prev = x64[:, k - 1, :]  # (B, D)
        yk_prev = y64[:, k - 1]  # (B,)
        gram = gram + torch.einsum("bd,be->bde", xk_prev, xk_prev)
        rhs = rhs + (xk_prev * yk_prev.unsqueeze(-1)).unsqueeze(-1)
        w_hat = torch.linalg.solve(gram + reg * eye, rhs).squeeze(-1)  # (B, D)
        preds[:, k] = torch.einsum("bd,bd->b", w_hat, x64[:, k, :])

    return preds.to(x.dtype)


@torch.no_grad()
def dmmse_predictions(
    x: torch.Tensor,
    y: torch.Tensor,
    task_pool: torch.Tensor,
    noise_var: float,
    batch_chunk_size: int = 128,
) -> torch.Tensor:
    """Compute exact causal discrete MMSE (dMMSE) predictions for every prefix k=1..K.

    For uniform discrete prior over task_pool = {w^(1), ..., w^(M)}:
        ell_m^{(k)} = -(1 / (2 sigma^2)) sum_{j=1}^{k-1} (y_j - x_j^T w^(m))^2
        p_m^{(k)}   = softmax_m(ell_m^{(k)})
        y_hat_k     = sum_m p_m^{(k)} (x_k^T w^(m))

    Uses log-sum-exp stabilization and chunks along the batch dimension so that
    even M = 2^15 = 32768 uses minimal GPU memory.

    Args:
        x: (B, K, D) inputs
        y: (B, K) targets
        task_pool: (M, D) fixed training tasks
        noise_var: sigma^2 > 0
        batch_chunk_size: chunk size over B to keep memory bounded

    Returns:
        y_hat: (B, K) predictions
    """
    if noise_var <= 0.0:
        raise ValueError("dMMSE requires noise_var > 0.")

    bsz, k_len, _ = x.shape
    inv_2var = -0.5 / float(noise_var)
    pool = task_pool.to(device=x.device, dtype=torch.float32)  # (M, D)
    out = torch.empty((bsz, k_len), device=x.device, dtype=torch.float32)

    for start in range(0, bsz, batch_chunk_size):
        end = min(start + batch_chunk_size, bsz)
        xc = x[start:end].to(torch.float32)  # (b, K, D)
        yc = y[start:end].to(torch.float32)  # (b, K)

        # Predicted noiseless target for every candidate task m: (b, K, M)
        y_cand = torch.einsum("bkd,md->bkm", xc, pool)
        sq_err = (yc.unsqueeze(-1) - y_cand).square()  # (b, K, M)

        # Prefix sum strictly before k (k=0 has 0 log-likelihood => uniform prior)
        cum_sq_err = torch.zeros_like(sq_err)
        if k_len > 1:
            cum_sq_err[:, 1:, :] = torch.cumsum(sq_err[:, :-1, :], dim=1)

        log_weights = inv_2var * cum_sq_err  # (b, K, M)
        probs = torch.softmax(log_weights, dim=-1)
        out[start:end] = (probs * y_cand).sum(dim=-1)

    return out.to(x.dtype)
