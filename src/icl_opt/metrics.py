"""Evaluation metrics, relative distance d_rel, and threshold interpolation (M*, M_{1/2})."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
import torch


def normalized_mse(preds: torch.Tensor, target: torch.Tensor, dim: int) -> float:
    """Dimension-normalized MSE: E[(1 / (K * D)) sum_k (pred_k - target_k)^2]."""
    return float((preds - target).square().mean().item() / float(dim))


def compute_d_rel(
    delta_ridge: float,
    delta_dmmse: float,
    delta_r_d: float,
    eps: float = 1e-12,
) -> tuple[float, float]:
    """Compute Wurgaft et al. relative distance d_rel in [0, 1] (0=ridge, 1=dMMSE).

    Returns both:
      - d_rel_mse:  0.5 * (1 + (Delta_ridge - Delta_dMMSE) / Delta_{r,d}) clipped to [0, 1].
                    Mathematically equals the exact orthogonal projection coordinate onto the
                    ridge--dMMSE line in L2 function space (orthogonal error cancels).
      - d_rel_rmse: Euclidean/RMSE variant using sqrt(Delta) distances, clipped to [0, 1].
    """
    if delta_r_d <= eps:
        return float("nan"), float("nan")

    raw_mse = 0.5 * (1.0 + (delta_ridge - delta_dmmse) / delta_r_d)
    d_rel_mse = float(min(1.0, max(0.0, raw_mse)))

    rmse_r = math.sqrt(max(delta_ridge, 0.0))
    rmse_d = math.sqrt(max(delta_dmmse, 0.0))
    rmse_rd = math.sqrt(max(delta_r_d, eps))
    raw_rmse = 0.5 * (1.0 + (rmse_r - rmse_d) / rmse_rd)
    d_rel_rmse = float(min(1.0, max(0.0, raw_rmse)))

    return d_rel_mse, d_rel_rmse


def estimate_m_star(
    m_values: Sequence[int],
    delta_ridge_bs256: Sequence[float],
    delta_ridge_bs512: Sequence[float],
) -> dict[str, float | str | None]:
    """Interpolate Raventós et al.'s crossover M* in log2(M).

    M* is the point where Delta_ridge(new tasks, BS=512) falls below
    Delta_ridge(new tasks, BS=256), i.e., diff = d512 - d256 crosses from > 0 to <= 0.
    """
    order = np.argsort(m_values)
    ms = np.asarray(m_values, dtype=np.float64)[order]
    log2_m = np.log2(ms)
    diff = np.asarray(delta_ridge_bs512, dtype=np.float64)[order] - np.asarray(
        delta_ridge_bs256, dtype=np.float64
    )[order]

    crossings: list[float] = []
    for i in range(len(log2_m) - 1):
        y0, y1 = diff[i], diff[i + 1]
        if y0 > 0.0 and y1 <= 0.0:
            frac = y0 / (y0 - y1) if (y0 - y1) != 0.0 else 0.0
            crossings.append(float(log2_m[i] + frac * (log2_m[i + 1] - log2_m[i])))

    if not crossings:
        status = "always_below_zero" if np.all(diff <= 0.0) else "no_crossing_found"
        return {"log2_m_star": None, "m_star": None, "status": status}

    # Take the last positive->negative crossing if noisy near the boundary
    log2_val = crossings[-1]
    return {
        "log2_m_star": log2_val,
        "m_star": float(2.0**log2_val),
        "status": "ok" if len(crossings) == 1 else f"multiple_crossings({len(crossings)})",
    }


def estimate_m_half(
    m_values: Sequence[int],
    d_rel_values: Sequence[float],
    threshold: float = 0.5,
) -> dict[str, float | str | None]:
    """Interpolate M_{1/2} in log2(M): first M where end-of-training d_rel falls to 0.5."""
    order = np.argsort(m_values)
    ms = np.asarray(m_values, dtype=np.float64)[order]
    log2_m = np.log2(ms)
    vals = np.asarray(d_rel_values, dtype=np.float64)[order]

    # Filter out NaNs (e.g., if Delta_{r,d} was degenerate)
    valid = ~np.isnan(vals)
    log2_m = log2_m[valid]
    vals = vals[valid]

    for i in range(len(log2_m) - 1):
        y0, y1 = vals[i], vals[i + 1]
        if y0 >= threshold and y1 <= threshold:
            frac = (y0 - threshold) / (y0 - y1) if (y0 - y1) != 0.0 else 0.0
            log2_val = float(log2_m[i] + frac * (log2_m[i + 1] - log2_m[i]))
            return {
                "log2_m_half": log2_val,
                "m_half": float(2.0**log2_val),
                "status": "ok",
            }

    if len(vals) > 0 and np.all(vals < threshold):
        status = "always_below_half"
    elif len(vals) > 0 and np.all(vals > threshold):
        status = "always_above_half"
    else:
        status = "no_crossing_found"
    return {"log2_m_half": None, "m_half": None, "status": status}


def summarize_trajectory(history: list[dict]) -> dict[str, float | int | None]:
    """Extract end-of-training and speed-invariant transient-ridge summaries from a run."""
    if not history:
        return {}

    final = history[-1]
    new_ridge_vals = [h["new_delta_ridge"] for h in history if "new_delta_ridge" in h]
    steps = [h["step"] for h in history if "new_delta_ridge" in h]

    best_idx = int(np.argmin(new_ridge_vals))
    best_step = int(steps[best_idx])
    min_new_delta_ridge = float(new_ridge_vals[best_idx])

    out: dict[str, float | int | None] = {
        "final_step": int(final["step"]),
        "final_new_loss": float(final["new_loss"]),
        "final_new_delta_ridge": float(final["new_delta_ridge"]),
        "min_new_delta_ridge": min_new_delta_ridge,
        "t_crit_step": best_step,
        # Transience rebound: how much new-task Delta_ridge worsened after its minimum
        "transient_rebound": float(final["new_delta_ridge"]) - min_new_delta_ridge,
    }
    for key in [
        "seen_loss",
        "seen_delta_ridge",
        "seen_delta_dmmse",
        "seen_delta_r_d",
        "seen_d_rel",
        "seen_d_rel_rmse",
        "new_delta_dmmse",
        "train_loss",
    ]:
        if key in final:
            out[f"final_{key}"] = final[key]
    return out
