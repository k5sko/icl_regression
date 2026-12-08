"""Evaluation metrics, relative distance d_rel, off-line filtering, and threshold interpolation (M*, M_{1/2})."""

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


def is_far_from_both(
    delta_ridge: float | None,
    delta_dmmse: float | None,
    threshold: float = 0.05,
) -> bool:
    """Flag runs far from both ridge and dMMSE (so d_rel is not fooled by e.g. zero prediction)."""
    if delta_ridge is None or delta_dmmse is None:
        return True
    if not (math.isfinite(delta_ridge) and math.isfinite(delta_dmmse)):
        return True
    return min(delta_ridge, delta_dmmse) > threshold


def off_line_fraction(
    delta_ridge: float | None,
    delta_dmmse: float | None,
    delta_r_d: float | None,
) -> float | None:
    """Squared distance from the ridge-dMMSE line, as a fraction of that line's squared length.

    With squared distances Delta_ridge = t^2 D + h^2 and Delta_dMMSE = (1 - t)^2 D + h^2 (D = Delta_r,d,
    t = unclipped d_rel, h = perpendicular distance), h^2 / D = Delta_ridge / D - t^2. Models on the
    line (anywhere between ridge and dMMSE) give ~0; a model predicting zero gives several times 1.
    """
    vals = (delta_ridge, delta_dmmse, delta_r_d)
    if any(v is None for v in vals) or not all(math.isfinite(float(v)) for v in vals):  # type: ignore[arg-type]
        return None
    dr, dd, drd = float(delta_ridge), float(delta_dmmse), float(delta_r_d)  # type: ignore[arg-type]
    if drd <= 0.0:
        return None
    t = 0.5 * (1.0 + (dr - dd) / drd)
    return max(0.0, dr / drd - t * t)


def is_off_line(
    delta_ridge: float | None,
    delta_dmmse: float | None,
    delta_r_d: float | None,
    max_frac: float = 0.5,
) -> bool:
    """Flag runs far off the ridge-dMMSE line (so d_rel is not fooled by e.g. zero prediction).

    Unlike is_far_from_both, this does not flag models genuinely between ridge and dMMSE, which are
    the runs that locate M_{1/2}.
    """
    frac = off_line_fraction(delta_ridge, delta_dmmse, delta_r_d)
    return True if frac is None else frac > max_frac


def estimate_m_star(
    m_values: Sequence[int],
    delta_ridge_low_budget: Sequence[float],
    delta_ridge_high_budget: Sequence[float],
) -> dict[str, float | str | None]:
    """Interpolate Raventós et al.'s crossover M* in log2(M).

    M* is the point where Delta_ridge(new tasks, higher data budget — 1M steps or BS=512)
    falls below Delta_ridge(new tasks, lower data budget — 500K steps or BS=256),
    i.e., diff = d_high - d_low crosses from > 0 (memorizing) to <= 0 (generalizing).
    """
    order = np.argsort(m_values)
    ms = np.asarray(m_values, dtype=np.float64)[order]
    log2_m = np.log2(ms)
    diff = np.asarray(delta_ridge_high_budget, dtype=np.float64)[order] - np.asarray(
        delta_ridge_low_budget, dtype=np.float64
    )[order]

    crossings: list[float] = []
    for i in range(len(log2_m) - 1):
        y0, y1 = diff[i], diff[i + 1]
        if y0 > 0.0 and y1 <= 0.0:
            frac = y0 / (y0 - y1) if (y0 - y1) != 0.0 else 0.0
            crossings.append(float(log2_m[i] + frac * (log2_m[i + 1] - log2_m[i])))

    if not crossings:
        if len(diff) > 0 and np.all(diff <= 0.0):
            status = "below_grid_min"
        elif len(diff) > 0 and np.all(diff > 0.0):
            status = "above_grid_max"
        else:
            status = "no_crossing_found"
        return {"log2_m_star": None, "m_star": None, "status": status}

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
    far_from_both_flags: Sequence[bool] | None = None,
) -> dict[str, float | str | int | None]:
    """Interpolate M_{1/2} in log2(M): first M where d_rel falls to 0.5 as M increases.

    Optionally sets aside runs flagged as far from both ridge and dMMSE (per revised proposal).
    """
    order = np.argsort(m_values)
    ms = np.asarray(m_values, dtype=np.float64)[order]
    log2_m = np.log2(ms)
    vals = np.asarray(d_rel_values, dtype=np.float64)[order]
    excluded_count = 0

    if far_from_both_flags is not None:
        flags = np.asarray(far_from_both_flags, dtype=bool)[order]
        excluded_count = int(flags.sum())
        valid = (~np.isnan(vals)) & (~flags)
    else:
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
                "excluded_off_line": excluded_count,
                "status": "ok",
            }

    if len(vals) > 0 and np.all(vals < threshold):
        status = "below_grid_min"
    elif len(vals) > 0 and np.all(vals > threshold):
        status = "above_grid_max"
    else:
        status = "no_crossing_found"
    return {
        "log2_m_half": None,
        "m_half": None,
        "excluded_off_line": excluded_count,
        "status": status,
    }


def extract_snapshot_at_step(history: list[dict], target_step: int) -> dict | None:
    """Find the eval record at target_step (or closest exact match within history)."""
    if not history:
        return None
    exact = [h for h in history if int(h.get("step", -1)) == target_step]
    if exact:
        return exact[-1]
    # Fallback: closest step if within 5% tolerance (e.g., tiny test runs)
    closest = min(history, key=lambda h: abs(int(h.get("step", -1)) - target_step))
    if abs(int(closest.get("step", -1)) - target_step) <= max(1, int(0.05 * target_step)):
        return closest
    return None


def summarize_trajectory(history: list[dict], mid_step: int | None = None) -> dict[str, float | int | None]:
    """Extract end-of-training, optional mid-point (e.g. 500K on 1M runs), and transient-ridge summaries."""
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
        "transient_rebound": float(final["new_delta_ridge"]) - min_new_delta_ridge,
    }
    copy_keys = [
        "seen_loss",
        "seen_delta_ridge",
        "seen_delta_dmmse",
        "seen_delta_r_d",
        "seen_d_rel",
        "seen_d_rel_rmse",
        "new_delta_dmmse",
        "train_loss",
    ]
    for key in copy_keys:
        if key in final:
            out[f"final_{key}"] = final[key]

    # Store exact midpoint snapshot (e.g. step 500K of a 1M-step run) for direct M* & M_{1/2} reading
    if mid_step is not None and int(final["step"]) >= mid_step:
        mid = extract_snapshot_at_step(history, mid_step)
        if mid is not None:
            out["mid_step"] = int(mid["step"])
            out["mid_new_loss"] = float(mid["new_loss"])
            out["mid_new_delta_ridge"] = float(mid["new_delta_ridge"])
            for key in copy_keys:
                if key in mid:
                    out[f"mid_{key}"] = mid[key]

    return out
