"""Experiment E2: Out-of-distribution probes on M=inf checkpoints (Garg et al., 2022).

Per revised proposal:
  - Query scaled by 1/16 to 16; all inputs scaled by 1/3 to 3; skewed input covariance
    (eigenvalues proportional to 1/i^2 in a random basis, rescaled to training input norm).
  - Primary error metric: squared gap to ridge on the shifted prompt, divided by ridge's
    mean squared prediction so that scales are comparable across shifts.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from icl_opt.config import ModelConfig
from icl_opt.data import sample_ood_batch
from icl_opt.estimators import ridge_predictions
from icl_opt.metrics import normalized_mse
from icl_opt.model import InContextRegressionGPT2
from icl_opt.train import resolve_device

QUERY_SCALES: list[float] = [1 / 16, 1 / 8, 1 / 4, 1 / 2, 1.0, 2.0, 4.0, 8.0, 16.0]
INPUT_SCALES: list[float] = [1 / 3, 1 / 2, 1.0, 2.0, 3.0]
SKEW_POWERS: list[float] = [2.0]  # lambda_i proportional to 1 / i^2


@torch.no_grad()
def build_ood_suite(
    n_eval: int = 2048,
    dim: int = 8,
    n_examples: int = 16,
    seed: int = 42,
    noise_vars: tuple[float, ...] = (0.25, 0.0),
) -> dict[str, dict]:
    """Precompute deterministic OOD prompt batches and exact Ridge targets once."""
    suite: dict[str, dict] = {}
    cpu = torch.device("cpu")

    def _add(name: str, shift_type: str, shift_param: float, noise_var: float, idx: int) -> None:
        gen = torch.Generator(device="cpu").manual_seed(777_000 + 131 * seed + 17 * idx)
        tokens, x, y, _ = sample_ood_batch(
            batch_size=n_eval,
            dim=dim,
            n_examples=n_examples,
            shift_type=shift_type,  # type: ignore[arg-type]
            shift_param=shift_param,
            noise_var=noise_var,
            device=cpu,
            generator=gen,
        )
        ridge = ridge_predictions(x, y, noise_var=noise_var)
        suite[name] = {
            "shift_type": shift_type,
            "shift_param": shift_param,
            "noise_var": noise_var,
            "tokens": tokens,
            "y": y,
            "ridge": ridge,
        }

    idx = 0
    for nv in noise_vars:
        tag = f"nv{nv:.2f}"
        _add(f"id_{tag}", "id", 1.0, nv, idx)
        idx += 1
        for qs in QUERY_SCALES:
            _add(f"query_scale_{qs:.5g}_{tag}", "query_scale", qs, nv, idx)
            idx += 1
        for ins in INPUT_SCALES:
            _add(f"input_scale_{ins:.5g}_{tag}", "input_scale", ins, nv, idx)
            idx += 1
        for sp in SKEW_POWERS:
            _add(f"skewed_cov_p{sp:.2g}_{tag}", "skewed_cov", sp, nv, idx)
            idx += 1

    return suite


@torch.no_grad()
def evaluate_checkpoint_ood(
    ckpt_path: Path,
    suite: dict[str, dict],
    device: torch.device,
    batch_size: int = 512,
) -> dict:
    """Evaluate a saved checkpoint across the entire OOD probe suite."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg_dict = ckpt["config"]
    model_cfg = ModelConfig(**cfg_dict["model"])
    dim = int(cfg_dict["task"]["dim"])

    model = InContextRegressionGPT2(model_cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    results: dict[str, dict[str, float]] = {}
    for name, item in suite.items():
        tokens = item["tokens"]
        ridge = item["ridge"].to(device)
        y = item["y"].to(device)

        preds_list = []
        for i in range(0, tokens.shape[0], batch_size):
            preds_list.append(model(tokens[i : i + batch_size].to(device)))
        preds = torch.cat(preds_list, dim=0)

        # Raw squared gap to ridge & ridge's mean squared prediction
        mse_all = float((preds - ridge).square().mean().item())
        ridge_msq_all = float(ridge.square().mean().item())
        mse_last = float((preds[:, -1] - ridge[:, -1]).square().mean().item())
        ridge_msq_last = float(ridge[:, -1].square().mean().item())

        # Proposal primary metric: squared gap to ridge divided by ridge's mean squared prediction
        rel_ridge_err_all = mse_all / max(ridge_msq_all, 1e-12)
        rel_ridge_err_last = mse_last / max(ridge_msq_last, 1e-12)

        delta_ridge_all = normalized_mse(preds, ridge, dim)
        delta_ridge_last = mse_last / float(dim)

        results[name] = {
            "shift_type": item["shift_type"],
            "shift_param": float(item["shift_param"]),
            "noise_var": float(item["noise_var"]),
            "rel_ridge_err_all": rel_ridge_err_all,
            "rel_ridge_err_last": rel_ridge_err_last,
            "ridge_msq_all": ridge_msq_all,
            "ridge_msq_last": ridge_msq_last,
            "delta_ridge_all": delta_ridge_all,
            "delta_ridge_last": delta_ridge_last,
            "loss_all": normalized_mse(preds, y, dim),
            "loss_last": float((preds[:, -1] - y[:, -1]).square().mean().item() / float(dim)),
        }

    return {
        "checkpoint": str(ckpt_path),
        "run_id": cfg_dict["run_id"],
        "optimizer": cfg_dict["optim"]["name"],
        "seed": int(cfg_dict["seed"]),
        "step": int(ckpt["step"]),
        "uses_ema": bool(ckpt.get("uses_ema", False)),
        "id_delta_ridge": results["id_nv0.25"]["delta_ridge_all"],
        "id_rel_ridge_err": results["id_nv0.25"]["rel_ridge_err_all"],
        "probes": results,
    }


def evaluate_runs_ood(
    run_dirs: list[Path],
    output_path: Path,
    device_str: str = "auto",
    n_eval: int = 2048,
) -> list[dict]:
    """Evaluate all step_*.pt checkpoints across a list of M=inf run directories."""
    device = resolve_device(device_str)
    suite = build_ood_suite(n_eval=n_eval)

    all_records: list[dict] = []
    for run_dir in run_dirs:
        ckpt_dir = run_dir / "checkpoints"
        if not ckpt_dir.exists():
            continue
        for ckpt_path in sorted(ckpt_dir.glob("step_*.pt")):
            rec = evaluate_checkpoint_ood(ckpt_path, suite, device=device)
            all_records.append(rec)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(".json.tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(all_records, f, indent=2)
    tmp_path.replace(output_path)
    return all_records


def main() -> None:
    parser = argparse.ArgumentParser(description="Run E2 OOD probes on M=inf checkpoints.")
    parser.add_argument("--runs-dir", type=str, required=True, help="Directory containing run folders.")
    parser.add_argument("--glob", type=str, default="*_M_inf_*", help="Glob pattern for M=inf runs.")
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--n-eval", type=int, default=2048)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    run_dirs = sorted(Path(args.runs_dir).glob(args.glob))
    records = evaluate_runs_ood(run_dirs, Path(args.output), device_str=args.device, n_eval=args.n_eval)
    print(f"Evaluated {len(records)} checkpoints across {len(run_dirs)} runs -> {args.output}")


if __name__ == "__main__":
    main()
