"""Evaluation-only mechanistic diagnostics tying results to Chen [7], Dragutinović [8], Liu [9], Ruan [10].

Computes on saved checkpoints:
  1. Weight spectral norm ||W||_op (Chen et al., 2026) and stable rank ||W||_F^2 / ||W||_op^2 (Liu et al., 2026).
  2. Final LayerNorm-readout output cap ||w_out * gamma_lnf||_2 * sqrt(d_model).
  3. Layer-wise hidden-state effective rank (eRank) and top-k spectral energy fraction (Ruan et al., 2026).
  4. Per-head output RMS contribution asymmetry per layer (Dragutinović et al., 2026).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch

from icl_opt.config import ModelConfig, TaskConfig
from icl_opt.data import sample_batch
from icl_opt.model import InContextRegressionGPT2
from icl_opt.train import resolve_device


def effective_rank_from_singular_values(s: torch.Tensor, eps: float = 1e-12) -> float:
    """Effective rank = exp(Shannon entropy of squared singular value distribution)."""
    p = s.to(torch.float64).square()
    total = p.sum()
    if float(total.item()) <= eps:
        return 0.0
    p = p / total
    p = p.clamp_min(eps)
    entropy = -(p * p.log()).sum().item()
    return float(math.exp(entropy))


@torch.no_grad()
def compute_weight_diagnostics(model: InContextRegressionGPT2) -> dict:
    """Spectral norms, stable ranks, effective ranks of 2D hidden matrices, and readout cap."""
    per_matrix: dict[str, dict[str, float]] = {}
    spec_norms: list[float] = []
    stable_ranks: list[float] = []
    eff_ranks: list[float] = []

    for name, param in model.hidden_matrix_parameters():
        s = torch.linalg.svdvals(param.detach().to(torch.float32))
        s_max = float(s[0].item())
        frob_sq = float(s.square().sum().item())
        s_rank = frob_sq / max(s_max * s_max, 1e-12)
        e_rank = effective_rank_from_singular_values(s)
        per_matrix[name] = {
            "spectral_norm": s_max,
            "frobenius_norm": math.sqrt(frob_sq),
            "stable_rank": s_rank,
            "effective_rank": e_rank,
        }
        spec_norms.append(s_max)
        stable_ranks.append(s_rank)
        eff_ranks.append(e_rank)

    # Final readout cap after final LayerNorm: max |w_out^T (gamma * u + beta) + b_out|
    # where ||u||_2 = sqrt(d_model) and mean(u) = 0
    w_out = model.out_proj.weight.detach().squeeze(0).to(torch.float32)  # (d_model,)
    gamma = model.ln_f.weight.detach().to(torch.float32)
    beta = model.ln_f.bias.detach().to(torch.float32)
    b_out = float(model.out_proj.bias.detach().item()) if model.out_proj.bias is not None else 0.0
    eff_w = w_out * gamma
    # Centered effective readout vector (since LN outputs have zero mean)
    eff_w_centered = eff_w - eff_w.mean()
    d_model = float(model.cfg.d_model)
    readout_cap = float(eff_w_centered.norm().item() * math.sqrt(d_model) + abs(float((w_out * beta).sum().item()) + b_out))

    return {
        "mean_spectral_norm": sum(spec_norms) / max(len(spec_norms), 1),
        "max_spectral_norm": max(spec_norms) if spec_norms else 0.0,
        "mean_stable_rank": sum(stable_ranks) / max(len(stable_ranks), 1),
        "mean_weight_effective_rank": sum(eff_ranks) / max(len(eff_ranks), 1),
        "readout_output_cap": readout_cap,
        "per_matrix": per_matrix,
    }


@torch.no_grad()
def compute_activation_diagnostics(
    model: InContextRegressionGPT2,
    tokens: torch.Tensor,
    batch_size: int = 512,
    top_k: int = 8,
) -> dict:
    """Layer-wise hidden-state effective rank (Ruan [10]) and per-head asymmetry (Dragutinović [8])."""
    model.eval()
    device = next(model.parameters()).device
    n_layers = model.cfg.n_layers
    n_heads = model.cfg.n_heads

    layer_chunks: list[list[torch.Tensor]] = [[] for _ in range(n_layers)]
    head_sq_sums = torch.zeros((n_layers, n_heads), dtype=torch.float64)
    head_counts = 0

    for i in range(0, tokens.shape[0], batch_size):
        batch = tokens[i : i + batch_size].to(device)
        diag = model.forward_with_diagnostics(batch)
        for ell in range(n_layers):
            hs = diag.layer_hidden_states[ell].cpu()  # (b, K, d_model)
            layer_chunks[ell].append(hs.reshape(-1, hs.shape[-1]))
            ph = diag.per_head_outputs[ell].to(torch.float64)  # (b, K, H, d_model)
            head_sq_sums[ell] += ph.square().sum(dim=(0, 1, 3)).cpu()
        head_counts += batch.shape[0] * diag.preds.shape[1]

    layer_eranks: list[float] = []
    layer_top_k_energy: list[float] = []
    for ell in range(n_layers):
        z = torch.cat(layer_chunks[ell], dim=0).to(torch.float32)  # (N*K, d_model)
        z = z - z.mean(dim=0, keepdim=True)
        # Gram matrix (d_model x d_model) for fast exact singular values
        gram = (z.T @ z) / float(z.shape[0])
        eigvals = torch.linalg.eigvalsh(gram.to(torch.float64)).clamp_min(0.0)
        eigvals = torch.flip(eigvals, dims=[0])
        s = eigvals.sqrt()
        erank = effective_rank_from_singular_values(s)
        total_e = float(eigvals.sum().item())
        topk_e = float(eigvals[:top_k].sum().item() / max(total_e, 1e-12))
        layer_eranks.append(erank)
        layer_top_k_energy.append(topk_e)

    # Head contribution RMS norms and asymmetry ratio in [1/H, 1.0]
    head_rms = (head_sq_sums / max(head_counts, 1)).sqrt()  # (n_layers, n_heads)
    head_asymmetry: list[float] = []
    head_norms_by_layer: list[list[float]] = []
    for ell in range(n_layers):
        norms = head_rms[ell].tolist()
        head_norms_by_layer.append([float(v) for v in norms])
        s_norm = sum(norms)
        asym = max(norms) / max(s_norm, 1e-12)
        head_asymmetry.append(float(asym))

    return {
        "layer_hidden_erank": layer_eranks,
        "mean_hidden_erank": sum(layer_eranks) / max(len(layer_eranks), 1),
        f"layer_top{top_k}_energy": layer_top_k_energy,
        "layer_head_rms": head_norms_by_layer,
        "layer_head_asymmetry": head_asymmetry,
        "mean_head_asymmetry": sum(head_asymmetry) / max(len(head_asymmetry), 1),
    }


def evaluate_checkpoints_diagnostics(
    ckpt_paths: list[Path],
    output_path: Path,
    device_str: str = "auto",
    n_eval: int = 1024,
) -> list[dict]:
    """Run weight + activation mechanistic diagnostics on a list of checkpoints."""
    device = resolve_device(device_str)
    gen = torch.Generator(device="cpu").manual_seed(555_123)
    tokens, _, _, _ = sample_batch(n_eval, TaskConfig(), device=torch.device("cpu"), task_pool=None, generator=gen)

    records: list[dict] = []
    for ckpt_path in ckpt_paths:
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        cfg_dict = ckpt["config"]
        model = InContextRegressionGPT2(ModelConfig(**cfg_dict["model"])).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        w_diag = compute_weight_diagnostics(model)
        a_diag = compute_activation_diagnostics(model, tokens)
        records.append(
            {
                "checkpoint": str(ckpt_path),
                "run_id": cfg_dict["run_id"],
                "optimizer": cfg_dict["optim"]["name"],
                "seed": int(cfg_dict["seed"]),
                "task_label": "inf" if not cfg_dict["task"]["num_tasks"] else str(cfg_dict["task"]["num_tasks"]),
                "step": int(ckpt["step"]),
                "weights": w_diag,
                "activations": a_diag,
            }
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(".json.tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(records, f, indent=2)
    tmp_path.replace(output_path)
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Run mechanistic diagnostics on saved checkpoints.")
    parser.add_argument("--runs-dir", type=str, required=True)
    parser.add_argument("--glob", type=str, default="*_M_inf_*")
    parser.add_argument("--final-only", action="store_true", help="Only evaluate the last checkpoint per run.")
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    ckpts: list[Path] = []
    for run_dir in sorted(Path(args.runs_dir).glob(args.glob)):
        found = sorted((run_dir / "checkpoints").glob("step_*.pt"))
        if not found:
            continue
        ckpts.extend([found[-1]] if args.final_only else found)

    records = evaluate_checkpoints_diagnostics(ckpts, Path(args.output), device_str=args.device)
    print(f"Computed diagnostics on {len(records)} checkpoints -> {args.output}")


if __name__ == "__main__":
    main()
