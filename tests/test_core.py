"""Unit and end-to-end smoke tests for icl_opt."""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch

from icl_opt.config import ModelConfig, OptimizerConfig, PipelineConfig, TaskConfig, TrainConfig
from icl_opt.data import generate_task_pool, sample_batch, sample_ood_batch
from icl_opt.diagnostics import compute_activation_diagnostics, compute_weight_diagnostics
from icl_opt.estimators import dmmse_predictions, ridge_predictions
from icl_opt.metrics import (
    compute_d_rel,
    estimate_m_half,
    estimate_m_star,
    is_far_from_both,
    is_off_line,
    normalized_mse,
    off_line_fraction,
)
from icl_opt.model import InContextRegressionGPT2
from icl_opt.optimizers import (
    build_optimizer,
    lr_multiplier,
    zeropower_via_newtonschulz5,
    zeropower_via_newtonschulz5_batched,
)
from icl_opt.pipeline import run_pipeline


def test_task_pool_nesting_and_determinism() -> None:
    w_small = generate_task_pool(16, dim=8, seed=3)
    w_large = generate_task_pool(64, dim=8, seed=3)
    assert torch.allclose(w_small, w_large[:16])
    w_other = generate_task_pool(16, dim=8, seed=4)
    assert not torch.allclose(w_small, w_other)


def test_closed_form_ridge_and_dmmse_bayes_optimality() -> None:
    """Verify dMMSE beats Ridge on seen small-M tasks, and Ridge beats dMMSE on new tasks."""
    cfg = TaskConfig(dim=8, n_examples=16, noise_var=0.25, num_tasks=8)
    pool = generate_task_pool(8, dim=8, seed=0)
    gen = torch.Generator().manual_seed(123)

    # On seen tasks (M=8), dMMSE is Bayes-optimal => strictly lower MSE than Ridge
    _, x_seen, y_seen, _ = sample_batch(512, cfg, device=torch.device("cpu"), task_pool=pool, generator=gen)
    r_seen = ridge_predictions(x_seen, y_seen, cfg.noise_var)
    d_seen = dmmse_predictions(x_seen, y_seen, pool, cfg.noise_var)
    assert normalized_mse(d_seen, y_seen, cfg.dim) < normalized_mse(r_seen, y_seen, cfg.dim)

    # k=1 Ridge prediction must be identically 0; dMMSE k=1 must be mean(pool)^T x_1
    assert torch.allclose(r_seen[:, 0], torch.zeros_like(r_seen[:, 0]))
    expected_k1_dmmse = x_seen[:, 0, :] @ pool.mean(dim=0)
    assert torch.allclose(d_seen[:, 0], expected_k1_dmmse, atol=1e-5)

    # On new tasks (w ~ N(0, I_D)), Ridge is Bayes-optimal => strictly lower MSE than dMMSE
    _, x_new, y_new, _ = sample_batch(512, cfg, device=torch.device("cpu"), task_pool=None, generator=gen)
    r_new = ridge_predictions(x_new, y_new, cfg.noise_var)
    d_new = dmmse_predictions(x_new, y_new, pool, cfg.noise_var)
    assert normalized_mse(r_new, y_new, cfg.dim) < normalized_mse(d_new, y_new, cfg.dim)


def test_newton_schulz_semi_orthogonality_and_muon_groups() -> None:
    torch.manual_seed(0)
    g_tall = torch.randn(256, 64)
    u_tall = zeropower_via_newtonschulz5(g_tall, steps=5)
    # Exact polar factor U V^T
    u_exact, _, vt_exact = torch.linalg.svd(g_tall, full_matrices=False)
    polar_exact = u_exact @ vt_exact
    cos_sim = torch.nn.functional.cosine_similarity(u_tall.flatten(), polar_exact.flatten(), dim=0).item()
    assert cos_sim > 0.98
    svals = torch.linalg.svdvals(u_tall)
    assert svals.min().item() > 0.65 and svals.max().item() < 1.35

    model = InContextRegressionGPT2(ModelConfig())
    opt = build_optimizer(model, OptimizerConfig(name="muon", lr=1e-2, aux_lr=5e-4, weight_decay=0.0))
    assert len(opt.param_groups) == 2
    assert opt.param_groups[0]["use_muon"] is True
    assert opt.param_groups[1]["use_muon"] is False
    assert opt.param_groups[0]["lr"] == 1e-2
    assert opt.param_groups[1]["lr"] == 5e-4
    # 4 layers * (q, k, v, o, fc1, fc2) = 24 hidden 2D matrices
    assert len(opt.param_groups[0]["params"]) == 24
    # Ensure every trainable parameter is covered exactly once
    total_opt_params = sum(p.numel() for g in opt.param_groups for p in g["params"])
    assert total_opt_params == sum(p.numel() for p in model.parameters())
    # Verify shape-batched NS5 matches single-matrix NS5 identically
    g_batch = torch.randn(4, 64, 256)
    u_batch = zeropower_via_newtonschulz5_batched(g_batch, steps=5)
    for i in range(4):
        u_single = zeropower_via_newtonschulz5(g_batch[i], steps=5)
        assert torch.allclose(u_batch[i], u_single, atol=1e-5)
    # Verify one full MuonWithAuxAdam step updates both hidden matrices and aux params cleanly
    tokens, _, y, _ = sample_batch(8, TaskConfig(), device=torch.device("cpu"))
    w_before_muon = opt.param_groups[0]["params"][0].detach().clone()
    w_before_aux = opt.param_groups[1]["params"][0].detach().clone()
    opt.zero_grad()
    loss = (model(tokens) - y).square().mean()
    loss.backward()
    opt.step()
    assert not torch.allclose(opt.param_groups[0]["params"][0], w_before_muon)
    assert not torch.allclose(opt.param_groups[1]["params"][0], w_before_aux)


def test_lr_schedules() -> None:
    cfg_cw = OptimizerConfig(schedule="constant_warmup", warmup_frac=0.1)
    assert math.isclose(lr_multiplier(0, 100, cfg_cw), 0.1)
    assert math.isclose(lr_multiplier(9, 100, cfg_cw), 1.0)
    assert math.isclose(lr_multiplier(99, 100, cfg_cw), 1.0)

    # Fixed warmup_steps makes 500K and 1M runs identical on shared prefix steps
    cfg_fixed = OptimizerConfig(schedule="constant_warmup", warmup_steps=20)
    assert math.isclose(lr_multiplier(4, 100, cfg_fixed), lr_multiplier(4, 200, cfg_fixed))
    assert math.isclose(lr_multiplier(50, 100, cfg_fixed), lr_multiplier(50, 200, cfg_fixed))

    cfg_tri = OptimizerConfig(schedule="one_cycle_triangle")
    assert math.isclose(lr_multiplier(49, 100, cfg_tri), 1.0)
    assert math.isclose(lr_multiplier(99, 100, cfg_tri), 0.0)


def test_d_rel_projection_and_threshold_interpolation() -> None:
    # Exact convex combination h = 0.7 * dMMSE + 0.3 * Ridge => d_rel = 0.7
    alpha = 0.7
    delta_rd = 0.25
    d_ridge = (alpha**2) * delta_rd
    d_dmmse = ((1.0 - alpha) ** 2) * delta_rd
    d_rel_mse, d_rel_rmse = compute_d_rel(d_ridge, d_dmmse, delta_rd)
    assert math.isclose(d_rel_mse, alpha, rel_tol=1e-6)
    assert math.isclose(d_rel_rmse, alpha, rel_tol=1e-6)

    # Orthogonal error h_perp cancels in MSE-based d_rel
    perp_sq = 0.5
    d_rel_mse_perp, _ = compute_d_rel(d_ridge + perp_sq, d_dmmse + perp_sq, delta_rd)
    assert math.isclose(d_rel_mse_perp, alpha, rel_tol=1e-6)

    # Threshold interpolation checks
    ms = [2**8, 2**10, 2**12, 2**14]
    m_star = estimate_m_star(ms, [0.10, 0.08, 0.06, 0.04], [0.12, 0.09, 0.05, 0.03])
    assert m_star["log2_m_star"] is not None
    assert math.isclose(m_star["log2_m_star"], 11.0, rel_tol=1e-6)

    m_half = estimate_m_half(ms, [0.9, 0.7, 0.3, 0.1])
    assert m_half["log2_m_half"] is not None
    assert math.isclose(m_half["log2_m_half"], 11.0, rel_tol=1e-6)

    # Off-line filter sets aside runs far from both ridge and dMMSE (e.g., predicting zero)
    assert is_far_from_both(0.65, 0.65, threshold=0.05) is True
    assert is_far_from_both(0.01, 0.20, threshold=0.05) is False
    m_half_filt = estimate_m_half(ms, [0.0, 0.8, 0.2, 0.1], far_from_both_flags=[True, False, False, False])
    assert m_half_filt["excluded_off_line"] == 1
    assert m_half_filt["log2_m_half"] is not None
    assert math.isclose(m_half_filt["log2_m_half"], 11.0, rel_tol=1e-6)

    # Off-line fraction: a model halfway between ridge and dMMSE (on the line) is ~0 and is kept,
    # even though it is > 0.05 from both; perpendicular error is recovered exactly.
    D = 0.18
    assert math.isclose(off_line_fraction(0.25 * D, 0.25 * D, D), 0.0, abs_tol=1e-12)
    assert math.isclose(off_line_fraction(0.25 * D + 0.03, 0.25 * D + 0.03, D), 0.03 / D, rel_tol=1e-9)
    assert is_off_line(0.089, 0.093, 0.1825) is False  # seed-0 Adam M=128 at 500K (transition run)
    assert is_far_from_both(0.089, 0.093, threshold=0.05) is True  # old filter dropped it
    assert is_off_line(0.65, 0.60, 0.12) is True  # predict-zero-like model
    assert is_off_line(None, 0.1, 0.1) is True


def test_ood_skewed_covariance_norm_preservation() -> None:
    gen = torch.Generator().manual_seed(7)
    _, x_skew, _, _ = sample_ood_batch(
        batch_size=4096, dim=8, n_examples=4, shift_type="skewed_cov", shift_param=2.0, noise_var=0.25, generator=gen
    )
    mean_sq_norm = x_skew.square().sum(dim=-1).mean().item()
    # Garg et al. Sec 3.2: normalized so E[||x||^2] = D = 8
    assert abs(mean_sq_norm - 8.0) < 0.2


def test_model_diagnostics_forward_consistency() -> None:
    torch.manual_seed(42)
    model = InContextRegressionGPT2(ModelConfig())
    model.eval()
    tokens, _, _, _ = sample_batch(16, TaskConfig(), device=torch.device("cpu"))
    preds_fast = model(tokens)
    diag = model.forward_with_diagnostics(tokens)
    assert torch.allclose(preds_fast, diag.preds, atol=1e-5)
    assert len(diag.layer_hidden_states) == 4
    assert len(diag.per_head_outputs) == 4
    assert diag.per_head_outputs[0].shape == (16, 16, 2, 64)

    w_diag = compute_weight_diagnostics(model)
    a_diag = compute_activation_diagnostics(model, tokens)
    assert w_diag["mean_spectral_norm"] > 0.0
    assert w_diag["readout_output_cap"] > 0.0
    assert 0.5 <= a_diag["mean_head_asymmetry"] <= 1.0


def test_end_to_end_mini_pipeline(tmp_path: Path) -> None:
    """Smoke-test all stages (1..6) matching the revised proposal (EMA, 500K/1M, Muon=Adam aux LR, Raventós check)."""
    import icl_opt.pipeline as pl

    orig_half = pl.default_m_half_only_grid
    orig_star = pl.default_m_star_grid
    orig_rav = pl.default_raventos_check_grid
    pl.default_m_half_only_grid = lambda: [4]
    pl.default_m_star_grid = lambda: [16, 64]
    pl.default_raventos_check_grid = lambda: [16, 64]
    try:
        pcfg = PipelineConfig(
            exp_dir=str(tmp_path / "mini_exp"),
            schedule="constant_warmup",
            base_steps=4,
            long_steps=8,
            pilot_steps=4,
            eval_every=2,
            eval_batches=1,
            ood_n_eval=64,
            diag_n_eval=64,
            seeds=[0, 1],
            optimizers=["sgd", "adam", "muon"],
            sgd_lr_grid=[1e-2],
            adam_lr_grid=[1e-3],
            muon_lr_grid=[1e-2],
            full_multiseed=False,
            run_raventos_check=True,
            workers_per_gpu=2,
            use_compile=False,
            wandb_project=None,
            mstar_low_step=4,
            mstar_high_step=8,
        )
        run_pipeline(pcfg, stages=[1, 2, 3, 4, 5, 6])
    finally:
        pl.default_m_half_only_grid = orig_half
        pl.default_m_star_grid = orig_star
        pl.default_raventos_check_grid = orig_rav

    exp_dir = tmp_path / "mini_exp"
    tuned = json.loads((exp_dir / "tuned_lrs.json").read_text(encoding="utf-8"))
    # Muon must reuse Adam's tuned LR for its Adam-handled params
    assert tuned["muon"]["aux_lr"] == tuned["adam"]["lr"]
    # SGD stays active even if pilot Delta_ridge >= 0.03 (flagged instead of dropped)
    assert tuned["sgd"]["active"] is True
    assert "threshold_flagged" in tuned["sgd"]

    assert (exp_dir / "ood_results.json").exists()
    assert (exp_dir / "diagnostics_results.json").exists()
    assert (exp_dir / "thresholds.json").exists()
    assert (exp_dir / "report.md").exists()
    for fig in [
        "fig1_q1_thresholds.png",
        "fig2_q1_speed_controls.png",
        "fig3_q2_ood.png",
        "fig4_mechanistic.png",
    ]:
        assert (exp_dir / "plots" / fig).exists()

    thresholds = json.loads((exp_dir / "thresholds.json").read_text(encoding="utf-8"))
    assert "_raventos_check_adam" in thresholds
    assert thresholds["_budgets"] == {"low_step": 4, "high_step": 8, "off_line_frac": 0.5}
    assert "0" in thresholds["adam"]["m_star_per_seed"]  # read from metrics.jsonl at steps 4 and 8

    ood = json.loads((exp_dir / "ood_results.json").read_text(encoding="utf-8"))
    assert len(ood) >= 6
    assert "rel_ridge_err_all" in ood[0]["probes"]["skewed_cov_p2_nv0.25"]
    assert ood[0]["uses_ema"] is True

    # Verify finite-M long run saves best_ridge.pt, midpoint (base_steps=4), and final (long_steps=8) EMA checkpoints
    finite_ckpt_dir = exp_dir / "runs" / "e1_adam_M_16_bs256_8_s0" / "checkpoints"
    assert (finite_ckpt_dir / "best_ridge.pt").exists()
    assert (finite_ckpt_dir / "step_0000004.pt").exists()
    assert (finite_ckpt_dir / "step_0000008.pt").exists()

    ckpt = torch.load(finite_ckpt_dir / "step_0000008.pt", map_location="cpu", weights_only=False)
    assert ckpt["uses_ema"] is True
    assert "raw_model_state_dict" in ckpt
    reloaded = InContextRegressionGPT2(ModelConfig(**ckpt["config"]["model"]))
    reloaded.load_state_dict(ckpt["model_state_dict"])
    assert "step" in ckpt and "eval_metrics" in ckpt


def test_wandb_model_artifact_upload_path(tmp_path: Path, monkeypatch) -> None:
    """Verify train.py packages checkpoints + config.json into a W&B model artifact."""
    import sys
    import types

    from icl_opt.train import run_training

    logged_artifacts: list[dict] = []

    class FakeArtifact:
        def __init__(self, name: str, type: str, metadata: dict | None = None) -> None:
            self.name = name
            self.type = type
            self.metadata = metadata or {}
            self.dirs: list[str] = []
            self.files: list[str] = []

        def add_dir(self, path: str, name: str | None = None) -> None:
            self.dirs.append(path)

        def add_file(self, path: str) -> None:
            self.files.append(path)

    class FakeRun:
        def __init__(self) -> None:
            self.summary: dict = {}

        def log(self, data: dict, step: int | None = None) -> None:
            pass

        def log_artifact(self, artifact: FakeArtifact, aliases: list[str] | None = None) -> None:
            logged_artifacts.append({"artifact": artifact, "aliases": aliases})

        def finish(self) -> None:
            pass

    fake_wandb = types.ModuleType("wandb")
    fake_wandb.Artifact = FakeArtifact  # type: ignore[attr-defined]
    fake_wandb.Settings = lambda **kw: kw  # type: ignore[attr-defined]
    fake_wandb.init = lambda **kw: FakeRun()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "wandb", fake_wandb)
    monkeypatch.delenv("WANDB_MODE", raising=False)

    cfg = TrainConfig(
        run_id="unit_art_test",
        output_dir=str(tmp_path),
        seed=0,
        task=TaskConfig(num_tasks=8),
        model=ModelConfig(),
        optim=OptimizerConfig(name="adam", lr=1e-3),
        batch_size=32,
        total_steps=4,
        eval_every=2,
        eval_batches=1,
        eval_batch_size=32,
        save_checkpoints=True,
        save_best_checkpoint=True,
        log_wandb_artifacts=True,
        use_compile=False,
        device="cpu",
        wandb_project="test-proj",
    )
    summary = run_training(cfg)
    assert summary["status"] == "completed"
    assert summary["wandb_artifact"] == "model-unit_art_test:latest"
    assert len(logged_artifacts) == 1
    art = logged_artifacts[0]["artifact"]
    assert art.type == "model"
    assert len(art.dirs) == 1
    assert any(f.endswith("config.json") for f in art.files)
    assert "latest" in logged_artifacts[0]["aliases"]
