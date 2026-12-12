# How Does the Optimizer Shape Generalization in In-Context Regression?

Code and compact evaluation data for our Berkeley CS 182/282 final project comparing **SGD with momentum**, **Adam**, and **Muon** on in-context linear regression ([Raventós et al., 2023](https://arxiv.org/abs/2306.15063); [Garg et al., 2022](https://arxiv.org/abs/2208.01066); [Wurgaft et al., 2025](https://arxiv.org/abs/2506.17859)).

---

## Quickstart: Reproduce Every Figure Offline (~15 seconds, no W&B key)

All compact final-LR evaluation tables are committed in `data/`. No saved PNG/PDF plots are tracked in git—regenerate all figures and tables cleanly into `figures/` with:

```bash
uv sync
./reproduce_plots.sh
```

This runs completely offline (`WANDB_MODE=disabled`) and writes:
- `figures/fig1_sgd_escape.{png,pdf}` + `escape_steps.csv` — **Figure 1:** SGD seen-task loss plateaus & $t_{\text{escape}} \propto M^{0.45}$ scaling.
- `figures/fig2_q1_transitions.{png,pdf}` — **Figure 2:** 5-seed $d_{\mathrm{rel}}$ at 500K, $\Delta_{\mathrm{ridge}}^{\text{new}}$ (`1M − 500K`), and (`500K − 250K`).
- `figures/fig3_q1_thresholds_summary.{png,pdf}` + `table2_thresholds.md` — **Figure 3 & Table 2:** 5-seed $M_{1/2}$ and $M^*$ medians and min–max ranges.
- `figures/fig4_q2_ood.{png,pdf}` + `fig4b_q2_ood_all_scales.{png,pdf}` — **Figure 4:** Q2 distribution-shift probes (final 500K sweeps & OOD error vs. in-distribution $\Delta_{\mathrm{ridge}}$).
- `figures/fig5_mechanistic.{png,pdf}` + `summary_report.md` — **Mechanistic probes:** layer-wise hidden eRank, weight stable rank, head asymmetry, and consolidated Markdown report.

---

## Repository Structure

```text
.
├── reproduce_plots.sh              # One-command offline reproduction of all figures & tables
├── data/                           # Compact final-LR evaluation outputs (SGD 1e-2, Adam 1e-3, Muon 1e-4/3e-4)
│   ├── sgd_histories_seed0.csv     #   Seed-0 SGD seen-task loss trajectories (Fig 1)
│   ├── e1_runs.json                #   All 5-seed E1 metrics at 250K, 500K, and 1M steps (Figs 2 & 3, Table 2)
│   ├── thresholds.json             #   Merged 5-seed M* and M_{1/2} threshold summary
│   ├── tuned_lrs.json              #   Final settled learning rates per optimizer
│   ├── stage3_plan.json            #   Focused multi-seed pool-size windows
│   ├── ood_results.json            #   All 5-seed M=inf OOD probe evaluations across 22 checkpoints (Fig 4)
│   └── diagnostics_results.json    #   All 5-seed M=inf weight/activation rank & head probes (Fig 5)
├── scripts/
│   ├── plotting/                   # Self-contained offline plotting scripts (called by reproduce_plots.sh)
│   │   ├── plot_fig1_sgd_escape.py
│   │   ├── plot_fig2_3_thresholds.py
│   │   ├── plot_fig4_ood.py
│   │   └── plot_fig5_mechanistic.py
│   └── training/                   # Multi-GPU cloud launchers, Muon stability sweep, optional W&B fetcher
│       ├── lambda_setup.sh
│       ├── run_lambda.sh
│       ├── muon_lr_sweep.py
│       └── fetch_from_wandb.py
├── src/icl_opt/                    # Core PyTorch package
│   ├── config.py                   #   Task, model, optimizer, and pipeline dataclasses
│   ├── data.py                     #   Nested task pools, interleaved prompts, and OOD shifts
│   ├── estimators.py               #   Exact closed-form causal Ridge and dMMSE Bayes baselines
│   ├── model.py                    #   4-layer, width-64, 2-head GPT-2 (202,817 params, separate Q/K/V/O)
│   ├── optimizers.py               #   SGD+Mom, fused Adam, shape-batched Newton-Schulz Muon + Aux Adam
│   ├── metrics.py                  #   Delta_ridge, d_rel, off-line filtering, M* and M_{1/2} interpolation
│   ├── train.py                    #   Training loop with constant LR + warmup, EMA eval, torch.compile
│   ├── worker.py                   #   Single-run subprocess entry point (`uv run icl-train`)
│   ├── eval_ood.py                 #   Experiment E2 OOD probe evaluator
│   ├── diagnostics.py              #   Hidden eRank, weight stable rank, spectral norm, head asymmetry
│   ├── plotting.py                 #   Shared figure & Markdown report utilities
│   └── pipeline.py                 #   7-stage resumable multi-GPU runner (`uv run icl-pipeline`)
└── tests/
    └── test_core.py                # Unit tests verifying math, nested pools, Muon NS, OOD, and pipeline
```

---

## Final Settled Hyperparameters

Shared across all optimizers: $D=8, K=16, \sigma^2=0.25$, 4-layer pre-LN GPT-2 ($d_{\text{model}}=64$, 2 heads, MLP width 256, `202,817` params), batch size `256`, weight decay `0.0`, grad clip `1.0`, constant LR with `25K`-step linear warmup, EMA weight evaluation (`decay = 0.999`), 5 seeds (`0–4`).

| Optimizer | Final `lr` | Aux Adam `lr` | Momentum / Betas |
|---|---:|---:|---|
| **SGD + Momentum** | `1e-2` | — | `momentum=0.9`, Nesterov |
| **Adam** | `1e-3` | — | $\beta=(0.9, 0.999), \varepsilon=10^{-8}$ |
| **Muon** | `1e-4` | `3e-4` | `momentum=0.95`, Nesterov, 5-step quintic NS, $\sqrt{\max(1, d_{\text{out}}/d_{\text{in}})}$ |

---

## Verification & Training From Scratch

### Run unit tests (~10 seconds on CPU)
```bash
uv run pytest -v -k "not end_to_end_mini_pipeline"
# Full suite including end-to-end 3-optimizer mini-pipeline (~5 min on CPU):
uv run pytest -v
```

### Short CPU smoke test (exercises training, Ridge, dMMSE, and all metrics)
```bash
uv run icl-train --run-id check --output-dir runs --optimizer adam \
  --lr 1e-3 --num-tasks 64 --total-steps 2000 --eval-every 500 --no-compile
```

### Full multi-GPU study (Lambda Labs `8× A100` / `8× H100`)
```bash
bash scripts/training/lambda_setup.sh
sudo nvidia-cuda-mps-control -d
export WANDB_API_KEY="your_wandb_api_key"
export LAMBDA_API_KEY="your_lambda_api_key"   # optional: auto-terminates VM when done
bash scripts/training/run_lambda.sh
```
