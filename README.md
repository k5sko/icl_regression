# Muon Requires a Higher Task Diversity than Adam to Favor Generalization

Code, compact evaluation tables, and checkpoint-reproduction scripts for our UC Berkeley CS 182/282 final project comparing **SGD with momentum**, **Adam**, and **Muon** on in-context linear regression ([Raventós et al., 2023](https://arxiv.org/abs/2306.15063); [Garg et al., 2022](https://arxiv.org/abs/2208.01066); [Wurgaft et al., 2025](https://arxiv.org/abs/2506.17859); [Carroll et al., 2025](https://arxiv.org/abs/2501.17745)).

**Authors:** Arihant Kaul, Phil Liu, Nayan Ramakrishnan

### Key Results (Table 1 — $\log_2 M$: median `[min, max]` over 5 seeds)

| Optimizer | Final LR (Aux LR) | $M_{1/2}$ (500K, unfiltered) | $M_{1/2}$ (500K, filtered) | $M^*$ (500K vs. 1M) |
|---|---|---:|---:|---:|
| **SGD+Mom** | `1e-2` (—) | `6.93 [6.78, 7.09]` | `7.31 [7.11, 7.49]` | `10.96 [10.26, 11.01]` |
| **Adam** | `1e-3` (—) | `7.33 [7.10, 7.42]` | `7.28 [7.17, 7.70]` | `10.77 [10.39, >12]` |
| **Muon** | `1e-4` (`3e-4`) | `7.11 [6.97, 7.21]` | `7.82 [7.46, 7.83]` | **`12.48 [12.31, 12.81]`** |

- **SGD saddle escape (Section 4.1):** Without a curriculum, SGD+Mom stays trapped on the predict-zero plateau (`loss ≈ 1.031`) at $M = \infty$ across all 5 seeds, and escapes at finite $M$ after a plateau scaling roughly as $t_{\text{escape}} \propto M^{0.45}$.
- **Task-diversity thresholds (Q1, Section 4.2):** Muon's crossover threshold $M^*$ is roughly **3× larger** (~1.5–1.7 octaves later) than Adam's and SGD's, beyond seed spread, while $M_{1/2}$ overlaps across all three optimizers.
- **Distribution shifts (Q2, Section 4.3):** At $M=\infty$ and matched in-distribution $\Delta_{\mathrm{ridge}}$, Adam's median error under query/input scaling is 2–3× lower than Muon's, but seed 1 reverses this so the difference stays within seed spread.

---

## Setup

All data are synthetic and generated deterministically on the fly from fixed seeds—there is no external dataset to download. Install dependencies with [`uv`](https://docs.astral.sh/uv/) (Python 3.10–3.13):

```bash
git clone https://github.com/k5sko/icl_regression.git
cd icl_regression
uv sync --extra dev
```

---

## Replicating the Experiments

Choose the level of replication that fits your hardware and time budget. **Options 1–3 require no Weights & Biases API key and no GPU.**

### Option 1: Regenerate Every Figure & Table Offline (~1 min, CPU)

All compact final-LR evaluation tables (`5.8 MB` total) are committed under `data/`. No rendered PNG/PDF figures are tracked in git—regenerate every figure in the report into `figures/` with:

```bash
./reproduce_plots.sh
```

This runs offline (`WANDB_MODE=disabled`) and writes:
- `figures/fig1_sgd_escape.{png,pdf}` + `escape_steps.csv` — **Figure 1:** SGD seen-task loss plateaus & $t_{\text{escape}} \propto M^{0.45}$ scaling.
- `figures/fig2_q1_transitions.{png,pdf}` — **Figure 2:** 5-seed $d_{\mathrm{rel}}$ at 500K ($M_{1/2}$) and $\Delta_{\mathrm{ridge}}^{\text{new}}(1\text{M}) - \Delta_{\mathrm{ridge}}^{\text{new}}(500\text{K})$ ($M^*$).
- `figures/fig3_q1_thresholds_summary.{png,pdf}` + `table1_thresholds.md` — **Figure 3 & Table 1:** 5-seed $\log_2 M_{1/2}$ (500K) and $\log_2 M^*$ (500K vs. 1M) medians and min–max ranges.
- `figures/fig4_q2_ood.{png,pdf}` + `summary_report.md` — **Figure 4:** Q2 distribution-shift probes for Adam & Muon at $M=\infty$ (500K sweeps, in-dist vs. skewed cov., and per-seed trajectories from 17K steps onward vs. ID $\Delta_{\mathrm{ridge}}$).
- `figures/fig5_train_loss.{png,pdf}`, `fig6_seen_loss.{png,pdf}`, `fig7_new_loss.{png,pdf}` — **Figures 5–7 (Appendix H):** 5-seed × 3-optimizer training, seen-task, and new-task loss trajectories across all $M$ (+ dashed black $M=\infty$ on Figs 5 & 7).

Each plotting script can also be run standalone, e.g.:

```bash
uv run python scripts/plotting/plot_fig4_ood.py --data-dir data --out-dir figures
```

---

### Option 2: Recompute Q1 & Q2 Directly From Saved Model Checkpoints (No Retraining)

To verify our numbers directly via PyTorch forward passes on the trained model weights—without relying on logged evaluation tables—use `./reproduce_from_checkpoints.sh`. It automatically downloads and SHA-256-verifies our **577 exported fp32 EMA checkpoints** (`checkpoints_v1.tar.gz`, `420 MB`, hosted on the `checkpoints-v1` GitHub Release: 247 finite-$M$ Q1 checkpoints + 330 $M=\infty$ Q2 trajectory checkpoints), evaluates them on the exact deterministic held-out splits (`src/icl_opt/train.py` & `src/icl_opt/eval_ood.py`), prints a `max |diff|` parity report against `data/`, and regenerates all figures into `figures_from_checkpoints/`:

```bash
# Recommended on any CUDA GPU (~1-2 min) — exact full 577-checkpoint evaluation (n_eval=2048):
./reproduce_from_checkpoints.sh

# Recommended on a laptop CPU (~2.5 min) — seed 0 full 16-point M-grid + 11-step Q2 trajectories @ n_eval=512:
./reproduce_from_checkpoints.sh --quick-cpu
```

| Mode | Command | Checkpoints Evaluated | Laptop CPU (4-core) | Single GPU (T4 / A100) |
|---|---|---:|---:|---:|
| **Full exact** | `./reproduce_from_checkpoints.sh` | all **577** (247 Q1 + 330 Q2) | ~75 min | **~1–2 min** |
| **Quick CPU** | `./reproduce_from_checkpoints.sh --quick-cpu` | **108** (75 seed-0 Q1 + 33 Q2, `n_eval=512`) | **~2.5 min** | ~15 sec |
| **5-seed Q1 + final Q2** | `./reproduce_from_checkpoints.sh --q2-final-only` | **262** (247 Q1 + 15 final Q2, `n_eval=2048`) | ~12 min | ~25 sec |
| **5-seed Q1 only** | `./reproduce_from_checkpoints.sh --q1-only` | **247** (all Q1 thresholds, `n_eval=2048`) | ~8 min | ~15 sec |

- **Custom mirror / local tarball:** Override `CHECKPOINTS_URL=...` (or place `checkpoints_v1.tar.gz` in the repo root before running).
- **Note on dense training curves:** Finite-$M$ checkpoints were saved at 500K and 1M steps rather than every 10K steps, so Figure 1 and Figures 5–7 still read the logged 10K-step loss histories while Figures 2, 3, 4, and Table 1 are recomputed from scratch from the `.pt` weights.

---

### Option 3: Unit Tests & Single-Run Local Training Smoke Test (CPU)

Verify the exact closed-form Ridge and dMMSE estimators, nested task pools, Muon Newton-Schulz orthogonalization, $d_{\mathrm{rel}}$ / threshold interpolation, and OOD covariance normalization:

```bash
# Fast unit test suite (~8 seconds on CPU):
uv run --extra dev pytest -v -k "not end_to_end_mini_pipeline"

# Full test suite including end-to-end 3-optimizer mini-pipeline (~3-5 min on CPU):
uv run --extra dev pytest -v
```

Train a single model from scratch (no W&B required) and evaluate its saved checkpoints on the OOD suite:

```bash
# Single training run (e.g., Adam, M=64, 2000 steps on CPU; omit --no-compile on CUDA GPUs):
uv run icl-train --run-id demo_adam_M64 --output-dir runs \
  --optimizer adam --lr 1e-3 --num-tasks 64 \
  --total-steps 2000 --eval-every 500 --no-compile

# Run E2 OOD probes on any saved M=inf run directory:
uv run icl-train --run-id demo_adam_Minf --output-dir runs \
  --optimizer adam --lr 1e-3 --num-tasks 0 \
  --total-steps 2000 --eval-every 500 --no-compile
uv run icl-eval-ood --runs-dir runs --glob "demo_adam_Minf" --output runs/ood_demo.json
```

---

### Option 4: Full Multi-GPU Study From Scratch

The full study (~179 final-LR runs across 5 seeds plus LR pilots) runs via the 6-stage resumable multi-GPU orchestrator `uv run icl-pipeline` (Stages `0` benchmark, `1` LR pilot, `2` seed-0 full grid, `3` seeds 1–4 threshold windows + Raventós check, `4` E2 OOD evaluation, `5` plots & artifact sync).

#### On any CUDA machine (or multi-GPU node):

```bash
# Enable CUDA MPS so multiple tiny-model workers share each GPU efficiently (Linux/CUDA):
sudo nvidia-cuda-mps-control -d

# Run the full 6-stage pipeline (add --no-wandb to run purely locally without W&B):
uv run icl-pipeline --exp-dir experiments/main --workers-per-gpu 5 --no-wandb
```

To reproduce the settled learning rates directly (skipping Stage 1 pilots) or run the Muon 1M-step stability sweep (`muon_lr ∈ {1e-4, 3e-4, 5e-4, 1e-3} × aux_lr ∈ {3e-4, 1e-3}` at $M=\infty$ and $M=8192$):

```bash
# Muon 1M-step lower-LR sweep (+ optional --then-run-full to launch Stages 2..5 automatically):
uv run python scripts/training/muon_lr_sweep.py \
  --exp-dir experiments/muon_clean \
  --muon-lrs 1e-4 3e-4 5e-4 1e-3 --aux-lrs 3e-4 1e-3 \
  --canary-ms 8192 --workers-per-gpu 5 --no-wandb --then-run-full
```

#### On Lambda Labs (`8× A100` / `8× H100`, ~30 node-hours total including sweeps):

```bash
bash scripts/training/lambda_setup.sh
sudo nvidia-cuda-mps-control -d
export WANDB_API_KEY="your_wandb_api_key"       # or pass EXTRA_ARGS="--no-wandb"
export LAMBDA_API_KEY="your_lambda_api_key"     # optional: auto-terminates VM 60s after finish
WORKERS_PER_GPU=5 bash scripts/training/run_lambda.sh
```

---

## Experimental Configuration (Table 4 of Paper)

| Setting | Value |
|---|---|
| Task & prompt | $D = 8$, $K = 16$, $\sigma^2 = 0.25$, nested task pools across $M$ per seed |
| Architecture | 4-layer pre-LN GPT-2, $d_{\text{model}} = 64$, 2 heads, MLP width 256 (GELU), separate Q/K/V/O (`202,817` params) |
| Training budget | Batch size `256`; `500K` steps for $M \in \{2^2 \dots 2^8\}$ and $M=\infty$; `1M` steps for $M \in \{2^9 \dots 2^{15}\}$ (read at 500K & 1M) |
| Schedule & regularization | `25K`-step linear warmup then constant LR; weight decay `0.0`; global grad-norm clip `1.0`; EMA eval (`decay = 0.999`) |
| Evaluation | `2048` fixed prompts per split every `10K` steps; 5 seeds (`0` full grid, `1–4` threshold windows + $M=\infty$) |
| **SGD+Mom** | `lr = 1e-2`, Nesterov `momentum = 0.9` (grid `{3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0}`) |
| **Adam** | `lr = 1e-3`, $\beta = (0.9, 0.999), \varepsilon = 10^{-8}$ (grid `{1e-4, 3e-4, 1e-3, 3e-3, 1e-2}`; lowered from `3e-3` due to 1M instability) |
| **Muon** | `lr = 1e-4`, aux Adam `lr = 3e-4`, Nesterov `momentum = 0.95`, 5-step quintic NS, $\sqrt{\max(1, d_{\text{out}}/d_{\text{in}})}$ scaling |

---

## Repository Structure

```text
.
├── reproduce_plots.sh                  # Offline reproduction of all 7 figures & Table 1 from data/ (~1 min)
├── reproduce_from_checkpoints.sh       # Auto-download 577 checkpoints, run PyTorch eval, check parity & plot
├── checkpoints_v1.tar.gz.sha256        # SHA-256 checksum for the released model checkpoint tarball
├── pyproject.toml / uv.lock            # Reproducible Python dependency lockfile
├── data/                               # Compact final-LR evaluation tables (5.8 MB total, no W&B key needed)
│   ├── sgd_histories_seed0.csv         #   Seed-0 SGD seen-task loss trajectories (Fig 1)
│   ├── e1_runs.json                    #   All 5-seed E1 metrics at 500K & 1M steps (Figs 2 & 3, Table 1)
│   ├── e1_loss_histories.csv.gz        #   All 5-seed step-wise train/seen/new loss curves (Figs 5-7)
│   ├── ood_results.json                #   All 5-seed M=inf OOD probe evaluations across 22 checkpoints (Fig 4)
│   ├── thresholds.json                 #   Merged 5-seed M* and M_{1/2} threshold summary
│   ├── tuned_lrs.json                  #   Final settled learning rates per optimizer
│   └── stage3_plan.json                #   Focused multi-seed pool-size windows
├── scripts/
│   ├── eval/
│   │   └── evaluate_from_checkpoints.py # Recompute Q1 & Q2 tables directly from saved .pt checkpoints
│   ├── plotting/                       # Self-contained offline figure scripts (Figs 1-7 & Table 1)
│   │   ├── plot_fig1_sgd_escape.py
│   │   ├── plot_fig2_3_thresholds.py
│   │   ├── plot_fig4_ood.py
│   │   └── plot_loss_curves.py
│   └── training/                       # Multi-GPU launchers, Muon sweep, & maintainer W&B export helpers
│       ├── lambda_setup.sh
│       ├── run_lambda.sh
│       ├── muon_lr_sweep.py
│       ├── fetch_from_wandb.py
│       └── export_checkpoints.py
├── src/icl_opt/                        # Core PyTorch package (`icl-train`, `icl-eval-ood`, `icl-pipeline`, `icl-plot`)
│   ├── config.py                       #   Task, model, optimizer, and pipeline dataclasses
│   ├── data.py                         #   Deterministic nested task pools, interleaved prompts, and OOD shifts
│   ├── estimators.py                   #   Exact closed-form causal Ridge and dMMSE Bayes baselines
│   ├── model.py                        #   4-layer, width-64, 2-head GPT-2 (202,817 params, separate Q/K/V/O)
│   ├── optimizers.py                   #   SGD+Mom, fused Adam, shape-batched Newton-Schulz Muon + Aux Adam
│   ├── metrics.py                      #   Delta_ridge, d_rel, off-line filtering, M* and M_{1/2} interpolation
│   ├── train.py                        #   Training loop (constant LR + 25K warmup, EMA eval, torch.compile)
│   ├── worker.py                       #   Single-run subprocess worker invoked by pipeline.py
│   ├── eval_ood.py                     #   Experiment E2 OOD probe evaluator
│   ├── plotting.py                     #   Shared plotting utilities & Markdown report writer
│   └── pipeline.py                     #   6-stage resumable multi-GPU experiment pipeline
└── tests/
    └── test_core.py                    # Unit tests verifying Bayes baselines, nested pools, Muon NS, OOD, & pipeline
```
