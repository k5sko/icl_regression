# How Does the Optimizer Shape Generalization in In-Context Regression?

End-to-end, resumable PyTorch codebase for **CS 182** comparing **SGD with momentum**, **Adam**, and **Muon** (all without weight decay) on the Raventós et al. (2023) / Wurgaft et al. (2025) / Garg et al. (2022) in-context linear regression testbed.

> ### ⚡ TL;DR — Exact Commands to Run Everything on Lambda Labs (`2× A100`)
>
> Rent a **`2× A100 (40 GB PCIe)`** (~$3.98/hr, **~4–8 hrs / ~$16–$32** for the full revised 5-seed protocol) — or a **`1× A100 (40 GB PCIe)`** (~$1.99/hr, **~7–14 hrs / ~$14–$28** overnight) on [Lambda Cloud](https://cloud.lambdalabs.com/).
>
> **1. Push this repo to GitHub/Git, then SSH into your Lambda instance, clone, and bootstrap:**
> ```bash
> ssh -A ubuntu@<LAMBDA_IP>           # -A forwards your SSH key for private git repos
> git clone <YOUR_REPO_URL> cs182_research
> cd cs182_research
> bash scripts/lambda_setup.sh
> ```
>
> **2. Export your W&B + Lambda API keys and launch in `tmux`:**
> ```bash
> export WANDB_API_KEY="your_wandb_api_key_here"
> export LAMBDA_API_KEY="your_lambda_api_key_here"   # auto-terminates VM when finished!
>
> # Optional 3-second W&B sanity check before starting:
> uv run python -c "import os, wandb; r = wandb.init(entity='cs182-proj', project='icl_regression', name='check'); print(r.get_project_url()); r.finish()"
>
> # Launch everything (defaults to 6 workers/GPU = 12 workers on 2x A100):
> bash scripts/run_lambda.sh
> ```
>
> **3. Monitor anytime (safe to close your laptop):**
> ```bash
> tmux attach -t icl_opt       # detach anytime with Ctrl+B, then D
> ```
>
> **4. Done automatically:** Every model checkpoint (`best_ridge.pt` + final `step_0500000.pt` + all $M=\infty$ trajectory checkpoints), JSON summary, `report.md`, and NeurIPS-style figure is uploaded to **[`https://wandb.ai/cs182-proj/icl_regression`](https://wandb.ai/cs182-proj/icl_regression)**, and `run_lambda.sh` **automatically terminates your Lambda instance via the Lambda Cloud API 60s after uploads finish** so billing stops immediately.
>
> *(To keep the VM alive after finishing, pass `AUTO_TERMINATE=0 bash scripts/run_lambda.sh`.)*

---

## Table of Contents

1. [What the Pipeline Runs](#1-what-the-pipeline-runs)
2. [Choosing a Lambda Labs GPU Instance](#2-choosing-a-lambda-labs-gpu-instance)
3. [Step-by-Step: Running Everything on Lambda Labs](#3-step-by-step-running-everything-on-lambda-labs)
4. [Monitoring, Resuming & Pulling Weights/Plots from W&B](#4-monitoring-resuming--pulling-weightsplots-from-wb)
5. [Running Individual Stages or Single Runs](#5-running-individual-stages-or-single-runs)
6. [Output Files Produced](#6-output-files-produced)
7. [CLI Reference](#7-cli-reference)
8. [Local Testing & Troubleshooting](#8-local-testing--troubleshooting)
9. [Seed-0 Analyses: E2 OOD Probes & SGD Plateau Escape](#9-seed-0-analyses-e2-ood-probes--sgd-plateau-escape)

---

## 1. What the Pipeline Runs

The automated runner (`icl-pipeline`) executes **7 resumable stages** end to end:

| Stage | Name | What It Does |
|---:|---|---|
| **0** | `benchmark` | Runs a 300-step GPU benchmark for SGD, Adam, and Muon at BS=256 and prints measured steps/s + exact projected wall-clock hours. |
| **1** | `pilot` | Tunes LR once at $M=\infty, B=256$ (500K steps, constant LR + warmup + EMA). Muon reuses Adam's tuned LR for its Adam-handled parameters. SGD stays in the comparison either way (thresholds flagged if pilot $\Delta_{\mathrm{ridge}} \ge 0.03$). |
| **2** | `grid_seed0` | Runs seed 0 across the full E1 grid at fixed $B=256$: $M \in \{2^2 \dots 2^8\}$ and $M=\infty$ to **500K steps**; $M \in \{2^9 \dots 2^{15}\}$ to **1M steps** (read at both 500K and 1M from the same run for $M^*$ and $M_{1/2}$ drift). Auto-checks bracketing and extends if needed. |
| **3** | `grid_multiseed` | Runs **seeds 2–5** (0-indexed `1..4`, 5 seeds total) at $M=\infty$ and around each optimizer's $M^*$ and $M_{1/2}$ windows, plus the optional **10-run Raventós et al. [2] replication check** (Adam, triangle LR, BS 256 & 512 at 5 $M$ values around $2^{11.5}$, seed 0). |
| **4** | `eval_ood` | Runs E2 out-of-distribution probes (query scaling $1/16\text{--}16$, input scaling $1/3\text{--}3$, trace-normalized skewed covariance $\lambda_i \propto 1/i^2$) on every saved $M=\infty$ EMA checkpoint, normalized by ridge's mean squared prediction $\mathbb{E}[\hat{y}_{\mathrm{ridge}}^2]$. |
| **5** | `diagnostics` | Runs zero-training-cost mechanistic probes on final $M=\infty$ EMA checkpoints: weight spectral norm & stable rank, final LayerNorm readout cap, layer-wise hidden-state effective rank (eRank), and per-head contribution asymmetry. |
| **6** | `plot` | Generates 4 publication-ready NeurIPS-style figures (`png` + `pdf`), `thresholds.json` ($M^*$, $M_{1/2}$ at 500K & 1M, off-line filter, Raventós check), and `report.md`, and uploads figures + a `results` artifact to W&B. |

---

## 2. Choosing a Lambda Labs GPU Instance

The 4-layer width-64 GPT-2 (~205K params, sequence length 32) uses `< 250 MB` VRAM per process and ~10 GFLOPs/step (~64 µs of A100 compute). Our implementation batches Muon's 24 Newton-Schulz orthogonalizations into 3 shape-batched `bmm` calls, uses fused CUDA Adam, eliminates per-step CPU–GPU syncs, and packs multiple worker processes per GPU (`--workers-per-gpu`).

Total workload for the revised 5-seed protocol (~16 pilot runs @ 500K + 51 seed-0 runs + ~95 focused seeds 2–5 runs + 10 Raventós check runs) is **~130M training steps** (nearly all at light `BS=256`).

| Lambda Cloud Instance | Rate (On-Demand) | `--workers-per-gpu` | Est. Time (Proposal Default) | Est. Cost (Proposal Default) |
|---|---:|---:|---:|---:|
| **`2× A100 (40 GB PCIe)`** *(Default / best availability)* | ~$3.98/hr | **6** (12 workers) | **~4–8 h** | **~$16–$32** |
| **`1× A100 (40 GB PCIe)`** *(Cheapest / overnight)* | ~$1.99/hr | **6** (6 workers) | **~7–14 h** | **~$14–$28** |
| `4× A100 (40 GB PCIe)` *(Fastest when in stock)* | ~$7.96/hr | 4 (16 workers) | ~2–4.5 h | ~$16–$36 |
| `1× A10 (24 GB)` | ~$1.29/hr | 4 | ~14–24 h | ~$18–$31 |
| `1× H100 (80 GB PCIe)` | ~$3.79/hr | 6–8 | ~5–9 h | ~$19–$34 |

> **Why not `8× A100`?** Stage 1 runs in two passes (11 Adam/SGD jobs, then 5 Muon jobs), and Stages 4–6 run on 1 GPU, so most of an `8× A100` sits idle during barriers—making `4× A100` (or `1× A100` overnight) cheaper and higher utilization.

---

## 3. Step-by-Step: Running Everything on Lambda Labs

### Step 3.1 — Launch the Lambda Instance
1. Log in to [Lambda Cloud](https://cloud.lambdalabs.com/) and add your SSH public key under **SSH Keys**.
2. Click **Launch instance** and choose **`2× A100 (40 GB PCIe)`** (or **`1× A100`** / **`4× A100`** — the pipeline auto-detects GPU count).
3. *(Optional)* Attach a **Persistent Filesystem** if you also want raw local files (`metrics.jsonl`, `checkpoints/`) to persist after the VM terminates—though note that **all model weights, JSONs, and plots are already uploaded to W&B Artifacts automatically**.
4. Copy your **Lambda Cloud API Key** from **API Keys** in the Lambda sidebar (needed for auto-termination).

### Step 3.2 — SSH In, Clone the Repo, and Bootstrap
```bash
ssh ubuntu@<LAMBDA_IP>
git clone <YOUR_REPO_URL> cs182_research
cd cs182_research
bash scripts/lambda_setup.sh
```
*(If using a Lambda Persistent Filesystem mounted at e.g. `~/my-fs`, clone inside `~/my-fs/cs182_research` instead.)*

### Step 3.3 — Export API Keys & Verify W&B Project
Everything defaults to **`https://wandb.ai/cs182-proj/icl_regression`**:

```bash
export WANDB_API_KEY="your_wandb_api_key_here"
export LAMBDA_API_KEY="your_lambda_api_key_here"

# Quick 3-second check that W&B writes to cs182-proj/icl_regression:
uv run python -c "
import wandb
r = wandb.init(entity='cs182-proj', project='icl_regression', name='connection_check')
print('Verified W&B project URL:', r.get_project_url())
r.finish()
"
```

### Step 3.4 — Optional 20-Second GPU Benchmark
Measure your exact node's steps/sec and ETA before starting the full run:
```bash
uv run icl-pipeline --stages 0 --exp-dir experiments/main --workers-per-gpu 6 --no-wandb
```

### Step 3.5 — Launch the Full Pipeline in `tmux` (with Auto-Terminate)
```bash
# Default: constant LR + warmup + EMA, 5 seeds, 6 workers/GPU (12 workers on 2x A100), auto-terminates VM
bash scripts/run_lambda.sh
```

**Important Lambda billing note:** On Lambda Labs, `sudo shutdown -h now` does **not** stop billing (it puts the VM in an "Alert" state). `scripts/run_lambda.sh` instead uses the **Lambda Cloud REST API** (`POST /api/v1/instance-operations/terminate`):
- At launch, it automatically matches your VM's public IP to find `LAMBDA_INSTANCE_ID` and prints `Auto-terminate: ARMED for Lambda instance '<id>'` so you can verify it's armed.
- After Stage 6 finishes uploading all W&B Model & Results Artifacts, it flushes disk, waits 60s (`Ctrl+C` in `tmux` cancels), and terminates the instance cleanly.
- If the script fails within `< 120s` (e.g. a typo), it skips auto-termination so you can fix it without re-renting a VM.
- Pass `AUTO_TERMINATE=0` to keep the VM running after completion.

**Common launch variations:**
```bash
# Variant A: Run all 5 seeds on the entire 17-point grid (no threshold focusing)
EXTRA_ARGS="--full-multiseed" bash scripts/run_lambda.sh

# Variant B: Skip the 10-run Raventós et al. [2] replication check
EXTRA_ARGS="--no-raventos-check" bash scripts/run_lambda.sh

# Variant C: Lower worker packing if you prefer extra VRAM/CPU headroom
WORKERS_PER_GPU=4 bash scripts/run_lambda.sh

# Variant D: Keep instance alive after finishing (disable auto-terminate)
AUTO_TERMINATE=0 bash scripts/run_lambda.sh
```

---

## 4. Monitoring, Resuming & Pulling Weights/Plots from W&B

### Monitor Live Progress
```bash
# Attach to tmux (detach safely anytime with Ctrl+B, then D):
tmux attach -t icl_opt

# Tail master log without attaching:
tail -f experiments/main/pipeline_master.log

# Watch GPU utilization across all GPUs:
watch -n 2 nvidia-smi

# Count completed training runs so far:
ls experiments/main/runs/*/summary.json 2>/dev/null | wc -l
```

Track live curves and artifacts at **`https://wandb.ai/cs182-proj/icl_regression`** (grouped by `stage1_pilot`, `e1_sgd`, `e1_adam`, `e1_muon`, and `summary`).

### Resume After Any Interruption
Every completed training run writes an atomic `summary.json`. Re-running `bash scripts/run_lambda.sh` with the same `EXP_DIR` automatically skips completed runs and picks up where it left off (ideal if using a Lambda Persistent Filesystem).

### Downloading Model Weights & Final Results from W&B (After VM Terminates!)
Every run automatically uploads its weights as a **W&B Model Artifact** (`type="model"`), and Stage 6 uploads all plots and reports as a **Results Artifact** (`type="results"`):
- **Finite-$M$ E1 runs:** `best_ridge.pt` (EMA weights at transient-ridge peak $t_{\mathrm{crit}}$) + `step_0500000.pt` (and `step_1000000.pt` for $M \ge 2^9$) + `config.json`.
- **$M = \infty$ E1 runs:** ~20 dense EMA trajectory checkpoints (`step_0000000.pt` … `step_0500000.pt`) + `best_ridge.pt` + `config.json`.
- **Stage 6 results:** `results-main:latest` containing `report.md`, `thresholds.json`, `tuned_lrs.json`, `ood_results.json`, `diagnostics_results.json`, and all `plots/*.{png,pdf}`.

Download and reload any model or the full results bundle on your laptop:
```python
import torch, wandb
from icl_opt.config import ModelConfig
from icl_opt.model import InContextRegressionGPT2

api = wandb.Api()

# 1. Download all plots, report.md, thresholds.json, OOD & diagnostic JSONs:
results_dir = api.artifact("cs182-proj/icl_regression/results-main:latest").download()

# 2. Download and reload any trained model checkpoint:
ckpt_dir = api.artifact("cs182-proj/icl_regression/model-e1_muon_M_2048_bs256_1000k_s0:latest").download()
ckpt = torch.load(f"{ckpt_dir}/step_1000000.pt", map_location="cpu", weights_only=False)
model = InContextRegressionGPT2(ModelConfig(**ckpt["config"]["model"]))
model.load_state_dict(ckpt["model_state_dict"])
```

---

## 5. Running Individual Stages or Single Runs

```bash
# Re-run ONLY Stage 4 (E2 OOD probes), Stage 5 (mechanistic probes), and Stage 6 (plots + report):
uv run icl-pipeline --exp-dir experiments/main --stages 4 5 6 --no-wandb

# Re-generate plots and report.md only (~3 seconds):
uv run icl-plot --exp-dir experiments/main

# Run a single standalone training job:
uv run icl-train \
  --run-id test_muon_M2048 \
  --output-dir experiments/debug \
  --optimizer muon \
  --lr 1e-2 --aux-lr 1e-3 \
  --schedule constant_warmup \
  --num-tasks 2048 \
  --batch-size 256 \
  --total-steps 500000 \
  --seed 0 \
  --wandb-entity cs182-proj \
  --wandb-project icl_regression
```

---

## 6. Output Files Produced

Inside `experiments/main/` (and mirrored in W&B Artifacts):

```text
experiments/main/
├── pipeline_master.log           # Full console log of all stages
├── benchmark_summary.json        # Stage 0 measured steps/s and ETA
├── tuned_lrs.json                # Stage 1 selected LR (and Muon aux LR) per optimizer
├── stage3_plan.json              # Exact focused M windows & Raventós check plan used in Stage 3
├── thresholds.json               # Per-seed & summary M* (500K->1M), M_{1/2} (500K & 1M), Raventós check
├── ood_results.json              # E2 OOD metrics across every M=inf EMA checkpoint
├── diagnostics_results.json      # Weight spectra, readout cap, hidden eRank, head asymmetry
├── report.md                     # Auto-generated summary tables + seed-spread separation checks
├── plots/
│   ├── fig1_q1_thresholds.{png,pdf}      # Q1: M* (500K vs 1M), d_rel / M_{1/2} (500K & 1M), seed spread
│   ├── fig2_q1_speed_controls.{png,pdf}  # Q1: phase portrait, d_rel vs new-task loss, min_t Delta_ridge
│   ├── fig3_q2_ood.{png,pdf}             # Q2: query scale, input scale, skewed cov vs ID loss
│   └── fig4_mechanistic.{png,pdf}        # Bonus: hidden eRank, weight stable rank, head asymmetry
└── runs/
    └── <run_id>/
        ├── config.json           # Exact TrainConfig used
        ├── metrics.jsonl         # Full evaluation trajectory (every eval_every steps)
        ├── summary.json          # Final + transient-ridge metrics (also marks completion)
        ├── train.log             # Per-worker stdout/stderr
        └── checkpoints/          # best_ridge.pt + step_*.pt weights (also in W&B Artifacts)
```

---

## 7. CLI Reference

Key options for `uv run icl-pipeline`:

| Flag | Default | Description |
|---|---|---|
| `--exp-dir` | `experiments/main` | Output directory for all runs, JSONs, and plots. |
| `--schedule` | `constant_warmup` | `constant_warmup` (5% warmup, clean trajectories) or `one_cycle_triangle` (Raventós 50% warmup + linear decay). |
| `--base-steps` | `500000` | Base training budget (500K) for $M=\infty$ and $M \in \{2^2 \dots 2^8\}$. |
| `--long-steps` | `1000000` | Doubled training budget (1M) for $M^*$ grid ($M \in \{2^9 \dots 2^{15}\}$), read at 500K & 1M. |
| `--pilot-steps` | `500000` | Training steps per Stage 1 LR-pilot run at $M=\infty$. |
| `--eval-every` | `10000` | Evaluation frequency (steps). |
| `--seeds` | `0 1 2 3 4` | Five random seeds (seed 0 runs full grid; seeds 1..4 run at $M=\infty$ + threshold windows). |
| `--optimizers` | `sgd adam muon` | Subset of optimizers to run. |
| `--no-ema` | `False` | Evaluate raw weights instead of EMA weights (`ema_decay=0.999`). |
| `--workers-per-gpu` | `6` | Concurrent worker processes packed onto each GPU (12 total on `2× A100`). |
| `--full-multiseed` | `False` | Run all seeds on the entire 17-point grid instead of focusing seeds 2–5 around thresholds. |
| `--no-raventos-check` | `False` | Skip the optional 10-run Raventós et al. [2] replication check (Adam, triangle LR, BS 256/512). |
| `--finite-ckpt-every` | `0` | Periodic checkpoint interval for finite-$M$ runs (`0` = save `best_ridge.pt` + final only). |
| `--no-wandb-artifacts` | `False` | Disable uploading model weights & results as W&B Artifacts. |
| `--no-compile` | `False` | Disable `torch.compile`. |
| `--wandb-project` | `icl_regression` | Weights & Biases project name. |
| `--wandb-entity` | `cs182-proj` | Weights & Biases entity (team/username). |
| `--no-wandb` | `False` | Disable W&B completely. |
| `--stages` | `0 1 2 3 4 5 6` | Subset of stages to execute. |

---

## 8. Local Testing & Troubleshooting

### Run Unit & End-to-End Tests Locally
```bash
uv sync --extra dev --python 3.12
uv run pytest -v
```

### Troubleshooting on Lambda Labs
- **Auto-terminate couldn't auto-detect `LAMBDA_INSTANCE_ID`:** Copy your Instance ID from the Lambda Cloud dashboard and launch with `LAMBDA_INSTANCE_ID=<id> WORKERS_PER_GPU=4 bash scripts/run_lambda.sh`.
- **`torch.compile` slow on the first ~60 seconds:** Normal—Triton compiles kernels once per worker process and caches them, then runs fast. If you hit a Triton/driver mismatch, pass `EXTRA_ARGS="--no-compile"`.
- **CUDA OOM or CPU contention with many workers:** Default `WORKERS_PER_GPU=6` (12 workers on `2× A100`) fits easily in 40 GB VRAM/GPU; lower to `4` if you see CPU contention.
- **W&B auth errors:** Run the 3-second W&B verification snippet in Step 3.3 before launching, or run `uv run wandb login` once interactively.
- **tmux session already exists:** Attach with `tmux attach -t icl_opt`, kill an old finished session with `tmux kill-session -t icl_opt`, or launch under a new name with `SESSION_NAME=icl_opt_2 bash scripts/run_lambda.sh`.

---

## 9. Seed-0 Analyses: E2 OOD Probes & SGD Plateau Escape

Two analyses run **locally on a laptop** (CPU is fine) against the finished seed-0 runs, pulling checkpoints and training curves from W&B instead of re-running the pipeline. Both need a W&B login with access to `cs182-proj/icl_regression` (`wandb login`).

Set up once from the repo root (plain `venv` + `pip` works if you don't have `uv`):
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e .
```

### 9.1 E2 OOD probes on the seed-0 $M=\infty$ runs

```bash
python scripts/run_e2_seed0.py --download      # fetch checkpoints from W&B, then evaluate
python scripts/run_e2_seed0.py                 # re-evaluate checkpoints already in e2_seed0/runs/
```

- Downloads the `model-e1_{sgd,adam,muon}_M_inf_bs256_500k_s0` artifacts (22 EMA checkpoints each, ~37 MB per run) into `e2_seed0/runs/` (git-ignored), then runs the same probe suite as pipeline Stage 4 (`icl_opt.eval_ood`) on every checkpoint.
- Error metric: squared gap to ridge divided by ridge's mean squared prediction (0 = matches ridge, ≈1 = no better than predicting 0). Query-scale probes are read at the query position $x_K$ only.
- To add more seeds, append their run IDs to `RUN_IDS` at the top of the script.

| Output | Contents |
|---|---|
| `e2_seed0/ood_results.json` | Every checkpoint × every probe (same format as Stage 4's `ood_results.json`) |
| `e2_seed0/e2_final.csv` | Final (500K) checkpoint, one row per optimizer × probe |
| `e2_seed0/e2_trajectory.csv` | Every checkpoint: in-distribution $\Delta_{\mathrm{ridge}}$ + each probe's error |
| `e2_seed0/fig_e2_seed0.{png,pdf}` | Top: each probe at the final checkpoint. Bottom: probe error vs. in-distribution $\Delta_{\mathrm{ridge}}$ through training (matched-loss comparison) |

**Seed-0 results (one seed, so no seed-spread test yet):**
- **SGD** outputs ≈0 at every checkpoint (error 1.000 on every probe). All six SGD pilot LRs ($3\times10^{-3}$ to $1$) stall at the same $\Delta_{\mathrm{ridge}} \approx 0.647$, so SGD is excluded from E2 (see 9.2).
- **Final checkpoint:** Muon has lower error than Adam on in-distribution (0.0030 vs 0.0051), inputs ×3 (0.19 vs 0.28) and skewed covariance (0.012 vs 0.031). Query ×16 saturates for both (≈0.9), consistent with H2's prediction of no optimizer effect when the query is scaled up.
- **Matched in-distribution $\Delta_{\mathrm{ridge}}$:** at ≈0.0035, Muon is modestly better on input scaling and skewed covariance (0.70–0.86× Adam's error) and Adam is better on query ×4 (Muon 1.4×). Earlier in training (≈0.02 and ≈0.007), Adam is better on nearly every probe by 1.5–3.7×. The curves don't coincide, so the optimizer changes more than speed, but which one is more robust depends on where along training you compare.
- **Adam's OOD error rises** while its in-distribution error keeps falling (inputs ×3: 0.18 at ~50K → 0.34 at ~280K → 0.28 at 500K); Muon's stays flat or falls.

### 9.2 SGD plateau escape vs. task diversity $M$

```bash
python scripts/pull_histories.py   # full training curves of every finished seed-0 E1 run -> escape/histories.csv
python scripts/plot_escape.py      # escape steps + figure
```

- **Escape step:** the first step where seen-task loss has fallen a fraction (10%, 25%, 50%) of the way from its step-0 (≈predict-0) value to its best value, linearly interpolated between evals. Runs only evaluate every 10K steps, so escapes inside the first interval are plotted as upper bounds and left out of the fit.
- Where an $M$ has duplicate finished runs (an earlier launch on Dec 7, ~9:30 am), the latest run is used.
- `pull_histories.py` only keeps rows that have seen-task metrics, so the $M=\infty$ runs are not in `histories.csv`.

| Output | Contents |
|---|---|
| `escape/histories.csv` | One row per run × eval step (seen/new loss, $\Delta_{\mathrm{ridge}}$, $d_{\mathrm{rel}}$, reference losses) |
| `escape/escape_steps.csv` | Escape step per optimizer × $M$ × threshold (`first_interval=True` means only bounded) |
| `escape/fig_escape_vs_M.{png,pdf}` | (A) SGD seen-task loss curves for every $M$; (B) escape step vs. $M$ with a power-law fit and a $\sqrt{M}$ reference |

**Seed-0 results:**
- SGD sits at the predict-0 loss before learning at every finite $M$, and the wait grows with $M$: ~13K steps at $M=64$, ~24K at $M=1024$, ~140K at $M=32768$, and no escape within 500K at $M=\infty$.
- Fit for $M \ge 64$: escape step $\propto M^{0.45}$ (10% threshold); stricter thresholds give ≈$M^{0.38}$. Roughly $\sqrt{M}$, but not pinned down at this eval resolution.
- For $M = 2896$–$8192$, SGD escapes in two stages: a drop to ≈0.77, a shelf of tens of thousands of steps, then a drop to ridge level (≈0.38).
- Adam and Muon escape before the first eval (10K) at every $M$, so these runs can't show whether their escape time depends on $M$.

**Known issues surfaced by these analyses:**
- **SGD at $M=\infty$ never learns at any LR**, so its tuned LR (0.01) is effectively arbitrary, and its finite-$M$ learning may run through the task-pool mean rather than in-context learning. Read SGD's E1 thresholds with that in mind.
- **Adam spikes late in 1M-step runs** under the constant LR: seen-task loss at 1M jumps to 0.45 ($M=1024$), 1.01 ($M=2048$) and 0.71 ($M=4096$), and $M=5793$ diverged at 960K. This corrupts the 1M side of Adam's $M^*$ comparison.
- **Next step for the scaling claim:** rerun a few SGD $M$ values with `--eval-every 1000` for the first ~200K steps to resolve escape steps to 1K instead of 10K.
