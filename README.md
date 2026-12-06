# How Does the Optimizer Shape Generalization in In-Context Regression?

End-to-end, resumable PyTorch codebase for **CS 182** comparing **SGD with momentum**, **Adam**, and **Muon** (all without weight decay) on the Raventós et al. (2023) / Wurgaft et al. (2025) / Garg et al. (2022) in-context linear regression testbed.

> ### ⚡ TL;DR — Exact Commands to Run Everything on AWS EC2
>
> Spin up a **`g6.12xlarge`** (4× L4) or **`g5.12xlarge`** (4× A10G) with *Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 22.04)* and ≥ 60 GB EBS (~4–7 hrs total, ~$25–45).
>
> **1. SSH into EC2, clone the repo, install dependencies, set your W&B key, and launch in `tmux`:**
> ```bash
> ssh -i /path/to/key.pem ubuntu@<EC2_IP>
> git clone <YOUR_REPO_URL> cs182_research
> cd cs182_research
> bash scripts/ec2_setup.sh
>
> export WANDB_API_KEY="your_wandb_api_key_here"
> WORKERS_PER_GPU=4 bash scripts/run_ec2.sh
> ```
>
> **2. Monitor (optional — safe to close your laptop; EC2 automatically stops 60s after the job finishes):**
> ```bash
> tmux attach -t icl_opt       # detach anytime with Ctrl+B, then D
> ```
>
> **3. When finished:** The EC2 instance stops itself automatically (`sudo shutdown -h now`, preserving your EBS disk while halting GPU billing). All model weights, JSONs, and plots are already uploaded to W&B (`https://wandb.ai/cs182-proj/icl_regression`).
> *(To disable auto-stop while debugging, pass `AUTO_SHUTDOWN=0 WORKERS_PER_GPU=4 bash scripts/run_ec2.sh`. If interrupted, re-running automatically resumes.)*

---

## Table of Contents

1. [What the Pipeline Runs](#1-what-the-pipeline-runs)
2. [Choosing an AWS EC2 Instance (< 24 Hours)](#2-choosing-an-aws-ec2-instance--24-hours)
3. [Step-by-Step: Running Everything on AWS EC2](#3-step-by-step-running-everything-on-aws-ec2)
4. [Monitoring, Resuming, and Downloading Results](#4-monitoring-resuming-and-downloading-results)
5. [Running Individual Stages or Single Runs](#5-running-individual-stages-or-single-runs)
6. [Output Files Produced](#6-output-files-produced)
7. [CLI Reference](#7-cli-reference)
8. [Local Testing & Troubleshooting](#8-local-testing--troubleshooting)

---

## 1. What the Pipeline Runs

The automated runner (`icl-pipeline`) executes **7 resumable stages** end to end:

| Stage | Name | What It Does |
|---:|---|---|
| **0** | `benchmark` | Runs a 300-step GPU benchmark for SGD, Adam, and Muon at BS=256 & BS=512 and prints measured throughput + projected wall-clock hours. |
| **1** | `pilot` | Tunes each optimizer's LR at $M=\infty, B=256$ (100K steps), including a 2-pass coordinate sweep over Muon's matrix LR and auxiliary Adam LR (Wen et al., 2026). Automatically drops SGD only if it fails to reach ridge-level loss ($\Delta_{\mathrm{ridge}} > 0.05$). |
| **2** | `grid_seed0` | Runs seed 0 across the full E1 task-diversity grid: $M \in \{2^2 \dots 2^{15}\}$ at $B=256$, $M \in \{2^9 \dots 2^{15}\}$ at $B=512$, and $M=\infty$ at $B=256$ (with dense checkpoints saved for E2). |
| **3** | `grid_multiseed` | Runs seeds 1 and 2 on auto-focused transition windows around each optimizer's detected $M^*$ and $M_{1/2}$ + anchors + $M=\infty$ (or all 234 cells with `--full-3seed`), plus a 1-seed **step-doubling sanity check** ($B=256$, 1M steps) near $M^*$. |
| **4** | `eval_ood` | Runs E2 out-of-distribution probes (query scaling $1/16\text{--}16$, input scaling $1/3\text{--}3$, trace-normalized skewed covariance $\lambda_i \propto 1/i^2$; both $\sigma^2=0.25$ and noiseless $\sigma^2=0$) on every saved $M=\infty$ checkpoint. |
| **5** | `diagnostics` | Runs zero-training-cost mechanistic probes on final $M=\infty$ checkpoints: weight spectral norm & stable rank, final LayerNorm readout cap, layer-wise hidden-state effective rank (eRank), and per-head contribution asymmetry. |
| **6** | `plot` | Generates 4 publication-ready NeurIPS-style figures (`png` + `pdf`), `thresholds.json`, and `report.md` (with automatic seed-spread separation checks), logs figures to W&B, and optionally syncs to S3. |

---

## 2. Choosing an AWS EC2 Instance (< 24 Hours)

The 4-layer width-64 GPT-2 (~205K params, sequence length 32) uses `< 250 MB` VRAM per process and is **kernel-launch bound**. The pipeline saturates each GPU by packing multiple concurrent worker processes per GPU (`--workers-per-gpu`).

Total workload:
- **Default auto-focused 3-seed mode**: ~18 pilot runs (100K) + ~150 E1 runs (500K) + ~9 step checks (1M) $\approx$ **90M steps**.
- **Full 3-seed mode (`--full-3seed`)**: all 234 E1 runs + pilot + step checks $\approx$ **128M steps**.

| AWS EC2 Instance | GPUs | `--workers-per-gpu` | Est. Aggregate Speed | Est. Time (Default) | Est. Time (`--full-3seed`) | Est. On-Demand Cost |
|---|---:|---:|---:|---:|---:|---|
| `g5.xlarge` / `g6.xlarge` | 1× A10G / L4 | 4 | ~1,000–1,600 steps/s | ~16–25 h *(tight)* | ~22–35 h | ~$20–30 |
| **`g6.12xlarge`** *(Recommended)* | **4× L4** | **4** (16 workers) | **~4,000–6,400 steps/s** | **~4–7 hours** | **~6–9 hours** | **~$25–35** |
| **`g5.12xlarge`** *(Alternative)* | **4× A10G** | **4** (16 workers) | **~4,000–6,400 steps/s** | **~4–7 hours** | **~6–9 hours** | **~$30–45** |
| `p4d.24xlarge` / `g5.48xlarge` | 8× A100 / A10G | 6 (48 workers) | ~12,000–20,000 steps/s | ~1.5–2.5 hours | ~2–3 hours | Higher/hr, fast burst |

> **Recommended AMI:** AWS *Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 22.04)* with **≥ 50 GB gp3 EBS** storage.

---

## 3. Step-by-Step: Running Everything on AWS EC2

### Step 3.1 — Launch the EC2 Instance
1. In the AWS EC2 Console, click **Launch instance**.
2. **AMI:** Select **Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 22.04)**.
3. **Instance type:** Select **`g6.12xlarge`** (4× L4) or **`g5.12xlarge`** (4× A10G).
   - *(Note: If AWS says your G-instance vCPU quota is 0, request a Service Quota increase for "Running On-Demand G and VT instances" to at least 48 vCPUs for `12xlarge`, or 4 vCPUs for `xlarge`.)*
4. **Key pair:** Select or create an SSH `.pem` key pair.
5. **Storage:** Set root EBS volume to **60 GB gp3** (checkpoints + logs take `< 5 GB`, but PyTorch + CUDA wheels need ~10 GB).
6. Launch and note the instance's **Public IPv4 address** (`<EC2_IP>`).

### Step 3.2 — SSH In, Clone the Repo, and Bootstrap
```bash
ssh -i /path/to/your-key.pem ubuntu@<EC2_IP>
git clone <YOUR_REPO_URL> cs182_research
cd cs182_research
bash scripts/ec2_setup.sh
```

`ec2_setup.sh` verifies `nvidia-smi`, installs `uv` and `tmux` if needed, runs `uv sync --extra dev` (Python 3.12 + PyTorch CUDA + W&B + matplotlib + scipy), and confirms PyTorch detects all GPUs.

### Step 3.3 — Set Your Weights & Biases API Key
```bash
export WANDB_API_KEY="paste_your_wandb_api_key_here"
```
*(Optional: if you want to log to a team W&B account rather than your personal entity, add `--wandb-entity your_team` via `EXTRA_ARGS` below.)*

### Step 3.4 — Run a 20-Second GPU Benchmark First (Recommended)
Before launching the full run, run **Stage 0 only** to measure real throughput on your exact GPU and verify how many workers per GPU (`4` vs `6`) gives the fastest ETA:

```bash
uv run icl-pipeline --stages 0 --exp-dir experiments/main --workers-per-gpu 4 --no-wandb
```

Look at the printed line:
```text
[Benchmark] 16 slots @ 350.0 steps/s each -> ~4.5h estimated for 155 runs of 500000 steps.
```
If GPU utilization in `nvidia-smi` is still `< 75%` and VRAM is low, you can bump `WORKERS_PER_GPU=6`.

### Step 3.5 — Launch the Full Pipeline in `tmux`
Use `scripts/run_ec2.sh` so training keeps running even if SSH drops, and **automatically stops the EC2 instance 60 seconds after the job completes** (`AUTO_SHUTDOWN=1` by default):

```bash
# Standard run (constant LR + 5% warmup, auto-focused 3 seeds, 4 workers/GPU, auto-stops EC2 when done):
WORKERS_PER_GPU=4 bash scripts/run_ec2.sh
```

> **Auto-shutdown safety rules:**
> - On normal completion (exit code `0`) or a crash after running `>= 120s`, `run_ec2.sh` flushes disk (`sync`), waits 60s (`Ctrl+C` in `tmux` cancels it), and runs `sudo shutdown -h now` (stops the instance and halts GPU billing while preserving the EBS volume).
> - On an immediate startup error (`< 120s`), auto-shutdown is skipped so you can inspect and fix the typo without restarting EC2.
> - Pass `AUTO_SHUTDOWN=0` to disable auto-shutdown completely.

**Common variations:**

```bash
# Variant A: Full 234-run 3-seed grid (no auto-pruning of seeds 1 & 2)
WORKERS_PER_GPU=4 \
EXTRA_ARGS="--full-3seed" \
bash scripts/run_ec2.sh

# Variant B: Exact Raventós et al. one-cycle triangle LR schedule (separate exp dir!)
SESSION_NAME=icl_tri \
EXP_DIR=experiments/triangle \
SCHEDULE=one_cycle_triangle \
WORKERS_PER_GPU=4 \
bash scripts/run_ec2.sh

# Variant C: Auto-backup all results & plots to Amazon S3 when finished
WORKERS_PER_GPU=4 \
EXTRA_ARGS="--s3-uri s3://your-bucket-name/cs182-icl-main" \
bash scripts/run_ec2.sh

# Variant D: Run without W&B (local JSONL + plots only)
WORKERS_PER_GPU=4 EXTRA_ARGS="--no-wandb" bash scripts/run_ec2.sh
```

---

## 4. Monitoring, Resuming, and Downloading Results

### Monitor Live Progress
```bash
# Attach to the running tmux session (detach safely anytime with Ctrl+B, then D):
tmux attach -t icl_opt

# Or tail the master log without attaching:
tail -f experiments/main/pipeline_master.log

# Watch live GPU utilization and VRAM across all GPUs:
watch -n 2 nvidia-smi

# Count completed training runs so far:
ls experiments/main/runs/*/summary.json 2>/dev/null | wc -l

# Inspect a specific run's log if anything looks unexpected:
tail -n 30 experiments/main/runs/<run_id>/train.log
```

You can also track every pilot and E1 run live in your Weights & Biases dashboard at **`https://wandb.ai/cs182-proj/icl_regression`** (grouped by `stage1_pilot`, `e1_sgd`, `e1_adam`, `e1_muon`, and `summary`).

### Resume After Any Interruption
Every completed training run writes an atomic `summary.json`. If the instance reboots, you hit `Ctrl+C`, or you want to add `--full-3seed` later, **simply re-run the exact same command**:
```bash
export WANDB_API_KEY="paste_your_wandb_api_key_here"
WORKERS_PER_GPU=4 bash scripts/run_ec2.sh
```
All previously completed runs are skipped automatically, and the pipeline picks up right where it left off.

### Downloading Model Weights & Results from W&B Artifacts

Every training run automatically checkpoints its weights locally **and** uploads them as a **W&B Model Artifact** (`type="model"`, named `model-<run_id>:latest`):

- **All finite-$M$ E1 runs:** save both the **final weights** (`step_0500000.pt`) and the **best transient-ridge (`t_crit`) weights** (`best_ridge.pt`), plus `config.json` (~1.6 MB per run; pass `--finite-ckpt-every 100000` if you also want periodic snapshots).
- **All $M = \infty$ E1 runs:** save ~20 dense trajectory checkpoints (`step_0000000.pt` … `step_0500000.pt`) + `best_ridge.pt` + `config.json`.
- **Stage 1 pilot runs:** save their final weights (`step_0100000.pt`) + `config.json`.
- **Stage 6 summary run:** uploads a `results-<exp_name>:latest` artifact containing `report.md`, `thresholds.json`, `tuned_lrs.json`, `ood_results.json`, `diagnostics_results.json`, and all `plots/`.

You can download and reload any model checkpoint later on any machine (even after terminating EC2):

```python
import torch, wandb
from icl_opt.config import ModelConfig
from icl_opt.model import InContextRegressionGPT2

api = wandb.Api()
artifact = api.artifact("cs182-proj/icl_regression/model-e1_muon_M_2048_bs256_s0:latest")
ckpt_dir = artifact.download()

ckpt = torch.load(f"{ckpt_dir}/step_0500000.pt", map_location="cpu", weights_only=False)
model = InContextRegressionGPT2(ModelConfig(**ckpt["config"]["model"]))
model.load_state_dict(ckpt["model_state_dict"])
```

### Download Results to Your Laptop & Terminate EC2
Once `pipeline_master.log` finishes Stage 6 (`Generating figures and report`), copy the results back to your local machine:

```bash
# Run this from your LOCAL machine:
# 1. Fast pull of plots, report, thresholds, OOD & diagnostics JSONs (~5 MB):
rsync -avz -e "ssh -i /path/to/your-key.pem" \
  ubuntu@<EC2_IP>:~/cs182_research/experiments/main/{plots,report.md,thresholds.json,tuned_lrs.json,ood_results.json,diagnostics_results.json,pipeline_master.log} \
  ./results_main/

# 2. (Optional) Pull full experiment directory including all metrics.jsonl & checkpoints:
rsync -avz -e "ssh -i /path/to/your-key.pem" \
  ubuntu@<EC2_IP>:~/cs182_research/experiments/main/ \
  ./experiments/main/
```

> **Important:** After verifying your local `results_main/` files (or S3 backup), **Stop or Terminate the EC2 instance** in the AWS Console so you aren't billed while idle!

---

## 5. Running Individual Stages or Single Runs

You can re-run any subset of stages cleanly without retraining:

```bash
# Re-run ONLY Stage 4 (E2 OOD probes), Stage 5 (mechanistic probes), and Stage 6 (plots + report):
uv run icl-pipeline --exp-dir experiments/main --stages 4 5 6 --no-wandb

# Re-generate plots and report.md only (takes ~3 seconds):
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

Inside `experiments/main/` (or your chosen `--exp-dir`):

```text
experiments/main/
├── pipeline_master.log           # Full console log of all stages
├── benchmark_summary.json        # Stage 0 measured steps/s and ETA
├── tuned_lrs.json                # Stage 1 selected LR (and Muon aux LR) per optimizer
├── stage3_plan.json              # Exact focused M grids & step-check Ms used in Stage 3
├── thresholds.json               # Per-seed & summary M* and M_{1/2} per optimizer
├── ood_results.json              # E2 OOD metrics across every M=inf checkpoint
├── diagnostics_results.json      # Weight spectra, readout cap, hidden eRank, head asymmetry
├── report.md                     # Auto-generated summary tables + seed-spread separation checks
├── plots/
│   ├── fig1_q1_thresholds.{png,pdf}      # Q1: M* crossover, d_rel / M_{1/2}, seed-level spread
│   ├── fig2_q1_speed_controls.{png,pdf}  # Q1: phase portrait, d_rel vs train loss, min_t Delta_ridge
│   ├── fig3_q2_ood.{png,pdf}             # Q2: query scale, input scale, skewed cov vs ID loss
│   └── fig4_mechanistic.{png,pdf}        # Bonus: hidden eRank, weight stable rank, head asymmetry
└── runs/
    └── <run_id>/
        ├── config.json           # Exact TrainConfig used
        ├── metrics.jsonl         # Full evaluation trajectory (every eval_every steps)
        ├── summary.json          # Final + transient-ridge metrics (also marks completion)
        ├── train.log             # Per-worker stdout/stderr
        ├── checkpoints/          # Saved best_ridge.pt + step_*.pt weights (also uploaded to W&B Artifacts)
```

---

## 7. CLI Reference

Key options for `uv run icl-pipeline`:

| Flag | Default | Description |
|---|---|---|
| `--exp-dir` | `experiments/main` | Output directory for all runs, JSONs, and plots. |
| `--schedule` | `constant_warmup` | `constant_warmup` (5% warmup, clean trajectories) or `one_cycle_triangle` (Raventós 50% warmup + linear decay). |
| `--total-steps` | `500000` | Training steps per E1 run. |
| `--pilot-steps` | `100000` | Training steps per Stage 1 LR-pilot run. |
| `--eval-every` | `10000` | Evaluation frequency (steps). |
| `--seeds` | `0 1 2` | Random seeds (shared across optimizers for weights, task pools, and data streams). |
| `--optimizers` | `sgd adam muon` | Subset of optimizers to run. |
| `--workers-per-gpu` | `4` | Concurrent worker processes packed onto each GPU. |
| `--full-3seed` | `False` | Run all 3 seeds on all 26 E1 cells (234 runs) instead of auto-focusing seeds 1–2. |
| `--no-step-check` | `False` | Skip the 1-seed 1M-step batch-vs-step doubling sanity check near $M^*$. |
| `--finite-ckpt-every` | `0` | Periodic checkpoint interval for finite-$M$ runs (`0` = save `best_ridge.pt` + final only). |
| `--no-wandb-artifacts` | `False` | Disable uploading model weights & results as W&B Artifacts. |
| `--no-compile` | `False` | Disable `torch.compile` (useful if debugging or on older GPUs). |
| `--wandb-project` | `icl_regression` | Weights & Biases project name. |
| `--wandb-entity` | `cs182-proj` | Weights & Biases entity (team/username). |
| `--no-wandb` | `False` | Disable W&B completely. |
| `--s3-uri` | `None` | Optional `s3://bucket/prefix` synced via AWS CLI at the end of Stage 6. |
| `--stages` | `0 1 2 3 4 5 6` | Subset of stages to execute. |

---

## 8. Local Testing & Troubleshooting

### Run Unit & End-to-End Tests Locally
```bash
uv sync --extra dev --python 3.12
uv run pytest -v
```

### Troubleshooting on EC2
- **`torch.compile` slow on the first 60 seconds:** Normal — Triton compiles kernels once per worker process and caches them, then training runs fast. If you see a driver/Triton mismatch on an older AMI, pass `EXTRA_ARGS="--no-compile"`.
- **CUDA OOM when packing many workers:** Lower `WORKERS_PER_GPU=2` or `3`. Each worker uses ~250–400 MB VRAM plus ~500 MB CUDA context overhead (~3–4 GB total for 4 workers/GPU, well under the 24 GB of L4/A10G).
- **W&B auth errors:** Make sure `export WANDB_API_KEY="..."` is set in the shell *before* running `bash scripts/run_ec2.sh`, or run `uv run wandb login` once interactively. You can also set `WANDB_MODE=offline` to log locally and run `uv run wandb sync` later.
- **tmux session already exists:** Attach with `tmux attach -t icl_opt`, kill an old finished session with `tmux kill-session -t icl_opt`, or launch under a new name with `SESSION_NAME=icl_opt_2 bash scripts/run_ec2.sh`.
