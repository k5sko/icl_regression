# CS 182 In-Context Regression Optimizer Study — Results Summary

## Q1: Task-Diversity Thresholds ($M^*$, $M_{1/2}$ at 500K, and $M_{1/2}$ at 1M)

| Optimizer | Pilot $\Delta_{\mathrm{ridge}}$ | $\log_2 M^*$ (500K→1M) | $\log_2 M_{1/2}$ (500K) | $\log_2 M_{1/2}$ (1M) | Notes |
|---|---:|---:|---:|---:|---|
| Adam | 0.0036 | 10.67 [10.39, 10.89] | 7.38 [7.17, 7.70] | n/a | ok |

**Raventós et al. [2] replication check (Adam, triangle LR, BS 256 vs 512, seed 0):** $\log_2 M^* = 10.75$ (Raventós reports $\approx 11.5$).

## Q2: Out-of-Distribution Probes ($M=\infty$, Final EMA Checkpoints)

Metric: $\mathbb{E}[(f_\theta - \hat{y}_{\mathrm{ridge}})^2] / \mathbb{E}[\hat{y}_{\mathrm{ridge}}^2]$.

| Optimizer | ID $\Delta_{\mathrm{ridge}}$ | Skewed Cov ($1/i^2$) | Query Scale 16x | Input Scale 3x |
|---|---:|---:|---:|---:|
| Adam | 2.7900e-03 | 6.2630e-02 | 9.3927e-01 | 3.3809e-01 |

## Bonus Mechanistic Probes ($M=\infty$, Final EMA Checkpoints)

| Optimizer | Mean Hidden eRank | Mean Weight Stable Rank | Mean Spec Norm | Readout Cap | Mean Head Asymmetry |
|---|---:|---:|---:|---:|---:|
| Adam | 1.78 | 6.64 | 18.11 | 27.58 | 0.556 |
