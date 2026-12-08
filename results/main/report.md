# CS 182 In-Context Regression Optimizer Study — Results Summary

## Q1: Task-Diversity Thresholds ($M^*$, $M_{1/2}$ at 500K, and $M_{1/2}$ at 1M)

| Optimizer | Pilot $\Delta_{\mathrm{ridge}}$ | $\log_2 M^*$ (500K→1M) | $\log_2 M_{1/2}$ (500K) | $\log_2 M_{1/2}$ (1M) | Notes |
|---|---:|---:|---:|---:|---|
| Adam | 0.0029 | 12.95 [12.91, 13.00] | 7.31 [7.16, 7.51] | n/a | ok |
| Muon | 0.0019 | 14.63 [14.57, 14.76] | 8.01 [7.97, 8.05] | n/a | ok |
| SGD+Mom | 0.6466 | 10.73 [10.26, 11.01] | 7.30 [7.11, 7.49] | n/a | FLAGGED (pilot $\Delta_{\mathrm{ridge}} \ge 0.03$) |

**Raventós et al. [2] replication check (Adam, triangle LR, BS 256 vs 512, seed 0):** $\log_2 M^* = 11.05$ (Raventós reports $\approx 11.5$).

### Descriptive Seed-Spread Separation Check (Null Hypothesis Criterion)
- **M* (500K→1M)** (adam vs muon): EXCEEDS seed spread ([12.91, 13.00] vs [14.57, 14.76])
- **M* (500K→1M)** (adam vs sgd): EXCEEDS seed spread ([12.91, 13.00] vs [10.26, 11.01])
- **M* (500K→1M)** (muon vs sgd): EXCEEDS seed spread ([14.57, 14.76] vs [10.26, 11.01])
- **M_{1/2} (500K)** (adam vs muon): EXCEEDS seed spread ([7.16, 7.51] vs [7.97, 8.05])
- **M_{1/2} (500K)** (adam vs sgd): overlaps seed spread ([7.16, 7.51] vs [7.11, 7.49])
- **M_{1/2} (500K)** (muon vs sgd): EXCEEDS seed spread ([7.97, 8.05] vs [7.11, 7.49])

## Q2: Out-of-Distribution Probes ($M=\infty$, Final EMA Checkpoints)

Metric: $\mathbb{E}[(f_\theta - \hat{y}_{\mathrm{ridge}})^2] / \mathbb{E}[\hat{y}_{\mathrm{ridge}}^2]$.

| Optimizer | ID $\Delta_{\mathrm{ridge}}$ | Skewed Cov ($1/i^2$) | Query Scale 16x | Input Scale 3x |
|---|---:|---:|---:|---:|
| Adam | 3.2303e-03 | 3.5128e-02 | 8.7377e-01 | 2.7175e-01 |
| Muon | 2.1135e-03 | 1.3918e-02 | 9.0291e-01 | 1.8447e-01 |
| SGD+Mom | 6.6659e-01 | 9.9999e-01 | 1.0000e+00 | 9.9999e-01 |

## Bonus Mechanistic Probes ($M=\infty$, Final EMA Checkpoints)

| Optimizer | Mean Hidden eRank | Mean Weight Stable Rank | Mean Spec Norm | Readout Cap | Mean Head Asymmetry |
|---|---:|---:|---:|---:|---:|
| Adam | 1.94 | 6.10 | 44.91 | 37.85 | 0.581 |
| Muon | 6.09 | 8.60 | 10.64 | 24.80 | 0.541 |
| SGD+Mom | 14.99 | 18.14 | 0.30 | 0.11 | 0.549 |
