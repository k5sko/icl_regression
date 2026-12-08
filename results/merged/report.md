# CS 182 In-Context Regression Optimizer Study — Results Summary

## Q1: Task-Diversity Thresholds ($M^*$, $M_{1/2}$ at 500K, and $M_{1/2}$ at 1M)

| Optimizer | Pilot $\Delta_{\mathrm{ridge}}$ | $\log_2 M^*$ (500K→1M) | $\log_2 M_{1/2}$ (500K) | $\log_2 M_{1/2}$ (1M) | Notes |
|---|---:|---:|---:|---:|---|
| Muon | 0.0019 | 14.63 [14.57, 14.76] | 8.01 [7.97, 8.05] | n/a | ok |
| SGD+Mom | 0.6466 | 10.73 [10.26, 11.01] | 7.30 [7.11, 7.49] | n/a | FLAGGED (pilot $\Delta_{\mathrm{ridge}} \ge 0.03$) |
| Adam | 0.0036 | 10.67 [10.39, 10.89] | 7.38 [7.17, 7.70] | n/a | ok |

**Raventós et al. [2] replication check (Adam, triangle LR, BS 256 vs 512, seed 0):** $\log_2 M^* = 10.75$ (Raventós reports $\approx 11.5$).

### Descriptive Seed-Spread Separation Check (Null Hypothesis Criterion)
- **M* (500K→1M)** (muon vs sgd): EXCEEDS seed spread ([14.57, 14.76] vs [10.26, 11.01])
- **M* (500K→1M)** (muon vs adam): EXCEEDS seed spread ([14.57, 14.76] vs [10.39, 10.89])
- **M* (500K→1M)** (sgd vs adam): overlaps seed spread ([10.26, 11.01] vs [10.39, 10.89])
- **M_{1/2} (500K)** (muon vs sgd): EXCEEDS seed spread ([7.97, 8.05] vs [7.11, 7.49])
- **M_{1/2} (500K)** (muon vs adam): EXCEEDS seed spread ([7.97, 8.05] vs [7.17, 7.70])
- **M_{1/2} (500K)** (sgd vs adam): overlaps seed spread ([7.11, 7.49] vs [7.17, 7.70])

## Q2: Out-of-Distribution Probes ($M=\infty$, Final EMA Checkpoints)

Metric: $\mathbb{E}[(f_\theta - \hat{y}_{\mathrm{ridge}})^2] / \mathbb{E}[\hat{y}_{\mathrm{ridge}}^2]$.

| Optimizer | ID $\Delta_{\mathrm{ridge}}$ | Skewed Cov ($1/i^2$) | Query Scale 16x | Input Scale 3x |
|---|---:|---:|---:|---:|
| Adam | 2.7900e-03 | 6.2630e-02 | 9.3927e-01 | 3.3809e-01 |
| Muon | 2.1135e-03 | 1.3918e-02 | 9.0291e-01 | 1.8447e-01 |
| SGD+Mom | 6.6659e-01 | 9.9999e-01 | 1.0000e+00 | 9.9999e-01 |

## Bonus Mechanistic Probes ($M=\infty$, Final EMA Checkpoints)

| Optimizer | Mean Hidden eRank | Mean Weight Stable Rank | Mean Spec Norm | Readout Cap | Mean Head Asymmetry |
|---|---:|---:|---:|---:|---:|
| Adam | 1.78 | 6.64 | 18.11 | 27.58 | 0.556 |
| Muon | 6.09 | 8.60 | 10.64 | 24.80 | 0.541 |
| SGD+Mom | 14.99 | 18.14 | 0.30 | 0.11 | 0.549 |
