#!/usr/bin/env bash
# Regenerate every figure and summary table in the paper from committed data/ files.
# Runs completely offline in ~15 seconds — NO Weights & Biases API key required!
set -euo pipefail

OUT_DIR="${1:-figures}"
export WANDB_MODE=disabled

echo "=== Reproducing all figures & tables into ${OUT_DIR}/ (offline, no W&B key) ==="
mkdir -p "${OUT_DIR}"

uv run python scripts/plotting/plot_fig1_sgd_escape.py     --data-dir data --out-dir "${OUT_DIR}"
uv run python scripts/plotting/plot_fig2_3_thresholds.py   --data-dir data --out-dir "${OUT_DIR}"
uv run python scripts/plotting/plot_fig4_ood.py            --data-dir data --out-dir "${OUT_DIR}"
uv run python scripts/plotting/plot_fig5_mechanistic.py    --data-dir data --out-dir "${OUT_DIR}"

echo ""
echo "=== Done! Generated files in ${OUT_DIR}/ ==="
ls -lh "${OUT_DIR}"
