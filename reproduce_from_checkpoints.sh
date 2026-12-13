#!/usr/bin/env bash
# Reproduce all Q1 & Q2 evaluation tables and paper figures directly from saved model
# checkpoints (PyTorch forward passes — NO Weights & Biases API key, NO retraining).
#
# Usage:
#   ./reproduce_from_checkpoints.sh                 # Full 577-ckpt Q1 + Q2 eval (~1-2 min GPU / ~75 min CPU)
#   ./reproduce_from_checkpoints.sh --quick-cpu     # Fast CPU preset (~2.5 min): seed 0 full M-grid + 11-step Q2 trajectories @ n_eval=512
#   ./reproduce_from_checkpoints.sh --q2-final-only # All 5 seeds Q1 (247 ckpts) + 15 final Q2 ckpts (omits Row 2 trajectories)
#   ./reproduce_from_checkpoints.sh --q1-only       # All 5 seeds Q1 thresholds only (247 ckpts, ~8 min CPU)
#
# Environment overrides:
#   CHECKPOINTS_URL  Download URL for checkpoints_v1.tar.gz (default: GitHub Release)
#   CHECKPOINTS_DIR  Local checkpoint directory (default: checkpoints)
#   OUT_DATA_DIR     Output directory for recomputed JSON tables (default: data_from_checkpoints)
#   OUT_FIG_DIR      Output directory for regenerated figures (default: figures_from_checkpoints)
set -euo pipefail

CHECKPOINTS_URL="${CHECKPOINTS_URL:-https://github.com/k5sko/icl_regression/releases/download/checkpoints-v1/checkpoints_v1.tar.gz}"
CHECKPOINTS_DIR="${CHECKPOINTS_DIR:-checkpoints}"
OUT_DATA_DIR="${OUT_DATA_DIR:-data_from_checkpoints}"
OUT_FIG_DIR="${OUT_FIG_DIR:-figures_from_checkpoints}"
TARBALL="${TARBALL:-checkpoints_v1.tar.gz}"

export WANDB_MODE=disabled

if [ ! -f "${CHECKPOINTS_DIR}/manifest.json" ]; then
  echo "=== [1/3] Downloading model checkpoints (${TARBALL}) ==="
  echo "    URL: ${CHECKPOINTS_URL}"
  if [ ! -f "${TARBALL}" ]; then
    curl -fSL --retry 3 -o "${TARBALL}.part" "${CHECKPOINTS_URL}"
    mv "${TARBALL}.part" "${TARBALL}"
  fi
  if [ -f "${TARBALL}.sha256" ] && command -v sha256sum >/dev/null 2>&1; then
    echo "    Verifying SHA-256 checksum..."
    sha256sum -c "${TARBALL}.sha256"
  fi
  echo "    Unpacking ${TARBALL} -> ${CHECKPOINTS_DIR}/ ..."
  tar -xzf "${TARBALL}"
else
  echo "=== [1/3] Found local checkpoints at ${CHECKPOINTS_DIR}/manifest.json ==="
fi

echo ""
echo "=== [2/3] Evaluating saved model checkpoints -> ${OUT_DATA_DIR}/ ==="
uv run python scripts/eval/evaluate_from_checkpoints.py \
  --checkpoints-dir "${CHECKPOINTS_DIR}" \
  --out-data-dir "${OUT_DATA_DIR}" \
  --ref-data-dir data \
  "$@"

echo ""
echo "=== [3/3] Regenerating all figures & tables from ${OUT_DATA_DIR}/ -> ${OUT_FIG_DIR}/ ==="
mkdir -p "${OUT_FIG_DIR}"
uv run python scripts/plotting/plot_fig1_sgd_escape.py     --data-dir "${OUT_DATA_DIR}" --out-dir "${OUT_FIG_DIR}"
uv run python scripts/plotting/plot_fig2_3_thresholds.py   --data-dir "${OUT_DATA_DIR}" --out-dir "${OUT_FIG_DIR}"
uv run python scripts/plotting/plot_fig4_ood.py            --data-dir "${OUT_DATA_DIR}" --out-dir "${OUT_FIG_DIR}"
uv run python scripts/plotting/plot_loss_curves.py         --data-dir "${OUT_DATA_DIR}" --out-dir "${OUT_FIG_DIR}"

echo ""
echo "=== Done! Recomputed tables in ${OUT_DATA_DIR}/ and figures in ${OUT_FIG_DIR}/ ==="
ls -lh "${OUT_FIG_DIR}"
