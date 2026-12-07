#!/usr/bin/env bash
# One-shot bootstrap script for a Lambda Labs (Lambda Cloud) GPU instance.
set -euo pipefail

echo "=== Checking GPU availability ==="
nvidia-smi

echo "=== Installing uv (if missing) ==="
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

echo "=== Installing tmux (if missing) ==="
if ! command -v tmux >/dev/null 2>&1; then
  sudo apt-get update -y && sudo apt-get install -y tmux
fi

echo "=== Creating Python 3.12 environment & syncing dependencies ==="
uv sync --extra dev --python 3.12

echo "=== Verifying PyTorch CUDA ==="
uv run python -c "import torch; print('PyTorch:', torch.__version__, 'CUDA:', torch.cuda.is_available(), 'GPUs:', torch.cuda.device_count())"

echo "=== Lambda setup complete ==="
echo "Next:"
echo "  export WANDB_API_KEY='your_wandb_api_key'"
echo "  export LAMBDA_API_KEY='your_lambda_api_key'   # enables auto-termination when done"
echo "  WORKERS_PER_GPU=4 bash scripts/run_lambda.sh"
