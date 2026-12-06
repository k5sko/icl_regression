#!/usr/bin/env bash
# One-shot bootstrap script for AWS EC2 Ubuntu / Deep Learning AMI (GPU).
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

echo "=== Creating Python environment & syncing dependencies ==="
uv sync --extra dev

echo "=== Verifying PyTorch CUDA ==="
uv run python -c "import torch; print('PyTorch:', torch.__version__, 'CUDA:', torch.cuda.is_available(), 'GPUs:', torch.cuda.device_count())"

echo "=== Setup complete ==="
echo "Next:"
echo "  export WANDB_API_KEY='your_key_here'"
echo "  bash scripts/run_ec2.sh"
