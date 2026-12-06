#!/usr/bin/env bash
# Launch the full resumable pipeline inside a persistent tmux session on EC2.
# By default, stops the EC2 instance automatically when the job finishes (AUTO_SHUTDOWN=1).
set -euo pipefail

SESSION_NAME="${SESSION_NAME:-icl_opt}"
EXP_DIR="${EXP_DIR:-experiments/main}"
SCHEDULE="${SCHEDULE:-constant_warmup}"
WORKERS_PER_GPU="${WORKERS_PER_GPU:-4}"
WANDB_PROJECT="${WANDB_PROJECT:-icl_regression}"
WANDB_ENTITY="${WANDB_ENTITY:-cs182-proj}"
AUTO_SHUTDOWN="${AUTO_SHUTDOWN:-1}"
SHUTDOWN_DELAY_SEC="${SHUTDOWN_DELAY_SEC:-60}"
EXTRA_ARGS="${EXTRA_ARGS:-}"

if [ -z "${WANDB_API_KEY:-}" ]; then
  echo "WARNING: WANDB_API_KEY is not set. Set it before running or pass EXTRA_ARGS='--no-wandb'."
fi

mkdir -p "$EXP_DIR"
LOG_FILE="$EXP_DIR/pipeline_master.log"
RUNNER_SCRIPT="$EXP_DIR/.tmux_runner.sh"

ENTITY_FLAG=""
if [ -n "$WANDB_ENTITY" ]; then
  ENTITY_FLAG="--wandb-entity $WANDB_ENTITY"
fi

cat > "$RUNNER_SCRIPT" <<EOF
#!/usr/bin/env bash
set -u
export PATH="\$HOME/.local/bin:\$PATH"
export WANDB_API_KEY="${WANDB_API_KEY:-}"

START_TS=\$(date +%s)
echo "=== [run_ec2] Starting pipeline at \$(date -u) (AUTO_SHUTDOWN=${AUTO_SHUTDOWN}) ===" | tee -a "${LOG_FILE}"

uv run icl-pipeline \\
  --exp-dir "${EXP_DIR}" \\
  --schedule "${SCHEDULE}" \\
  --workers-per-gpu "${WORKERS_PER_GPU}" \\
  --wandb-project "${WANDB_PROJECT}" \\
  ${ENTITY_FLAG} \\
  ${EXTRA_ARGS} 2>&1 | tee -a "${LOG_FILE}"
PIPE_RC=\${PIPESTATUS[0]}

ELAPSED=\$(( \$(date +%s) - START_TS ))
echo "=== [run_ec2] Pipeline exited with code \${PIPE_RC} after \${ELAPSED}s at \$(date -u) ===" | tee -a "${LOG_FILE}"

if [ "${AUTO_SHUTDOWN}" = "1" ]; then
  if [ "\${PIPE_RC}" -ne 0 ] && [ "\${ELAPSED}" -lt 120 ]; then
    echo "=== [run_ec2] Fast failure (<120s); skipping auto-shutdown so you can inspect/fix. ===" | tee -a "${LOG_FILE}"
    exit "\${PIPE_RC}"
  fi
  echo "=== [run_ec2] Syncing disk & stopping EC2 instance in ${SHUTDOWN_DELAY_SEC}s (Ctrl+C to cancel)... ===" | tee -a "${LOG_FILE}"
  sync
  sleep "${SHUTDOWN_DELAY_SEC}"
  sync
  sudo shutdown -h now
fi

exit "\${PIPE_RC}"
EOF
chmod +x "$RUNNER_SCRIPT"

if tmux has-session -t "$SESSION_NAME" 2>/dev/null; then
  echo "tmux session '$SESSION_NAME' already exists. Attach with: tmux attach -t $SESSION_NAME"
  exit 1
fi

tmux new-session -d -s "$SESSION_NAME" "bash -l '$RUNNER_SCRIPT'"
echo "Launched pipeline in tmux session '$SESSION_NAME' (AUTO_SHUTDOWN=$AUTO_SHUTDOWN)."
echo "  Monitor live: tmux attach -t $SESSION_NAME"
echo "  Tail log:     tail -f $LOG_FILE"
if [ "$AUTO_SHUTDOWN" = "1" ]; then
  echo "  Auto-stop:    EC2 will stop automatically ${SHUTDOWN_DELAY_SEC}s after the job finishes."
fi
