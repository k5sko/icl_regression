#!/usr/bin/env bash
# Launch the full resumable pipeline inside a persistent tmux session on Lambda Labs.
# When LAMBDA_API_KEY is set (and AUTO_TERMINATE=1), automatically terminates this
# Lambda instance via the Lambda Cloud REST API 60s after the job finishes so billing stops.
#
# NOTE: On Lambda Labs, `sudo shutdown -h now` does NOT stop billing — only API termination does!
set -euo pipefail

SESSION_NAME="${SESSION_NAME:-icl_opt}"
EXP_DIR="${EXP_DIR:-experiments/main}"
SCHEDULE="${SCHEDULE:-constant_warmup}"
WORKERS_PER_GPU="${WORKERS_PER_GPU:-6}"
WANDB_PROJECT="${WANDB_PROJECT:-icl_regression}"
WANDB_ENTITY="${WANDB_ENTITY:-cs182-proj}"
AUTO_TERMINATE="${AUTO_TERMINATE:-1}"
TERMINATE_DELAY_SEC="${TERMINATE_DELAY_SEC:-60}"
LAMBDA_API_KEY="${LAMBDA_API_KEY:-}"
LAMBDA_INSTANCE_ID="${LAMBDA_INSTANCE_ID:-}"
EXTRA_ARGS="${EXTRA_ARGS:-}"
CUSTOM_CMD="${CUSTOM_CMD:-}"

if [ -z "${WANDB_API_KEY:-}" ]; then
  echo "WARNING: WANDB_API_KEY is not set. Set it before running or pass EXTRA_ARGS='--no-wandb'."
fi

# Resolve Lambda Instance ID automatically from this VM's public IP if LAMBDA_API_KEY is provided
if [ "$AUTO_TERMINATE" = "1" ]; then
  if [ -z "$LAMBDA_API_KEY" ]; then
    echo "WARNING: LAMBDA_API_KEY is not set — auto-termination DISABLED."
    echo "         Billing will continue until you terminate the instance in the Lambda Cloud console!"
    AUTO_TERMINATE="0"
  elif [ -z "$LAMBDA_INSTANCE_ID" ]; then
    echo "Detecting this Lambda instance ID via Lambda Cloud API..."
    MY_IP=$(curl -s --max-time 10 https://api.ipify.org || true)
    LAMBDA_INSTANCE_ID=$(
      curl -sS --max-time 15 -u "${LAMBDA_API_KEY}:" https://cloud.lambdalabs.com/api/v1/instances \
      | python3 -c "
import json, sys
my_ip = '${MY_IP}'.strip()
data = json.load(sys.stdin).get('data', [])
matches = [inst for inst in data if inst.get('ip') == my_ip]
if len(matches) == 1:
    print(matches[0]['id'])
elif len(data) == 1:
    print(data[0]['id'])
else:
    sys.stderr.write(f'Could not uniquely match IP {my_ip!r} among {len(data)} Lambda instances.\n')
" || true
    )
    if [ -z "$LAMBDA_INSTANCE_ID" ]; then
      echo "WARNING: Could not auto-detect LAMBDA_INSTANCE_ID. Pass LAMBDA_INSTANCE_ID=<id> explicitly to enable auto-termination."
      AUTO_TERMINATE="0"
    fi
  fi
fi

mkdir -p "$EXP_DIR"
LOG_FILE="$EXP_DIR/pipeline_master.log"
RUNNER_SCRIPT="$EXP_DIR/.tmux_runner.sh"

ENTITY_FLAG=""
if [ -n "$WANDB_ENTITY" ]; then
  ENTITY_FLAG="--wandb-entity $WANDB_ENTITY"
fi

if [ -n "$CUSTOM_CMD" ]; then
  RUN_LINE="${CUSTOM_CMD}"
else
  RUN_LINE="uv run icl-pipeline --exp-dir \"${EXP_DIR}\" --schedule \"${SCHEDULE}\" --workers-per-gpu \"${WORKERS_PER_GPU}\" --wandb-project \"${WANDB_PROJECT}\" ${ENTITY_FLAG} ${EXTRA_ARGS}"
fi

cat > "$RUNNER_SCRIPT" <<EOF
#!/usr/bin/env bash
set -u
export PATH="\$HOME/.local/bin:\$PATH"
export WANDB_API_KEY="${WANDB_API_KEY:-}"

START_TS=\$(date +%s)
echo "=== [run_lambda] Starting pipeline at \$(date -u) (AUTO_TERMINATE=${AUTO_TERMINATE}, INSTANCE=${LAMBDA_INSTANCE_ID}) ===" | tee -a "${LOG_FILE}"

${RUN_LINE} 2>&1 | tee -a "${LOG_FILE}"
PIPE_RC=\${PIPESTATUS[0]}

ELAPSED=\$(( \$(date +%s) - START_TS ))
echo "=== [run_lambda] Pipeline exited with code \${PIPE_RC} after \${ELAPSED}s at \$(date -u) ===" | tee -a "${LOG_FILE}"

if [ "${AUTO_TERMINATE}" = "1" ] && [ -n "${LAMBDA_INSTANCE_ID}" ]; then
  if [ "\${PIPE_RC}" -ne 0 ] && [ "\${ELAPSED}" -lt 120 ]; then
    echo "=== [run_lambda] Fast failure (<120s); skipping auto-termination so you can inspect/fix. ===" | tee -a "${LOG_FILE}"
    exit "\${PIPE_RC}"
  fi
  echo "=== [run_lambda] All W&B uploads complete. Terminating Lambda instance ${LAMBDA_INSTANCE_ID} in ${TERMINATE_DELAY_SEC}s (Ctrl+C to cancel)... ===" | tee -a "${LOG_FILE}"
  sync
  sleep "${TERMINATE_DELAY_SEC}"
  curl -sS -u "${LAMBDA_API_KEY}:" \\
    -X POST https://cloud.lambdalabs.com/api/v1/instance-operations/terminate \\
    -H "Content-Type: application/json" \\
    -d '{"instance_ids": ["${LAMBDA_INSTANCE_ID}"]}' | tee -a "${LOG_FILE}"
  echo "" | tee -a "${LOG_FILE}"
fi

exit "\${PIPE_RC}"
EOF
chmod +x "$RUNNER_SCRIPT"

if tmux has-session -t "$SESSION_NAME" 2>/dev/null; then
  echo "tmux session '$SESSION_NAME' already exists. Attach with: tmux attach -t $SESSION_NAME"
  exit 1
fi

tmux new-session -d -s "$SESSION_NAME" "bash -l '$RUNNER_SCRIPT'"
echo "Launched pipeline in tmux session '$SESSION_NAME'."
echo "  W&B dashboard:  https://wandb.ai/${WANDB_ENTITY}/${WANDB_PROJECT}"
echo "  Monitor live:   tmux attach -t $SESSION_NAME"
echo "  Tail log:       tail -f $LOG_FILE"
if [ "$AUTO_TERMINATE" = "1" ]; then
  echo "  Auto-terminate: ARMED for Lambda instance '${LAMBDA_INSTANCE_ID}' (${TERMINATE_DELAY_SEC}s after job finishes)."
else
  echo "  Auto-terminate: OFF (remember to terminate the instance manually in Lambda Cloud when done!)."
fi
