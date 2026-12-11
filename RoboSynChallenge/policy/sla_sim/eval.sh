#!/bin/bash
# ----------------------------------------------------------------------------
# SLA simulation evaluation: start the SLA policy server (SLA venv) on the chosen GPU, then run
# scripts/eval_policy.py (simulator venv = the pi0.5 venv, as for pi0.5) with the sla_sim client adapter.
#
# source <repo>/scripts/activate.sh pi05   (as for pi0.5 evaluation: simulator libraries and paths)
# bash eval.sh <task_name> <setting> <checkpoint step dir> <gpu_id> [extra eval_policy opts...]
# bash eval.sh click_bell eval_grid9 /path/to/sla_checkpoints/.../19999 0 --max_episodes 50
#
# SLA_ROOT: the SLA policy dir with its .venv (default: <repo>/RoboSynChallenge/policy/sla; the
# sim-eval branch has no SLA, so point it at a main checkout, e.g. .../RoboSynChallenge-sla/RoboSynChallenge/policy/sla).
# SLA_PORT: server port (default 8600 + gpu id).
# SLA_CONFIG: training config of the checkpoint (default: <ckpt>/effective_config.json 'name', else sla_base_robosynchallenge_full).
# ----------------------------------------------------------------------------
set -uo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
WORKSPACE_ROOT="$(cd "$REPO_ROOT/.." && pwd)"
EMBODICHAIN_ROOT="${EMBODICHAIN_ROOT:-$WORKSPACE_ROOT/EmbodiChain}"
PI05_DIR="$REPO_ROOT/policy/pi05"
PYTHON_BIN="${PYTHON_BIN:-$PI05_DIR/.venv/bin/python}"
SLA_ROOT="${SLA_ROOT:-$REPO_ROOT/policy/sla}"
SLA_PY="${SLA_PYTHON:-$SLA_ROOT/.venv/bin/python}"

TASK_NAME="$1"; SETTING="$2"; CKPT="$(cd "$3" && pwd)"; GPU_ID="$4"
shift 4
EXTRA_ARGS=("$@")
PORT="${SLA_PORT:-$((8600 + GPU_ID))}"
LOG_DIR="${SLA_SERVER_LOG_DIR:-$REPO_ROOT/eval_result/sla_server_logs}"
mkdir -p "$LOG_DIR"
SERVER_LOG="$LOG_DIR/server_${TASK_NAME}_${SETTING}_gpu${GPU_ID}_$(date +%Y%m%d_%H%M%S).log"

echo "========================================="
echo "  SLA Policy Evaluation"
echo "  Task:       $TASK_NAME ($SETTING)"
echo "  Checkpoint: $CKPT"
echo "  GPU / port: $GPU_ID / $PORT"
echo "  Server log: $SERVER_LOG"
echo "========================================="
[ -x "$SLA_PY" ] || { echo "Error: SLA python not found: $SLA_PY (set SLA_ROOT or SLA_PYTHON)" >&2; exit 1; }
[ -d "$CKPT/params" ] || { echo "Error: no params/ in $CKPT" >&2; exit 1; }

# Server: only the chosen GPU is visible to it; the simulator keeps all GPUs visible (DexSim picks
# its render device by gpu_id among all GPUs, see policy/pi05/eval.sh).
# The simulator side runs after `source scripts/activate.sh pi05` (sysroot libs, pi0.5 paths); the server
# must not inherit PYTHONPATH / LD_LIBRARY_PATH / VIRTUAL_ENV from it, or it would import pi0.5's openpi.
( cd "$SLA_ROOT" && exec env -u PYTHONPATH -u LD_LIBRARY_PATH -u VIRTUAL_ENV CUDA_VISIBLE_DEVICES="$GPU_ID" \
  XLA_PYTHON_CLIENT_MEM_FRACTION=0.5 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 \
  "$SLA_PY" "$SCRIPT_DIR/sla_server.py" --ckpt "$CKPT" --port "$PORT" ${SLA_CONFIG:+--config "$SLA_CONFIG"} ) \
  > "$SERVER_LOG" 2>&1 &
SERVER_PID=$!
cleanup() { kill "$SERVER_PID" 2>/dev/null; sleep 2; kill -9 "$SERVER_PID" 2>/dev/null; }
trap cleanup EXIT

# Wait until the server listens (model load ~1-2 min); stop if it dies.
for _ in $(seq 1 120); do
    grep -q SLA_SERVER_READY "$SERVER_LOG" 2>/dev/null && break
    kill -0 "$SERVER_PID" 2>/dev/null || { echo "Error: SLA server exited; see $SERVER_LOG" >&2; tail -20 "$SERVER_LOG" >&2; exit 1; }
    sleep 5
done
grep -q SLA_SERVER_READY "$SERVER_LOG" || { echo "Error: SLA server not ready after 10 min; see $SERVER_LOG" >&2; exit 1; }

# Per-episode distractor facts for the report (deploy_policy._DistractorTracker); set SLA_EVAL_EPISODE_LOG= to disable.
export SLA_EVAL_EPISODE_LOG="${SLA_EVAL_EPISODE_LOG-$LOG_DIR/episodes_${TASK_NAME}_${SETTING}_$(basename "$(dirname "$CKPT")")_$(basename "$CKPT")_$(date +%Y%m%d_%H%M%S).jsonl}"
export PYTHONPATH="$REPO_ROOT:$REPO_ROOT/policy:$PI05_DIR/packages/openpi-client/src${PYTHONPATH:+:$PYTHONPATH}"
[ -d "$EMBODICHAIN_ROOT" ] && export PYTHONPATH="$EMBODICHAIN_ROOT:$PYTHONPATH"
cd "$REPO_ROOT"
PYTHONWARNINGS=ignore::UserWarning \
EMBODICHAIN_SIM_EXIT_PROCESS=0 \
"$PYTHON_BIN" scripts/eval_policy.py \
    --config policy/sla_sim/deploy_policy.yml \
    --overrides \
    --task_name "$TASK_NAME" \
    --setting "$SETTING" \
    --model_name "$(basename "$(dirname "$CKPT")")_$(basename "$CKPT")" \
    --train_config_name "${SLA_CONFIG:-sla}" \
    --checkpoint_path "$CKPT" \
    --server_port "$PORT" \
    --gpu_id "$GPU_ID" \
    --pytorch_device cpu \
    "${EXTRA_ARGS[@]}"
