#!/bin/bash
# ----------------------------------------------------------------------------
# bash policy/sla/eval.sh <task_name> <setting> <gpu_id> [--key value ...]
# bash policy/sla/eval.sh click_bell random 0 --max_episodes 20
# The official argument order also works (train_config is not needed: checkpoints.yml gives it; model_name only
# names the result folder):
# bash policy/sla/eval.sh <task_name> <setting> <train_config> <model_name> <gpu_id> [--key value ...]
#
# Runs scripts/eval_policy.py with policy/sla/deploy_policy.yml in the simulator environment (the official
# RoboSynChallenge + EmbodiChain environment, activated before calling this script, or PYTHON_BIN). The SLA model
# itself runs in policy/sla/.venv: get_model() starts policy/sla/sla_server.py there on the same GPU.
# The checkpoint and its training config come from policy/sla/checkpoints.yml for <task_name>;
# --checkpoint_path / --train_config_name and any other deploy_policy.yml key can be overridden after <gpu_id>.
# ----------------------------------------------------------------------------

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
WORKSPACE_ROOT="$(cd "$REPO_ROOT/.." && pwd)"
EMBODICHAIN_ROOT="${EMBODICHAIN_ROOT:-$WORKSPACE_ROOT/EmbodiChain}"
# Simulator-side Python. Not policy/sla/.venv: that venv is the SLA server's and has no simulator.
PYTHON_BIN="${PYTHON_BIN:-python}"

POLICY_NAME=sla

TASK_NAME="${1}"
SETTING="${2}"
is_int() { [[ "$1" =~ ^[0-9]+$ ]]; }
if is_int "${3}"; then # <task> <setting> <gpu_id>
    GPU_ID="${3}"
    MODEL_NAME="${MODEL_NAME:-sla_${TASK_NAME}}"
    shift 3
elif [[ $# -ge 5 ]] && is_int "${5}"; then # official: <task> <setting> <train_config> <model_name> <gpu_id>
    echo "Official argument order: train_config '${3}' ignored (checkpoints.yml gives the config;" \
        "override with --train_config_name), model_name '${4}' names the results"
    GPU_ID="${5}"
    MODEL_NAME="${4}"
    shift 5
else
    echo "Usage: bash policy/sla/eval.sh <task_name> <setting> <gpu_id> [--key value ...]" >&2
    echo "   or: bash policy/sla/eval.sh <task_name> <setting> <train_config> <model_name> <gpu_id> [--key value ...]" >&2
    exit 1
fi
if [[ -z "$TASK_NAME" || -z "$SETTING" ]]; then
    echo "Error: task_name and setting are required" >&2
    exit 1
fi
EXTRA_ARGS=("$@")

export CUDA_VISIBLE_DEVICES="$GPU_ID"

echo "========================================="
echo "  SLA Policy Evaluation"
echo "  Task:       $TASK_NAME ($SETTING)"
echo "  GPU:        $GPU_ID"
echo "========================================="

if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
    echo "Error: cannot find Python command: $PYTHON_BIN" >&2
    exit 1
fi

if [[ -d "$EMBODICHAIN_ROOT" ]]; then
    export PYTHONPATH="$EMBODICHAIN_ROOT${PYTHONPATH:+:$PYTHONPATH}"
fi
cd "$REPO_ROOT" # move to RoboSynChallenge root

PYTHONWARNINGS=ignore::UserWarning \
EMBODICHAIN_SIM_EXIT_PROCESS=0 \
"$PYTHON_BIN" scripts/eval_policy.py \
    --config policy/$POLICY_NAME/deploy_policy.yml \
    --overrides \
    --task_name "$TASK_NAME" \
    --setting "$SETTING" \
    --model_name "$MODEL_NAME" \
    "${EXTRA_ARGS[@]}"
