# Source this file from anywhere:  source <repo>/scripts/activate.sh [sim|pi05|sla]
#   sim  (default) activates the simulation / data-collection venv  <repo>/.venv
#   pi05           activates the pi0.5 training venv                 <repo>/RoboSynChallenge/policy/pi05/.venv
#   sla            activates the SLA training venv                   <repo>/RoboSynChallenge/policy/sla/.venv
#                  (run SLA scripts from RoboSynChallenge/policy/sla: its configs use paths relative to it)
# Everything (Python, uv, venvs, caches, EmbodiChain assets, datasets, weights) lives inside the repository.
ROBOSYN_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export ROBOSYN_ROOT
export ROBOSYN_DATASET_ROOT="${ROBOSYN_DATASET_ROOT:-$ROBOSYN_ROOT/datasets}"
export HF_LEROBOT_HOME="$ROBOSYN_DATASET_ROOT"
export EMBODICHAIN_DATA_ROOT="$ROBOSYN_ROOT/d"
export EMBODICHAIN_DATASET_ROOT="$ROBOSYN_ROOT/outputs/embodichain_datasets"
export OPENPI_DATA_HOME="${OPENPI_DATA_HOME:-$ROBOSYN_ROOT/.cache/openpi}"
export TMPDIR="$ROBOSYN_ROOT/.cache/tmp" TMP="$ROBOSYN_ROOT/.cache/tmp" TEMP="$ROBOSYN_ROOT/.cache/tmp"
export XDG_CACHE_HOME="$ROBOSYN_ROOT/.cache/xdg"
export HF_HOME="$ROBOSYN_ROOT/.cache/huggingface"
export TORCH_HOME="$ROBOSYN_ROOT/.cache/torch"
export MODELSCOPE_CACHE="$ROBOSYN_ROOT/.cache/modelscope"
export MODELSCOPE_CREDENTIALS_PATH="$ROBOSYN_ROOT/.cache/modelscope_credentials"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$ROBOSYN_ROOT/.cache/uv}"
export UV_PYTHON_INSTALL_DIR="$ROBOSYN_ROOT/.tools/python"
export UV_TOOL_DIR="$ROBOSYN_ROOT/.tools/uv-tools"
export UV_LINK_MODE=copy
# User-space system libraries (libGLU, libusb, ...) that setup.sh unpacks when the host lacks them.
export LD_LIBRARY_PATH="$ROBOSYN_ROOT/.tools/sysroot/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PATH="$ROBOSYN_ROOT/.tools/bin:$ROBOSYN_ROOT/.tools/uv-package/bin:$PATH"
# Vulkan ICD written by setup.sh only when the host has none (e.g. some containers).
if [ -f "$ROBOSYN_ROOT/.tools/vulkan/icd.d/nvidia_icd.json" ]; then
  export VK_ICD_FILENAMES="$ROBOSYN_ROOT/.tools/vulkan/icd.d/nvidia_icd.json"
fi
mkdir -p "$ROBOSYN_DATASET_ROOT" "$TMPDIR" "$XDG_CACHE_HOME" "$HF_HOME" "$TORCH_HOME" "$EMBODICHAIN_DATA_ROOT"
case "${1:-sim}" in
  pi05|sla)
    [ -f "$ROBOSYN_ROOT/RoboSynChallenge/policy/$1/.venv/bin/activate" ] && source "$ROBOSYN_ROOT/RoboSynChallenge/policy/$1/.venv/bin/activate"
    # FFmpeg for torchcodec (LeRobot's video decoder), installed by setup.sh when the host has none. Appended last,
    # so the libraries of this conda prefix never shadow the system's or the venv's own copies.
    if [ -d "$ROBOSYN_ROOT/.tools/ffmpeg/lib" ]; then
      case ":$LD_LIBRARY_PATH:" in *":$ROBOSYN_ROOT/.tools/ffmpeg/lib:"*) ;;
        *) export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:+$LD_LIBRARY_PATH:}$ROBOSYN_ROOT/.tools/ffmpeg/lib" ;; esac
      # SLA venv: preload these libraries at Python start-up (scripts/setup/robosyn_ffmpeg_preload.py).
      if [ "$1" = sla ]; then export ROBOSYN_FFMPEG_LIB="$ROBOSYN_ROOT/.tools/ffmpeg/lib"; fi
    fi ;;
  *)    [ -f "$ROBOSYN_ROOT/.venv/bin/activate" ] && source "$ROBOSYN_ROOT/.venv/bin/activate" ;;
esac
# Prevent large crash dumps from filling shared disks.
ulimit -c 0
