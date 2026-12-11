#!/usr/bin/env bash
# One-step environment setup for this repository: simulation data collection + pi0.5 / SLA training.
# Everything is installed inside the repository (uv, Python, venvs, caches, assets, weights); nothing is
# written to the home directory or the system. Re-running is safe: finished steps are skipped.
#
# Usage: bash setup.sh [PART ...] [OPTIONS]
#   PARTS (default: sim assets pi05 verify)
#     sim          uv + Python 3.11 + simulation venv (.venv): EmbodiChain, RoboSynChallenge, dexsim, torch
#     assets       EmbodiChain assets used by the 10 tasks (d/), checked by md5
#     distractors  distractor asset library (asset_libs/distractor_lib)
#     pi05         pi0.5 venv (RoboSynChallenge/policy/pi05/.venv) for training and sim evaluation, versions from
#                  its uv.lock; dexsim follows the simulation venv
#     pi05-weights pi05_base checkpoint (~12 GB) into $OPENPI_DATA_HOME
#     sla          SLA venv (RoboSynChallenge/policy/sla/.venv), versions from its uv.lock
#     sla-weights  SLA_base, OmniVGGT and DINOv2 weights (~19 GB) into RoboSynChallenge/policy/sla/checkpoints
#     verify       import checks; with --gpu also a 1-episode click_bell collection smoke test
#   OPTIONS
#     --mirror cn|none        package mirrors (default cn: Aliyun PyPI, npmmirror Python builds, Tsinghua
#                             conda-forge); set UV_INDEX_URL to use another PyPI mirror
#     --assets-from SRC       auto (default) | modelscope | hf | <dir or .tar made by `resources.py pack-embodichain`>
#     --distractors-from SRC  modelscope (default) | <dir or .tar>
#     --weights-from SRC      auto (default) | modelscope | gcs (pi05-weights) or hf (sla-weights; through hf-mirror.com
#                             unless HF_ENDPOINT is set)
#     --ms-repo NS/NAME       private ModelScope repo with the resources (default Innovationasuna/robosyn-resources,
#                             or env ROBOSYN_MS_REPO; empty = use hf-mirror / GCS instead). Needs a token in
#                             MODELSCOPE_API_TOKEN or ~/.config/robosyn/modelscope_token; without one, `auto`
#                             sources use hf-mirror / GCS and the distractor library cannot be downloaded
#     --gpu N                 GPU index for the smoke test
# After setup:  source scripts/activate.sh        (simulation / collection)
#               source scripts/activate.sh pi05   (pi0.5 training; sim evaluation with policy/pi05/eval.sh)
#               source scripts/activate.sh sla    (SLA training)
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
UV_VERSION=0.8.17
PY_VERSION=3.11.12
OPEN3DV_INDEX=http://pyp.open3dv.site:2345/simple/
# FFmpeg for torchcodec (pi0.5 data loading), from conda-forge through micromamba
MICROMAMBA_VERSION=2.9.0
MICROMAMBA_SHA256=8761c382127e6363bd9e0a2451aa3ef90d071a79133f736e2f759a3bf13040dd
FFMPEG_SPEC="ffmpeg=7.1.1=lgpl_hdf6edfb_811"

PARTS=(); MIRROR=cn; ASSETS_FROM=auto; DISTRACTORS_FROM=modelscope; WEIGHTS_FROM=auto; GPU=""
MS_REPO=${ROBOSYN_MS_REPO:-Innovationasuna/robosyn-resources}
while [ $# -gt 0 ]; do
  case "$1" in
    sim|assets|distractors|pi05|pi05-weights|sla|sla-weights|verify) PARTS+=("$1") ;;
    --mirror) MIRROR=$2; shift ;;
    --assets-from) ASSETS_FROM=$2; shift ;;
    --distractors-from) DISTRACTORS_FROM=$2; shift ;;
    --weights-from) WEIGHTS_FROM=$2; shift ;;
    --ms-repo) MS_REPO=$2; shift ;;
    --gpu) GPU=$2; shift ;;
    -h|--help) sed -n '2,28p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
  shift
done
[ ${#PARTS[@]} -eq 0 ] && PARTS=(sim assets pi05 verify)
want() { local p; for p in "${PARTS[@]}"; do [ "$p" = "$1" ] && return 0; done; return 1; }
export ROBOSYN_MS_REPO=$MS_REPO

activate() { set +u; source "$ROOT/scripts/activate.sh"; set -u; }
activate
mkdir -p "$ROOT/.cache/setup_logs"
LOG="$ROOT/.cache/setup_logs/setup_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1
step() { echo; echo "==== [$(date +%T)] $*"; }
echo "setup.sh parts: ${PARTS[*]}  mirror=$MIRROR  log=$LOG"

CONDA_FORGE=https://conda.anaconda.org/conda-forge
if [ "$MIRROR" = cn ]; then
  export UV_INDEX_URL=${UV_INDEX_URL:-https://mirrors.aliyun.com/pypi/simple/}
  export UV_PYTHON_INSTALL_MIRROR=${UV_PYTHON_INSTALL_MIRROR:-https://registry.npmmirror.com/-/binary/python-build-standalone}
  CONDA_FORGE=https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
fi
export UV_HTTP_TIMEOUT=${UV_HTTP_TIMEOUT:-300} UV_HTTP_RETRIES=${UV_HTTP_RETRIES:-8}
PIP_ARGS=(--index-strategy unsafe-best-match --extra-index-url "$OPEN3DV_INDEX" --allow-insecure-host pyp.open3dv.site)

need_uv() {
  if [ -x "$ROOT/.tools/uv-package/bin/uv" ]; then UV="$ROOT/.tools/uv-package/bin/uv"; return; fi
  step "uv $UV_VERSION -> .tools/uv-package/bin"
  command -v python3 >/dev/null || { echo "python3 is required to bootstrap uv" >&2; exit 1; }
  python3 "$ROOT/scripts/setup/get_uv.py" "$ROOT/.tools/uv-package/bin" "$UV_VERSION"
  UV="$ROOT/.tools/uv-package/bin/uv"
}
need_python() {
  need_uv
  if ! "$UV" python find "$PY_VERSION" >/dev/null 2>&1; then
    step "Python $PY_VERSION -> .tools/python"
    "$UV" python install "$PY_VERSION"
  fi
}
venv() {  # venv <dir>
  [ -x "$1/bin/python" ] || "$UV" venv --python "$PY_VERSION" "$1"
}
msvenv() {  # small separate venv with the ModelScope SDK and google-crc32c, used to fetch resources
  need_python
  if [ ! -x "$ROOT/.tools/msvenv/bin/python" ] || ! "$ROOT/.tools/msvenv/bin/python" -c "import modelscope, google_crc32c" 2>/dev/null; then
    step "ModelScope SDK -> .tools/msvenv"
    venv "$ROOT/.tools/msvenv"
    "$UV" pip install --python "$ROOT/.tools/msvenv/bin/python" modelscope google-crc32c
  fi
  PYRES="$ROOT/.tools/msvenv/bin/python"
}
res_python() {  # resources.py runs in the small tool venv (ModelScope SDK + google-crc32c)
  msvenv
}
locked_requirements() {  # locked_requirements <project dir> <requirements file>
  # Same versions as `uv sync --frozen`, but installed through the configured mirror (uv sync would use the
  # pypi.org URLs recorded in the lock). GitHub dependencies (lerobot) are downloaded as source archives of the
  # locked commit from codeload.github.com (uv cannot install from a codeload URL directly: no file extension).
  local req=$2 url repo sha tgz top
  (cd "$1" && "$UV" export --frozen --no-hashes --no-emit-project --no-emit-workspace --no-emit-local -o "$req" >/dev/null)
  mkdir -p "$ROOT/.cache/src"
  for url in $(grep -oE 'git\+https://github\.com/[^@ ]+@[0-9a-f]{40}' "$req" | sort -u); do
    repo=${url#git+https://github.com/}; sha=${repo##*@}; repo=${repo%@*}; repo=${repo%.git}
    tgz="$ROOT/.cache/src/${repo##*/}-$sha.tar.gz"
    if ! tar -tzf "$tgz" >/dev/null 2>&1; then
      echo "downloading $repo@$sha"
      curl -fL --retry 5 --connect-timeout 30 -o "$tgz.part" "https://codeload.github.com/$repo/tar.gz/$sha"
      top=$(tar -tzf "$tgz.part" | awk 'NR==1')  # awk reads the whole list (no SIGPIPE under pipefail)
      case "$top" in *-"$sha"/*) ;; *) echo "unexpected archive for $repo@$sha: $top" >&2; exit 1 ;; esac
      mv "$tgz.part" "$tgz"
    fi
    sed "s|$url|file://$tgz|" "$req" > "$req.tmp" && mv "$req.tmp" "$req"  # not sed -i: it fails on some NFS mounts
  done
}
ffmpeg_for_torchcodec() {  # ffmpeg_for_torchcodec <activate.sh mode>
  # torchcodec, LeRobot's default video decoder, needs FFmpeg 4-7 shared libraries. Without them on the host,
  # FFmpeg is installed from conda-forge into .tools/ffmpeg (activate.sh pi05/sla add its lib directory).
  if ! (set +u; source "$ROOT/scripts/activate.sh" "$1"; python -c "import torchcodec.decoders") >/dev/null 2>&1; then
    step "FFmpeg for torchcodec ($FFMPEG_SPEC from conda-forge) -> .tools/ffmpeg"
    local MM="$ROOT/.tools/micromamba/bin/micromamba" PKG
    if [ ! -x "$MM" ]; then
      PKG="$ROOT/.cache/micromamba-$MICROMAMBA_VERSION-0.tar.bz2"
      curl -fL --retry 5 --connect-timeout 30 -o "$PKG" "$CONDA_FORGE/linux-64/micromamba-$MICROMAMBA_VERSION-0.tar.bz2"
      echo "$MICROMAMBA_SHA256  $PKG" | sha256sum -c -
      mkdir -p "$ROOT/.tools/micromamba" && tar -xjf "$PKG" -C "$ROOT/.tools/micromamba" bin/micromamba
    fi
    # This conda-forge build requires the __cuda>=12.8 virtual package although torchcodec only uses it on the CPU,
    # so pin the virtual package: hosts with an older driver (or one micromamba fails to detect) cannot solve otherwise.
    CONDA_OVERRIDE_CUDA=${CONDA_OVERRIDE_CUDA:-12.8} MAMBA_ROOT_PREFIX="$ROOT/.cache/mamba" \
      "$MM" create -y -p "$ROOT/.tools/ffmpeg" --override-channels -c "$CONDA_FORGE" "$FFMPEG_SPEC" \
      || { echo "FFmpeg install failed (see the micromamba output above)" >&2; exit 1; }
  fi
}

if want sim; then
  need_python
  step "simulation venv (.venv), pinned versions from scripts/setup/requirements-sim.txt"
  venv "$ROOT/.venv"
  "$UV" pip install --python "$ROOT/.venv/bin/python" --no-deps -r "$ROOT/scripts/setup/requirements-sim.txt" "${PIP_ARGS[@]}"
  "$UV" pip install --python "$ROOT/.venv/bin/python" --no-deps -e "$ROOT/EmbodiChain" -e "$ROOT/RoboSynChallenge"
  step "system libraries (user space if missing)"
  DEXSIM_DIR=$("$ROOT/.venv/bin/python" -c "import importlib.util,os;print(os.path.dirname(importlib.util.find_spec('dexsim').origin))")
  "$ROOT/.venv/bin/python" "$ROOT/scripts/setup/syslibs.py" "$ROOT" "$DEXSIM_DIR"
  activate
  # Newer kernels/glibc refuse libraries that request an executable stack (seen with kernel 7.0 / glibc 2.43).
  if ! out=$("$ROOT/.venv/bin/python" -c "import dexsim" 2>&1); then
    if echo "$out" | grep -qi "executable stack"; then
      step "clearing the executable-stack flag of dexsim libraries"
      LIB=$("$ROOT/.venv/bin/python" -c "import importlib.util,os;print(os.path.join(os.path.dirname(importlib.util.find_spec('dexsim').origin),'lib'))")
      PATCHELF=$(command -v patchelf || true)
      if [ -z "$PATCHELF" ]; then "$UV" pip install --python "$ROOT/.venv/bin/python" patchelf; PATCHELF="$ROOT/.venv/bin/patchelf"; fi
      for so in "$LIB"/*.so*; do "$PATCHELF" --clear-execstack "$so" 2>/dev/null || true; done
      "$ROOT/.venv/bin/python" -c "import dexsim"
    else
      echo "$out" >&2; exit 1
    fi
  fi
fi

if want assets; then
  step "EmbodiChain assets -> d/ (source: $ASSETS_FROM)"
  res_python "$ASSETS_FROM"
  "$PYRES" "$ROOT/scripts/setup/resources.py" embodichain --root "$EMBODICHAIN_DATA_ROOT" --source "$ASSETS_FROM"
fi

if want distractors; then
  step "distractor library -> asset_libs/distractor_lib (source: $DISTRACTORS_FROM)"
  res_python "$DISTRACTORS_FROM"
  "$PYRES" "$ROOT/scripts/setup/resources.py" distractors --dest "$ROOT/asset_libs/distractor_lib" --source "$DISTRACTORS_FROM"
fi

if want pi05; then
  need_python
  Q="$ROOT/RoboSynChallenge/policy/pi05"
  step "pi0.5 venv ($Q/.venv), versions from its uv.lock"
  REQ="$ROOT/.cache/pi05_requirements.txt"
  locked_requirements "$Q" "$REQ"
  venv "$Q/.venv"
  "$UV" pip install --python "$Q/.venv/bin/python" --no-deps -r "$REQ" "${PIP_ARGS[@]}"
  "$UV" pip install --python "$Q/.venv/bin/python" --no-deps -e "$Q" -e "$Q/packages/openpi-client" -e "$ROOT/EmbodiChain" -e "$ROOT/RoboSynChallenge"
  # Sim evaluation (policy/pi05/eval.sh) runs the simulator inside this venv. The uv.lock pins an older dexsim
  # that the current EmbodiChain cannot import, so use the version of the simulation venv.
  DEXSIM_REQ=$(grep -E '^dexsim-engine==' "$ROOT/scripts/setup/requirements-sim.txt")
  "$UV" pip install --python "$Q/.venv/bin/python" --no-deps "$DEXSIM_REQ" "${PIP_ARGS[@]}"
  if ! out=$(set +u; source "$ROOT/scripts/activate.sh" pi05; python -c "import dexsim" 2>&1); then
    if echo "$out" | grep -qi "executable stack"; then
      step "clearing the executable-stack flag of dexsim libraries (pi0.5 venv)"
      LIB=$("$Q/.venv/bin/python" -c "import importlib.util,os;print(os.path.join(os.path.dirname(importlib.util.find_spec('dexsim').origin),'lib'))")
      PATCHELF=$(command -v patchelf || true)
      if [ -z "$PATCHELF" ]; then "$UV" pip install --python "$Q/.venv/bin/python" patchelf; PATCHELF="$Q/.venv/bin/patchelf"; fi
      for so in "$LIB"/*.so*; do "$PATCHELF" --clear-execstack "$so" 2>/dev/null || true; done
    else
      echo "$out" >&2; exit 1
    fi
  fi
  # openpi's PyTorch path patches transformers (official step in docs/tutorials/policy/pi05.md).
  TF=$("$Q/.venv/bin/python" -c "import transformers,os;print(os.path.dirname(transformers.__file__))")
  cp -r "$Q/src/openpi/models_pytorch/transformers_replace/"* "$TF/"
  ffmpeg_for_torchcodec pi05
fi

if want pi05-weights; then
  step "pi05_base checkpoint -> $OPENPI_DATA_HOME/openpi-assets/checkpoints/pi05_base (source: $WEIGHTS_FROM)"
  res_python "$WEIGHTS_FROM"
  "$PYRES" "$ROOT/scripts/setup/resources.py" pi05-base --dest "$OPENPI_DATA_HOME/openpi-assets/checkpoints/pi05_base" --source "$WEIGHTS_FROM"
fi

if want sla; then
  need_python
  Q="$ROOT/RoboSynChallenge/policy/sla"
  step "SLA venv ($Q/.venv), versions from its uv.lock"
  REQ="$ROOT/.cache/sla_requirements.txt"
  locked_requirements "$Q" "$REQ"
  venv "$Q/.venv"
  "$UV" pip install --python "$Q/.venv/bin/python" --no-deps -r "$REQ" "${PIP_ARGS[@]}"
  # As upstream `uv pip install -e .` (src/ is on the path, so vggt and omnivggt import from there too).
  "$UV" pip install --python "$Q/.venv/bin/python" --no-deps -e "$Q" -e "$Q/packages/openpi-client"
  # Start-up hook that preloads .tools/ffmpeg when activate.sh sla points to it (see robosyn_ffmpeg_preload.py).
  SP=$("$Q/.venv/bin/python" -c "import sysconfig;print(sysconfig.get_paths()['purelib'])")
  cp "$ROOT/scripts/setup/robosyn_ffmpeg_preload.py" "$SP/"
  echo "import robosyn_ffmpeg_preload" > "$SP/robosyn_ffmpeg_preload.pth"
  ffmpeg_for_torchcodec sla
fi

if want sla-weights; then
  step "SLA weights -> RoboSynChallenge/policy/sla/checkpoints (source: $WEIGHTS_FROM)"
  res_python "$WEIGHTS_FROM"
  SRC=$WEIGHTS_FROM; [ "$SRC" = gcs ] && SRC=hf  # the SLA weights are on Hugging Face, not GCS
  "$PYRES" "$ROOT/scripts/setup/resources.py" sla-weights --dest "$ROOT/RoboSynChallenge/policy/sla/checkpoints" \
    --source "$SRC" --openpi-data-home "$OPENPI_DATA_HOME"
fi

if want verify; then
  step "verify"
  if [ -x "$ROOT/.venv/bin/python" ]; then
    "$ROOT/.venv/bin/python" -c "import torch, dexsim, embodichain, robosynchallenge; print('sim: torch', torch.__version__, 'cuda', torch.cuda.is_available(), '| dexsim', dexsim.__version__, '| embodichain', embodichain.__version__)"
  fi
  if [ -x "$ROOT/RoboSynChallenge/policy/pi05/.venv/bin/python" ]; then
    (set +u; source "$ROOT/scripts/activate.sh" pi05
     python -c "import jax, torch, openpi, lerobot, torchcodec.decoders; print('pi05: jax', jax.__version__, jax.devices(), '| torch', torch.__version__, '| torchcodec ok')"
     # sim evaluation: simulator and policy in one process
     cd "$ROOT/RoboSynChallenge" && PYTHONPATH="$ROOT/RoboSynChallenge:$ROOT/RoboSynChallenge/policy:$ROOT/RoboSynChallenge/policy/pi05/src:$ROOT/EmbodiChain" \
       python -c "import dexsim, embodichain, robosynchallenge, openpi, imageio_ffmpeg; print('pi05 sim eval: dexsim', dexsim.__version__, '| eval video ffmpeg', imageio_ffmpeg.get_ffmpeg_exe())")
  fi
  if [ -x "$ROOT/RoboSynChallenge/policy/sla/.venv/bin/python" ]; then
    (set +u; source "$ROOT/scripts/activate.sh" sla; cd "$ROOT/RoboSynChallenge/policy/sla"
     python -c "import jax, torch, openpi, omnivggt, lerobot, torchcodec.decoders; from openpi.training import config; config.get_config('sla_base_robosynchallenge_full'); print('sla: jax', jax.__version__, jax.devices(), '| torch', torch.__version__, '| torchcodec ok | config ok')")
  fi
  if [ -n "$GPU" ] && [ -x "$ROOT/.venv/bin/python" ]; then
    step "smoke test: click_bell clear, 1 episode, GPU $GPU, no dataset saved"
    (cd "$ROOT/RoboSynChallenge" && "$ROOT/.venv/bin/python" -m scripts.run_env \
      --gym_config configs/click_bell/clear/gym_config.json --action_config configs/click_bell/action_config.json \
      --num_envs 1 --max_episodes 1 --headless --gpu_id "$GPU" --filter_dataset_saving)
  fi
fi
step "done. log: $LOG"
