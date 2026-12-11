#!/usr/bin/env bash
# Collect simulation episodes of one task setting with several worker processes.
#
#   bash scripts/collect.sh start  <task> <config> <run_dir> [options]
#   bash scripts/collect.sh status <run_dir>        # saved episodes, speed, estimated finish time
#   bash scripts/collect.sh stop   <run_dir>          # workers finish their current batch, then exit
#
#   <task> <config>   a folder RoboSynChallenge/configs/<task>/<config>/ (gym_config.json, action_config.json),
#                     e.g. click_bell grid9, table_rearrangement grid9, mixer_operating grid9
#   <run_dir>         output folder of this machine; reuse the same folder to continue a run
#   --host NAME       short unique name of this machine, part of every batch id (default: hostname)
#   --gpus "0 1"      GPU indices to use (default: 0)
#   --per-gpu N       worker processes per GPU (default: 2)
#   --cores N         CPU cores pinned per worker, 0 = no pinning (default: 8; collection is CPU-bound)
#   --core-start K    first core of the first worker (default: 0)
#   --batch N         episodes per batch (default: 20)
#   --quota N         stop when this run_dir holds N saved episodes (default: 900)
#
# The renderer is fixed to hybrid (env RENDERER overrides): the default "auto" picks fast-rt on datacenter GPUs
# (A100/A800, H100/H200, ...), where the wrist cameras render black and frames differ from the consumer-GPU data.
#
# Every batch is one run_env process with its own seed, its own LeRobot dataset <run_dir>/batches/<id>/data and its
# own placement ledger <run_dir>/ledger/<id>.jsonl; the 3x3 placement grids are balanced over all ledgers of the
# run_dir. A batch gets an empty file _READY, and only such batches count, when its parquet files are all readable,
# the saved rows of its ledger equal the episodes in its dataset and its run.log has no "Failed to save episode"
# (some experts log an episode as saved before it is written, so a failed write would leave an extra ledger row).
# Batches refused for the last two reasons are listed by `status` and logged in run.log and logs/progress.log.
# After every batch the progress line of `status` is also appended to <run_dir>/logs/progress.log.
set -u
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
die() { echo "collect.sh: $*" >&2; exit 1; }
PY=$ROOT/.venv/bin/python  # the simulation venv; system python3 may be missing

saved_total() {  # saved episodes of the finished batches of a run_dir
  "$PY" - "$1" <<'PY'
import glob, json, sys
print(sum(json.load(open(f)).get("episodes", 0) for f in glob.glob(sys.argv[1] + "/batches/*/batch.json")))
PY
}

report() {  # progress and estimated finish time of a run_dir, from its finished batches
  "$PY" - "$1" "$(cat "$1/quota" 2>/dev/null || echo 0)" "$(ls "$1"/batches/*/pid 2>/dev/null | wc -l)" <<'PY'
import glob, json, sys, time
run, quota, running = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
bs = [json.load(open(f)) for f in glob.glob(run + "/batches/*/batch.json")]
eps = sum(b["episodes"] for b in bs)
sec = sum(b["seconds"] for b in bs)  # worker time, failed and empty batches included
msg = f"saved {eps}/{quota} episodes | batches done {len(bs)}, empty {sum(b['episodes'] == 0 and not b.get('refused') for b in bs)} | running workers {running}"
refused = sorted(b["batch"] for b in bs if b.get("refused"))
if refused:
    msg += f" | refused {len(refused)} (ledger or save check): {' '.join(refused[-5:])}"
if eps and sec:
    per_worker = 3600 * eps / sec
    msg += f" | {per_worker:.0f} episodes/hour per worker"
    left = max(0, quota - eps)
    if left == 0:
        msg += " | quota reached"
    elif running:
        hours = left / (per_worker * running)
        msg += (f", {per_worker * running:.0f} in total | about {hours:.1f} h left, done around "
                + time.strftime("%m-%d %H:%M", time.localtime(time.time() + 3600 * hours)))
    else:
        msg += " | no worker running"
else:
    msg += " | no finished batch with data yet, the estimate appears after the first one"
print(time.strftime("%F %T"), msg)
PY
}

worker() {  # worker <task> <config> <run_dir> <host> <wid> <gpu> <cpus|-> <batch>
  local TASK=$1 CFGNAME=$2 RUN=$3 HOST=$4 WID=$5 GPU=$6 CPUS=$7 B=$8
  local CFG=configs/$TASK/$CFGNAME LOG=$RUN/logs/w$WID.log seq=0 empty=0
  cd "$ROOT/RoboSynChallenge" || exit 1
  source "$ROOT/scripts/activate.sh" >/dev/null 2>&1
  while true; do
    [ -f "$RUN/_STOP" ] && { echo "$(date '+%F %T') stop file" >> "$LOG"; break; }
    if [ "$(saved_total "$RUN")" -ge "$(cat "$RUN/quota")" ]; then echo "$(date '+%F %T') quota reached" >> "$LOG"; break; fi
    while [ -d "$RUN/batches/${HOST}_w${WID}_$(printf %04d $seq)" ]; do seq=$((seq + 1)); done
    local ID D SEED RC T0 PRE=()
    ID=${HOST}_w${WID}_$(printf %04d $seq); D=$RUN/batches/$ID; mkdir -p "$D"
    # seed from the run's random salt and the batch id: two machines never repeat each other, even with equal --host
    SEED=$("$PY" -c "import zlib;print(zlib.crc32(b'$(cat "$RUN/salt" 2>/dev/null)$ID') % 2000000000)")
    export DISTRACTOR_LOG=$D/distractors.jsonl
    case $TASK in  # placement ledger of the task's grid event
      click_bell) export CB_LEDGER=$RUN/ledger/$ID.jsonl ;;
      table_rearrangement) export TR_LEDGER=$RUN/ledger/$ID.jsonl ;;
      items_handover) export IH_LEDGER=$RUN/ledger/$ID.jsonl ;;
      manipulate_pipette) export PIP_LEDGER=$RUN/ledger/$ID.jsonl ;;
      handle_basket) export HB_LEDGER=$RUN/ledger/$ID.jsonl ;;
      sample_loading) export SL_LEDGER=$RUN/ledger/$ID.jsonl ;;
      item_assembly) export IA_LEDGER=$RUN/ledger/$ID.jsonl ;;
      drawer_open_place) export DRAWER_LEDGER=$RUN/ledger/$ID.jsonl ;;
      mixer_operating) export MIXER_LEDGER=$RUN/ledger/$ID.jsonl ;;
      water_pouring) export WATER_LEDGER=$RUN/ledger/$ID.jsonl ;;
    esac
    "$PY" - "$CFG/gym_config.json" "$D/gym_config.json" "$D/data" <<'PY'
import json, sys
c = json.load(open(sys.argv[1])); c["env"]["dataset"]["lerobot"]["params"]["save_path"] = sys.argv[3]
json.dump(c, open(sys.argv[2], "w"), indent=1)
PY
    [ "$CPUS" != "-" ] && PRE=(taskset -c "$CPUS")
    echo "$(date '+%F %T') start $ID seed=$SEED gpu=$GPU cpus=$CPUS" >> "$LOG"
    T0=$(date +%s)
    # setsid: the batch gets its own process group, so children that outlive a killed run_env can be ended below
    setsid ${PRE[@]+"${PRE[@]}"} python -u -m scripts.run_env --gym_config "$D/gym_config.json" \
      --action_config "$CFG/action_config.json" --num_envs 1 --headless --max_episodes "$B" --seed "$SEED" \
      --gpu_id "$GPU" --renderer "${RENDERER:-hybrid}" > "$D/run.log" 2>&1 &
    local BPID=$!
    echo "$BPID" > "$D/pid"
    wait $BPID; RC=$?
    local LEFT
    LEFT=$(ps -eo pid=,pgid= | awk -v g="$BPID" '$2 == g {print $1}' | tr '\n' ' ')
    [ -n "${LEFT// /}" ] && { kill -9 $LEFT 2>/dev/null; echo "$(date '+%F %T') $ID: ended leftover processes $LEFT" >> "$LOG"; }
    rm -f "$D/pid"
    "$PY" - "$D" "$ID" "$SEED" "$RC" "$T0" "$HOST" "$GPU" "$TASK" "$CFGNAME" "$(git -C "$ROOT" rev-parse HEAD 2>/dev/null)" \
      "$RUN/ledger/$ID.jsonl" "$RUN/logs/progress.log" <<'PY' >> "$LOG"
import glob, json, os, sys, time
d, bid, seed, rc, t0, host, gpu, task, cfg, commit, ledger, progress = sys.argv[1:13]
infos = glob.glob(d + "/data/*/meta/info.json")
eps = sum(json.load(open(f)).get("total_episodes", 0) for f in infos)
frames = sum(json.load(open(f)).get("total_frames", 0) for f in infos)
corrupt = []
try:  # every parquet must be readable (a killed run_env leaves files without a footer)
    import pyarrow.parquet as pq
    for f in glob.glob(d + "/data/*/**/*.parquet", recursive=True):
        try:
            pq.read_metadata(f)
        except Exception:
            corrupt.append(os.path.relpath(f, d))
except ImportError:
    corrupt.append("pyarrow missing")
if corrupt:
    eps = 0
refused = []  # episodes the ledger calls saved must all be in the dataset, and no episode may have failed to save
if os.path.exists(ledger):
    with open(ledger) as f:
        n_led = sum(1 for line in f if line.strip() and json.loads(line).get("saved"))
    if n_led != eps:
        refused.append(f"ledger saved {n_led} != dataset episodes {eps}")
with open(d + "/run.log", "rb") as f:
    if b"Failed to save episode" in f.read():
        refused.append("run.log has 'Failed to save episode'")
if refused:
    note = time.strftime("%F %T") + f" {bid} refused, no _READY: " + "; ".join(refused)
    for path in (d + "/run.log", progress):
        with open(path, "a") as f:
            f.write(note + "\n")
json.dump({"batch": bid, "host": host, "gpu": gpu, "task": task, "config": cfg, "commit": commit, "seed": int(seed),
           "rc": int(rc), "episodes": 0 if refused else eps, "dataset_episodes": eps, "refused": refused, "frames": frames,
           "datasets": [os.path.relpath(os.path.dirname(os.path.dirname(f)), d) for f in infos],
           "seconds": int(time.time() - int(t0)), "end": time.strftime("%F %T"), "corrupt": corrupt},
          open(d + "/batch.json", "w"), indent=1)
if eps > 0 and not refused:
    open(d + "/_READY", "w").close()
print(time.strftime("%F %T"), "end", bid, "episodes", 0 if refused else eps, "rc", rc, "corrupt", corrupt[:3],
      *(["refused:", "; ".join(refused)] if refused else []))
PY
    report "$RUN" >> "$RUN/logs/progress.log" 2>&1
    # three batches in a row without a saved episode: something is broken (see the batches' run.log), do not loop
    if [ -f "$D/_READY" ]; then empty=0; else empty=$((empty + 1)); fi
    [ "$empty" -ge 3 ] && { echo "$(date '+%F %T') 3 empty batches in a row, worker stops; see $D/run.log" >> "$LOG"; break; }
    seq=$((seq + 1))
  done
}

CMD=${1:-}; shift || true
case $CMD in
  _worker) worker "$@" ;;
  status) report "${1:?run_dir}" ;;
  stop) RUN=${1:?run_dir}; touch "$RUN/_STOP"; echo "stop file written; workers exit after their current batch" ;;
  start)
    TASK=${1:?task}; CFGNAME=${2:?config}; RUN=${3:?run_dir}; shift 3
    HOST=$(hostname -s | tr -c 'A-Za-z0-9\n' '-'); GPUS="0"; P=2; CORES=8; CSTART=0; B=20; QUOTA=900
    while [ $# -gt 0 ]; do
      case $1 in
        --host) HOST=$2 ;; --gpus) GPUS=$2 ;; --per-gpu) P=$2 ;; --cores) CORES=$2 ;; --core-start) CSTART=$2 ;;
        --batch) B=$2 ;; --quota) QUOTA=$2 ;; *) die "unknown option $1" ;;
      esac
      shift 2
    done
    [ -f "$ROOT/RoboSynChallenge/configs/$TASK/$CFGNAME/gym_config.json" ] || die "no config configs/$TASK/$CFGNAME"
    [ -x "$ROOT/.venv/bin/python" ] || die "no simulation venv; run: bash setup.sh sim assets distractors verify"
    mkdir -p "$RUN/batches" "$RUN/ledger" "$RUN/logs"; RUN=$(cd "$RUN" && pwd)
    ls "$RUN"/batches/*/pid >/dev/null 2>&1 && die "this run_dir still has running batches (see status); stop them first"
    rm -f "$RUN/_STOP"; echo "$QUOTA" > "$RUN/quota"
    [ -s "$RUN/salt" ] || od -An -N8 -tx1 /dev/urandom | tr -d ' \n' > "$RUN/salt"
    w=0
    for g in $GPUS; do
      for _ in $(seq 1 "$P"); do
        c=-; [ "$CORES" -gt 0 ] && c=$((CSTART + w * CORES))-$((CSTART + w * CORES + CORES - 1))
        setsid nohup bash "$ROOT/scripts/collect.sh" _worker "$TASK" "$CFGNAME" "$RUN" "$HOST" "$w" "$g" "$c" "$B" \
          > "$RUN/logs/worker_$w.out" 2>&1 < /dev/null &
        echo "worker $w gpu $g cpus $c pid $!" | tee -a "$RUN/logs/launch.log"
        w=$((w + 1)); sleep 15
      done
    done
    echo "started $w workers for $TASK/$CFGNAME, quota $QUOTA, host $HOST; logs in $RUN/logs"
    ;;
  *) sed -n '2,20p' "${BASH_SOURCE[0]}"; exit 1 ;;
esac
