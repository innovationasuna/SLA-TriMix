#!/usr/bin/env bash
# H200, as robosyn: select900.py for the tasks taken into stage 1, then switch each dataset to s900.
# Usage: bash run_select900.sh [task ...]   (default: the 8 tasks taken in on 11-14 02:00)
set -uo pipefail
R=${ROBOSYN_ROOT:?set ROBOSYN_ROOT to the repository root}; S=$R/outputs/multitask_prep/scripts; PY=$R/RoboSynChallenge/policy/pi05/.venv/bin/python
declare -A W=( [table_rearrangement]=sim_finalize/table_rearrangement_grid9_batch998 [click_bell]=sim_finalize2/click_bell_grid9_batch999
  [manipulate_pipette]=sim_finalize2/manipulate_pipette_grid9_batch999 [handle_basket]=sim_finalize/handle_basket_grid9_batch999
  [sample_loading]=sim_finalize2/sample_loading_grid9_batch999 [mixer_operating]=sim_finalize2/mixer_operating_grid9_batch999
  [item_assembly]=sim_finalize/item_assembly_grid9_batch999 [drawer_open_place]=sim_finalize/drawer_open_place_grid9_batch999
  [items_handover]=sim_finalize2/items_handover_grid9_batch02 )
declare -A N=( [table_rearrangement]=grid9_batch998_qpos14 [items_handover]=grid9_batch02_qpos14 )
TASKS=("$@"); [ ${#TASKS[@]} -gt 0 ] || TASKS=(table_rearrangement click_bell manipulate_pipette handle_basket sample_loading mixer_operating item_assembly drawer_open_place)
cd $R/RoboSynChallenge/policy/pi05
for t in "${TASKS[@]}"; do
    D=$R/datasets/sim/$t/${N[$t]:-grid9_batch999_qpos14}
    BASE=(); [ "$t" = item_assembly ] && BASE=(--base $D/meta/train_frames.still.json)
    taskset -c 48-95 $PY $S/select900.py $t $D $R/outputs/${W[$t]}/merged/episodes_meta.jsonl "${BASE[@]}" || { echo "FAILED $t"; continue; }
    bash $S/set_train_frames.sh $D s900 >/dev/null
    python3 - $D/meta/selected900.json <<'PY'
import json, sys, statistics as s
d = json.load(open(sys.argv[1])); e = [d['episodes'][str(i)] for i in d['selected']]
cl = [v['clearance_mm'] for v in e if v['clearance_mm'] is not None]
print('   selected: clearance mm min/median', (round(min(cl), 1), round(s.median(cl), 1)) if cl else None,
      '| mid_still median/max', s.median(v['mid_still'] for v in e), max(v['mid_still'] for v in e),
      '| plan retries', sum(v['plan_retry'] for v in e))
PY
done
echo RUN_SELECT900_DONE
