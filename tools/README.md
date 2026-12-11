# Working scripts

Scripts we used around the pipeline that never lived in the main code tree. They are published as they were used:
paths and dataset locations are passed by argument or environment variable, and some comments are in Chinese.

| Folder | Script | What it does |
|---|---|---|
| `select900/` | `select900.py`, `run_select900.sh` | Pick the 900 training episodes of a task from the merged collection: drop episodes with corrective motions, score the rest (longest pause, episode length, clearance margin, planning retries) and keep about 100 per placement cell |
| `distribution/` | `plot_table.py`, `plot_dist.py` | Plot where the objects were placed in a collected dataset, per nine-cell grid |
| `range/` | `principle_region.py`, `regular_region.py`, `draw_range_tablestyle.py` | Build and draw an object's placement range from the real-demo positions, the official simulation range and the reachable area |
| `motion_audit/` | `audit_lib.py` | Compare the simulated expert with the real demos phase by phase (joint paths, wrist rotation, timing) |
| `upload/` | `ms_uploader2.py`, `prune_uploaded.py` | Upload collected batches to a ModelScope dataset in one commit and delete local copies that were verified |

The merge-and-check pipeline (download, merge, pre-check, convert, self-check) ran on a training server and is not
included here; `scripts/convert_sim_to_qpos14.py` in the repository root is the conversion step it used.
