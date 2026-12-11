# SLA-TriMix

**Real-Guided Synthetic Data Generation and Three-Stage Training for Bimanual Manipulation**

Yinuo Ge\*, Yifan Liu\*, Wei Shan\*, Zepeng Lin\*†, Muyang Li\*, Qichao Zhao\*, Cen Chen‡, Huiping Zhuang‡

MIAA Lab and HCC Lab, South China University of Technology · Tsinghua University
(\* equal contribution, † project lead, ‡ corresponding authors)

Team MIAA-HCC's entry to the [NeurIPS 2026 RoboSynChallenge](https://robosyn-bench.net/). In the official real-robot
finals it succeeded in **106 of 200 trials (53%)** across ten bimanual tasks and placed **3rd (Second Prize)**.

This repository contains the code behind that entry:

- the **data pipeline** that turns the official real demonstrations into simulated training data,
- the **training configurations** of the three-stage schedule (TriMix) on top of SLA,
- on the [`finals`](../../tree/finals) branch, the **inference code** that was evaluated in the finals.

## Overview

The challenge gives each team simulated data that can be generated without limit and only 60 real demonstrations per
task. Our approach has three parts.

**Data: a pipeline from real demos to sim data.** 565 cleaned official demos go in, 9,000 simulated trajectories
(900 per task) come out.

1. *Align.* The simulator is matched to the real robot in control (10 Hz, gripper readings, joint limits), cameras
   (fitted wrist-camera poses), objects (task objects rebuilt from real images) and expert motions (the simulated
   expert replays retargeted real end-effector trajectories).
2. *Expand.* One real demo is retargeted to many object layouts. Each object's range is wider than in the real demos,
   split into nine equal-area cells, and the emptiest cell is always filled first.
3. *Randomize.* Distractors (0-10 per episode), object scale and mass, appearance, tabletop and lighting, and the
   intrinsics and extrinsics of all three cameras.

**Model.** We adopt [SLA](https://github.com/OpenHelix-Team/Spatial-Forcing), a π0.5-based policy whose visual tokens
are aligned with a frozen 3D model (OmniVGGT) during training. SLA is not our method; we use it as released.

**Training: TriMix.** Stage 1 trains on simulation for all ten tasks, Stage 2 on the real demos of all ten tasks
together, Stage 3 fine-tunes each task on its own real demos.

## Finals results

| Task | Successes / Trials |
|---|---|
| Click Bell | 17 / 20 |
| Drawer Open & Place | 12 / 20 |
| Handle Basket | 18 / 20 |
| Item Assembly | 0 / 20 |
| Items Handover | 20 / 20 |
| Manipulate Pipette | 3 / 20 |
| Mixer Operating | 9 / 20 |
| Sample Loading | 7 / 20 |
| Table Rearrangement | 17 / 20 |
| Water Pouring | 3 / 20 |
| **Overall** | **106 / 200 (53%)** |

## Repository layout

The repository is a fork of two upstream projects, imported with `git subtree`, plus our changes.

| Path | What it is |
|---|---|
| `RoboSynChallenge/` | Fork of [EDEM-AI/RoboSynChallenge](https://github.com/EDEM-AI/RoboSynChallenge) (official challenge code) |
| `EmbodiChain/` | [DexForce/EmbodiChain](https://github.com/DexForce/EmbodiChain) simulator, tag `v0.2.4.post1` |
| `setup.sh`, `scripts/activate.sh` | One-command environment setup |
| `scripts/collect.sh` | Multi-process collection of simulated episodes |
| `scripts/convert_sim_to_qpos14.py`, `scripts/convert_real_to_qpos14.py` | Convert simulated / real data to the 14-D joint training format |
| `docs/install.md`, `docs/collect.md` | Installation and data-collection notes (in Chinese) |
| `tools/` | Working scripts around the pipeline: episode selection, placement plots, range building, motion audit, upload |
| `real_robot/` | Deployment on our own Cobot Magic setup: inference servers, ROS 2 deployment node and the lab web UI (notes in Chinese) |

Where our changes live inside `RoboSynChallenge/`:

| Path | Contents |
|---|---|
| `configs/<task>/grid9/` | Collection settings of the ten tasks: aligned assets and cameras, nine-cell placement, randomization |
| `robosynchallenge/tasks/common/demo_replay.py` | Shared module that retargets a real end-effector trajectory to a new layout |
| `robosynchallenge/tasks/<task>/demo_expert.py` | Expert that replays real demos, for eight tasks; `demos/*.npz` are the demo libraries. Items Handover and Manipulate Pipette use scripted experts tuned against the real demos |
| `robosynchallenge/tasks/<task>/` | Placement events, success checks and visibility checks |
| `assets/` | Task objects rebuilt to match the real ones (bell, pipette, tubes, bottles, drawer handle, ...) |
| `policy/sla/` | SLA code with our training configs in `src/openpi/external_config/train_robosynchallenge*.py` |
| `policy/pi05/` | π0.5 baseline configuration |

## Getting started

```bash
bash setup.sh sim assets pi05 verify --gpu 0        # see docs/install.md for the options
source scripts/activate.sh

# collect 900 simulated episodes of one task with the nine-cell placement
bash scripts/collect.sh start click_bell grid9 /path/to/run_dir --gpus "0" --per-gpu 2
bash scripts/collect.sh status /path/to/run_dir

# convert to the training format
python scripts/convert_sim_to_qpos14.py --help
```

Training uses the SLA entry points under `RoboSynChallenge/policy/sla/scripts/` with these configurations:

| Stage | Config name | Data |
|---|---|---|
| 1 | `sla_robosynchallenge_sim10` | simulation, ten tasks |
| 2 | `sla_robosynchallenge_real10` | official real demos, ten tasks |
| 3 | `sla_robosynchallenge_real_<task>` | official real demos, one task |

The checkpoints evaluated in the finals are at
[innovationasuna/robosynchallenge-final-checkpoint](https://huggingface.co/innovationasuna/robosynchallenge-final-checkpoint).

## What is not in this repository

- **Real demonstrations.** Download them from the organizers:
  [huggingface.co/RoboSynChallenge](https://huggingface.co/RoboSynChallenge). The files under
  `robosynchallenge/tasks/<task>/demos/` hold joint trajectories extracted from those demos for the replay experts.
- **The 9,000 simulated trajectories.** They can be regenerated with `scripts/collect.sh`.

Simulator resources, the π0.5 and SLA base weights and the distractor library are not stored in git. `setup.sh`
downloads them from the public ModelScope repository
[Innovationasuna/robosyn-resources](https://www.modelscope.cn/models/Innovationasuna/robosyn-resources)
(`bash setup.sh distractors` for the 578 distractor objects, which come from RoboTwin and EmbodiedSmith). These files
belong to their original projects and keep their original licenses.

## Citation

```bibtex
@techreport{ge2026slatrimix,
  title  = {SLA-TriMix: A RoboSynChallenge Technical Report},
  author = {Ge, Yinuo and Liu, Yifan and Shan, Wei and Lin, Zepeng and Li, Muyang and Zhao, Qichao and Chen, Cen and Zhuang, Huiping},
  year   = {2026},
  note   = {NeurIPS 2026 RoboSynChallenge, 3rd place}
}
```

## Acknowledgments and license

This work builds on [RoboSynChallenge](https://github.com/EDEM-AI/RoboSynChallenge),
[EmbodiChain](https://github.com/DexForce/EmbodiChain), [openpi](https://github.com/Physical-Intelligence/openpi),
[SLA / Spatial-Forcing](https://github.com/OpenHelix-Team/Spatial-Forcing), OmniVGGT, RoboTwin and EmbodiedSmith. We
thank the organizers of the challenge.

Our changes are released under the Apache License 2.0, the license of the upstream projects. Each upstream directory
keeps its own `LICENSE` file; third-party code under `policy/*/third_party/` keeps its original license.
