# SLA policy for RoboSynChallenge (team MIAA-HCC)

This directory is our final-round policy: SLA (Spatial-Language-Action, the openpi / JAX pi0.5 model with
[Spatial Forcing](https://github.com/OpenHelix-Team/Spatial-Forcing) alignment, upstream commit `18896e7`) trained
for the ten RoboSynChallenge tasks. Everything we add lives under `policy/sla/`; the rest of the repository is the
official RoboSynChallenge at `45d9b9c4`.

- **Interface**: the standard adapter (`eval.sh`, `deploy_policy.yml`, `deploy_policy.py` with `get_model(usr_args)`,
  `eval(env, model, observation)` and `reset_model(model)`), driven by the official `scripts/eval_policy.py`.
- **Execution**: each `eval()` call executes `exec_steps` actions (10; 25 for click_bell, 15 for drawer_open_place and
  5 for item_assembly) of one inferred chunk of 50 absolute joint targets (14 = left 6 joints + gripper, right 6
  joints + gripper; grippers 0 = closed, 1 = open) with `env.step`, then returns (the first call of an episode
  executes 4 actions fewer); manipulate_pipette and mixer_operating execute only the actions that their step-wise
  corrections can no longer change (at least one). Each chunk is inferred from the observation `eval()` receives.
- **Two processes**: SLA needs its own Python environment (`policy/sla/.venv`), so `get_model()` starts
  `sla_server.py` in it on `127.0.0.1` (same GPU, authenticated local socket, warmed up before the first episode) and
  the adapter in the simulator / robot process is its client. The server stops with the evaluation process.
- **Episodes**: `reset_model()` starts a new episode. If a harness does not call it, a new episode is still detected
  when the environment's step counter goes back (EmbodiChain resets itself on success / timeout) or when the next call
  comes more than `new_episode_gap_s` (30 s) after the previous one; while the harness passes back the observation
  `eval()` returned, nothing is reset. The adapter never cuts an episode itself: episode length is up to the
  environment (in the official simulation, each task's `max_episode_steps` in its gym config; 1000 steps on the real
  robot in the final round).
- **Task names** are matched in lower case without a `Real_` prefix (`Real_click_bell` = `click_bell`).

## Checkpoints (Hugging Face)

`checkpoints.yml` maps every task to its checkpoint (training config + directory in the Hugging Face repository); its
`default` entry serves any task without an entry of its own. The repository has one directory per task.

| Task | Training config | Hugging Face directory |
| --- | --- | --- |
| click_bell | `sla_robosynchallenge_real10` | `click_bell` |
| drawer_open_place | `sla_robosynchallenge_real10` | `drawer_open_place` |
| handle_basket | `sla_robosynchallenge_real10` | `handle_basket` |
| item_assembly | `sla_robosynchallenge_real_item_assembly` | `item_assembly` |
| items_handover | `sla_robosynchallenge_real10` | `items_handover` |
| manipulate_pipette | `sla_robosynchallenge_real_manipulate_pipette` | `manipulate_pipette` |
| mixer_operating | `sla_robosynchallenge_real_mixer_operating` | `mixer_operating` |
| sample_loading | `sla_robosynchallenge_real10` | `sample_loading` |
| table_rearrangement | `sla_robosynchallenge_real10` | `table_rearrangement` |
| water_pouring | evaluated with `policy/pi05`, see `policy/pi05/README.md` | `water_pouring` |

Repository: `innovationasuna/robosynchallenge-final-checkpoint` (revision `main`). An SLA checkpoint directory holds
`params/` (bfloat16 weights, about 5.3 GB) and `assets/sla_robosynchallenge_real10/norm_stats.json` (the normalization
statistics the model was trained with). `sla_robosynchallenge_real10` is one model for all ten tasks;
`sla_robosynchallenge_real_<task>` is that model fine-tuned on the task's own data. Tasks with the same model have
identical directories.

Training data: the official released real-robot data of the ten tasks, after simulation pre-training on ten-task data
we generated with the RoboSynChallenge simulator (`sla_robosynchallenge_sim10`, then `sla_robosynchallenge_real10`,
then the per-task fine-tuning where listed).

## Installation

Requirements: Linux x86_64, NVIDIA GPU with CUDA 12 drivers, Python 3.11, and access to GitHub for `uv sync`
(LeRobot is a git dependency; if Python 3.11 is not installed, uv also downloads python-build-standalone from
GitHub, unless a local 3.11 is given with `UV_PYTHON`). GPU memory: the SLA server reserves `server_mem_fraction`
(default 0.5) of the GPU's memory, about 16 GB on a 32 GB RTX 5090, and uses about 7 GB of it; lower the fraction if
the simulator needs more.

### 1. Simulator environment (official)

Install EmbodiChain v0.2.4.post1 and this repository exactly as in the official
[installation guide](https://edem-ai.github.io/RoboSynChallenge/html/getting_started/installation.html)
(`docs/getting_started/installation.md`), e.g. the Docker image `dexforce/embodichain:ubuntu22.04-cuda12.8` with the
`robosyn` conda environment. The adapter needs nothing beyond it (it uses NumPy, PyTorch, PyYAML and the standard
library). `eval.sh` runs `python` from the active environment, or `$PYTHON_BIN` if set.

### 2. SLA environment (`policy/sla/.venv`)

```bash
cd policy/sla
curl -LsSf https://astral.sh/uv/install.sh | sh     # if uv is not installed
GIT_LFS_SKIP_SMUDGE=1 uv sync --frozen               # versions from uv.lock (JAX 0.5.3 CUDA 12, ...)
.venv/bin/python -c "import jax, openpi; print(jax.devices())"   # should list the GPU
```

`uv sync` fetches LeRobot from GitHub (`GIT_LFS_SKIP_SMUDGE=1` as in upstream openpi). Nothing else is downloaded
at run time: the model loads only the checkpoint above, and the PaliGemma tokenizer that openpi would fetch from
`gs://big_vision` is shipped in `third_party/paligemma/` (Gemma terms, `LICENSE_GEMMA.txt`). The SLA_base, VGGT /
OmniVGGT and DINOv2 weights are used only for training and are not needed for evaluation. The training configs read a
dataset manifest at import time; for inference it is the copy in `configs/real10_manifest.json` (the dataset paths in
it are never opened), see `sla_inference.py`.

### 3. Checkpoints

```bash
# from the repository root (log in first with `policy/sla/.venv/bin/huggingface-cli login` if the
# repository requires authentication)
policy/sla/.venv/bin/python policy/sla/download_checkpoints.py            # all tasks in checkpoints.yml
```

One task only, or the equivalent `huggingface-cli` command (files land in `policy/sla/checkpoints/<task>`):

```bash
policy/sla/.venv/bin/python policy/sla/download_checkpoints.py --tasks click_bell
policy/sla/.venv/bin/huggingface-cli download innovationasuna/robosynchallenge-final-checkpoint --revision main \
    --include "click_bell/*" --local-dir policy/sla/checkpoints
```

## Evaluation

```bash
# from the repository root, simulator environment active
bash policy/sla/eval.sh <task_name> <setting> <gpu_id> [--key value ...]
# the official argument order works too; <train_config> is not needed (checkpoints.yml gives it, --train_config_name
# overrides) and <model_name> only names the result folder
bash policy/sla/eval.sh <task_name> <setting> <train_config> <model_name> <gpu_id> [--key value ...]
```

`<setting>` is a folder of `configs/<task_name>/` (`random` or `clear`); any `deploy_policy.yml` key can be overridden
after `<gpu_id>`, e.g. `--max_episodes 20`. One command per task:

```bash
bash policy/sla/eval.sh click_bell random 0
bash policy/sla/eval.sh drawer_open_place random 0
bash policy/sla/eval.sh handle_basket random 0
bash policy/sla/eval.sh item_assembly random 0
bash policy/sla/eval.sh items_handover random 0
bash policy/sla/eval.sh manipulate_pipette random 0
bash policy/sla/eval.sh mixer_operating random 0
bash policy/sla/eval.sh sample_loading random 0
bash policy/sla/eval.sh table_rearrangement random 0
# water_pouring uses policy/pi05 (checkpoint download and options: policy/pi05/README.md):
bash policy/pi05/eval.sh water_pouring random pi05_base_robosynchallenge_full water_pouring 0
# e.g. in the official order:
bash policy/sla/eval.sh click_bell random sla_robosynchallenge_real10 sla_click_bell 0
```

The task name selects the checkpoint (`checkpoints.yml`) and the language prompt (the task string of the official
real-robot dataset, identical to the `instruction` of the task's `gym_config.json`). Results go to
`eval_result/<task>/sla/...` as for the other policies; the server log to `eval_result/sla_server_logs/`.

Policy arguments (`deploy_policy.yml`):

| Key | Default | Meaning |
| --- | --- | --- |
| `exec_steps` | `null` | actions executed per inference (chunk length 50); `null`: `task_exec_steps` of the task, else `default_exec_steps` |
| `task_exec_steps`, `default_exec_steps` | `click_bell: 25`, `item_assembly: 5`, `drawer_open_place: 15`; `10` | per-task actions per inference, chosen on the real robot |
| `new_episode_gap_s` | `30` | pause that starts a new episode when `reset_model` is not called (`null`: off) |
| `checkpoint_path` / `train_config_name` | from `checkpoints.yml` | use another checkpoint step directory / config |
| `prompt` | training prompt of the task | language prompt override |
| `sla_python` | `policy/sla/.venv/bin/python` | Python of the SLA environment (or `$SLA_PYTHON`) |
| `server_mem_fraction` | `0.5` | `XLA_PYTHON_CLIENT_MEM_FRACTION` of the server |
| `server_start_timeout_s` | `1800` | model load + compilation limit |
| `server_infer_timeout_s` | `60` | longest wait for one inference reply; then the server is stopped and `eval()` raises |
| `server_drop_env` | `PYTHONPATH`, `PYTHONHOME`, `VIRTUAL_ENV` | variables not passed to the server |

Booleans accept `true` / `false` in any case, `1` / `0`, `yes` / `no`, `on` / `off`.

Without `eval.sh` (e.g. another evaluation harness), use the adapter package `policy.sla` directly: `get_model` reads
`deploy_policy.yml` for its defaults, overrides them with the keys it is given (at least `task_name`), and starts the
server itself; without `CUDA_VISIBLE_DEVICES`, the server is given GPU `gpu_id` (default 0) only.

## Files

| Path | Content |
| --- | --- |
| `eval.sh`, `deploy_policy.yml`, `deploy_policy.py`, `__init__.py` | adapter (simulator / robot side) |
| `grasp_assist.py` | per-task assists (NumPy only) |
| `sla_server.py`, `sla_inference.py`, `sla_rtc.py` | inference server, policy construction and sampler (SLA side) |
| `checkpoints.yml`, `download_checkpoints.py` | task -> checkpoint mapping and download |
| `scripts/check_real_bridge.py` | timing and failure check of the adapters with a stand-in robot station |
| `configs/real10_manifest.json` | dataset manifest of the training run (read by the config module, paths unused) |
| `third_party/paligemma/paligemma_tokenizer.model` | PaliGemma tokenizer (`gs://big_vision/paligemma_tokenizer.model`) |
| `src/`, `packages/`, `scripts/`, `pyproject.toml`, `uv.lock` | SLA / openpi code, including training (`scripts/train_align.py`) and our configs in `src/openpi/external_config/train_robosynchallenge*.py` |
