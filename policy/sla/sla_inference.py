"""Build an SLA inference policy from a RoboSynChallenge checkpoint (runs in the SLA venv).

The training configs sla_robosynchallenge_real10 (stage 2) and sla_robosynchallenge_real_<task> (stage 3) are mixed
LeRobot configs whose module reads a dataset manifest (SLA_MT_MANIFEST) at import time. For inference:

  - SLA_MT_MANIFEST points at configs/real10_manifest.json, a byte copy of the manifest the stage-2 run trained with
    (sha256 c5b1706f...). Only the task names, frame counts and weights in it are read; the dataset paths it lists are
    never opened, so no dataset has to exist. The configs are therefore the training config objects themselves.
  - A mixed data config carries no transforms of its own, so the policy is built from the data factory of its sources,
    which are identical except for the dataset path (checked here), with the normalization asset of the mixed config
    (sla_robosynchallenge_real10) read from <checkpoint>/assets/.
  - The PaliGemma tokenizer that openpi fetches from gs://big_vision is shipped in third_party/paligemma and seeded
    into the openpi cache, so nothing is downloaded at run time.

Call setup_environment() before importing anything from openpi.
"""

import dataclasses
import os
import pathlib
import shutil

POLICY_ROOT = pathlib.Path(__file__).resolve().parent
MANIFEST = POLICY_ROOT / "configs" / "real10_manifest.json"
TOKENIZER = POLICY_ROOT / "third_party" / "paligemma" / "paligemma_tokenizer.model"
# openpi caches gs://big_vision/paligemma_tokenizer.model as <OPENPI_DATA_HOME>/big_vision/paligemma_tokenizer.model.
TOKENIZER_CACHE_PATH = pathlib.Path("big_vision") / "paligemma_tokenizer.model"


def setup_environment(cache_dir=None):
    """Point the config modules at the shipped manifest and openpi at a pre-seeded cache; returns the cache dir."""
    os.environ["SLA_MT_MANIFEST"] = str(MANIFEST)
    cache = pathlib.Path(cache_dir or os.environ.get("OPENPI_DATA_HOME") or POLICY_ROOT / ".cache" / "openpi")
    target = cache / TOKENIZER_CACHE_PATH
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(TOKENIZER, target)
    os.environ["OPENPI_DATA_HOME"] = str(cache)
    for key in ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE", "TRANSFORMERS_OFFLINE"):
        os.environ.setdefault(key, "1")
    os.environ.setdefault("WANDB_MODE", "disabled")
    return cache


def single_source_factory(data_factory):
    """The per-dataset factory the policy is built from; for a mixed config, its sources' common factory."""
    from openpi.training import config as _config

    if not isinstance(data_factory, _config.MixedLeRobotDataConfig):
        return data_factory, data_factory.assets.asset_id, data_factory.use_quantile_norm
    factories = [source.data_factory for source in data_factory.sources]
    if not factories:
        raise ValueError("mixed data config has no sources")
    reference = factories[0]
    for source in data_factory.sources:
        if dataclasses.replace(source.data_factory, repo_id=reference.repo_id) != reference:
            raise ValueError(
                f"source {source.name} differs from {data_factory.sources[0].name} beyond the dataset path"
            )
    # Same rule as MixedLeRobotDataConfig.create: the mixed setting overrides the components' normalization mode.
    use_quantile_norm = (
        reference.use_quantile_norm if data_factory.use_quantile_norm is None else data_factory.use_quantile_norm
    )
    return reference, data_factory.assets.asset_id, use_quantile_norm


def inference_train_config(config_name, checkpoint_dir):
    """The training config `config_name` with its data factory reduced to the one the policy transforms come from."""
    from openpi.training import config as _config

    cfg = _config.get_config(config_name)
    factory, asset_id, use_quantile_norm = single_source_factory(cfg.data)
    if not asset_id:
        raise ValueError(f"config {config_name} has no normalization asset id")
    stats = pathlib.Path(checkpoint_dir) / "assets" / asset_id / "norm_stats.json"
    if not stats.is_file():
        raise FileNotFoundError(
            f"{stats} not found: the checkpoint must ship the {asset_id} statistics it trained with"
        )
    factory = dataclasses.replace(
        factory,
        # repo_id is only a label at inference (no dataset is opened); asset_id names the statistics.
        repo_id=asset_id,
        assets=_config.AssetsConfig(assets_dir=str(pathlib.Path(checkpoint_dir) / "assets"), asset_id=asset_id),
        use_quantile_norm=use_quantile_norm,
    )
    return dataclasses.replace(cfg, data=factory), asset_id


def load_policy(config_name, checkpoint_dir):
    """Load the trained policy; returns (policy, asset_id). Inputs: images/{cam_high, cam_left_wrist, cam_right_wrist}
    (uint8 HWC), joint_state (14), prompt. Output: actions (action_horizon, 14), absolute joint targets."""
    from openpi.policies import policy_config as _policy_config

    checkpoint_dir = str(pathlib.Path(checkpoint_dir).resolve())
    if not os.path.isdir(os.path.join(checkpoint_dir, "params")):
        raise FileNotFoundError(f"{checkpoint_dir}/params not found")
    cfg, asset_id = inference_train_config(config_name, checkpoint_dir)
    return _policy_config.create_trained_policy(cfg, checkpoint_dir), asset_id
