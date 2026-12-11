"""pi0.5 checkpoint wrapper used by deploy_policy.py.

The checkpoint is taken from ``checkpoint_path`` when given, otherwise from
``policy/pi05/checkpoints/<train_config>/<model_name>/<checkpoint_id>``. Normalization
statistics are read from the checkpoint's own ``assets/`` (the asset id is the path of the
directory holding ``norm_stats.json``, e.g. ``sim/click_bell/real_aligned_v1_trim_qpos14``), so
inference uses exactly the statistics the run was trained with.

eval.sh keeps every GPU visible to CUDA (the simulator needs that) and names the policy GPU
in ``JAX_CUDA_VISIBLE_DEVICES``. JAX 0.5.3 does not read that variable, and openpi replicates
the params on every visible device, so each eval would hold a copy (~8.5 GB) on every GPU.
The value is therefore applied through ``jax.config`` before any JAX backend starts.
"""
import os
import pathlib

import jax
import numpy as np

if os.environ.get("JAX_CUDA_VISIBLE_DEVICES"):
    jax.config.update("jax_cuda_visible_devices", os.environ["JAX_CUDA_VISIBLE_DEVICES"])
from openpi.policies import policy_config as _policy_config
from openpi.training import checkpoints as _checkpoints
from openpi.training import config as _config


def _find_asset_id(assets_dir: pathlib.Path) -> str:
    found = sorted(p.parent for p in assets_dir.rglob("norm_stats.json"))
    if len(found) != 1:
        raise ValueError(f"Expected exactly one norm_stats.json under {assets_dir}, found {len(found)}: {found}")
    return str(found[0].relative_to(assets_dir))


class PI0:

    def __init__(self, train_config_name, model_name, checkpoint_id, pi0_step,
                 pytorch_device=None, checkpoint_path=None):
        self.train_config_name = train_config_name
        self.model_name = model_name
        self.checkpoint_id = checkpoint_id
        self.pytorch_device = pytorch_device

        if checkpoint_path:
            ckpt = pathlib.Path(checkpoint_path)
        else:
            ckpt = pathlib.Path(f"policy/pi05/checkpoints/{train_config_name}/{model_name}/{checkpoint_id}")
        ckpt = ckpt.resolve()
        if not (ckpt / "params").is_dir():
            raise FileNotFoundError(f"No params/ in checkpoint directory {ckpt}")
        self.checkpoint_path = str(ckpt)
        self.asset_id = _find_asset_id(ckpt / "assets")
        norm_stats = _checkpoints.load_norm_stats(ckpt / "assets", self.asset_id)

        config = _config.get_config(train_config_name)
        self.policy = _policy_config.create_trained_policy(config, ckpt, norm_stats=norm_stats)
        print(f"loading model success! {ckpt} (norm stats: {self.asset_id}; JAX devices: {jax.devices()})")
        self.observation_window = None
        self.instruction = None
        self.pi0_step = pi0_step

    def set_language(self, instruction):
        self.instruction = instruction
        print(f"\nsuccessfully set instruction:{instruction}")

    def update_observation_window(self, img_arr, state):
        """img_arr: [front, right wrist, left wrist] as (H, W, 3) uint8; state: (14,) float."""
        img_front, img_right, img_left = img_arr
        # Keys follow the repack transform of LeRobotEmbodiChainDataConfig (training/config.py).
        self.observation_window = {
            "observation/image": img_front,
            "observation/left_wrist_image": img_left,
            "observation/right_wrist_image": img_right,
            "observation/state": np.asarray(state, dtype=np.float32),
            "prompt": self.instruction,
        }

    def get_action(self):
        assert self.observation_window is not None, "update observation_window first!"
        return self.policy.infer(self.observation_window)["actions"]

    def reset_obsrvationwindows(self):
        self.instruction = None
        self.observation_window = None
        print("successfully unset obs and language intruction")
