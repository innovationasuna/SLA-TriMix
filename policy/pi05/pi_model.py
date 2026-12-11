"""pi0.5 checkpoint wrapper used by deploy_policy.py.

The checkpoint is taken from ``checkpoint_path`` when given, otherwise from
``policy/pi05/checkpoints/<train_config>/<model_name>/<checkpoint_id>``. Normalization
statistics are read from the checkpoint's own ``assets/`` (the asset id is the path of the
directory holding ``norm_stats.json``, e.g. ``real/water_pouring/clean59_qpos14``), so
inference uses exactly the statistics the run was trained with; the config's placeholder
``repo_id`` is not used.
"""

import os
import pathlib

import jax
import numpy as np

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
            ckpt = pathlib.Path(os.path.expanduser(str(checkpoint_path)))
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
        self.horizon = 50  # the model's action horizon; updated from every output

    def set_language(self, instruction):
        self.instruction = instruction
        print(f"\nsuccessfully set instruction:{instruction}")

    def update_observation_window(self, img_arr, state):
        """img_arr: [front, right wrist, left wrist] as (H, W, 3) uint8; state: (14,) float."""
        self.observation_window = self.make_window(img_arr, state)

    def make_window(self, img_arr, state):
        img_front, img_right, img_left = img_arr
        # Keys follow the repack transform of LeRobotEmbodiChainDataConfig (training/config.py): the policy's
        # inputs at inference time must look like the repacked training samples.
        return {
            "observation/image": img_front,
            "observation/left_wrist_image": img_left,
            "observation/right_wrist_image": img_right,
            "observation/state": np.asarray(state, dtype=np.float32),
            "prompt": self.instruction,
        }

    def get_action(self, simple=None, window=None):
        """Infer a chunk from the observation window (or the given one). simple: SimpleRTC request {"prev": (k, 14)
        rest of the previous chunk whose row 0 is at the same time as this chunk's action 0, "delay": d, "window": L,
        "decay": ...} (openpi/policies/rtc.py): the new chunk keeps the previous one for d steps and blends into its
        own prediction over the next L while denoising."""
        window = window if window is not None else self.observation_window
        assert window is not None, "update observation_window first!"
        request = None
        if simple is not None:
            from openpi.policies.rtc import simple_rtc_request

            prev = np.asarray(simple["prev"], dtype=np.float64).reshape(-1, 14)
            request = simple_rtc_request(
                prev, self.horizon, int(simple["delay"]), int(simple["window"]), simple.get("decay", "linear")
            )
        actions = self.policy.infer(window, rtc=request)["actions"]
        self.horizon = int(np.asarray(actions).shape[0])
        return actions

    def reset_obsrvationwindows(self):
        self.instruction = None
        self.observation_window = None
        print("successfully unset obs and language intruction")
