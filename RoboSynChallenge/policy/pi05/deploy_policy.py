# ----------------------------------------------------------------------------
# π₀ Policy Adapter for RoboSynChallenge
#
# 遵循 RoboTwin 统一评估接口:
#   - get_model(usr_args) -> model
#   - eval(env, model, obs) -> obs, info
#   - reset_model(model) -> None
# ----------------------------------------------------------------------------

import os
import sys
import numpy as np
import torch

current_file_path = os.path.abspath(__file__)
parent_directory = os.path.dirname(current_file_path)
sys.path.insert(0, parent_directory)

from pi_model import PI0
from policy.inference_timing import finish_inference, start_inference


def _format_env_action(action, env):
    """Convert pi0 output into the torch action format EmbodiChain accepts."""
    action_array = np.asarray(action, dtype=np.float32).reshape(-1)
    env_action_dim = int(np.prod(env.unwrapped.single_action_space.shape))
    if action_array.shape[0] < env_action_dim:
        raise ValueError(
            f"Policy action has dim {action_array.shape[0]}, but env expects {env_action_dim}."
        )
    action_array = action_array[:env_action_dim]

    action_tensor = torch.as_tensor(
        action_array, dtype=torch.float32, device=env.unwrapped.device
    )
    return action_tensor.unsqueeze(0)


def _to_numpy(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _any(flag):
    """True if a done flag is set; env.step may return a bool, a numpy array or a tensor."""
    if isinstance(flag, torch.Tensor):
        return bool(flag.any().item())
    return bool(np.any(flag))


# Gripper columns of the 14-dim state (left 6 joints + gripper, right 6 joints + gripper).
GRIPPER_DIMS = (6, 13)


def encode_obs(obs):
    """Convert the EmbodiChain observation to the pi0.5 inputs.

    EmbodiChain observation keys:
        "sensor/cam_high/color"        -> base camera
        "sensor/cam_left_wrist/color"  -> left wrist
        "sensor/cam_right_wrist/color" -> right wrist
        "robot/qpos"                   -> joint state (grippers already normalized to 0-1)

    Returns:
        img_arr:  [img_front, img_right, img_left] as (H, W, 3) uint8 numpy arrays
        state:    (14,) float32 numpy array; grippers clipped to [0, 1] like the training
                  converters (closed fingers pressing on something read slightly below 0).
    """
    img_front = _to_numpy(obs["sensor"]["cam_high"]["color"][0, ..., :3])
    img_left = _to_numpy(obs["sensor"]["cam_left_wrist"]["color"][0, ..., :3])
    img_right = _to_numpy(obs["sensor"]["cam_right_wrist"]["color"][0, ..., :3])

    state = _to_numpy(obs["robot"]["qpos"][0]).astype(np.float32).copy()
    if state.shape[0] == 14:
        state[list(GRIPPER_DIMS)] = np.clip(state[list(GRIPPER_DIMS)], 0.0, 1.0)
    img_arr = [img_front, img_right, img_left]

    return img_arr, state


def get_model(usr_args):
    """Create and return a π₀ policy model instance.

    usr_args 中需要的字段:
        train_config_name  — openpi training config name
        model_name         — model name (e.g. "pi0_base")
        checkpoint_id      — checkpoint step number
        checkpoint_path    — checkpoint directory (optional; overrides the three fields above)
        pi0_step           — number of action steps to execute per inference (default 50)
    """
    train_config_name = usr_args.get("train_config_name")
    model_name = usr_args.get("model_name")
    checkpoint_id = int(usr_args.get("checkpoint_id", 30000))
    pi0_step = int(usr_args.get("pi0_step", 50))
    pytorch_device = usr_args.get("pytorch_device", "cuda")
    checkpoint_path = usr_args.get("checkpoint_path")

    if train_config_name is None or model_name is None:
        raise ValueError(
            "train_config_name and model_name must be provided in usr_args"
        )

    model = PI0(
        train_config_name=train_config_name,
        model_name=model_name,
        checkpoint_id=checkpoint_id,
        pi0_step=pi0_step,
        pytorch_device=pytorch_device,
        checkpoint_path=checkpoint_path,
    )
    return model


def eval(env, model, obs):
    """Run one inference cycle and execute actions in the environment.

    This function:
    1. Sets the language instruction (on first call when observation_window is None)
    2. Encodes observation and updates the model's observation window
    3. Calls model.get_action() to get multi-step actions
    4. Steps through each action in the environment
    """
    # Set language instruction if first call
    if model.observation_window is None:
        instruction = getattr(env, "_current_instruction", None)
        model.set_language(instruction)

    inference_times_s = []
    started_at = start_inference(model.pytorch_device)
    img_arr, state = encode_obs(obs)
    model.update_observation_window(img_arr, state)
    actions = model.get_action()[: model.pi0_step]
    action_tensors = [_format_env_action(action, env) for action in actions]
    finish_inference(started_at, inference_times_s, model.pytorch_device)

    # Execute actions one by one in the environment
    final_obs = obs
    info = None
    truncated = False
    for action_tensor in action_tensors:
        final_obs, reward, terminated, truncated, info = env.step(action_tensor)
        # The `gym_config` setting configures the `actionmanager` to support delta action input;
        # the default action must be absolute `qpos`.

        if env.get_wrapper_attr("is_task_success")():
            break
        if _any(truncated):
            break

        # Update observation window after each step
        img_arr, state = encode_obs(final_obs)
        model.update_observation_window(img_arr, state)

    return final_obs, info, truncated, inference_times_s


def reset_model(model):
    """Reset π₀ internal state (observation window and instruction)."""
    model.reset_obsrvationwindows()
