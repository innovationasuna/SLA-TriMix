# ----------------------------------------------------------------------------
# π₀ Policy Adapter for RoboSynChallenge
#
# 遵循 RoboTwin 统一评估接口:
#   - get_model(usr_args) -> model
#   - eval(env, model, obs) -> obs, info, truncated, inference_times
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


# Prompts the checkpoints were trained with (meta/tasks.jsonl of the official real-robot datasets, identical to the
# "instruction" of the task's official gym_config.json). Used when the environment provides no instruction.
TASK_PROMPTS = {
    "water_pouring": "Pick the cup and the bottle with the other arm, pour the water from bottle to cup",
}

STATE_DIM = 14  # left 6 joints + left gripper, right 6 joints + right gripper
GRIPPERS = [6, 13]  # 0 = closed, 1 = open
ARM_JOINTS = (slice(0, 6), slice(7, 13))
ACTION_HORIZON = 50  # chunk length of the checkpoint (checked against the model's output in get_model)
# rad, joints 1-6, both arms: the joint limits of the official URDF (assets/CobotMagicArm/CobotMagicWithGripperV100.urdf)
JOINT_LIMITS = np.array(
    [[-2.618, 2.618], [0.0, 3.14], [-2.967, 0.0], [-1.745, 1.745], [-1.3, 1.3], [-2.988, 2.988]], dtype=np.float32
)


def _to_numpy(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _image(raw):
    frame = _to_numpy(raw[0, ..., :3])
    if frame.dtype != np.uint8:
        if frame.size and float(np.nanmax(frame)) <= 1.5:
            frame = frame * 255.0
        frame = np.clip(frame, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(frame)


def encode_obs(obs):
    """Convert gym Gymnasium Dict observation to π₀ input format.

    EmbodiChain observation keys:
        "sensor/cam_high/color"        -> base camera
        "sensor/cam_left_wrist/color"  -> left wrist
        "sensor/cam_right_wrist/color" -> right wrist
        "robot/qpos"                   -> joint state

    Returns:
        img_arr:  list of [img_front, img_right, img_left] as (H, W, 3) uint8 numpy arrays (the model resizes them)
        state:    (14,) float32 numpy array, the layout of the training data (grippers clipped to [0, 1])
    """
    img_front = _image(obs["sensor"]["cam_high"]["color"])
    img_left = _image(obs["sensor"]["cam_left_wrist"]["color"])
    img_right = _image(obs["sensor"]["cam_right_wrist"]["color"])

    # Joint state — (num_envs, num_joints) -> squeeze env dim
    state = _to_numpy(obs["robot"]["qpos"][0]).astype(np.float32).reshape(-1)
    if state.shape[0] < STATE_DIM:
        raise ValueError(f"robot/qpos has {state.shape[0]} values, expected {STATE_DIM}")
    state = state[:STATE_DIM].copy()
    state[GRIPPERS] = np.clip(state[GRIPPERS], 0.0, 1.0)
    img_arr = [img_front, img_right, img_left]

    return img_arr, state


def get_model(usr_args):
    """Create and return a π₀ policy model instance.

    usr_args 中需要的字段:
        train_config_name  — openpi training config name
        model_name         — model name (e.g. "pi0_base")
        checkpoint_id      — checkpoint step number
        pi0_step           — number of action steps to execute per inference (default 50)
        checkpoint_path    — optional checkpoint directory (params/, assets/); default
                             policy/pi05/checkpoints/<train_config_name>/<model_name>/<checkpoint_id>
        prompt             — optional language prompt; default: the environment's instruction, else TASK_PROMPTS
    """
    train_config_name = usr_args.get("train_config_name")
    model_name = usr_args.get("model_name")
    checkpoint_id = int(usr_args.get("checkpoint_id", 30000))
    pi0_step = int(usr_args.get("pi0_step", 50))
    pytorch_device = usr_args.get("pytorch_device", "cuda")
    prefix = int(usr_args.get("blend_prefix", 4))
    if not (1 <= prefix < pi0_step and prefix + pi0_step <= ACTION_HORIZON):
        raise ValueError(
            f"blend_prefix must be 1 to min(pi0_step - 1, {ACTION_HORIZON} - pi0_step) for pi0_step {pi0_step}, "
            f"not {prefix}"
        )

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
        checkpoint_path=usr_args.get("checkpoint_path"),
    )
    task_name = str(usr_args.get("task_name") or "").lower().removeprefix("real_")
    model.prompt_override = usr_args.get("prompt")
    model.default_prompt = TASK_PROMPTS.get(task_name)
    model.blend_prefix = prefix

    # Warm-up: the first inference compiles the JAX graph (about 10 s); do it here, not in the first episode.
    # Input shapes do not depend on the camera resolution or the prompt (images are resized to 224 x 224 and the
    # prompt is padded to a fixed token length), so one dummy call compiles everything.
    _clear_chunks(model)
    model.set_language(model.prompt_override or model.default_prompt or "")
    model.update_observation_window([np.zeros((480, 640, 3), dtype=np.uint8)] * 3, np.zeros(STATE_DIM, np.float32))
    model.get_action()
    # the sampler with the previous chunk is a second compiled program
    model.get_action({"prev": np.zeros((40, STATE_DIM)), "delay": model.blend_prefix, "window": pi0_step})
    model.reset_obsrvationwindows()
    if prefix + pi0_step > model.horizon:
        raise ValueError(f"blend_prefix + pi0_step ({prefix + pi0_step}) exceeds the chunk length {model.horizon}")
    return model


def _clear_chunks(model):
    model.chunk = None  # the latest inferred chunk
    model.plan_end = 0  # its rows before plan_end are executed before the next inference
    model.seg = None  # those rows, clipped, as env actions
    model.seg_row = 0  # actions of seg executed


def _commands(actions):
    """Actions as sent: grippers clipped to [0, 1], joints to the official URDF limits."""
    actions = np.array(actions, dtype=np.float32)
    actions[:, GRIPPERS] = np.clip(actions[:, GRIPPERS], 0.0, 1.0)  # 0 = closed, 1 = open, as in training
    for joints in ARM_JOINTS:
        actions[:, joints] = np.clip(actions[:, joints], JOINT_LIMITS[:, 0], JOINT_LIMITS[:, 1])
    return actions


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
        instruction = (
            getattr(model, "prompt_override", None)
            or getattr(env, "_current_instruction", None)
            or getattr(model, "default_prompt", None)
        )
        model.set_language(instruction)

    inference_times_s = []
    n, d = int(model.pi0_step), model.blend_prefix
    if model.seg is None or model.seg_row == len(model.seg):
        started_at = start_inference(model.pytorch_device)
        img_arr, state = encode_obs(obs)
        model.update_observation_window(img_arr, state)
        simple = None
        if model.chunk is not None:  # the unexecuted rest of the previous chunk
            simple = {
                "prev": np.array(model.chunk[model.plan_end :, :STATE_DIM], dtype=np.float64),
                "delay": d,
                "window": n,
            }
        model.plan_end = n if model.chunk is not None else n - d
        model.chunk = np.asarray(model.get_action(simple), dtype=np.float32)
        model.seg = [_format_env_action(action, env) for action in _commands(model.chunk[: model.plan_end])]
        model.seg_row = 0
        finish_inference(started_at, inference_times_s, model.pytorch_device)

    # Execute actions one by one in the environment
    final_obs = obs
    info = None
    truncated = False
    actions = model.seg[model.seg_row :]
    for action in actions:
        final_obs, reward, terminated, truncated, info = env.step(action)
        model.seg_row += 1
        # The `gym_config` setting configures the `actionmanager` to support delta action input;
        # the default action must be absolute `qpos`.

        if env.get_wrapper_attr("is_task_success")():
            break
        if torch.as_tensor(truncated).any():
            break

        # Update observation window after each step
        img_arr, state = encode_obs(final_obs)
        model.update_observation_window(img_arr, state)

    return final_obs, info, truncated, inference_times_s


def reset_model(model):
    """Reset π₀ internal state (observation window, instruction, chunks)."""
    _clear_chunks(model)
    model.reset_obsrvationwindows()
