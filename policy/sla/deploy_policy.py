# ----------------------------------------------------------------------------
# SLA policy adapter for RoboSynChallenge (simulation and real-robot evaluation).
#
# Official adapter interface (policy/Your_Policy, scripts/eval_policy.py):
#   - get_model(usr_args) -> model
#   - eval(env, model, obs) -> obs, info, truncated, inference_times
#   - reset_model(model) -> None
#
# Every eval() call executes `exec_steps` actions of one inferred chunk (50 x 14 absolute joint targets) with
# env.step, one by one, and returns (the first call of an episode executes blend_prefix actions fewer); the tasks
# with a step-wise assist (vertical_grasp_tasks, left_park_tasks, place_shift_tasks) execute per call only the
# actions that the readings still to come can no longer change (at least one).
# Each chunk is inferred from the observation eval() receives.
#
# The SLA model needs its own Python environment (policy/sla/.venv, JAX), so get_model() starts sla_server.py in it
# on 127.0.0.1 and this adapter, which runs in the simulator / robot environment, is its client. It only uses the
# standard library, NumPy, PyTorch and PyYAML.
#
# Episode boundaries: reset_model() starts a new episode. Harnesses that do not call it between episodes are covered
# by new_episode(), which only declares a new episode on unambiguous evidence (see there).
# ----------------------------------------------------------------------------

import atexit
import copy
import json
import os
import secrets
import subprocess
import threading
import time

import numpy as np
import torch
import yaml

from policy.inference_timing import finish_inference, start_inference

from . import grasp_assist

POLICY_ROOT = os.path.dirname(os.path.abspath(__file__))

# Language prompts the models were trained with: meta/tasks.jsonl of the official real-robot datasets (identical to
# the "instruction" of each task's official gym_config.json).
TASK_PROMPTS = {
    "click_bell": "Click the bell",
    "drawer_open_place": "Open the drawer, pick the tomato with the other arm then place it in the drawer.",
    "handle_basket": "Pick the bottle then place it to the basket, carry the basket with the other arm.",
    "item_assembly": "Pick up two centrifuge tubes from the table and dock them horizontally.",
    "items_handover": "Pick up the pen, hand it over to the other arm and then place it in to the pen holder",
    "manipulate_pipette": "Use the pipette on the table to transfer liquid from one beaker to another",
    "mixer_operating": "Pick the beaker, place it on the mixer, then flip the toggle switch with the other arm.",
    "sample_loading": "Pick up the test tube, and it to the other arm, and insert it to the rack.",
    "table_rearrangement": "Pick the fork and the spoon, place them next to the plate.",
    "water_pouring": "Pick the cup and the bottle with the other arm, pour the water from bottle to cup",
}

# 14-dim joint layout: left joints 0-5, left gripper 6, right joints 7-12, right gripper 13.
STATE_DIM = 14
LEFT_ARM = slice(0, 7)  # left joints + left gripper
ARM_JOINTS = (slice(0, 6), slice(7, 13))
GRIPPERS = [6, 13]
CAMERAS = ("cam_high", "cam_left_wrist", "cam_right_wrist")
ACTION_HORIZON = 50  # chunk length of the trained models (checked against the server's output in get_model)


def canonical_task(name):
    """Task name as used here: lower case, without the "Real_" prefix of the real-robot task names (Real_click_bell)."""
    name = str(name or "").strip().lower()
    return name[len("real_") :] if name.startswith("real_") else name


def _as_bool(value):
    """YAML / command-line boolean: false, False, 0, no, off (and true, True, 1, yes, on) as strings too."""
    if isinstance(value, str):
        text = value.strip().lower()
        if text in ("1", "true", "yes", "on"):
            return True
        if text in ("0", "false", "no", "off", "none", "null", ""):
            return False
        raise ValueError(f"not a boolean: {value!r}")
    return bool(value)


def _as_list(value):
    """List setting; also accepts a comma-separated string and none / null / false / [] for an empty list."""
    if value is None or value is False:
        return []
    if isinstance(value, str):
        text = value.strip()
        if text.lower() in ("", "none", "null", "false", "[]"):
            return []
        return [item.strip().strip("'\"") for item in text.strip("[]").split(",") if item.strip()]
    return list(value)


def _as_dict(value, name):
    """Table setting; none / null / off / false / "" (a command-line override that clears it) give an empty table."""
    if value is None or value is False:
        return {}
    if isinstance(value, str) and value.strip().lower() in ("", "none", "null", "off", "false", "{}"):
        return {}
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a table (YAML mapping) or none, not {value!r}")
    return dict(value)


def _as_float_or_none(value):
    if value is None or (isinstance(value, str) and value.strip().lower() in ("", "none", "null", "false", "off")):
        return None
    return float(value)


def load_settings(usr_args):
    """deploy_policy.yml next to this file as defaults, overridden by the non-null usr_args (direct imports included)."""
    with open(os.path.join(POLICY_ROOT, "deploy_policy.yml")) as f:
        settings = yaml.safe_load(f) or {}
    settings.update({key: value for key, value in dict(usr_args or {}).items() if value is not None})
    return settings


def _to_numpy(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _pack(array):
    array = np.ascontiguousarray(array)
    return (array.tobytes(), array.dtype.str, tuple(array.shape))


def _unpack(packed):
    data, dtype, shape = packed
    return np.frombuffer(data, dtype=np.dtype(dtype)).reshape(shape)


def _image(obs, key):
    frame = _to_numpy(obs["sensor"][key]["color"][0, ..., :3])
    if frame.dtype != np.uint8:
        if frame.size and float(np.nanmax(frame)) <= 1.5:
            frame = frame * 255.0
        frame = np.clip(frame, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(frame)


def encode_obs(observation, clip_gripper_state=True):
    """EmbodiChain observation -> (images {cam_high, cam_left_wrist, cam_right_wrist}: HxWx3 uint8 RGB, state (14,)).

    Images go to the model at full resolution (it resizes to 224 x 224 itself, as in training). The state is
    robot/qpos: 6 joints (rad) + gripper (0 = closed, 1 = open) per arm, left first, the layout of the training data."""
    images = {key: _image(observation, key) for key in CAMERAS}
    state = _to_numpy(observation["robot"]["qpos"][0]).astype(np.float32).reshape(-1)
    if state.shape[0] < STATE_DIM:
        raise ValueError(f"robot/qpos has {state.shape[0]} values, expected {STATE_DIM}")
    state = state[:STATE_DIM].copy()
    if clip_gripper_state:
        state[GRIPPERS] = np.clip(state[GRIPPERS], 0.0, 1.0)
    return images, state


def encode_action(action, env):
    """One 14-dim absolute joint target -> the (1, action_dim) torch action EmbodiChain accepts."""
    action_array = np.asarray(action, dtype=np.float32).reshape(-1)
    env_action_dim = int(np.prod(env.unwrapped.single_action_space.shape))
    if action_array.shape[0] < env_action_dim:
        raise ValueError(f"Policy action has dim {action_array.shape[0]}, but env expects {env_action_dim}.")
    action_tensor = torch.as_tensor(action_array[:env_action_dim], dtype=torch.float32, device=env.unwrapped.device)
    return action_tensor.unsqueeze(0)


class SLAServer:
    """sla_server.py in the SLA venv, started and stopped with this process."""

    def __init__(
        self,
        python,
        checkpoint,
        config,
        prompt,
        log_path,
        mem_fraction=None,
        start_timeout_s=1800,
        drop_env=(),
        extra_env=None,
        infer_timeout_s=60,
    ):
        self.log_path = log_path
        self.infer_timeout_s = float(infer_timeout_s)
        self.ready_file = f"{log_path}.ready.json"
        os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
        if os.path.exists(self.ready_file):
            os.remove(self.ready_file)
        authkey = secrets.token_bytes(32)
        env = {k: v for k, v in os.environ.items() if k not in set(drop_env)}
        env["SLA_SERVER_AUTHKEY"] = authkey.hex()
        env["PYTHONUNBUFFERED"] = "1"
        env.update(extra_env or {})
        if mem_fraction is not None:
            env["XLA_PYTHON_CLIENT_MEM_FRACTION"] = str(mem_fraction)
        command = [
            python,
            os.path.join(POLICY_ROOT, "sla_server.py"),
            "--ckpt",
            checkpoint,
            "--config",
            config,
            "--ready-file",
            self.ready_file,
            "--warmup-prompt",
            prompt,
            "--parent-pid",
            str(os.getpid()),
        ]
        print(f"[sla] starting inference server: {' '.join(command)}\n[sla] server log: {log_path}", flush=True)
        self._log = open(log_path, "ab")
        self.process = subprocess.Popen(command, cwd=POLICY_ROOT, env=env, stdout=self._log, stderr=subprocess.STDOUT)
        atexit.register(self.close)
        self.meta = self._wait_ready(start_timeout_s)
        from multiprocessing.connection import Client

        self.conn = Client(("127.0.0.1", int(self.meta["port"])), authkey=authkey)
        print(f"[sla] server ready: {self.meta}", flush=True)

    def _tail(self, lines=30):
        try:
            with open(self.log_path, "rb") as f:
                return b"".join(f.readlines()[-lines:]).decode("utf-8", "replace")
        except OSError:
            return ""

    def _wait_ready(self, timeout_s):
        deadline = time.time() + float(timeout_s)
        while time.time() < deadline:
            if os.path.exists(self.ready_file):
                with open(self.ready_file) as f:
                    return json.load(f)
            if self.process.poll() is not None:
                raise RuntimeError(
                    f"SLA server exited with code {self.process.returncode}; " f"see {self.log_path}:\n{self._tail()}"
                )
            time.sleep(1.0)
        self.close()
        raise RuntimeError(f"SLA server not ready after {timeout_s} s; see {self.log_path}:\n{self._tail()}")

    def infer(self, images, state, prompt, simple=None):
        request = {
            "cmd": "infer",
            "images": {k: _pack(v) for k, v in images.items()},
            "state": _pack(state),
            "prompt": prompt,
        }
        if simple is not None:
            request["simple"] = dict(simple, prev=_pack(np.asarray(simple["prev"], dtype=np.float32)))
        if self.conn is None:
            raise RuntimeError(f"SLA server is not running; see {self.log_path}:\n{self._tail()}")
        # Send the request and wait for the reply at most infer_timeout_s in all, and only while the server process
        # is alive. A server that stops reading can block send() (large images fill the socket), so it runs in a
        # helper thread.
        deadline = time.monotonic() + self.infer_timeout_s
        sent = {}

        def send():
            try:
                self.conn.send(request)
            except BaseException as exc:  # noqa: BLE001 - handed to the calling thread
                sent["error"] = exc

        sender = threading.Thread(target=send, daemon=True)
        sender.start()
        try:
            while True:
                sender.join(0.2)
                if not sender.is_alive():
                    break
                self._check(deadline, sender)
            if "error" in sent:
                raise sent["error"]
            while not self.conn.poll(0.2):
                self._check(deadline)
            reply = self.conn.recv()
        except (OSError, EOFError) as exc:
            self._abort(f"SLA server connection lost during inference ({exc!r}; exit code {self.process.poll()})")
        if "error" in reply:
            raise RuntimeError(f"SLA server inference failed:\n{reply['error']}")
        return _unpack(reply["actions"])

    def _check(self, deadline, sender=None):
        if self.process.poll() is not None:
            self._abort(f"SLA server exited with code {self.process.returncode} during inference", sender)
        if time.monotonic() > deadline:
            self._abort(f"no reply from the SLA server within {self.infer_timeout_s:g} s", sender)

    def _abort(self, reason, sender=None):
        """Stop the server (a late reply must not answer a later request) and raise with the end of its log."""
        process = getattr(self, "process", None)
        if process is not None and process.poll() is None:
            process.kill()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
        if sender is not None:
            sender.join(1.0)  # a send blocked on the dead server fails now
        conn, self.conn = getattr(self, "conn", None), None
        if conn is not None:
            try:
                conn.close()
            except OSError:
                pass
        if getattr(self, "_log", None) is not None:
            self._log.close()
            self._log = None
        raise RuntimeError(f"{reason}; see {self.log_path}:\n{self._tail()}")

    def close(self):
        conn = getattr(self, "conn", None)
        if conn is not None:
            try:
                conn.send({"cmd": "close"})
                conn.close()
            except (OSError, EOFError):
                pass
            self.conn = None
        process = getattr(self, "process", None)
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        if getattr(self, "_log", None) is not None:
            self._log.close()
            self._log = None


class SLAModel:
    """Client-side model: observation window, prompt, and the per-episode state of the post-processing."""

    def __init__(
        self,
        server,
        task_name,
        prompt,
        exec_steps,
        joint_limits,
        clip_gripper,
        clip_gripper_state,
        lock_left_arm,
        new_episode_gap_s,
        inference_device,
        blend_window=None,
        blend_decay="linear",
        assists=None,
        blend_prefix=4,
    ):
        self.server = server
        self.task_name = task_name
        self.prompt = prompt
        self.exec_steps = int(exec_steps)
        self.joint_limits = None if joint_limits is None else np.asarray(joint_limits, dtype=np.float64)
        self.clip_gripper = bool(clip_gripper)
        self.clip_gripper_state = bool(clip_gripper_state)
        self.lock_left_arm = bool(lock_left_arm)
        self.new_episode_gap_s = new_episode_gap_s
        self.inference_device = inference_device
        window = _as_float_or_none(blend_window)
        self.blend_window = int(window) if window else self.exec_steps
        if blend_decay not in ("linear", "quadratic", "exp"):
            raise ValueError(f"blend_decay must be linear, quadratic or exp, not {blend_decay!r}")
        self.blend_decay = blend_decay
        self.blend_prefix = int(blend_prefix)
        self.chunk = None  # the latest inferred chunk (left arm parked where applicable)
        self.plan_end = 0  # its rows before plan_end are executed before the next inference
        self.seg = None  # post-processed actions of self.chunk from row seg_off, executed from seg[seg_row]
        self.seg_tensors = None  # the same, as env actions
        self.seg_off = 0
        self.seg_row = 0
        self.instruction = None
        self.observation_window = None
        self.held_left = None  # left joints + gripper held at the episode's first observation (lock_left_arm)
        # Per-task assists (grasp_assist.py); their per-episode state is created with the episode's first chunk.
        self.assists = assists or {}
        # Only the actions final under the readings so far, per eval() call, for the tasks with a step-wise assist.
        a = self.assists
        self.one_action = bool(a.get("vertical_arms")) or any(a.get(k) is not None for k in ("left_park", "place_shift"))
        self.feedback_due = False  # one-action tasks: the readings after the last action are still to be observed
        self.vertical = None  # {arm: VerticalGrasp}
        self.left_park = None  # LeftPark
        self.place = None  # PlaceShift
        self.grip_latch = {}
        # What the previous eval() call returned / saw, for new_episode().
        self.last_obs = None
        self.last_counter = None
        self.last_return_time = None
        self.env_restarted = False

    def set_language(self, instruction):
        self.instruction = instruction

    def update_observation_window(self, images, state):
        self.observation_window = {"images": images, "state": state}

    def get_action(self):
        """Infer a chunk; after the first of an episode, with the unexecuted rest of the previous one."""
        assert self.observation_window is not None, "update observation_window first!"
        simple = None
        if self.chunk is not None:
            simple = {
                "prev": np.array(self.chunk[self.plan_end :, :STATE_DIM], dtype=np.float64),
                "delay": self.blend_prefix,
                "window": self.blend_window,
                "decay": self.blend_decay,
            }
        self.chunk = np.asarray(
            self.server.infer(
                self.observation_window["images"], self.observation_window["state"], self.instruction, simple
            )
        )
        return self.chunk

    def set_segment(self, off, n, park=True):
        """n actions of the chunk from row `off`, post-processed (left arm parked first if `park`), executed next."""
        chunk = self.park_chunk(self.chunk, self.observation_window["state"], off) if park else self.chunk
        self.seg = self.postprocess(chunk, off, n)
        self.seg_off, self.seg_row = off, 0

    def start_assists(self):
        """Per-episode state of the task's assists, created with the episode's first chunk."""
        if self.vertical is not None:
            return
        a = self.assists
        park = a.get("left_park")
        self.left_park = grasp_assist.LeftPark(park, a["limits"]) if park is not None else None
        arms = a.get("vertical_arms", "")
        if self.left_park is not None:
            arms = arms.replace("L", "")  # the parked left arm keeps its park pose
        self.vertical = {arm: grasp_assist.VerticalGrasp(arm, a.get("vertical"), a["limits"]) for arm in arms}
        place = a.get("place_shift")
        self.place = grasp_assist.PlaceShift(place, a["limits"]) if place is not None else None
        self.grip_latch = {}

    def park_chunk(self, chunk, state, off=0):
        """The chunk with the left arm parked (left_park_tasks); it replaces the stored chunk, so the rest handed to
        the next inference is what was executed. Row `off` is the next one to be executed."""
        self.start_assists()
        if self.left_park is None:
            return chunk
        chunk = np.array(chunk, dtype=np.float64)
        chunk[:, :STATE_DIM] = self.left_park.apply(chunk[:, :STATE_DIM], state[LEFT_ARM], off)
        self.chunk = chunk
        return chunk

    def observe(self, observation):
        """After every executed step: the joint and gripper readings for the assists' detectors."""
        if not self.vertical and self.left_park is None and self.place is None:
            return
        state = _to_numpy(observation["robot"]["qpos"][0]).astype(np.float64).reshape(-1)[:STATE_DIM]
        width = float(self.assists.get("gripper_width_m", 0.1))
        for arm, vertical in self.vertical.items():
            col = 0 if arm == "L" else 7
            vertical.observe(state[col : col + 6], state[col + 6] * width)
        if self.left_park is not None:
            self.left_park.observe(state[7:13], state[13] * width)
        if self.place is not None:
            self.place.observe(state[7:13], state[13] * width)

    def step_assists(self, action, ahead=0):
        """The action with the vertical grasp and the place shift applied, right before it is executed (both follow
        the readings step by step; `ahead`: computed that many steps in advance), then clipped to the joint limits."""
        action = np.array(action, dtype=np.float64)
        for vertical in self.vertical.values():
            vertical.apply(action[None], ahead)
        if self.place is not None:
            self.place.apply(action, ahead)
        if self.joint_limits is not None:
            for joints in ARM_JOINTS:
                action[joints] = np.clip(action[joints], self.joint_limits[:, 0], self.joint_limits[:, 1])
        return action

    def final_actions(self, env):
        """One-action tasks: the next actions of the segment that no reading still to come can change (at least the
        next one), as env actions. The assists' ready_steps() bound how far ahead the readings cannot reach. An action
        that would change the place shift's state, or its offset while placing (a release logs it), ends the batch
        before it: it is computed again in its own call, after the readings before it."""
        n = len(self.seg) - self.seg_row
        for assist in list(self.vertical.values()) + ([self.place] if self.place is not None else []):
            n = min(n, assist.ready_steps())
        actions = []
        for i in range(max(1, n)):
            if not (self.vertical or self.place is not None):
                actions.append(self.seg_tensors[self.seg_row + i])
                continue
            saved = copy.deepcopy((self.vertical, self.place))
            action = self.step_assists(self.seg[self.seg_row + i], i)
            place = saved[1]
            if i and place is not None and (
                self.place.state != place.state
                or (place.state == "placing" and not np.array_equal(self.place.off, place.off))
            ):
                self.vertical, self.place = saved
                break
            actions.append(encode_action(action, env))
        return actions

    def assist_events(self):
        """New (step, text) events of the assists since the last call, for the log."""
        sources = [(f"vertical grasp {arm}", vertical) for arm, vertical in (self.vertical or {}).items()]
        if self.left_park is not None:
            sources.append(("left park", self.left_park))
        if self.place is not None:
            sources.append(("place shift", self.place))
        events = []
        for name, source in sources:
            events += [(k, f"{name}: {text}") for k, text in source.log]
            source.log = []
        return sorted(events)

    def postprocess(self, actions, off=0, n=None):
        """n (default exec_steps) actions of the chunk from row `off`, with the left-arm hold, the task's assists and
        the joint / gripper clipping applied."""
        actions = np.array(actions[off : off + (n or self.exec_steps), :STATE_DIM], dtype=np.float64)
        if self.lock_left_arm and self.held_left is not None:
            actions[:, LEFT_ARM] = self.held_left
        if self.joint_limits is not None and not (self.vertical or self.place is not None):  # else in step_assists
            for joints in ARM_JOINTS:
                actions[:, joints] = np.clip(actions[:, joints], self.joint_limits[:, 0], self.joint_limits[:, 1])
        rules = self.assists.get("gripper_thresholds") or {}
        for arm, col in (("left", GRIPPERS[0]), ("right", GRIPPERS[1])):
            if rules.get(arm):
                for i in range(len(actions)):
                    actions[i, col] = grasp_assist.gripper_command(actions[i, col], rules[arm], self.grip_latch, arm)
        if self.clip_gripper:
            actions[:, GRIPPERS] = np.clip(actions[:, GRIPPERS], 0.0, 1.0)
        return actions

    def reset(self):
        self.feedback_due = False
        self.chunk = None
        self.plan_end = 0
        self.seg = None
        self.seg_tensors = None
        self.seg_off = 0
        self.seg_row = 0
        self.instruction = None
        self.observation_window = None
        self.held_left = None
        self.vertical = None
        self.left_park = None
        self.place = None
        self.grip_latch = {}
        self.last_obs = None
        self.last_counter = None
        self.last_return_time = None
        self.env_restarted = False


def _resolve(path, root):
    path = os.path.expanduser(str(path))
    return path if os.path.isabs(path) else os.path.join(root, path)


def resolve_checkpoint(usr_args):
    """(checkpoint dir, train config name) for usr_args['task_name'] from checkpoints.yml, unless overridden."""
    task_name = canonical_task(usr_args.get("task_name"))
    with open(_resolve(usr_args.get("checkpoints_file") or "checkpoints.yml", POLICY_ROOT)) as f:
        table = yaml.safe_load(f)
    entry = (table.get("tasks") or {}).get(task_name) or table.get("default") or {}
    config = usr_args.get("train_config_name") or entry.get("config")
    checkpoint = usr_args.get("checkpoint_path")
    if checkpoint:
        checkpoint = os.path.abspath(os.path.expanduser(str(checkpoint)))
    elif entry.get("hf_subdir"):
        checkpoint = os.path.join(_resolve(table.get("local_root") or "checkpoints", POLICY_ROOT), entry["hf_subdir"])
    if not config or not checkpoint:
        raise ValueError(
            f"no SLA checkpoint / config for task {task_name!r}: add it to checkpoints.yml or set "
            "checkpoint_path and train_config_name"
        )
    if not os.path.isdir(os.path.join(checkpoint, "params")):
        raise FileNotFoundError(f"{checkpoint}/params not found (run policy/sla/download_checkpoints.py)")
    return checkpoint, config


def task_exec_steps(settings, task_name):
    """exec_steps if set (a command-line override), else the task's entry in task_exec_steps, else default_exec_steps."""
    value = _as_float_or_none(settings.get("exec_steps"))
    if value is None:
        table = {canonical_task(k): v for k, v in dict(settings.get("task_exec_steps") or {}).items()}
        value = table.get(task_name, settings.get("default_exec_steps", 10))
    value = int(value)
    if not 1 <= value <= ACTION_HORIZON:
        raise ValueError(f"exec_steps must be 1-{ACTION_HORIZON} (the chunk length), not {value}")
    return value


def task_assists(settings, task_name):
    """The task's entries of vertical_grasp_tasks, left_park_tasks and gripper_thresholds (grasp_assist.py)."""

    def table(key):
        return {canonical_task(k): v for k, v in _as_dict(settings.get(key), key).items()}

    arm = str(table("vertical_grasp_tasks").get(task_name) or "off").strip().lower()
    if arm not in ("off", "none", "false", "left", "right", "both"):
        raise ValueError(f"vertical_grasp_tasks[{task_name}] must be left, right or both, not {arm!r}")
    vertical = _as_dict(settings.get("vertical_grasp"), "vertical_grasp")
    shift = table("vertical_grasp_shift_m").get(task_name)
    if shift is not None:
        vertical["shift_m"] = float(shift)
    if not 0.0 <= float(vertical.get("shift_m", 0.0)) <= 0.06:
        raise ValueError(f"vertical grasp shift must be 0-0.06 m, not {vertical.get('shift_m')}")
    park = None
    if task_name in {canonical_task(t) for t in _as_list(settings.get("left_park_tasks"))}:
        park = _as_dict(settings.get("left_park"), "left_park")
    place = table("place_shift_tasks").get(task_name)
    if place is not None:
        place = _as_dict(place, f"place_shift_tasks[{task_name}]")
        if not all(abs(float(place.get(k, 0.0))) <= 0.05 for k in ("dx_m", "dz_m")):
            raise ValueError(f"place_shift_tasks[{task_name}]: dx_m and dz_m must be within 0.05 m")
        place = place or None
    thresholds = _as_dict(table("gripper_thresholds").get(task_name), f"gripper_thresholds[{task_name}]")
    for side, rule in thresholds.items():
        if side not in ("left", "right") or not isinstance(rule, dict):
            raise ValueError(f"gripper_thresholds[{task_name}] takes left / right rules, not {side!r}: {rule!r}")
        unknown = set(rule) - {"close_below", "close_to", "open_above", "full_open_above"}
        if unknown or not all(0.0 <= float(v) <= 1.0 for v in rule.values() if v is not None):
            raise ValueError(f"gripper_thresholds[{task_name}][{side}]: values 0-1, unknown keys {sorted(unknown)}")
        if float(rule.get("close_to") or 0.0) >= float(rule.get("close_below") or 0.0) > 0:
            raise ValueError(f"gripper_thresholds[{task_name}][{side}]: close_to must be below close_below")
    return {
        "vertical_arms": {"left": "L", "right": "R", "both": "LR"}.get(arm, ""),
        "vertical": vertical,
        "left_park": park,
        "place_shift": place,
        "gripper_thresholds": thresholds,
        "limits": np.asarray(settings.get("assist_joint_limits") or settings["joint_limits"], dtype=np.float64),
        "gripper_width_m": float(settings.get("gripper_width_m", 0.1)),
    }


def get_model(usr_args):
    """Start the SLA server for usr_args['task_name'] and return the client model.

    deploy_policy.yml next to this file gives the defaults; usr_args (the evaluator's config) override them."""
    settings = load_settings(usr_args)
    task_name = canonical_task(settings.get("task_name"))
    exec_steps = task_exec_steps(settings, task_name)
    prefix = int(settings.get("blend_prefix", 4))
    if not (1 <= prefix < exec_steps and prefix + exec_steps <= ACTION_HORIZON):
        raise ValueError(
            f"blend_prefix must be 1 to min(exec_steps - 1, {ACTION_HORIZON} - exec_steps) for exec_steps "
            f"{exec_steps}, not {prefix}"
        )
    checkpoint, config = resolve_checkpoint(settings)
    prompt = settings.get("prompt") or TASK_PROMPTS.get(task_name)
    python = (
        settings.get("sla_python")
        or os.environ.get("SLA_PYTHON")
        or os.path.join(POLICY_ROOT, ".venv", "bin", "python")
    )
    if not os.path.exists(python):
        raise FileNotFoundError(f"SLA python not found: {python} (see policy/sla/README.md)")
    log_dir = settings.get("server_log_dir") or os.path.join("eval_result", "sla_server_logs")
    log_path = os.path.abspath(
        os.path.join(log_dir, f"server_{task_name}_{time.strftime('%Y%m%d_%H%M%S')}_" f"{os.getpid()}.log")
    )
    # Without CUDA_VISIBLE_DEVICES, JAX would reserve memory on every GPU: give the server the evaluation GPU only.
    extra_env = {}
    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        extra_env["CUDA_VISIBLE_DEVICES"] = str(settings.get("gpu_id", 0))
    server = SLAServer(
        python,
        checkpoint,
        config,
        prompt or "",
        log_path,
        mem_fraction=_as_float_or_none(settings.get("server_mem_fraction")),
        start_timeout_s=float(settings.get("server_start_timeout_s", 1800)),
        drop_env=_as_list(settings.get("server_drop_env")),
        extra_env=extra_env,
        infer_timeout_s=float(settings.get("server_infer_timeout_s", 60)),
    )
    horizon = int((server.meta.get("action_shape") or [ACTION_HORIZON])[0])
    if prefix + exec_steps > horizon:
        server.close()
        raise ValueError(f"blend_prefix + exec_steps ({prefix + exec_steps}) exceeds the chunk length {horizon}")
    joint_limits = settings.get("joint_limits") if _as_bool(settings.get("clip_joints", False)) else None
    lock_left_arm = task_name in {canonical_task(t) for t in _as_list(settings.get("lock_left_arm_tasks"))}
    assists = task_assists(settings, task_name)
    model = SLAModel(
        server,
        task_name,
        prompt,
        exec_steps,
        joint_limits,
        _as_bool(settings.get("clip_gripper", True)),
        _as_bool(settings.get("clip_gripper_state", True)),
        lock_left_arm,
        _as_float_or_none(settings.get("new_episode_gap_s")),
        settings.get("pytorch_device", "cpu"),
        settings.get("blend_window"),
        settings.get("blend_decay", "linear"),
        assists,
        prefix,
    )
    print(
        f"[sla] task {task_name}: config {config}, checkpoint {checkpoint}, prompt {prompt!r}, exec_steps "
        f"{model.exec_steps}, joint clipping {'on' if model.joint_limits is not None else 'off'}, gripper clipping "
        f"{'on' if model.clip_gripper else 'off'}, left-arm hold {'on' if lock_left_arm else 'off'}, blend "
        + f"window {model.blend_window} ({model.blend_decay}), prefix {model.blend_prefix}"
        + f", {'final actions' if model.one_action else f'{model.exec_steps} actions'} per call"
        + f", vertical grasp {assists['vertical_arms'] or 'off'}"
        + (f" (shift {assists['vertical'].get('shift_m', 0.0)} m)" if assists["vertical_arms"] else "")
        + f", left park {'on' if assists['left_park'] is not None else 'off'}, place shift "
        + (json.dumps(assists["place_shift"]) if assists["place_shift"] else "off")
        + ", gripper thresholds "
        + (json.dumps(assists["gripper_thresholds"]) if assists["gripper_thresholds"] else "off"),
        flush=True,
    )
    return model


def _env_step_counter(env):
    """The env's own step counter of the current episode (EmbodiChain: elapsed_steps), or None if it has none."""
    try:
        counter = env.unwrapped.elapsed_steps
    except AttributeError:
        return None
    try:
        return int(np.asarray(_to_numpy(counter)).reshape(-1)[0])
    except (TypeError, ValueError, IndexError):
        return None


def new_episode(env, model, obs):
    """Whether this eval() call starts a new episode although reset_model() was not called.

    Only on unambiguous evidence: a false boundary makes the click_bell left arm hold a wrong pose; a missed one
    makes the new episode's first chunk blend into the old episode's last chunk, so harnesses should call
    reset_model() between episodes. A new episode if
      - the env restarted during our previous call (its step counter went back: EmbodiChain resets itself on success
        and timeout);
    otherwise never while the harness passes back the observation the previous call returned (the official loop does
    that within an episode), and else only if
      - the env's step counter is lower than when the previous call returned, or
      - more than new_episode_gap_s seconds passed since the previous call returned (within an episode the harness
        calls back right away; between episodes the scene is reset by hand).
    """
    if model.observation_window is None:
        return None  # nothing to reset
    if model.env_restarted:
        return "the env restarted during the previous call"
    if obs is model.last_obs:
        return None
    counter = _env_step_counter(env)
    if counter is not None and model.last_counter is not None and counter < model.last_counter:
        return f"env step counter {model.last_counter} -> {counter}"
    if model.new_episode_gap_s is not None and model.last_return_time is not None:
        gap = time.monotonic() - model.last_return_time
        if gap > model.new_episode_gap_s:
            return f"{gap:.0f} s since the previous call"
    return None


def eval(env, model, obs):
    """One cycle: once the planned actions of the current chunk are executed, infer the next chunk from obs; then
    execute the next planned actions (for the tasks with a step-wise assist, those already final)."""
    reason = new_episode(env, model, obs)
    if reason:
        print(f"[sla] new episode without reset_model ({reason}): per-episode state reset", flush=True)
        model.reset()
    if model.observation_window is None:
        env_instruction = getattr(env, "_current_instruction", None)
        model.set_language(model.prompt or env_instruction)
        if env_instruction and env_instruction != model.instruction:
            print(
                f"[sla] using the training prompt {model.instruction!r} instead of the env instruction "
                f"{env_instruction!r}",
                flush=True,
            )
    if model.feedback_due:
        model.observe(obs)
        model.feedback_due = False

    inference_times_s = []
    if model.seg is None or model.seg_off + model.seg_row == model.plan_end:
        started_at = start_inference(model.inference_device)
        images, state = encode_obs(obs, model.clip_gripper_state)
        if model.lock_left_arm and model.held_left is None:
            model.held_left = state[LEFT_ARM].astype(np.float64)
        first = model.chunk is None
        model.update_observation_window(images, state)
        model.get_action()
        if first:
            model.plan_end = model.exec_steps - model.blend_prefix
            model.set_segment(0, model.plan_end)
        elif model.one_action:
            # The first blend_prefix rows follow the previous chunk, parked with it; the rest is parked when it is due
            # (without a left park, nothing in the rest waits for later readings: one segment).
            model.plan_end = model.exec_steps
            model.set_segment(0, model.blend_prefix if model.left_park is not None else model.plan_end, park=False)
        else:
            model.plan_end = model.exec_steps
            model.set_segment(0, model.plan_end)
        model.seg_tensors = [encode_action(action, env) for action in model.seg]
        finish_inference(started_at, inference_times_s, model.inference_device)
    elif model.seg_row == len(model.seg):  # one-action tasks: the rest of the chunk's plan
        model.set_segment(model.seg_off + len(model.seg), model.plan_end - model.seg_off - len(model.seg))
        model.seg_tensors = [encode_action(action, env) for action in model.seg]

    final_obs, info, truncated = obs, None, False
    counter = _env_step_counter(env)
    if model.one_action:
        # Hand-written corrections from the latest readings: only the actions they can no longer change.
        actions = model.final_actions(env)
    else:
        actions = [model.seg_tensors[row] for row in range(model.seg_row, len(model.seg))]
    last_row = model.seg_row + len(actions)
    for action_tensor in actions:
        final_obs, reward, terminated, truncated, info = env.step(action_tensor)
        model.seg_row += 1
        previous, counter = counter, _env_step_counter(env)
        if previous is not None and counter is not None and counter < previous:
            model.env_restarted = True  # the env reset itself (EmbodiChain does on success / timeout)
        if env.get_wrapper_attr("is_task_success")():
            break
        if torch.as_tensor(truncated).any():
            break
        if model.one_action and model.seg_row < last_row:
            model.observe(final_obs)  # the readings after the last action are observed in the next call
    model.feedback_due = model.one_action
    for step, text in model.assist_events():
        print(f"[sla] step {step}: {text}", flush=True)
    model.last_obs, model.last_counter, model.last_return_time = final_obs, counter, time.monotonic()
    return final_obs, info, truncated, inference_times_s


def reset_model(model):
    model.reset()
