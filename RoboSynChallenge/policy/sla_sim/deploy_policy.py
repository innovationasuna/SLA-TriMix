# ----------------------------------------------------------------------------
# SLA policy adapter for RoboSynChallenge simulation evaluation (client side).
#
# Same interface and stepping as policy/pi05/deploy_policy.py:
#   - get_model(usr_args) -> model
#   - eval(env, model, obs) -> obs, info, truncated, inference_times
#   - reset_model(model) -> None
# The SLA model runs in its own venv as a websocket server (sla_server.py, started by eval.sh);
# this adapter only builds the observation the way the training repack does and steps the env.
# ----------------------------------------------------------------------------

import atexit
import json
import os

import numpy as np
import torch

from openpi_client import websocket_client_policy as _websocket_client_policy
from policy.inference_timing import finish_inference, start_inference

# Gripper columns of the 14-dim state (left 6 joints + gripper, right 6 joints + gripper).
GRIPPER_DIMS = (6, 13)


def _format_env_action(action, env):
    """Convert one 14-dim absolute joint target into the torch action EmbodiChain accepts."""
    action_array = np.asarray(action, dtype=np.float32).reshape(-1)
    env_action_dim = int(np.prod(env.unwrapped.single_action_space.shape))
    if action_array.shape[0] < env_action_dim:
        raise ValueError(f"Policy action has dim {action_array.shape[0]}, but env expects {env_action_dim}.")
    action_tensor = torch.as_tensor(action_array[:env_action_dim], dtype=torch.float32, device=env.unwrapped.device)
    return action_tensor.unsqueeze(0)


def _to_numpy(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _any(flag):
    if isinstance(flag, torch.Tensor):
        return bool(flag.any().item())
    return bool(np.any(flag))


def encode_obs(obs):
    """EmbodiChain observation -> SLA inputs (keys of the training repack transform).

    images: cam_high / cam_left_wrist / cam_right_wrist as (H, W, 3) uint8, full resolution (the
    model resizes to 224x224 itself, exactly as in training); joint_state: (14,) float32 with the
    grippers clipped to [0, 1] like the training converters."""
    images = {
        "cam_high": np.ascontiguousarray(_to_numpy(obs["sensor"]["cam_high"]["color"][0, ..., :3]).astype(np.uint8)),
        "cam_left_wrist": np.ascontiguousarray(_to_numpy(obs["sensor"]["cam_left_wrist"]["color"][0, ..., :3]).astype(np.uint8)),
        "cam_right_wrist": np.ascontiguousarray(_to_numpy(obs["sensor"]["cam_right_wrist"]["color"][0, ..., :3]).astype(np.uint8)),
    }
    state = _to_numpy(obs["robot"]["qpos"][0]).astype(np.float32).copy()
    if state.shape[0] == 14:
        state[list(GRIPPER_DIMS)] = np.clip(state[list(GRIPPER_DIMS)], 0.0, 1.0)
    return images, state


class _DistractorTracker:
    """Per-episode distractor facts for the evaluation report (off unless SLA_EVAL_EPISODE_LOG is set).

    At the first policy call of an episode (the scene as reset): which pool distractors are on the table (within 1.5 m
    horizontally and 0.5 m vertically of the bell), their distance to the bell, and whether one touches the bell
    (< 1 cm) or lies on it. Every env step: each placed distractor's displacement and tilt since the start, and whether
    one moved (> 2 cm or > 15 deg, the collection's rejection rule) before the first success. One JSON line per
    episode, in evaluation order (match with the run's evaluation_metrics.json by episode index / seed).
    """

    MOVE_XY, MOVE_TILT, TOUCH = 0.02, 15.0, 0.01

    def __init__(self, path):
        self.path, self.rec, self.ref, self.n = path, None, {}, 0
        atexit.register(self.flush)

    @staticmethod
    def _pose(obj):
        return obj.get_local_pose(to_matrix=True)[0].float().cpu().numpy()

    @staticmethod
    def _world(obj, M):
        try:
            v = obj.get_vertices(scale=True)[0].float().cpu().numpy()
            if len(v) > 600:
                v = v[np.linspace(0, len(v) - 1, 600).astype(int)]
            return v @ M[:3, :3].T + M[:3, 3]
        except Exception:  # noqa: BLE001
            return M[None, :3, 3]

    def _bell_points(self, sim):
        art = sim.get_articulation("button")
        M = self._pose(art)
        pts = []
        try:
            for _, vf in art.body_data.link_vert_face.items():
                v = vf[0].cpu().numpy() if torch.is_tensor(vf[0]) else np.asarray(vf[0])
                pts.append(np.asarray(v, dtype=np.float64).reshape(-1, 3))
        except Exception:  # noqa: BLE001
            pass
        if pts:
            v = np.concatenate(pts)
            try:
                v = v * float(np.asarray(art.get_body_scale()[0]).reshape(-1)[0])
            except Exception:  # noqa: BLE001
                pass
            return M, v @ M[:3, :3].T + M[:3, 3], "link_vertices"
        return M, None, "pose_only"

    def start(self, env):
        self.flush()
        sim = env.unwrapped.sim
        Mb, bell_pts, method = self._bell_points(sim)
        center = Mb[:3, 3]
        if bell_pts is not None:
            radius = float(np.max(np.hypot(*(bell_pts[:, :2] - center[:2]).T)))
            top = float(bell_pts[:, 2].max())
        else:
            radius, top = 0.06, float(center[2]) + 0.06
        self.ref, near = {}, []
        for uid in sim.get_rigid_object_uid_list():
            if not uid.startswith("distractor_pool_"):
                continue
            obj = sim.get_rigid_object(uid)
            M = self._pose(obj)
            if np.hypot(*(M[:2, 3] - center[:2])) > 1.5 or abs(M[2, 3] - center[2]) > 0.5:
                continue  # parked off the table this episode
            self.ref[uid] = (obj, M)
            w = self._world(obj, M)
            d_xy = np.hypot(*(w[:, :2] - center[:2]).T)
            gap = float(d_xy.min() - radius)  # < 0: overlaps the bell footprint
            on = bool(np.any((d_xy < radius) & (w[:, 2] > top - 0.01)))
            near.append({"uid": uid, "center_dist": round(float(np.hypot(*(M[:2, 3] - center[:2]))), 4),
                         "edge_gap": round(gap, 4), "on_bell": on})
        near.sort(key=lambda r: r["edge_gap"])
        self.rec = {"episode": self.n, "bell_xy": [round(float(x), 4) for x in center[:2]], "bell_radius": round(radius, 4),
                    "bell_geometry": method, "n_distractors": len(self.ref), "closest": near[:3],
                    "touch_at_start": any(r["edge_gap"] < self.TOUCH for r in near),
                    "on_bell_at_start": any(r["on_bell"] for r in near),
                    "steps": 0, "first_success_step": None, "moved_before_success": False, "moved_items": {},
                    "max_xy": 0.0, "max_tilt_deg": 0.0}
        self.n += 1

    def step(self, success):
        r = self.rec
        if r is None:
            return
        r["steps"] += 1
        for uid, (obj, M0) in self.ref.items():
            M1 = self._pose(obj)
            xy = float(np.hypot(*(M1[:2, 3] - M0[:2, 3])))
            tilt = float(np.degrees(np.arccos(np.clip(M0[:3, 2] @ M1[:3, 2], -1.0, 1.0))))
            r["max_xy"], r["max_tilt_deg"] = max(r["max_xy"], round(xy, 4)), max(r["max_tilt_deg"], round(tilt, 2))
            if (xy > self.MOVE_XY or tilt > self.MOVE_TILT) and r["first_success_step"] is None:
                r["moved_before_success"] = True
                r["moved_items"].setdefault(uid, {"step": r["steps"], "xy": round(xy, 4), "tilt_deg": round(tilt, 2)})
        if success and r["first_success_step"] is None:
            r["first_success_step"] = r["steps"]

    def flush(self):
        if self.rec is not None and self.path:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(self.rec) + "\n")
        self.rec = None


_TRACKER = _DistractorTracker(os.environ["SLA_EVAL_EPISODE_LOG"]) if os.environ.get("SLA_EVAL_EPISODE_LOG") else None


class SLAClient:
    def __init__(self, host, port, pi0_step, pytorch_device):
        # WebsocketClientPolicy waits until the server accepts connections (model load + JIT).
        self.client = _websocket_client_policy.WebsocketClientPolicy(host=host, port=port)
        self.pi0_step = pi0_step
        self.pytorch_device = pytorch_device
        self.instruction = None
        self.observation_window = None
        print(f"connected to SLA server {host}:{port}; metadata {self.client.get_server_metadata()}")

    def set_language(self, instruction):
        self.instruction = instruction

    def update_observation_window(self, images, state):
        self.observation_window = {"images": images, "joint_state": state, "prompt": self.instruction}

    def get_action(self):
        assert self.observation_window is not None, "update observation_window first!"
        return np.asarray(self.client.infer(self.observation_window)["actions"])

    def reset(self):
        self.instruction = None
        self.observation_window = None


def get_model(usr_args):
    """usr_args: server_host (default 127.0.0.1), server_port, pi0_step (steps executed per inference)."""
    return SLAClient(host=usr_args.get("server_host") or "127.0.0.1", port=int(usr_args["server_port"]),
                     pi0_step=int(usr_args.get("pi0_step", 10)), pytorch_device=usr_args.get("pytorch_device", "cpu"))


def eval(env, model, obs):
    """One inference, then execute the first pi0_step actions (same as the pi0.5 adapter)."""
    if model.observation_window is None:
        model.set_language(getattr(env, "_current_instruction", None))
        if _TRACKER is not None:
            _TRACKER.start(env)
    inference_times_s = []
    started_at = start_inference(model.pytorch_device)
    images, state = encode_obs(obs)
    model.update_observation_window(images, state)
    actions = model.get_action()[: model.pi0_step]
    action_tensors = [_format_env_action(a, env) for a in actions]
    finish_inference(started_at, inference_times_s, model.pytorch_device)

    final_obs, info, truncated = obs, None, False
    for action_tensor in action_tensors:
        final_obs, reward, terminated, truncated, info = env.step(action_tensor)
        success = env.get_wrapper_attr("is_task_success")()
        if _TRACKER is not None and not _any(truncated):  # a truncating step auto-resets the scene
            _TRACKER.step(_any(success))
        if success:
            break
        if _any(truncated):
            break
        images, state = encode_obs(final_obs)
        model.update_observation_window(images, state)
    return final_obs, info, truncated, inference_times_s


def reset_model(model):
    model.reset()
