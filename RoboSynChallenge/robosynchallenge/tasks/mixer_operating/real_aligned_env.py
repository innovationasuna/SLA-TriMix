"""Mixer-only collection environment with physical switch and strict acceptance."""

from __future__ import annotations
import os, json, time, hashlib
import numpy as np
import torch
from embodichain.lab.gym.envs import EmbodiedEnv
from embodichain.lab.gym.utils.registration import register_env
from .real_aligned_expert import MixerRealAlignedExpert


def angle(R):
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def tilt(R):
    return float(np.degrees(np.arccos(np.clip(R[2, 2], -1, 1))))


@register_env("MixerOperatingGrid9", max_episode_steps=1000)
class MixerOperatingGrid9Env(EmbodiedEnv):
    def __init__(self, cfg=None, **kwargs):
        super().__init__(cfg, **kwargs)
        self.action_config = kwargs.get("action_config", {})
        self.mix_cfg = self.action_config.get("python_expert", {})
        self._mix_meta = None
        self._mix_track = None
        self._sw_target = None
        self._mix_episode = 0
        self._mix_failures = []
        ecfg = self.mix_cfg.get("expert", {})
        rng = np.random.default_rng(self.cfg.seed)
        if ecfg.get("planner") == "demo_replay":  # replay of the real demos (demo_expert.py)
            from .demo_expert import MixerDemoExpert

            self._mix_expert = MixerDemoExpert(self, rng, ecfg)
        else:
            self._mix_expert = MixerRealAlignedExpert(self, rng, ecfg)

    def _object(self, uid):
        obj = (
            self.sim.get_articulation(uid)
            if uid == "beaker_mixer"
            else self.sim.get_rigid_object(uid)
        )
        return obj.get_local_pose(to_matrix=True)[0].cpu().numpy().astype(float)

    def create_demo_action_list(self, *args, **kwargs):
        fails = []
        act = None
        for n in range(int(self.mix_cfg.get("plan_attempts", 40))):
            act, meta = self._mix_expert.plan()
            if act is not None:
                break
            fails.append(meta)
        self._mix_failures = fails
        if act is None:
            self._write(
                {
                    "event": "plan_failed",
                    "saved": False,
                    "plan_failures": fails,
                    "layout": getattr(self, "_mix_layout", {}),
                }
            )
            return None
        meta["plan_attempts"] = n + 1
        meta["issued_action_sha256"] = hashlib.sha256(
            np.asarray(act, dtype="<f4").tobytes(order="C")
        ).hexdigest()
        self.start_tracking(meta)
        return torch.as_tensor(act, dtype=torch.float32)[:, None, :]

    def start_tracking(self, meta):
        self._mix_meta = meta
        self._mix_track = {
            "k": 0,
            "initial_beaker": self._object("beaker"),
            "initial_mixer": self._object("beaker_mixer"),
            "max_lift": 0.0,
            "mixer_move": 0.0,
            "mixer_rotation": 0.0,
            "max_joint_step": 0.0,
            "min_joint_margin": 9.0,
            "held_gap_mm": [],
            "switch_peak": -9.0,
            "first_switch": None,
            "switch_min_after_flip": 9.0,
            "switch_contact_after_release": False,
            "official_contact": False,
            "switch_peak_impulse": 0.0,
            "release_move": 0.0,
            "release_tilt": 0.0,
            "release_pose": None,
            "previous_q": None,
        }

    def _write(self, row):
        led = os.environ.get("MIXER_LEDGER")
        if not led:
            return
        os.makedirs(os.path.dirname(os.path.abspath(led)), exist_ok=True)
        with open(led, "a") as f:
            f.write(
                json.dumps(
                    {"time": time.time(), "episode": self._mix_episode, **row},
                    ensure_ascii=False,
                )
                + "\n"
            )

    def _grip(self, side):
        ids = self.robot.get_joint_ids(f"{side}_eef", remove_mimic=False)
        return float(self.robot.get_qpos()[0, ids].abs().sum()) * 1000

    def _contact(self):
        sensor = self.sim.get_sensor("mixer_switch_contact")
        if sensor is None:
            return 0.0
        data = sensor.get_data()
        valid = data["is_valid"]
        if not valid.any():
            return 0.0
        return float(data["impulse"][valid].max())

    def _switch_bistable(self):
        """The real rocker snaps to its end once pushed past the middle: the toggle drive (stiffness from the config)
        aims at the off end until the angle passes +band, then at the on end (and back below -band)."""
        band = self._mix_expert.cfg.get("switch_bistable_band")
        if band is None:
            return
        lim = abs(float(self._mix_expert.cfg["switch_off"]))
        m = self.sim.get_articulation("beaker_mixer")
        q = float(m.get_qpos()[0, 0])
        tgt = self._sw_target
        if q > band:
            tgt = lim
        elif q < -band:
            tgt = -lim
        if tgt != self._sw_target:
            m.set_qpos(torch.tensor([[tgt]], dtype=torch.float32), target=True)
            self._sw_target = tgt

    def compute_task_state(self, **kwargs):
        f = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._switch_bistable()
        tr = getattr(self, "_mix_track", None)
        if tr is None:
            return f, f, {}
        meta = self._mix_meta
        k = tr["k"]
        B = meta["bounds"]
        bp = self._object("beaker")
        mp = self._object("beaker_mixer")
        sw = float(self.sim.get_articulation("beaker_mixer").get_qpos()[0, 0])
        tr["max_lift"] = max(tr["max_lift"], bp[2, 3] - tr["initial_beaker"][2, 3])
        tr["mixer_move"] = max(
            tr["mixer_move"],
            float(np.linalg.norm(mp[:3, 3] - tr["initial_mixer"][:3, 3])),
        )
        tr["mixer_rotation"] = max(
            tr["mixer_rotation"], angle(mp[:3, :3] @ tr["initial_mixer"][:3, :3].T)
        )
        aids = sum(
            [
                list(self.robot.get_joint_ids(s + "_arm", remove_mimic=True))
                for s in ["left", "right"]
            ],
            [],
        )
        q = self.robot.get_qpos()[0, aids].cpu().numpy()
        lim = self.robot.body_data.qpos_limits[0, aids].cpu().numpy()
        tr["min_joint_margin"] = min(
            tr["min_joint_margin"],
            float(np.minimum(q - lim[:, 0], lim[:, 1] - q).min()),
        )
        if tr["previous_q"] is not None:
            tr["max_joint_step"] = max(
                tr["max_joint_step"], float(np.abs(q - tr["previous_q"]).max())
            )
        tr["previous_q"] = q
        if B["right"]["R2_hold"][0] <= k < B["right"]["R4_open"][0]:
            tr["held_gap_mm"].append(self._grip("right"))
        if k == B["right"]["R4_open"][1]:
            tr["release_pose"] = bp.copy()
        if tr["release_pose"] is not None and k < B["right"]["R5_exit"][1]:
            rp = tr["release_pose"]
            tr["release_move"] = max(
                tr["release_move"], float(np.linalg.norm(bp[:3, 3] - rp[:3, 3]))
            )
            tr["release_tilt"] = max(
                tr["release_tilt"], angle(bp[:3, :3] @ rp[:3, :3].T)
            )
        tr["switch_peak"] = max(tr["switch_peak"], sw)
        if sw > 0 and tr["first_switch"] is None:
            tr["first_switch"] = k
        if tr["first_switch"] is not None:
            tr["switch_min_after_flip"] = min(tr["switch_min_after_flip"], sw)
        impulse = self._contact()
        contact = impulse > 0.001
        tr["switch_peak_impulse"] = max(tr["switch_peak_impulse"], impulse)
        # Preserve the upstream 0.01 impulse threshold on the new switch link.
        tr["official_contact"] |= impulse >= 0.01
        if contact and k >= B["right"]["R4_open"][0]:
            tr["switch_contact_after_release"] = True
        tr["final_beaker"] = bp
        tr["final_mixer"] = mp
        tr["final_switch"] = sw
        tr["right_gap_mm"] = self._grip("right")
        tr["left_gap_mm"] = self._grip("left")
        tr["k"] += 1
        return f, f, {"switch_angle": torch.tensor([sw], device=self.device)}

    def accept(self):
        tr = self._mix_track
        meta = self._mix_meta
        if tr is None or "final_beaker" not in tr:
            return {"ok": False, "fail": ["not_executed"]}
        fail = []
        bp = tr["final_beaker"]
        mp = tr["final_mixer"]
        ex = self._mix_expert
        sm = meta.get("mixer_scale", 1.0)
        cross = mp[:3, 3] + mp[:3, :3] @ (np.array(ex.cfg["cross_offset"]) * sm)
        xy = float(np.linalg.norm(bp[:2, 3] - cross[:2]))
        dz = float(bp[2, 3] - (mp[2, 3] + sm * ex.cfg["platform_height"]))
        t = tilt(bp[:3, :3])
        official = bool(
            t < 60
            and np.linalg.norm(bp[:2, 3] - mp[:2, 3]) <= 0.08
            and tr["official_contact"]
        )
        checks = {
            "complete": tr["k"] >= meta["T"],
            "lift": tr["max_lift"] >= 0.10,
            "cup_xy": xy <= 0.03,
            "cup_height": abs(dz) < 0.01,
            "cup_upright": t < 10,
            "switch_final": tr["final_switch"] > 0,
            "switch_stays_on": tr["first_switch"] is not None
            and tr["switch_min_after_flip"] > 0,
            "switch_order": tr["first_switch"] is not None
            and tr["first_switch"] >= meta["bounds"]["right"]["R4_open"][0],
            "switch_contact": tr["switch_contact_after_release"],
            "mixer_move": tr["mixer_move"] <= 0.005,
            "mixer_rotation": tr["mixer_rotation"] <= 2,
            "right_open": tr["right_gap_mm"] >= 82.0,
            "left_closed": tr["left_gap_mm"] < 3.0,
            "release_move": tr["release_move"] <= 0.005,
            "release_tilt": tr["release_tilt"] <= 5.0,
            "joint_step": tr["max_joint_step"] <= 0.055,
            "joint_limits": tr["min_joint_margin"] >= -0.002,
            "clearance": bool(meta.get("clearance"))
            and not meta.get("clearance", {}).get("fail", []),
        }
        # Geometric separation of both hands from their targets at the end.
        for s in ["left", "right"]:
            q = self.robot.get_qpos()[0, ex.ids[s]].cpu().numpy()
            P = ex.fk(s, q)[:3, 3]
            if s == "right":
                checks["right_departed"] = np.linalg.norm(P - bp[:3, 3]) > 0.09
            else:
                swp = (
                    self.sim.get_articulation("beaker_mixer")
                    .get_link_pose(link_name="switch", to_matrix=True)[0]
                    .cpu()
                    .numpy()
                )
                tip = swp[:3, 3] + swp[:3, :3] @ np.array(ex.cfg["switch_tip_local"])
                checks["left_departed"] = np.linalg.norm(P - tip) > 0.015
        checks["distractors"] = not any(
            getattr(getattr(hook, "__self__", None), "_pushed", False)
            for hook in getattr(self, "after_demo_plan_hooks", []) or []
        )
        fail = [k for k, v in checks.items() if not v]
        return {
            "ok": not fail,
            "fail": fail,
            "checks": {k: bool(v) for k, v in checks.items()},
            "official_success": official,
            "official_contact_mapping": "new_switch_link_impulse_ge_0.01",
            "switch_peak_impulse": tr["switch_peak_impulse"],
            "cup_xy_m": xy,
            "cup_bottom_height_error_m": dz,
            "cup_tilt_deg": t,
            "max_lift_m": tr["max_lift"],
            "mixer_move_m": tr["mixer_move"],
            "mixer_rotation_deg": tr["mixer_rotation"],
            "final_switch_rad": tr["final_switch"],
            "first_switch_step": tr["first_switch"],
            "switch_min_after_flip_rad": tr["switch_min_after_flip"],
            "release_move_m": tr["release_move"],
            "release_tilt_deg": tr["release_tilt"],
            "max_joint_step": tr["max_joint_step"],
            "min_joint_margin": tr["min_joint_margin"],
            "held_gap_mm_quantiles": (
                np.percentile(tr["held_gap_mm"], [0, 10, 50, 90, 100]).tolist()
                if tr["held_gap_mm"]
                else []
            ),
            "right_final_gap_mm": tr["right_gap_mm"],
            "left_final_gap_mm": tr["left_gap_mm"],
        }

    def is_task_success(self, **kwargs):
        return (
            torch.tensor([self.accept()["ok"]], dtype=torch.bool, device=self.device)
            if getattr(self, "_mix_track", None)
            else torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        )

    def reset(self, seed=None, options=None):
        if getattr(self, "_mix_track", None) is not None:
            acc = self.accept()
            actual_success = bool(self.is_task_success().reshape(-1)[0])
            saved = (
                acc["ok"] and actual_success and (options or {}).get("save_data", True)
            )
            acc["distractors_ok"] = actual_success or not acc["ok"]
            self._write(
                {
                    "event": "execution",
                    "saved": saved,
                    "meta": self._mix_meta,
                    "accept": acc,
                    "plan_failures": self._mix_failures,
                }
            )
            self._mix_episode += 1
        obs, info = super().reset(seed=seed, options=options)
        self._sw_target = float(self._mix_expert.cfg["switch_off"])   # the layout event put the switch at its off end
        self._mix_meta = None
        self._mix_track = None
        return obs, info
