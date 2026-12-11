# ----------------------------------------------------------------------------
# Copyright (c) 2021-2026 DexForce Technology Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ----------------------------------------------------------------------------

from __future__ import annotations

import json
import math
import os
import time
from typing import Dict, Optional, Tuple

import numpy as np
import torch

from embodichain.lab.gym.envs import EmbodiedEnv, EmbodiedEnvCfg
from embodichain.lab.gym.utils.registration import register_env
from embodichain.utils import logger
from robosynchallenge.managers.events import visualize_rigid_body_pose
from embodichain_tasks.tableware.base_agent_env import BaseAgentEnv
from .action_bank import HandleBasketActionBank
from .real_aligned_expert import BASKET, MILK_HALF, TABLE_Z, HandleBasketRealAlignedExpert

__all__ = [
    "HandleBasketEnv",
    "HandleBasketTestEnv",
    "HandleBasketAgentEnv",
]


def b_hold_right(k, bR):
    return bR["close"][1] + 3 <= k < bR["open"][0]


@register_env("HandleBasket", max_episode_steps=600)
class HandleBasketEnv(EmbodiedEnv):
    def __init__(self, cfg: EmbodiedEnvCfg = None, **kwargs):
        super().__init__(cfg, **kwargs)

        action_config = kwargs.get("action_config", None)
        if action_config is not None:
            self.action_config = action_config

        # Defaults used by handle_basket action config.
        self.milk_grasp_pose_object = np.eye(4, dtype=np.float32)
        self.basket_grasp_pose_object = np.eye(4, dtype=np.float32)
        self.milk_grasp_offset = 0.0
        self.basket_grasp_offset = 0.0
        self.milk_pose_orig = np.eye(4, dtype=np.float32)
        self.basket_pose_orig = np.eye(4, dtype=np.float32)
        self.milk_xy_random_center = np.zeros(2, dtype=np.float32)
        self.basket_xy_random_center = np.zeros(2, dtype=np.float32)

        self.agent_qpos_flip_ids = [3, 4]
        self.agent_qpos_flip_threshold = 3.455751918948773
        self.agent_qpos_flip_mode = "delta"
        # Keep old pose prior optional so v2 configs can use raw registered poses.
        self.use_legacy_pose_prior = bool(kwargs.get("use_legacy_pose_prior", False))

        self._success_flag = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        self._hb_origin_captured = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        self._hb_stable_steps = torch.zeros(
            self.num_envs, dtype=torch.long, device=self.device
        )
        self._hb_skip_first_eval = True
        self._hb_orig_basket_xy = None  # (num_envs, 2)
        self._hb_orig_basket_z = None  # (num_envs,)
        # Real-aligned expert (action_config {"python_expert": {...}}): per-episode random parameters, acceptance
        # checks of the real end state and a JSONL ledger (env var HB_LEDGER).
        self._hb_cfg = (getattr(self, "action_config", None) or {}).get("python_expert")
        self._hb_meta, self._hb_track, self._hb_episode, self._hb_eval = None, None, 0, None
        if self._hb_cfg is not None:
            self._hb_rng = np.random.default_rng(self.cfg.seed)
            ecfg = self._hb_cfg.get("expert", {})
            if ecfg.get("planner") == "demo_replay":   # replay of the real demos (demo_expert.py)
                from .demo_expert import HandleBasketDemoExpert

                self._hb_expert = HandleBasketDemoExpert(self, self._hb_rng, ecfg)
            else:
                self._hb_expert = HandleBasketRealAlignedExpert(self, self._hb_rng, ecfg)

    @staticmethod
    def _to_matrix4(data: np.ndarray | torch.Tensor | list | tuple) -> np.ndarray:
        arr = np.asarray(data)
        if arr.ndim == 3:
            arr = arr[0]
        return arr

    @staticmethod
    def _apply_legacy_pose_prior(pose: np.ndarray, obj_name: str) -> np.ndarray:
        """Apply legacy carry_basket object-pose priors used in v1 pipeline.

        In old carry_basket scene setup:
        - basket pose was post-multiplied by Rx(90deg)
        - milk orientation was pre-rotated by Rz(-19deg)
        """
        out_pose = np.asarray(pose, dtype=np.float32).copy()

        if obj_name == "basket":
            rot_x = np.eye(4, dtype=np.float32)
            c, s = np.cos(np.deg2rad(90.0)), np.sin(np.deg2rad(90.0))
            rot_x[:3, :3] = np.array(
                [[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float32
            )
            out_pose = out_pose @ rot_x
        elif obj_name == "milk":
            c, s = np.cos(np.deg2rad(-19.0)), np.sin(np.deg2rad(-19.0))
            rot_z = np.array(
                [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32
            )
            out_pose[:3, :3] = rot_z @ out_pose[:3, :3]

        return out_pose

    def _sync_carry_basket_runtime_attrs(self) -> None:
        """Sync old-style runtime attrs from current affordances/scene state.

        The carry_basket action config still references attrs like
        `milk_xy_random_center` and `basket_xy_random_center`. In v2, these may
        stay at zeros unless we refresh them from current object poses.
        """
        aff = getattr(self, "affordance_datas", {})

        def _first_existing(*keys: str) -> np.ndarray | None:
            for key in keys:
                if key in aff:
                    return self._to_matrix4(aff[key]).astype(np.float32)
            return None

        milk_pose = _first_existing("milk_pose", "milk_pose_orig")
        basket_pose = _first_existing("basket_pose", "basket_pose_orig")
        milk_grasp_pose_obj = _first_existing(
            "milk_grasp_pose_object",
            "milk_milk_grasp_pose_object",
        )
        basket_grasp_pose_obj = _first_existing(
            "basket_grasp_pose_object",
            "basket_basket_grasp_pose_object",
        )

        if milk_pose is not None:
            self.milk_pose_orig = milk_pose
        if basket_pose is not None:
            self.basket_pose_orig = basket_pose
        if milk_grasp_pose_obj is not None:
            self.milk_grasp_pose_object = milk_grasp_pose_obj
        if basket_grasp_pose_obj is not None:
            self.basket_grasp_pose_object = basket_grasp_pose_obj

        if self.use_legacy_pose_prior:
            # Keep action config aligned with legacy carry_basket pose conventions.
            self.milk_pose_orig = self._apply_legacy_pose_prior(self.milk_pose_orig, "milk")
            self.basket_pose_orig = self._apply_legacy_pose_prior(self.basket_pose_orig, "basket")

        self.milk_xy_random_center = np.asarray(self.milk_pose_orig[:2, 3], dtype=np.float32)
        self.basket_xy_random_center = np.asarray(self.basket_pose_orig[:2, 3], dtype=np.float32)

    def get_arm_fk(
        self, qpos: np.ndarray, control_part: str, is_world_coordinates=True
    ) -> np.ndarray:
        xpos = self.robot.compute_fk(
            name=control_part, qpos=torch.as_tensor(qpos), to_matrix=True
        ).squeeze(0)

        # the xpos computed from robot is in the local arena frame, which is equivalent to world frame of the
        # old version.
        return xpos.cpu().numpy()

    def get_arm_ik(
        self,
        target_xpos: np.ndarray,
        is_left: bool,
        qpos_seed: np.ndarray = None,
    ) -> Tuple[bool, np.ndarray]:
        xpos = torch.as_tensor(target_xpos, dtype=torch.float32, device=self.device)

        control_part = "left_arm" if is_left else "right_arm"
        seed = None if qpos_seed is None else torch.as_tensor(qpos_seed, dtype=torch.float32, device=self.device)

        try:
            ret, qpos = self.robot.compute_ik(name=control_part, pose=xpos, qpos_seed=seed)
        except TypeError:
            try:
                ret, qpos = self.robot.compute_ik(name=control_part, pose=xpos, joint_seed=seed)
            except TypeError:
                ret, qpos = self.robot.compute_ik(xpos, seed, control_part)

        return ret.all().item(), qpos.squeeze(0).cpu().numpy()

    def _get_arm_fk(self, qpos: np.ndarray, uid: str, is_world_coordinates: bool = True) -> np.ndarray:
        return self.get_arm_fk(qpos=qpos, control_part=uid, is_world_coordinates=is_world_coordinates)

    def _get_arm_ik(
        self,
        target_xpos: np.ndarray,
        is_left: bool = True,
        qpos_seed: np.ndarray | None = None,
    ) -> Tuple[bool, np.ndarray]:
        return self.get_arm_ik(target_xpos=target_xpos, is_left=is_left, qpos_seed=qpos_seed)

    def action_bank_compute_ik(
        self,
        target_xpos: np.ndarray | torch.Tensor,
        qpos_seed: np.ndarray | torch.Tensor | None,
        control_part: str,
    ):
        """IK adapter for action-bank utils.get_ik_ret/get_ik_qpos.

        Expected signature is (target_xpos, qpos_seed, control_part), matching
        cached_ik() call style in gym.utils.misc.
        """
        pose = torch.as_tensor(target_xpos, dtype=torch.float32, device=self.device)
        seed = (
            None
            if qpos_seed is None
            else torch.as_tensor(qpos_seed, dtype=torch.float32, device=self.device)
        )
        return self.robot.compute_ik(pose=pose, joint_seed=seed, name=control_part)

    def adapt_cobotmagic_grasp_pose(self, pose: np.ndarray) -> np.ndarray:
        """Apply legacy CobotMagic grasp orientation adaptation.

        Old carry_basket logic remapped local grasp axes for CobotMagic so IK
        targets match gripper convention. Keep this as a no-op for other robots.
        """
        robot_uid = str(getattr(self.robot, "uid", ""))
        robot_name = self.robot.__class__.__name__
        if "cobotmagic" not in robot_uid.lower() and "cobotmagic" not in robot_name.lower():
            return pose

        adapted_pose = np.asarray(pose).copy()
        old_x = adapted_pose[:3, 0].copy()
        adapted_pose[:3, 0] = -adapted_pose[:3, 1]
        adapted_pose[:3, 1] = old_x
        return adapted_pose

    def find_nearest_valid_pose(self, pose: np.ndarray, select_arm: str, xpos_resolution: float = 0.02) -> np.ndarray:
        # Fallback implementation for configs that request this helper in rejected_processes.
        return pose

    def create_demo_action_list(self, *args, **kwargs):
        logger.log_info("Create demo action list for HandleBasket Task.")

        if self._hb_cfg is not None:
            fails = []
            act = None
            for attempt in range(int(self._hb_cfg.get("plan_attempts", 40))):
                act, meta = self._hb_expert.plan()
                if act is not None:
                    break
                cl = (getattr(self, "_hb", None) or {}).get("cells") or {}
                fails.append(f"{meta}@m{cl.get('milk')}b{cl.get('basket')}" if cl else meta)   # reason@cells
            self._hb_plan_failures = getattr(self, "_hb_plan_failures", []) + fails
            if act is None:
                logger.log_warning(f"Real-aligned handle_basket expert: planning failed {fails[-5:]}")
                return None
            meta["plan_attempts"] = attempt + 1
            self._hb_meta = meta
            self._hb_start_track()
            logger.log_info(f"Real-aligned handle_basket demo: {len(act)} steps ({meta['kind']}, corr {meta['corr']}).", color="green")
            return torch.as_tensor(act, dtype=torch.float32)[:, None, :]

        if self.action_config is None:
            logger.log_error("No action_config found in env, please check again.")

        self._sync_carry_basket_runtime_attrs()

        self._init_action_bank(HandleBasketActionBank, self.action_config)
        action_list = self.create_expert_demo_action_list(*args, **kwargs)

        if action_list is None:
            return action_list

        logger.log_info(
            f"Demo action list created with {len(action_list)} steps.", color="green"
        )
        return action_list

    def create_expert_demo_action_list(self, **kwargs):
        if hasattr(self, "action_bank") is False or self.action_bank is None:
            logger.log_error("Action bank is not initialized. Cannot create expert demo action list.")

        ret = self.action_bank.create_action_list(self, self.graph_compose, self.packages)

        if ret is None:
            logger.log_warning("Failed to generate expert demo action list.")
            return None

        left_arm_joints = self.robot.get_joint_ids(name="left_arm", remove_mimic=True)
        right_arm_joints = self.robot.get_joint_ids(name="right_arm", remove_mimic=True)
        left_eef_joints = self.robot.get_joint_ids(name="left_eef", remove_mimic=True)
        right_eef_joints = self.robot.get_joint_ids(name="right_eef", remove_mimic=True)

        total_traj_num = ret[list(ret.keys())[0]].shape[-1]
        num_active_joints = len(self.active_joint_ids)
        actions = torch.zeros((total_traj_num, self.num_envs, num_active_joints), dtype=torch.float32)

        global_to_active_idx = {
            joint_id: active_idx for active_idx, joint_id in enumerate(self.active_joint_ids)
        }

        for key, joints in [
            ("left_arm", left_arm_joints),
            ("left_eef", left_eef_joints),
            ("right_arm", right_arm_joints),
            ("right_eef", right_eef_joints),
        ]:
            if key in ret:
                local_action_data = torch.as_tensor(ret[key].T, dtype=torch.float32)
                for i, joint_id in enumerate(joints):
                    if joint_id in global_to_active_idx:
                        active_idx = global_to_active_idx[joint_id]
                        actions[:, 0, active_idx] = local_action_data[:, i]

        return actions

    # ------------------------------------------------------------------ real-aligned collection
    def _hb_obj(self, uid):
        return self.sim.get_rigid_object(uid).get_local_pose(to_matrix=True)[0].cpu().numpy().astype(np.float64)

    def _hb_gn(self, q, lim, side):
        """Normalised gripper opening from both finger joints (the simulated fingers are not coupled; see
        robosynchallenge.managers.observations.symmetric_gripper_qpos)."""
        g = [int(i) for i in self.robot.get_joint_ids(f"{side}_eef")]
        return float(np.mean([(q[i] - lim[i, 0]) / (lim[i, 1] - lim[i, 0]) for i in g]))

    def _hb_tcp(self, q, side):
        ids = self.robot.get_joint_ids(f"{side}_arm", remove_mimic=True)
        return self.robot.compute_fk(qpos=torch.as_tensor(q[ids], dtype=torch.float32, device=self.device)[None],
                                     name=f"{side}_arm", to_matrix=True)[0].cpu().numpy()

    def _hb_start_track(self):
        q = self.robot.get_qpos()[0].cpu().numpy()
        self._hb_track = {"k": 0, "milk0": self._hb_obj("milk").tolist(), "basket0": self._hb_obj("basket").tolist(), "q_prev": q,
                          "max_step": 0.0, "limit_margin": 9.0, "milk_lift": 0.0, "basket_lift": 0.0, "carry_min_lift": 9.0,
                          "tilt_at_open": None, "hold": {}, "pre_push": {"milk": 0.0, "basket": 0.0},
                          "success_end": False, "end": {}}

    def _hb_step(self):
        t, m = self._hb_track, self._hb_meta
        t["k"] += 1
        k = t["k"] - 1  # index of the action just executed
        r = self.robot
        q = r.get_qpos()[0].cpu().numpy()
        lim = r.body_data.qpos_limits[0].cpu().numpy()
        bL, bR = m["bounds"]["left"], m["bounds"]["right"]
        for side in ("left", "right"):
            ids = r.get_joint_ids(f"{side}_arm", remove_mimic=True)
            t["max_step"] = max(t["max_step"], float(np.abs(q[ids] - t["q_prev"][ids]).max()))
            b = m["bounds"][side]
            w0, w1 = (b["L1"][0], b["L5up"][1]) if side == "left" else (b["R1b"][0], b["R5up"][1])
            if w0 <= k < w1:   # near the objects only: the zero start sits on j2's lower limit
                mg = np.minimum(q[ids] - lim[ids, 0], lim[ids, 1] - q[ids])
                if float(mg.min()) < t["limit_margin"]:
                    t["limit_margin"], t["limit_joint"] = float(mg.min()), f"{side}_j{int(np.argmin(mg)) + 1}@{k}"
            if b["close"][1] + 3 <= k < b["open"][0]:
                h = t["hold"].setdefault(side, [9.0, -9.0])
                gn = self._hb_gn(q, lim, side)
                h[0], h[1] = min(h[0], gn), max(h[1], gn)
                f = [int(i) for i in r.get_joint_ids(f"{side}_eef")]   # off-centre grasp: half the finger difference (m)
                off = t.setdefault("finger_offset", {}).setdefault(side, [])
                off.append(round(abs(float(q[f[0]] - q[f[-1]])) / 2, 5))
        M, Bk = self._hb_obj("milk"), self._hb_obj("basket")
        M0, B0 = np.array(t["milk0"]), np.array(t["basket0"])
        t["milk_lift"] = max(t["milk_lift"], float(M[2, 3] - M0[2, 3]))
        t["basket_lift"] = max(t["basket_lift"], float(Bk[2, 3] - B0[2, 3]))
        if k < bL["close"][0]:
            t["pre_push"]["milk"] = max(t["pre_push"]["milk"], float(np.linalg.norm(M[:2, 3] - M0[:2, 3])))
        if k < bR["close"][0]:
            t["pre_push"]["basket"] = max(t["pre_push"]["basket"], float(np.linalg.norm(Bk[:2, 3] - B0[:2, 3])))
            if "basket_moved" not in t and t["pre_push"]["basket"] > 0.005:   # first step the basket moved > 5 mm
                t["basket_moved"] = {"k": k, "left": next((n for n, (a, b_) in bL.items() if a <= k < b_), "?"),
                                     "right": next((n for n, (a, b_) in bR.items() if a <= k < b_), "?")}
        lift = float(Bk[2, 3] - B0[2, 3])
        if bR["R2"][1] <= k < bR["R3"][1]:     # carrying: the basket bottom stays >= 1 cm above the table
            t["carry_min_lift"] = min(t["carry_min_lift"], lift)
        if bR["R3"][1] <= k < bR["open"][0]:   # lowering to the release height (sampled 0.5-3.5 cm, real releases)
            t["lower_min_lift"] = min(t.get("lower_min_lift", 9.0), lift)
        ph = next((n for n, (a, b_) in bR.items() if a <= k < b_), "?")
        if ph in ("R2", "R3", "R4", "open"):   # hanging basket: largest tilt per phase
            tm = t.setdefault("tilt_max", {})
            tm[ph] = max(tm.get(ph, 0.0), round(self._hb_tilt(Bk), 2))
        if b_hold_right(k, bR):   # grip slip: the grasped handle-top point in the right TCP frame, drift from the start (m)
            sb = float((getattr(self, "_hb", None) or {}).get("basket_scale", 1.0))
            top = Bk[:3, :3] @ np.array([0.0, BASKET["handle_top"] * sb, 0.0]) + Bk[:3, 3]
            Tt = self._hb_tcp(q, "right")
            pl = Tt[:3, :3].T @ (top - Tt[:3, 3])
            if "slip_ref" not in t:
                t["slip_ref"] = pl.tolist()
            d = float(np.linalg.norm(pl - np.array(t["slip_ref"])))
            if d > t.get("slip_max", 0.0):
                t["slip_max"], t["slip_phase"] = d, ph
        hr = t["hold"].get("right")
        if hr and "jump_right" not in t and b_hold_right(k, bR) and self._hb_gn(q, lim, "right") - hr[0] > 0.05:
            # first step the right fingers are pushed open: phase, basket tilt and height (11-12 trial: 17/190)
            t["jump_right"] = {"k": k, "phase": ph, "tilt": round(self._hb_tilt(Bk), 2), "lift": round(lift, 4),
                               "gn": round(self._hb_gn(q, lim, "right"), 3)}
        if k == bR["open"][0]:
            t["tilt_at_open"] = self._hb_tilt(Bk)
        t["q_prev"] = q
        ok, det = self._hb_end_state(M, Bk, B0, q, lim, check_hands=True)
        t["success_end"], t["end"] = bool(ok), det
        return ok

    @staticmethod
    def _hb_tilt(Bk):
        return math.degrees(math.acos(float(np.clip(Bk[2, 1], -1.0, 1.0))))   # basket up axis = local y

    def _hb_end_state(self, M, Bk, B0, q, lim, check_hands=True):
        """Real end state: milk inside the basket (within the rim radius - 3 cm, below the rim), the basket back on the
        table (height within 1 cm of the start, tilt < 10 deg), moved >= 15 cm and inside the put-down range (+2 cm);
        with check_hands both grippers open and the right fingertip clear of the handle."""
        hb = getattr(self, "_hb", None) or {}
        sb = float(hb.get("basket_scale", 1.0))
        exp = (self._hb_cfg or {}).get("expert", {})
        (x0, y0), (x1, y1) = exp.get("R_put_box", [[0.42, 0.05], [0.60, 0.22]])
        dxy = float(np.linalg.norm(M[:2, 3] - Bk[:2, 3]))
        in_b = dxy <= BASKET["rim_r"] * sb - 0.03 and M[2, 3] < Bk[2, 3] + BASKET["rim_h"] * sb
        disp = float(np.linalg.norm(Bk[:2, 3] - B0[:2, 3]))
        dz = float(Bk[2, 3] - B0[2, 3])
        tilt = self._hb_tilt(Bk)
        in_put = (x0 - 0.02) <= Bk[0, 3] <= (x1 + 0.02) and (y0 - 0.02) <= Bk[1, 3] <= (y1 + 0.02)
        ok = in_b and abs(dz) < 0.01 and tilt < 10.0 and disp >= 0.15 and in_put
        det = {"milk_dxy": dxy, "milk_in": bool(in_b), "basket_dz": dz, "basket_tilt": tilt, "basket_disp": disp, "in_put": bool(in_put),
               "basket_xy": [round(float(Bk[0, 3]), 4), round(float(Bk[1, 3]), 4)]}
        if check_hands:
            gl, gr = self._hb_gn(q, lim, "left"), self._hb_gn(q, lim, "right")
            top = Bk[:3, :3] @ np.array([0.0, BASKET["handle_top"] * sb, 0.0]) + Bk[:3, 3]   # BASKET: pose frame at body scale [1, 0.5, 1]
            gap = float(self._hb_tcp(q, "right")[2, 3] - top[2])
            ok = ok and gl > 0.5 and gr > 0.5 and gap >= 0.01
            det.update({"g_left": gl, "g_right": gr, "handle_gap": gap})
        return bool(ok), det

    def _hb_eval_step(self):
        """Success for policy evaluation (no expert plan): the end state (without the hand checks) once the milk was
        lifted > 3 cm and the basket > 2 cm since the start of the episode."""
        M, Bk = self._hb_obj("milk"), self._hb_obj("basket")
        if self._hb_eval is None:
            self._hb_eval = {"milk0": M.copy(), "basket0": Bk.copy(), "lm": 0.0, "lb": 0.0}
        e = self._hb_eval
        e["lm"] = max(e["lm"], float(M[2, 3] - e["milk0"][2, 3]))
        e["lb"] = max(e["lb"], float(Bk[2, 3] - e["basket0"][2, 3]))
        if e["lm"] < 0.03 or e["lb"] < 0.02:
            return False
        ok, _ = self._hb_end_state(M, Bk, e["basket0"], None, None, check_hands=False)
        return ok

    def _hb_accept(self):
        t, m = self._hb_track, self._hb_meta
        lim = self._hb_cfg.get("accept") or {}
        hl, hr = t["hold"].get("left", [9, -9]), t["hold"].get("right", [9, -9])
        sm = float(m["scales"]["milk"])
        lw = 2 * MILK_HALF[0] * sm / 0.1           # normalised reading for the 51 mm faces (1.0 = 100 mm)
        checks = {
            "success": t["success_end"],
            "milk_lifted": t["milk_lift"] >= lim.get("milk_lift", 0.05),
            "basket_lifted": t["basket_lift"] >= lim.get("basket_lift", 0.03),
            # carrying >= 1 cm; while lowering not below the planned release height - 4 mm (11-12: the first check
            # also covered the lowering and failed every release planned below 1 cm)
            "no_drag": t["carry_min_lift"] >= lim.get("carry_min_lift", 0.01)
                       and t.get("lower_min_lift", 9.0) >= float(m["params"]["R"]["R_bottom_open"]) - 0.004,
            # opening from both fingers (11-12): ~0.51 on the 51 mm faces (real 0.508)
            "hold_left": lw - 0.05 <= hl[0] and hl[1] <= lw + 0.05 and hl[1] - hl[0] <= lim.get("hold_range", 0.05),
            "hold_right": lim.get("handle_lo", 0.06) <= hr[0] and hr[1] <= lim.get("handle_hi", 0.24) and hr[1] - hr[0] <= lim.get("hold_range", 0.05),
            "pre_push": t["pre_push"]["milk"] < 0.01 and t["pre_push"]["basket"] < 0.01,
            # spec 8 deg (starred); the hanging basket tilts 10-17 deg at the release in the first trials, flat (0.3 deg) on the table
            "tilt_at_open": t["tilt_at_open"] is not None and t["tilt_at_open"] <= lim.get("tilt_at_open", 20.0),
            "max_step": t["max_step"] <= lim.get("max_step", 0.06),
            "limits": t["limit_margin"] >= lim.get("limit_margin", 0.07),
            "length": m["T"] <= lim.get("len", 520),
        }
        return {"ok": all(checks.values()), "checks": checks}

    def _hb_write_ledger(self):
        path = os.environ.get("HB_LEDGER")
        if not path or self._hb_meta is None or self._hb_track is None:
            return None
        acc = self._hb_accept()
        saved = bool(self.is_task_success()[0])
        t = {k: v for k, v in self._hb_track.items() if k not in ("q_prev", "milk0", "basket0")}
        rec = {"time": time.strftime("%F %T"), "pid": os.getpid(), "seed": self.cfg.seed, "episode": self._hb_episode,
               "saved": saved, "accept": acc, "track": t, "meta": self._hb_meta,
               "plan_failures": getattr(self, "_hb_plan_failures", [])[-50:], "cam_check": getattr(self, "_hb_cam_rec", None),
               "precheck": (getattr(self, "_hb", None) or {}).get("precheck"),
               "precheck_rejected": getattr(self, "_hb_precheck_rej", None) or []}
        with open(path, "a") as f:
            f.write(json.dumps(rec, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)) + "\n")
        self._hb_plan_failures = []
        self._hb_precheck_rej = []
        return saved

    def _hb_check_cameras(self, obs, chk, options):
        """Near-black share of each camera right after the reset; wrist cameras over black_max are drawn again
        (the fitted wrist mount plus its random offsets can put the camera inside a mesh; same as table / click_bell)."""
        from embodichain.lab.gym.envs.managers.cfg import SceneEntityCfg
        from embodichain.lab.gym.envs.managers.randomization.visual import randomize_camera_extrinsics

        def black(o):
            return {cam: float((o["sensor"][cam]["color"][0][..., :3].max(-1).values <= 8).float().mean())
                    for cam in ("cam_high", "cam_left_wrist", "cam_right_wrist")}

        env_ids = torch.arange(self.num_envs, device=self.device)
        b = black(obs)
        rec = {"first": b, "redraws": 0}
        for _ in range(int(chk.get("max_redraw", 5))):
            bad = [c for c in chk["redraw"] if b[c] > float(chk.get("black_max", 0.2))]
            if not bad:
                break
            for cam in bad:
                randomize_camera_extrinsics(self, env_ids, entity_cfg=SceneEntityCfg(uid=cam), **chk["redraw"][cam])
            rec["redraws"] += 1
            obs = self.get_obs(**options)
            b = black(obs)
        rec["final"] = b
        self._hb_cam_rec = rec
        return obs

    def compute_task_state(self, **kwargs):
        if self._hb_cfg is not None:
            ok = self._hb_step() if self._hb_track is not None else self._hb_eval_step()
            self._hb_success = torch.tensor([bool(ok)], device=self.device)
            z = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
            return z, z, {}
        basket = self.sim.get_rigid_object("basket")
        milk = self.sim.get_rigid_object("milk")
        basket_pose = basket.get_local_pose(to_matrix=True)
        milk_pose = milk.get_local_pose(to_matrix=True)

        basket_xy = basket_pose[:, :2, 3]
        basket_z = basket_pose[:, 2, 3]
        milk_xy = milk_pose[:, :2, 3]
        milk_z = milk_pose[:, 2, 3]

        if self._hb_orig_basket_xy is None:
            self._hb_orig_basket_xy = torch.full_like(basket_xy, float("nan"))
            self._hb_orig_basket_z = torch.full_like(basket_z, float("nan"))

        # 首帧（reset 后的第一次评估）仅跳过原点采集，避免把出生帧当原点
        first_eval = getattr(self, "_hb_skip_first_eval", True)
        self._hb_skip_first_eval = False

        capture_mask = ~self._hb_origin_captured
        if (not first_eval) and capture_mask.any():
            self._hb_orig_basket_xy[capture_mask] = basket_xy[capture_mask]
            self._hb_orig_basket_z[capture_mask] = basket_z[capture_mask]
            self._hb_origin_captured[capture_mask] = True

        IN_BASKET_DIST = 0.10
        MOVE_Y_DELTA = 0.15
        Z_LIFT_DELTA = 0.01
        REQUIRED_STABLE_STEPS = 55

        dist = torch.linalg.norm(milk_xy - basket_xy, dim=-1)
        in_basket = (dist < IN_BASKET_DIST) & (milk_z > basket_z)

        y_disp = basket_xy[:, 1] - self._hb_orig_basket_xy[:, 1]
        x_disp = self._hb_orig_basket_xy[:, 0] - basket_xy[:, 0]
        z_disp = basket_z - self._hb_orig_basket_z
        picked = z_disp > Z_LIFT_DELTA
        moved_left = (y_disp > MOVE_Y_DELTA) & (picked | in_basket)

        goal_hold = moved_left & in_basket
        self._hb_stable_steps = torch.where(
            goal_hold,
            self._hb_stable_steps + 1,
            torch.zeros_like(self._hb_stable_steps),
        )
        current_success = self._hb_stable_steps >= REQUIRED_STABLE_STEPS

        self._success_flag |= current_success

        metrics = {
            "milk_basket_dist": dist,
            "basket_x_disp": x_disp,
            "basket_y_disp": y_disp,
            "basket_z_lift": z_disp,
            "in_basket": in_basket,
            "picked": picked,
            "moved_left": moved_left,
            "stable_steps": self._hb_stable_steps,
        }
        fail = torch.zeros_like(self._success_flag, dtype=torch.bool)
        success = torch.zeros_like(fail, dtype=torch.bool)
        return success, fail, metrics

    def is_task_success(self, **kwargs) -> torch.Tensor:
        """Success when the carried basket moves left with milk inside stably."""
        if self._hb_cfg is not None:
            if self._hb_track is None:  # no expert plan: policy evaluation (see _hb_eval_step)
                return getattr(self, "_hb_success", torch.zeros(self.num_envs, dtype=torch.bool, device=self.device))
            return torch.tensor([bool(self._hb_accept()["ok"])], device=self.device)
        return self._success_flag

    def reset(self, seed: Optional[int] = None, options: Optional[Dict] = None):
        if self._hb_cfg is not None and self._hb_meta is not None:
            self._hb_write_ledger()
            self._hb_episode += 1
        obs, info = super().reset(seed=seed, options=options)
        if self._hb_cfg is not None:
            self._hb_meta, self._hb_track, self._hb_eval = None, None, None
            self._hb_success = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
            chk = self._hb_cfg.get("cam_check")
            if chk:
                obs = self._hb_check_cameras(obs, chk, options or {})

        if options is None:
            options = {}
        reset_ids = options.get(
            "reset_ids",
            torch.arange(self.num_envs, dtype=torch.int32, device=self.device),
        )
        self._success_flag[reset_ids] = False
        self._hb_origin_captured[reset_ids] = False
        self._hb_stable_steps[reset_ids] = 0
        self._hb_skip_first_eval = True
        if self._hb_orig_basket_xy is not None:
            self._hb_orig_basket_xy[reset_ids] = float("nan")
            self._hb_orig_basket_z[reset_ids] = float("nan")

        return obs, info

@register_env("HandleBasketTest", max_episode_steps=600)
class HandleBasketTestEnv(HandleBasketEnv):
    def compute_task_state(self, **kwargs):
    # It is difficult to determine whether a task has failed or succeeded based on conditions,
    # and manual assessment is required.
        return torch.zeros(self.num_envs, dtype=torch.bool), torch.zeros(self.num_envs, dtype=torch.bool), {}
    def is_task_success(self, **kwargs):
        return torch.ones(self.num_envs, dtype=torch.bool)

@register_env("HandleBasketAgent", max_episode_steps=600)
class HandleBasketAgentEnv(BaseAgentEnv, HandleBasketEnv):
    def __init__(self, cfg: EmbodiedEnvCfg = None, **kwargs):
        super().__init__(cfg, **kwargs)
        super()._init_agents(**kwargs)

    def reset(self, seed: Optional[int] = None, options: Optional[Dict] = None):
        obs, info = super().reset(seed=seed, options=options)
        super().get_states()
        return obs, info
