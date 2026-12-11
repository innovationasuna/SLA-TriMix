"""Real-aligned mixer expert: independent timing with release-triggered switch operation."""

from __future__ import annotations
import math
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from robosynchallenge.tasks.table_rearrangement.real_aligned_expert import (
    TableRealAlignedExpert,
)
from robosynchallenge.tasks.click_bell.real_aligned_expert import _min_rot

SEED_R = np.array([0.404576, 1.696163, -0.373806, 0.134198, -0.561097, 0.042621])
SEED_L = np.array([0.482200, 1.821879, -0.894490, -1.042433, 0.942548, 0.873651])
DEFAULTS = {
    "max_step": 0.05,
    "table_z": 0.825,
    "grasp_forward": -0.002,
    "grasp_height": [0.036, 0.062],
    "grasp_pitch": [29.0, 44.0],
    "grasp_yaw_delta": [-3.5, 0.5],
    "platform_height": 0.079,
    "cross_offset": [0.03, -0.005, 0.0],
    # rocker switch on the left side face (assets/mixer_operating/mixer.urdf, joint "toggle" about z; off = -24 deg
    # with its -x end raised 10.9 mm over the side wall, on = +24 deg); contact offset: the raised end in the off state,
    # from the pivot
    "switch_pivot": [-0.042, 0.1008, 0.046],
    "switch_contact_offset": [-0.0175, 0.0098, 0.0],
    "switch_off": -0.4188790,
    "switch_bistable_band": 0.035,   # rad: past +-2 deg the toggle drive aims at that end (env._switch_bistable)
    "switch_tip_local": [0.0, 0.0018, 0.0],        # switch frame: centre of the rocker face (left-hand departure check)
    # fingers may touch the side face inside this box around the pivot while the left hand works the switch (mixer
    # frame, unit scale: |dx|, dz below, dz above, y from the pivot plane outwards); the box reaches up to the top
    # edge of the side face because the real hands come down onto the switch from above along the face
    "switch_window": [0.035, 0.022, 0.04, 0.03],
    "switch_push_distance": [0.024, 0.030],
    "switch_gripper_table": 0.05,   # left gripper base over the table from the final approach to the switch to the lift-off
    "clearance": False,
    "fixed_parameters": False,
}


class MixerRealAlignedExpert(TableRealAlignedExpert):
    def __init__(self, env, rng, cfg=None):
        super().__init__(env, rng, {**DEFAULTS, **(cfg or {})})
        self.cfg = {**DEFAULTS, **(cfg or {})}

    def fk_fast(self, side, q):
        if not hasattr(self, "_fk_origins"):
            import xml.etree.ElementTree as ET
            from pathlib import Path

            root = ET.parse(
                Path(__file__).resolve().parents[3]
                / "assets/CobotMagicArm/CobotMagicWithGripperV100.urdf"
            ).getroot()
            self._fk_origins = []
            for i in range(1, 7):
                j = root.find(f"joint[@name='joint{i}']/origin")
                M = np.eye(4)
                M[:3, :3] = Rotation.from_euler(
                    "xyz", np.fromstring(j.get("rpy"), sep=" ")
                ).as_matrix()
                M[:3, 3] = np.fromstring(j.get("xyz"), sep=" ")
                self._fk_origins.append(M)
            self._fk_verified = set()
        T = np.eye(4)
        T[:3, 3] = [0.233, 0.30 if side == "left" else -0.30, 0.835]
        for M, a in zip(self._fk_origins, q):
            ca, sa = np.cos(a), np.sin(a)
            Z = np.array([[ca, -sa, 0, 0], [sa, ca, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
            T = T @ M @ Z
        T[:3, 3] += T[:3, 2] * 0.143
        T[:3, :3] = T[:3, :3] @ np.diag([-1.0, -1.0, 1.0])
        if side not in self._fk_verified:
            native = super().fk(side, q)
            if np.max(np.abs(T - native)) > 1e-4:
                raise ValueError(
                    "numpy_fk_mismatch_" + str(float(np.max(np.abs(T - native))))
                )
            self._fk_verified.add(side)
        return T

    def fk(self, side, q):
        return self.fk_fast(side, q)

    def cached_native_ik(self, side, T, seed):
        # The collection robot has a fixed root. Reuse the upstream solver and its fixed base transform.
        if not hasattr(self, "_ik_base_inv"):
            self._ik_base_inv = {}
            self._ik_checked = set()
        solver = self.env.robot._solvers[side + "_arm"]
        if side not in self._ik_base_inv:
            base = self.env.robot.get_link_pose(
                link_name=solver.root_link_name, to_matrix=True
            )
            self._ik_base_inv[side] = torch.inverse(base)
        target = torch.as_tensor(T, dtype=torch.float32, device=self.dev)[None]
        qs = torch.as_tensor(np.asarray(seed), dtype=torch.float32, device=self.dev)[
            None
        ]
        ok, q = solver.get_ik(
            target_xpos=torch.bmm(self._ik_base_inv[side], target),
            qpos_seed=qs,
            return_all_solutions=False,
        )
        result = None
        if bool(ok.reshape(-1)[0]):
            result = q.reshape(-1, 6)[0].cpu().numpy().astype(float)
            if np.any(np.abs(result[3:5] - np.asarray(seed)[3:5]) > 3.4557):
                result = None
        if side not in self._ik_checked:
            ref = super().ik(side, T, seed)
            if (ref is None) != (result is None) or (
                ref is not None and np.max(np.abs(ref - result)) > 1e-4
            ):
                raise ValueError("cached_native_ik_mismatch")
            self._ik_checked.add(side)
        return result

    def ik(self, side, T, seed):
        seed = np.asarray(seed, dtype=float)
        if side == "right":
            # Keep the real demo's small wrist roll while pitch changes; yaw follows the radial reach.
            # Locking a world yaw through q5=0 forces an artificial pi wrist flip.
            from scipy.optimize import least_squares

            lim = self.env.robot.body_data.qpos_limits[0, self.ids[side]].cpu().numpy()
            free = [0, 1, 2, 4]
            base = seed.copy()
            base[3] = 0.08
            base[5] = 0.04
            pitch = math.asin(float(np.clip(-T[2, 2], -1, 1)))

            def residual(x):
                qq = base.copy()
                qq[free] = x
                F = self.fk_fast(side, qq)
                return np.r_[
                    5 * (F[:3, 3] - T[:3, 3]),
                    0.25 * (math.asin(float(np.clip(-F[2, 2], -1, 1))) - pitch),
                ]

            fit = least_squares(
                residual,
                np.clip(base[free], lim[free, 0] + 1e-5, lim[free, 1] - 1e-5),
                bounds=(lim[free, 0] + 1e-6, lim[free, 1] - 1e-6),
                max_nfev=40,
                ftol=1e-8,
                xtol=1e-8,
                gtol=1e-8,
            )
            base[free] = fit.x
            F = self.fk_fast(side, base)
            if (
                np.linalg.norm(F[:3, 3] - T[:3, 3]) < 0.001
                and abs(math.asin(float(np.clip(-F[2, 2], -1, 1))) - pitch) < 0.02
            ):
                return base
            return None
        q = self.cached_native_ik(side, T, seed)
        if q is not None and np.abs(q - seed).max() < 0.5:
            return q
        # Near a wrist singularity, a local solve preserves continuity; acceptance still checks pose residuals.
        from scipy.optimize import least_squares

        lim = self.env.robot.body_data.qpos_limits[0, self.ids[side]].cpu().numpy()
        lo = np.maximum(lim[:, 0] + 1e-5, seed - 0.45)
        hi = np.minimum(lim[:, 1] - 1e-5, seed + 0.45)
        if np.any(lo >= hi):
            return q

        def residual(x):
            F = self.fk_fast(side, x)
            return np.r_[
                4 * (F[:3, 3] - T[:3, 3]),
                0.3 * Rotation.from_matrix(T[:3, :3].T @ F[:3, :3]).as_rotvec(),
                0.002 * (x - seed),
            ]

        fit = least_squares(
            residual,
            np.clip(seed, lo + 1e-6, hi - 1e-6),
            bounds=(lo, hi),
            diff_step=0.001,
            max_nfev=35,
            ftol=1e-6,
            xtol=1e-6,
            gtol=1e-6,
        )
        F = self.fk_fast(side, fit.x)
        err = np.linalg.norm(F[:3, 3] - T[:3, 3])
        rot = np.linalg.norm(Rotation.from_matrix(T[:3, :3].T @ F[:3, :3]).as_rotvec())
        if err < 0.001 and rot < 0.035:
            return fit.x
        return q

    def ik_line(self, side, Ta, Tb, seed, step=0.01):
        from scipy.spatial.transform import Slerp

        n = max(2, int(math.ceil(np.linalg.norm(Tb[:3, 3] - Ta[:3, 3]) / step)) + 1)
        sl = Slerp([0, 1], Rotation.from_matrix([Ta[:3, :3], Tb[:3, :3]]))
        q = np.array(seed)
        qs = []
        for t in np.linspace(0, 1, n)[1:]:
            M = np.eye(4)
            M[:3, :3] = sl([t]).as_matrix()[0]
            M[:3, 3] = (1 - t) * Ta[:3, 3] + t * Tb[:3, 3]
            qn = self.ik(side, M, q)
            if qn is None:
                self.last_ik_failure = {"kind": "ik", "xyz": M[:3, 3].round(4).tolist()}
                return None
            if np.abs(qn - q).max() > 0.5:
                self.last_ik_failure = {
                    "kind": "jump",
                    "jump": float(np.abs(qn - q).max()),
                    "xyz": M[:3, 3].round(4).tolist(),
                }
                return None
            qs.append(qn)
            q = qn
        return qs

    def sample(self):
        g = self.rng

        def u(a, b):
            return float(
                (a + b) / 2 if self.cfg["fixed_parameters"] else g.uniform(a, b)
            )

        def n(a, b):
            return (
                int(round((a + b) / 2))
                if self.cfg["fixed_parameters"]
                else int(g.integers(a, b + 1))
            )

        p = {
            "R0_delay": n(5, 28),
            "R0": n(38, 70),
            "R1": n(41, 88),
            "R1c": n(5, 7),
            "R2_hold": n(7, 21),
            "carry": n(58, 97),
            "R4_open": n(3, 6),
            "R5": n(42, 142),
            "height": u(*self.cfg["grasp_height"]),
            "pitch": u(*self.cfg["grasp_pitch"]),
            "yaw_delta": u(*self.cfg["grasp_yaw_delta"]),
            "lift_pitch": u(18.0, 38.0),
            "pre_d": u(0.07, 0.08),
            "pre_h": u(0.01, 0.05),
            "lift": u(0.14, 0.19),
            "release": u(0.84, 1.0),
            "place_dz": u(-0.004, 0.005),
            "retreat_h": u(0.079, 0.146),
            "end": [
                u(0.375, 0.458),
                u(-0.233, -0.105),
                self.cfg["table_z"] + u(0.21, 0.28),
            ],
            "L0_move": bool(g.random() < 0.7),
            "L0_delay": n(5, 45),
            "L0": n(20, 40),
            "wait": [u(0.39, 0.52), u(0.28, 0.33), self.cfg["table_z"] + u(0.21, 0.31)],
            "L1_delay": n(39, 66),
            "L1": n(14, 23),
            "L2": n(40, 78),
            "L3": n(12, 54),
            "L3_hold": n(5, 13),
            "L4": n(7, 15),
            "left_pitch": u(34, 58),
            "left_yaw": u(-72, -35),
            "push_yaw": u(190, 235),
            "push_d": u(*self.cfg["switch_push_distance"]),
            "leave_h": u(0.01, 0.09),
            "correction": "none",
        }
        r = g.random()
        if not self.cfg["fixed_parameters"]:
            p["correction"] = "right" if r < 0.1 else ("left" if r < 0.2 else "none")
        p["correction_offset"] = u(0.02, 0.05 if p["correction"] == "right" else 0.04)
        p["correction_hold"] = n(3, 8)
        p["leave_side"] = bool(g.random() < 0.30)
        if self.cfg["fixed_parameters"]:
            p["L0_move"] = False
        return p

    def orientation(self, side, yaw, pitch):
        ref = self.fk(side, SEED_R if side == "right" else SEED_L)[:3, :3]
        y, p = math.radians(yaw), math.radians(pitch)
        z = np.array(
            [math.cos(p) * math.cos(y), math.cos(p) * math.sin(y), -math.sin(p)]
        )
        return _min_rot(ref[:, 2], z) @ ref

    def plan(self):
        p = self.sample()
        e = self.env
        tz = self.cfg["table_z"]
        sm = float(getattr(e, "_mix_layout", {}).get("mixer_scale", 1.0))
        q0 = {
            s: e.robot.get_qpos()[0, self.ids[s]].cpu().numpy().astype(float)
            for s in ["left", "right"]
        }
        bp = (
            e.sim.get_rigid_object("beaker")
            .get_local_pose(to_matrix=True)[0]
            .cpu()
            .numpy()
        )
        mp = (
            e.sim.get_articulation("beaker_mixer")
            .get_local_pose(to_matrix=True)[0]
            .cpu()
            .numpy()
        )
        parts = {"left": [], "right": []}
        bounds = {"left": {}, "right": {}}
        current = {s: q.copy() for s, q in q0.items()}

        def add(side, name, x):
            start = sum(len(a) for _, a in parts[side])
            parts[side].append((name, x))
            bounds[side][name] = [start, start + len(x)]
            current[side] = x[-1].copy()

        def hold(side, name, n):
            add(side, name, np.repeat(current[side][None], int(n), 0))

        def move(side, name, T, n, line=True, seed=None):
            qa = current[side]
            Ta = self.fk(side, qa)
            if line:
                qs = self.ik_line(side, Ta, T, qa, step=0.012)
                if not qs:
                    raise ValueError(
                        name + "_ik_line:" + str(getattr(self, "last_ik_failure", None))
                    )
            else:
                q = self.ik(side, T, qa if seed is None else seed)
                if q is None:
                    raise ValueError(name + "_ik")
                qs = [q]
            add(side, name, self.segment(side, [qa] + qs, n))

        def pose(P, R):
            T = np.eye(4)
            T[:3, 3] = P
            T[:3, :3] = R
            return T

        try:
            yaw = (
                math.degrees(math.atan2(bp[1, 3] + 0.30, bp[0, 3] - 0.233))
                + p["yaw_delta"]
            )
            R = self.orientation("right", yaw, p["pitch"])
            z = R[:, 2]
            Pg = bp[:3, 3].copy()
            Pg[2] = tz + p["height"]
            Pg[:2] += self.cfg["grasp_forward"] * z[:2]
            Ppre = Pg - p["pre_d"] * z + np.array([0, 0, p["pre_h"]])
            Tg = pose(Pg, R)
            hold("right", "R0_delay", p["R0_delay"])
            Pcor = Ppre.copy()
            Pcor[1] += p["correction_offset"] if p["correction"] == "right" else 0
            move("right", "R0", pose(Pcor, R), p["R0"], False, SEED_R)
            if p["correction"] == "right":
                hold("right", "R0_corr_hold", p["correction_hold"])
                move("right", "R0_correct", pose(Ppre, R), 12)
            move("right", "R1", Tg, p["R1"])
            hold("right", "R1c", p["R1c"])
            hold("right", "R2_hold", p["R2_hold"])
            Rlift = self.orientation("right", yaw, p["lift_pitch"])
            Plift = Pg + np.array([0, 0, min(p["lift"], 0.075)])
            move("right", "R2", pose(Plift, Rlift), round(0.28 * p["carry"]))
            target = mp[:3, 3] + mp[:3, :3] @ (np.array(self.cfg["cross_offset"]) * sm)
            Pp = target.copy()
            yaw_p = (
                math.degrees(math.atan2(target[1] + 0.30, target[0] - 0.233))
                + p["yaw_delta"]
            )
            Rp = self.orientation("right", yaw_p, p["pitch"])
            zp = Rp[:, 2]
            Pp[:2] += self.cfg["grasp_forward"] * zp[:2]
            Pp[2] = (
                mp[2, 3]
                + sm * self.cfg["platform_height"]
                + p["height"]
                + p["place_dz"]
            )
            Pabove = Pp.copy()
            Pabove[2] = max(Pg[2] + p["lift"], Pp[2] + 0.06)
            move(
                "right",
                "R3",
                pose(Pabove, self.orientation("right", yaw_p, p["lift_pitch"])),
                round(0.42 * p["carry"]),
            )
            move("right", "R4", pose(Pp, Rp), round(0.30 * p["carry"]))
            hold("right", "R4_open", p["R4_open"])
            Pout = Pp - 0.095 * zp
            Pout[2] = max(Pout[2], Pp[2] + 0.025)
            move("right", "R5_exit", pose(Pout, Rp), max(15, round(0.35 * p["R5"])))
            Pend = np.array(p["end"])
            Pend[2] = max(Pend[2], Pp[2] + p["retreat_h"])
            move(
                "right",
                "R5",
                pose(Pend, self.orientation("right", yaw_p, 15.0)),
                max(20, round(0.65 * p["R5"])),
                False,
            )
            # The left hand starts closing relative to the actual right release index.
            if p["L0_move"]:
                hold("left", "L0_delay", p["L0_delay"])
                Rw = self.orientation("left", 0, 15)
                move("left", "L0", pose(np.array(p["wait"]), Rw), p["L0"], False)
            close_at = bounds["right"]["R4_open"][0] + p["L1_delay"]
            wait = close_at - sum(len(a) for _, a in parts["left"])
            if wait < 0:
                raise ValueError("left_wait_timing")
            hold("left", "L0_wait", wait)
            hold("left", "L1", p["L1"])
            Rl = self.orientation("left", p["left_yaw"], p["left_pitch"])
            Ps = mp[:3, 3] + mp[:3, :3] @ (
                (
                    np.array(self.cfg["switch_pivot"])
                    + np.array(self.cfg["switch_contact_offset"])
                )
                * sm
            )
            Psp = Ps + np.array([0, 0.035, 0.045])
            if p["correction"] == "left":
                Psp[0] += p["correction_offset"]
            move("left", "L2_pre", pose(Psp, Rl), round(0.65 * p["L2"]), False, SEED_L)
            if p["correction"] == "left":
                hold("left", "L2_corr_hold", p["correction_hold"])
                Psp[0] -= p["correction_offset"]
                move("left", "L2_correct", pose(Psp, Rl), 10)
            move("left", "L2", pose(Ps, Rl), round(0.35 * p["L2"]))
            az = math.radians(p["push_yaw"])
            dp = p["push_d"] * np.array([math.cos(az), math.sin(az), 0.0])
            Ppush = Ps + dp
            # Low-speed previews cross the switch near 11-12.5 mm.
            # End the slow segment just before that crossing, then finish
            # the push in four target steps (stretched by the joint-step cap).
            preflip_d = min(0.011 * sm, 0.8 * p["push_d"])
            Pflip = Ps + dp * (preflip_d / p["push_d"])
            p["preflip_distance"] = preflip_d
            p["L3_follow"] = 4
            move("left", "L3", pose(Pflip, Rl), p["L3"])
            move("left", "L3_follow", pose(Ppush, Rl), p["L3_follow"])
            hold("left", "L3_hold", p["L3_hold"])
            Pleave = Ppush + np.array(
                [0, 0.75 * p["leave_h"] if p["leave_side"] else 0, p["leave_h"]]
            )
            move("left", "L4", pose(Pleave, Rl), p["L4"])
        except ValueError as exc:
            return None, str(exc)
        T = max(sum(len(x) for _, x in parts[s]) for s in parts)
        if not 338 <= T <= 473:
            return None, f"duration_{T}"
        act = np.zeros((T, 14), np.float32)
        for s, off in [("left", 0), ("right", 7)]:
            arm = np.concatenate([x for _, x in parts[s]])
            act[: len(arm), off : off + 6] = arm
            act[len(arm) :, off : off + 6] = arm[-1]
            gr = np.ones(T)
            c0, c1 = bounds[s]["L1" if s == "left" else "R1c"]
            gr[c0:c1] = np.linspace(1, 0, c1 - c0 + 1)[1:] if s == "left" else 0
            gr[c1:] = 0
            if s == "right":
                o0, o1 = bounds[s]["R4_open"]
                gr[o0:o1] = np.linspace(0, p["release"], o1 - o0 + 1)[1:]
                gr[o1:] = p["release"]
            act[:, off + 6] = gr
        for s, off in [("left", 0), ("right", 7)]:
            lim = e.robot.body_data.qpos_limits[0, self.ids[s]].cpu().numpy()
            q = act[:, off : off + 6]
            if np.minimum(q - lim[:, 0], lim[:, 1] - q).min() < -1e-5:
                return None, {
                    "reason": s + "_joint_limits",
                    "min": float(np.minimum(q - lim[:, 0], lim[:, 1] - q).min()),
                    "where": list(
                        map(
                            int,
                            np.unravel_index(
                                np.argmin(np.minimum(q - lim[:, 0], lim[:, 1] - q)),
                                q.shape,
                            ),
                        )
                    ),
                }
        meta = {
            "params": p,
            "T": T,
            "bounds": bounds,
            "grasp_tcp": Pg.tolist(),
            "place_tcp": Pp.tolist(),
            "switch_contact": Ps.tolist(),
            "cells": getattr(e, "_mix_layout", {}).get("cells"),
            "layout": getattr(e, "_mix_layout", {}),
            "mixer_scale": sm,
            "max_step_cmd": float(
                np.abs(
                    np.diff(act[:, [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]], axis=0)
                ).max()
            ),
        }
        if self.cfg["clearance"]:
            clr = self.check_mixer_clearance(act, bounds, Pg, Pp, bp, mp)
            meta["clearance"] = clr
            if clr["fail"]:
                return None, {"reason": "clearance", "detail": clr}
        return act, meta

    def check_mixer_clearance(self, act, bounds, Pg, Pp, bp, mp):
        """Every-step mesh clearance; expected finger separation while carrying the cup."""
        from pathlib import Path
        import trimesh
        from robosynchallenge.tasks.click_bell.arm_clearance import (
            ArmClearance,
            ConvexBody,
        )

        if not hasattr(self, "_clr"):
            self._clr = ArmClearance()
        C = self._clr
        T = len(act)
        tz = self.cfg["table_z"]
        scale = (
            self.env.sim.get_rigid_object("beaker")
            .get_body_scale()[0]
            .cpu()
            .numpy()
            .astype(float)
        )
        sm = float(getattr(self.env, "_mix_layout", {}).get("mixer_scale", 1.0))
        held_gap = 0.802 * scale[1] / 1.33
        physical = act.copy()
        c0, c1 = bounds["right"]["R1c"]
        o0, o1 = bounds["right"]["R4_open"]
        physical[c0:o1, 13] = np.maximum(physical[c0:o1, 13], held_gap)
        # R1c holds the arm pose. Include the closing aperture envelope used in
        # the placement scan even though the motor command is zero throughout.
        physical[c0:c1, 13] = np.maximum(
            np.linspace(1, 0, c1 - c0 + 1)[1:], held_gap
        )
        poses = C.poses(physical)
        asset = Path(__file__).resolve().parents[3] / "assets"
        if not hasattr(self, "_mixer_body"):
            parts = sorted((asset / "mixer_operating").glob("body_collision_*.obj"))
            self._mixer_body = ConvexBody(
                np.concatenate([np.asarray(trimesh.load(f, force="mesh").vertices) for f in parts])
            )
            self._cup_vertices = np.asarray(
                trimesh.load(asset / "Beaker/beaker.ply", force="mesh").vertices
            )
            self._mixer_pose_key = None
            self._cup_scale_key = None
        key = (mp.tobytes(), sm)
        if key != self._mixer_pose_key:
            self._mixer_body.place(mp, sm)
            self._mixer_pose_key = key
        mixer = self._mixer_body

        def mixdist(P, k):
            return mixer.dist(P)

        piv = np.array(self.cfg["switch_pivot"])
        win = np.array(self.cfg["switch_window"])

        def mixdist_switch(P, k):
            """Distance to the mixer, ignoring the points in the switch window (the switch is the current target:
            the fingertips press its raised end and slide on the side face next to it)."""
            local = (P - mp[:3, 3]) @ mp[:3, :3] / sm - piv
            inside = ((np.abs(local[:, 0]) <= win[0]) & (local[:, 2] >= -win[1]) & (local[:, 2] <= win[2])
                      & (local[:, 1] >= -0.003) & (local[:, 1] <= win[3]))
            return np.where(inside, 1.0, mixer.dist(P))

        if tuple(scale) != self._cup_scale_key:
            self._cup_body = ConvexBody(self._cup_vertices * scale).place(
                np.eye(4), 1.0
            )
            self._cup_scale_key = tuple(scale)
        cup = self._cup_body
        cup_T = []
        Tg = self.fk_fast("right", act[c1, 7:13])
        rel = np.linalg.inv(Tg) @ bp
        last = None
        for k in range(T):
            if k < c1:
                tk = bp
            elif k < o0:
                tk = self.fk_fast("right", act[k, 7:13]) @ rel
                last = tk
            else:
                tk = last
            cup_T.append(tk.copy())

        def cupdist(P, k):
            tk = cup_T[k]
            return cup.dist((P - tk[:3, 3]) @ tk[:3, :3])

        def phase(s, k):
            for n, (a, b) in bounds[s].items():
                if a <= k < b:
                    return n
            return "end"

        near = {
            "right": {"R1", "R1c", "R2_hold", "R2", "R4", "R4_open", "R5_exit"},
            "left": {"L2", "L3", "L3_follow", "L3_hold", "L4"},
        }
        res = {}
        fail = []

        def put(name, result, threshold):
            d, k = result
            res[name] = {
                "mm": round(d * 1000, 3),
                "step": int(k),
                "threshold_mm": threshold * 1000,
            }
            if d < threshold:
                fail.append(name)

        put("arm_arm", C.arm_arm(poses, range(T), 0.05), 0.05)
        alln = [
            "link1",
            "link2",
            "link3",
            "link4",
            "link5",
            "link6",
            "gripper_base",
            "link7",
            "link8",
        ]
        nonfinger = ["link2", "link3", "link4", "link5", "link6", "gripper_base"]
        for s in ["left", "right"]:
            full = [f"{s}_{n}" for n in alln]
            nf = [f"{s}_{n}" for n in nonfinger]
            finger = [f"{s}_link7", f"{s}_link8"]
            gt = float(self.cfg.get("switch_gripper_table", 0.05))
            if s == "left" and gt < 0.05:
                # the gripper base works low at the switch (real demos: its lowest point 2.5-8.1 cm over the table,
                # median 5.0); from the final approach to the lift-off it keeps gt, link2-6 and the rest 5 cm
                sw = [k for k in range(T) if phase(s, k) in ("L2", "L3", "L3_follow", "L3_hold", "L4")]
                rest = [k for k in range(T) if k not in set(sw)]
                put(s + "_table_nonfinger", C.min_over(poses, range(T), [n for n in nf if not n.endswith("gripper_base")],
                                                       lambda P, k: P[:, 2] - tz, 0.05), 0.05)
                put(s + "_table_gripper_base", C.min_over(poses, rest, [f"{s}_gripper_base"], lambda P, k: P[:, 2] - tz, 0.05), 0.05)
                if sw:
                    put(s + "_table_gripper_base_switch", C.min_over(poses, sw, [f"{s}_gripper_base"], lambda P, k: P[:, 2] - tz, gt), gt)
            else:
                put(
                    s + "_table_nonfinger",
                    C.min_over(poses, range(T), nf, lambda P, k: P[:, 2] - tz, 0.05),
                    0.05,
                )
            put(
                s + "_body_nonfinger",
                C.arm_body(
                    poses,
                    s,
                    range(T),
                    ["link3", "link4", "link5", "link6", "gripper_base"],
                    0.05,
                ),
                0.05,
            )
            put(
                s + "_body_finger",
                C.arm_body(poses, s, range(T), ["link7", "link8"], 0.03),
                0.03,
            )
            for tier in ["B", "C"]:
                steps = [
                    k for k in range(T) if (phase(s, k) in near[s]) == (tier == "C")
                ]
                if not steps:
                    continue
                mt = 0.01 if tier == "C" else 0.03
                if s == "left" and tier == "C":   # fingers may touch the side face at the switch
                    put(s + "_mixer_" + tier, C.min_over(poses, steps, [n for n in full if n not in finger], mixdist, mt), mt)
                    put(s + "_mixer_finger_" + tier, C.min_over(poses, steps, finger, mixdist_switch, mt), mt)
                else:
                    put(
                        s + "_mixer_" + tier,
                        C.min_over(poses, steps, full, mixdist, mt),
                        mt,
                    )
                ft = 0.01 if tier == "C" else 0.03
                put(
                    s + "_table_finger_" + tier,
                    C.min_over(poses, steps, finger, lambda P, k: P[:, 2] - tz, ft),
                    ft,
                )
            # Only fingertips may contact the current cup; after exiting it is an obstacle again.
            # The current target permits fingertip contact only. Keep the palm strictly separated,
            # with 5 mm to cover the mesh sampling error; other-object B/C margins remain unchanged.
            active = (
                range(bounds["right"]["R1"][0], bounds["right"]["R5_exit"][1])
                if s == "right"
                else []
            )
            if s == "right":
                put(
                    s + "_cup_nonfinger_target",
                    C.min_over(poses, active, nf, cupdist, 0.005),
                    0.005,
                )
            for tier in ["B", "C"]:
                ks = [
                    k
                    for k in range(T)
                    if k not in active and (phase(s, k) in near[s]) == (tier == "C")
                ]
                if ks:
                    threshold = 0.015 if tier == "C" else 0.03
                    put(
                        s + "_cup_nonfinger_" + tier,
                        C.min_over(poses, ks, nf, cupdist, threshold),
                        threshold,
                    )
            st = (
                range(T)
                if s == "left"
                else [
                    k
                    for k in range(T)
                    if k < bounds["right"]["R1"][0]
                    or k >= bounds["right"]["R5_exit"][1]
                ]
            )
            put(s + "_cup_other", C.min_over(poses, st, finger, cupdist, 0.03), 0.03)
        return {
            "min": res,
            "fail": fail,
            "every_step": True,
            "held_gap_model_mm": round(held_gap * 100, 3),
        }
