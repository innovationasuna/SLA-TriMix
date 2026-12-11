# ----------------------------------------------------------------------------
# item_assembly expert that replays the real demos (2026-11-13; real demos clean49, tube sizes measured on their
# top-camera first frames, see assets/item_assembly_real/geometry.json).
# ----------------------------------------------------------------------------
"""item_assembly expert replaying a real demo through the simulated layout (robosynchallenge.tasks.common.demo_replay).

Both arms replay the same real demo (the docking couples their timing). The two tubes are the same part: the right
hand's tube takes the left tube's tail nozzle in its cap nozzle; at the end both caps point to the left arm's side
(+y), the tubes coaxial, the tail ins (10 mm) deep in the bore, both hands holding (the cleaned demos end held).
Each hand follows its demo trajectory mapped into the layout by rigid maps that are exact at key steps and blended
along the demo's path in between:
  zero start -> 6 cm before the grasp: joint space (the demo's joint motion with blended offsets);
  grasp: the demo's grasp orientation turned about the vertical so that the closing axis lies across the simulated
         tube and, half the way (grasp_level), about the closing axis towards a level tube in the hand (the demo's
         grasp orientation leaves the left tube ~10 deg cap-to-fingertips), the tube axis at the sampled grip point
         (grip_real from the cap face), the TCP at the demo's height above the table; kept through the 10 cm lift
         (the demo's own lift), then blended into the end map along the transfer;
  end:   the demo's end hand poses, turned about their TCPs so that the two tube axes they imply (tube rigid in the
         hand from the grasp on; 12 deg apart in the median demo) meet on a common axis: the first of a few candidate
         axes (share of the turn taken by the left hand, small pitch) that both arms reach, preferring the one that
         keeps the right joints furthest from their limits (the real right wrist docks with j5 near its 75 deg limit);
         the right hand then where its tube is coaxial with the left one at the insertion depth (roll about the axis
         free). The grip points are those measured on the real wrist-camera frames at the docked end, kept where the
         finger edges clear the cap skirt by 8 mm (left 56-62, right 56-59 mm from the cap face; grip_real_weight 0
         would choose them so that the right hand ends where the demo's did instead).
  docking: from the docking start on the right tube follows its demo motion relative to the left tube (both mapped);
         while its tail tip comes within straight_from + straight_blend of the final depth the relative pose is blended
         into the pure axial approach (same axial progress, no radial offset), with exact right joints there. When the
         tail tip is pre_insert before the mouth the left hand stops (it keeps that pose to the end) and both arms
         pause a few steps (the env measures the tubes in the hands at rest and corrects the right hand); then the
         right goes in along the axis with the demo's axial progress (never backing out) to the insertion depth.
All six joints track the mapped poses, seeded with the demo's joint velocity. Timing (each phase x 0.9-1.1), the
gripper profile (no release) and the order of the arms come from the demo; the end is held hold_end steps.
"""

from __future__ import annotations

import json
import math
import os

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from robosynchallenge.tasks.common.demo_replay import (DemoBank, SerialArm, cap_joint_steps, gripper_command, map_poses,
                                                       replay_arm, rigid, rot_z, solve_anchor, warp_demo, yaw_to_align)

__all__ = ["DEMO_DEFAULTS", "TUBE", "UID", "SIDES", "ItemAssemblyDemoExpert", "dock_geometry"]

SIDES = ("left", "right")
UID = {"left": "guijiao2", "right": "guijiao1"}
_HERE = os.path.dirname(os.path.abspath(__file__))
TUBE = json.load(open(os.path.join(_HERE, "..", "..", "..", "assets", "item_assembly_real", "geometry.json")))
TAIL_TIP_X = TUBE["male_tip_x"]          # left tube: tail nozzle tip (local x)
MOUTH_X = TUBE["female_mouth_x"]         # right tube: cap nozzle mouth (local x)
BODY_R = TUBE["body"]["outer_d"] / 2
CAP_R = TUBE["cap"]["outer_d"] / 2
REAL_TZ = 0.82                           # table height of the real demos' world frame

DEMO_DEFAULTS = {
    "demo_bank": "demos/item_assembly_clean49.npz",   # relative to this package
    "demo_k": 4,                  # the first demo: drawn among the k nearest
    "demo_scale": 0.05,           # then the others in a random order favouring near ones (weight exp(-d / scale))
    "demo_use_penalty": 1.0,      # down-weights demos already used often by this process
    "demo_force": None,           # real episode index: replay only this demo (comparison runs)
    "demo_tries": 20,             # demos tried per planning attempt
    "demo_w_angle": 0.15,         # m per rad of tube heading difference in the demo distance
    "demo_time_scale": [0.9, 1.1],
    "track_tol_pos": 0.012, "track_tol_rot_deg": 12.0,   # in the air (the grasp and the docking are checked apart)
    "grasp_track_tol": 0.003,     # m: tracked TCP vs target from the final approach to the hold
    # joint prior of the tracking IK per arm (demo_replay.SerialArm.solve): stiff on the left wrist, whose demo lift
    # passes near the wrist singularity (a weaker prior flips j4 / j6 there), weaker on the right, which must follow
    # the docking poses closely
    "track_mu": {"left": [2e-5, 2e-5, 2e-5, 1e-3, 1e-3, 1e-3], "right": [2e-5, 2e-5, 2e-5, 1e-4, 1e-4, 1e-4]},
    "anchor_tol_rot_deg": 5.0,
    "grasp_tol_rot_deg": 2.0,
    "grasp_tilts": [0, 3, -3, 6, -6],     # deg about the closing axis tried when the grasp is out of reach
    "grasp_tcp_dz": [0.002, 0.006],   # m: TCP above the table at the grasp (real median 4 mm), before the finger check
    "finger_low": [0.0035, 0.006],    # m: lowest fingertip point above the table at the grasp (clearance tier C: >= 3 mm)
    "finger_cap_gap": 0.008,      # m: finger edges (collision mesh, held opening) at least this far from the cap skirt
                                  # along the axis; the grip moves away from the cap until they are
    "grip": [0.048, 0.088],       # m from the cap face: range of the grip points (fingers clear of the cap, on the body)
    "grip_mid": [0.058, 0.074],   # m: mean of the two grip points for the first planning pass
    # grip points measured on the real wrist-camera frames at the docked end (silhouette fit and the image rows of the
    # cap nozzle: left ~56-60, right ~56-57 mm from the cap face; the earlier top-camera fit, 64 / 68, carried the
    # 1-2 cm error of the top-camera registration), from 56 mm on: the simulated fingers need >= 55-56 mm (at tilt 0)
    # to clear the cap skirt by finger_cap_gap. They keep the right nozzle mouth >= 25 px below the top edge of the
    # right wrist image (acceptance). Weight 1 (default) = these grips; weight 0 would choose the grips that make the
    # right hand end where the demo's did
    "grip_real_weight": 1.0,
    "grip_real": {"left": [0.056, 0.062], "right": [0.056, 0.059]},
    # deg, + = cap end towards the fingertips: tilt of the tube in the hand about the closing axis, sampled per hand;
    # the grasp orientation is turned about the closing axis (grasp_level = share of the turn, 1 = exactly to the
    # sample) from the demo's (left median +10, right -1 on a tube lying on the table). The real end hands make the
    # tubes coaxial (median 0.7 deg) with in-hand tilts left -4, right -2, but 12 deg apart with the demo grasp tilts.
    # The wrist views of the docking do not depend on it (the grips set them). Half the turn (default) keeps the left
    # grasp posture within the real demos' range (the full turn leaves the left hand ~9 deg more upright at the
    # grasp) and the right arm far enough from its j5 limit at the docked end that docking poses are reachable (with
    # none, ~1 layout in 4 found no demo the right arm could track). 0 keeps the demo's grasp orientation, as does
    # None; 1 turns all the way
    "grasp_inhand_tilt": [-4.0, 4.0],
    "grasp_level": 0.5,
    "head_clip": 0.005,
    "cart_from": 0.06,            # m: pose tracking from this far before the grasp on
    "insertion": None,            # m: tail depth in the bore at the end (None: geometry.json target_insertion)
    # the tube axes the demo's end hands imply differ by 12 deg (median, 1-22): the left hand takes this fraction of
    # the turn that makes them coaxial (its demo docking passes near the wrist singularity, so it keeps its demo poses
    # best), the right hand the rest; at most end_turn_max (left, right) deg
    "end_turn_left_frac": 0.3,    # for the grip choice
    "end_turn_max": [14.0, 20.0],
    "end_axis_candidates": [[0.3, 0.0], [0.5, 0.0], [0.1, 0.0], [0.3, 5.0], [0.3, -5.0], [0.7, 0.0], [0.5, 5.0], [0.5, -5.0],
                            [0.0, 0.0], [0.9, 0.0]],
    "end_shift_max": 0.05,        # m: right hand end position vs the demo's
    "end_margin": 0.08,           # rad: right end joints this far from the limits preferred (the real right wrist docks
                                  # with j5 near its 75 deg limit)
    "end_left_tol": 0.01,         # m: the left end pose may move this much to where the arm reaches it
    "end_rolls": [0, 6, -6, 12, -12, 20, -20, 30, -30],   # deg about the common axis tried for the right end pose
    "straight_from": 0.022,       # m: axial distance to the final depth below which the approach is purely axial
    "straight_blend": 0.015,      # m: blend into the axial approach above that
    "hold_end": [6, 10],          # steps held still at the end (acceptance needs >= 5 docked steps)
    "pre_insert": 0.004,          # m: tail tip before the mouth where the left stops and the right pauses (aligned)
    "pause": [6, 8],              # steps of that pause (the in-hand correction is measured at rest, twice; real demos
                                  # are still for 14 steps (median, p10 7) just before the insertion)
    "dock_tol": [0.0005, 0.5],    # planned docking precision (m radial at the tail tip, deg) after tracking
    "max_step": 0.05,
    "total": [380, 950],
    "clearance": True,
}


def _u(g, lo_hi):
    return float(g.uniform(lo_hi[0], lo_hi[1]))


def _rot_align(a, b):
    """Minimal rotation turning unit vector a onto b."""
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    v = np.cross(a, b)
    s, c = np.linalg.norm(v), float(np.clip(a @ b, -1, 1))
    if s < 1e-12:
        return np.eye(3)
    return Rotation.from_rotvec(v / s * math.atan2(s, c)).as_matrix()


def _ang(R):
    return math.degrees(np.linalg.norm(Rotation.from_matrix(R).as_rotvec()))


def dock_geometry(TL, TR):
    """Interface geometry of world tube poses TL (left, tail) and TR (right, cap nozzle): insertion depth of the tail
    tip past the mouth along the right axis (m), radial offset of the tip from the right axis (m), axis angle (deg)."""
    tip = TL[:3, 3] + TAIL_TIP_X * TL[:3, 0]
    mouth = TR[:3, 3] + MOUTH_X * TR[:3, 0]
    v = tip - mouth
    depth = -float(v @ TR[:3, 0])
    radial = float(np.linalg.norm(v + depth * TR[:3, 0]))
    angle = math.degrees(math.acos(float(np.clip(TL[:3, 0] @ TR[:3, 0], -1, 1))))
    return depth, radial, angle


class ItemAssemblyDemoExpert:
    def __init__(self, env, rng, cfg=None, arms=None):
        self.env, self.rng = env, rng
        self.cfg = {**DEMO_DEFAULTS, **(cfg or {})}
        if self.cfg["insertion"] is None:
            self.cfg["insertion"] = TUBE["target_insertion"]
        p = self.cfg["demo_bank"]
        self.bank = DemoBank(p if os.path.isabs(p) else os.path.join(_HERE, p))
        self.table_z = self.cfg.get("table_z", 0.825)
        if env is not None:
            r = env.robot
            self.ids = {s: r.get_joint_ids(f"{s}_arm", remove_mimic=True) for s in SIDES}
        if arms is None:
            import torch
            from robosynchallenge.tasks.click_bell.arm_clearance import ROBOT_ORIGIN, default_urdf

            urdf = default_urdf()
            arms = {}
            for s in SIDES:
                lim = env.robot.body_data.qpos_limits[0, self.ids[s]].cpu().numpy().astype(np.float64)
                a = SerialArm(urdf, f"{s}_link6", base=rigid(np.eye(3), ROBOT_ORIGIN), limits=lim)

                def fk_ref(q, s=s):
                    qt = torch.as_tensor(np.asarray(q, dtype=np.float32), device=env.device)[None]
                    return env.robot.compute_fk(qpos=qt, name=f"{s}_arm", to_matrix=True)[0].cpu().numpy().astype(np.float64)

                arms[s] = a.calibrate(fk_ref)
        self.arm = arms
        self.demo_feat = self._demo_features()
        self.finger_low = None      # callable(side, q, g) -> lowest fingertip z (set by the env; None offline)
        self.finger_cap = None      # callable(side, q, T_tube) -> axial gap of the finger edges to the cap skirt (env)
        self.view_check = None      # callable(XL_end, XR_end, rel) -> wrist views of the docking pass (env)

    # ---------------------------------------------------------------- demo features
    def _demo_features(self):
        """Per demo: left and right grasp TCP xy and the tube heading at the grasp (across the closing axis, cap
        towards +x). Rows: [lx, ly, lpsi, rx, ry, rpsi]."""
        F = []
        for i in range(len(self.bank)):
            d = self.bank.demo(i)
            row = []
            for s, c in (("left", slice(0, 6)), ("right", slice(6, 12))):
                X = self.arm[s].fk(d["q"][d["ev"][f"{s[0].upper()}_kc"], c])
                a = np.cross(X[:3, 1], [0.0, 0.0, 1.0])
                if a[0] < 0:
                    a = -a
                row += [X[0, 3], X[1, 3], math.atan2(a[1], a[0])]
            F.append(row)
        return np.array(F)

    # ---------------------------------------------------------------- planning
    def scene(self):
        return {s: self.env.sim.get_rigid_object(UID[s]).get_local_pose(to_matrix=True)[0].cpu().numpy().astype(np.float64)
                for s in SIDES}

    def plan(self):
        T = self.scene()
        q_all = self.env.robot.get_qpos()[0].cpu().numpy().astype(np.float64)
        q0 = {s: q_all[self.ids[s]].copy() for s in SIDES}
        g0 = getattr(self.env, "_tr_g0", {"left": 1.0, "right": 1.0})
        return self._plan(T, q0, g0)

    def _demo_order(self, T):
        c = self.cfg
        F = self.demo_feat
        dist = np.zeros(len(F))
        for k, s in enumerate(SIDES):
            u = T[s][:3, 0]
            pg = T[s][:2, 3] - 0.056 * u[:2]                  # grasp point (grip_real mean)
            psi = math.atan2(u[1], u[0])
            dist += np.hypot(F[:, 3 * k] - pg[0], F[:, 3 * k + 1] - pg[1])
            dist += c["demo_w_angle"] * np.abs((F[:, 3 * k + 2] - psi + math.pi) % (2 * math.pi) - math.pi)
        if c.get("demo_force") is not None:
            hit = [int(i) for i in np.where(self.bank.ep == int(c["demo_force"]))[0]]
            return hit * 4
        logit = -dist / c["demo_scale"]
        use = getattr(self, "_demo_uses", None)
        if use is not None and use.sum() > 0:
            logit = logit - c["demo_use_penalty"] * np.log1p(use / max(use.mean(), 1e-9))
        first = int(self.rng.choice(np.argsort(-logit)[: int(c["demo_k"])]))
        g = -np.log(-np.log(self.rng.uniform(1e-12, 1.0, len(F))))
        order = [int(j) for j in np.argsort(-(logit + g))]
        order = [first] + [j for j in order if j != first]
        return order[: int(c["demo_tries"])]

    def _plan(self, T, q0, g0):
        if not hasattr(self, "_demo_uses"):
            self._demo_uses = np.zeros(len(self.bank))
        fails, why = [], "no_demo"
        for i in self._demo_order(T):
            r = self._replay(i, T, q0, g0)
            if isinstance(r, str):
                fails.append(f"{r}#d{self.bank.ep[i]}")
                why = r
                continue
            act, meta = self._assemble(r, q0, g0)
            if act is None:
                fails.append(f"{meta}#d{self.bank.ep[i]}")
                why = meta
                continue
            self._demo_uses[i] += 1
            meta["demo_fails"] = fails[-40:]
            return act, meta
        self.last_fails = fails
        return None, {"fail": why, "demo_fails": fails[-40:]}

    def _anchor(self, arm, T, prior, tilts, tol_rot):
        c = self.cfg
        for t in tilts:
            Tt = T if not t else rigid(Rotation.from_rotvec(math.radians(t) * T[:3, 1]).as_matrix() @ T[:3, :3], T[:3, 3])
            r = solve_anchor(arm, Tt, prior, mu=self._mu("right" if arm is self.arm["right"] else "left"),
                             tol_pos=c["track_tol_pos"], tol_rot_deg=tol_rot)
            if r is not None:
                return (*r, t)
        return None

    @staticmethod
    def _inhand_tilt(R, u):
        """Tilt (deg) of the tube axis u (towards the cap) about the closing axis of a hand of orientation R; + = cap end
        towards the fingertips (TCP +z)."""
        v = R.T @ u
        return math.degrees(math.atan2(v[2], v[0]))

    def _grasp(self, side, T_tube, Xg_d, q_prior, g_pre, grip, dz, tilt=None):
        """Simulated grasp at `grip` from the cap face, the tube at in-hand tilt `tilt` (deg; None: the demo's grasp
        orientation); the grip moves away from the cap until the finger edges clear the skirt by finger_cap_gap.
        Returns (q, achieved TCP pose, rel = tube in the hand, tilt try, the demo's in-hand tilt, grip, skirt gap)."""
        c = self.cfg
        arm = self.arm[side]
        u = T_tube[:3, 0]
        n_xy = np.array([-u[1], u[0]])
        R = rot_z(yaw_to_align(Xg_d[:3, 1], n_xy)) @ Xg_d[:3, :3]
        t_demo = self._inhand_tilt(R, u)
        if tilt is not None:                                          # turn about the closing axis: tilt -> t_demo + turn
            turn = float(c["grasp_level"]) * (tilt - t_demo)
            R = Rotation.from_rotvec(math.radians(turn) * R[:, 1]).as_matrix() @ R
        zt = R[:, 2]
        gz = self.table_z + dz
        gap = None
        for _ in range(4):
            A = T_tube[:3, 3] - grip * u                              # grip point on the tube axis
            for _ in range(3):
                P = A + (gz - A[2]) / zt[2] * zt                      # TCP on the tool axis through the grip point
                anc = self._anchor(arm, rigid(R, P), q_prior, c["grasp_tilts"], c["grasp_tol_rot_deg"])
                if anc is None:
                    return None
                if self.finger_low is None:
                    break
                low = self.finger_low(side, anc[0], g_pre) - self.table_z
                lo, hi = c["finger_low"]
                if lo - 1e-4 <= low <= hi + 1e-4:
                    break
                gz += 0.5 * (lo + hi) - low
            else:
                return None
            if self.finger_cap is None:
                break
            gap = self.finger_cap(side, anc[0], T_tube)
            if gap >= c["finger_cap_gap"] - 1e-4:
                break
            grip += c["finger_cap_gap"] - gap + 0.0005
            if grip > c["grip"][1]:
                return None
        else:
            return None
        q, G = anc[0], anc[1]
        return q, G, np.linalg.inv(G) @ T_tube, anc[4], t_demo, grip, gap

    def _replay(self, i, T, q0, g0):
        c, rng = self.cfg, self.rng
        tz = self.table_z
        d, _, fac = warp_demo(self.bank.demo(i), rng, c["demo_time_scale"])
        ev = d["ev"]
        e = lambda n: int(ev[n])  # noqa: E731
        Q = {"left": d["q"][:, 0:6], "right": d["q"][:, 6:12]}
        G = {"left": d["g"][:, 0], "right": d["g"][:, 1]}
        X = {s: self.arm[s].fk_batch(Q[s]) for s in SIDES}
        P = {"left": "L", "right": "R"}
        kc = {s: e(f"{P[s]}_kc") for s in SIDES}
        cs = {s: e(f"{P[s]}_cs") for s in SIDES}
        end, dock = e("end"), e("dock")
        ins = c["insertion"]
        # ---- grip points: first pass with the mean, then the pair that matches the demo's end distance
        gm = _u(rng, c["grip_mid"])
        dz = {s: float(np.clip(X[s][kc[s], 2, 3] - REAL_TZ, *c["grasp_tcp_dz"])) for s in SIDES}
        g_pre = {s: float(np.clip(G[s][cs[s]], 0.45, 1.0)) for s in SIDES}
        grip = {"left": gm, "right": gm}
        tt = c["grasp_inhand_tilt"]
        tilt = {s: (None if tt is None else _u(rng, tt)) for s in SIDES}
        for rnd in range(2):
            gr = {}
            for s in SIDES:
                r = self._grasp(s, T[s], X[s][kc[s]], Q[s][kc[s]], g_pre[s], grip[s], dz[s], tilt[s])
                if r is None:
                    return f"{P[s]}_ik_grasp"
                gr[s] = r
            rel = {s: gr[s][2] for s in SIDES}
            # ---- end: the demo's end hands turned about their TCPs so that the implied tube axes meet
            XLe, XRe = X["left"][end], X["right"][end]
            if rnd == 0:
                e0 = self._end_nominal(XLe, XRe, rel, ins, c["end_turn_left_frac"], 0.0)
                dax = e0["dax"]
                # shift along the axis: d(dax)/d(grip_l) = +1, d(dax)/d(grip_r) = -1 -> split the correction
                lo, hi = c["grip"]
                gl = float(np.clip(gm - dax / 2, lo, hi))
                gr_ = float(np.clip(gm + dax / 2, lo, hi))
                gl = float(np.clip(gl - (gm + dax / 2 - gr_), lo, hi))   # what the right clamp left over goes left
                gr_ = float(np.clip(gr_ + (gl - (gm - dax / 2)), lo, hi))
                w = float(c["grip_real_weight"])          # pull towards the grips measured on the real demos
                if w > 0:
                    gl = (1 - w) * gl + w * _u(rng, c["grip_real"]["left"])
                    gr_ = (1 - w) * gr_ + w * _u(rng, c["grip_real"]["right"])
                grip = {"left": gl, "right": gr_}
        grip_drawn = dict(grip)
        grip = {s: gr[s][5] for s in SIDES}                  # as used (moved away from the cap if the fingers were near)
        # ---- the end poses as the arms reach them: the common axis from the candidates (share of the turn taken by
        #      the left hand, pitch of the axis about the horizontal), the left near its turned demo end (its exact place
        #      is free), the right exactly where its tube is coaxial at the depth (roll about the axis free)
        arm_l, arm_r = self.arm["left"], self.arm["right"]
        why_end = "end_turn"
        cands = []
        for frac, pitch in c["end_axis_candidates"]:
            e0 = self._end_nominal(XLe, XRe, rel, ins, frac, pitch)
            if e0["turnL"] > c["end_turn_max"][0] or e0["turnR"] > c["end_turn_max"][1]:
                continue
            rl = solve_anchor(arm_l, e0["XLe2"], Q["left"][end], mu=self._mu("left"), tol_pos=c["end_left_tol"],
                              tol_rot_deg=c["anchor_tol_rot_deg"])
            if rl is None:
                why_end = "L_ik_end"
                continue
            XLe2_ = rl[1]
            TLe_ = XLe2_ @ rel["left"]
            a_ = TLe_[:3, 0]
            tip = TLe_[:3, 3] + TAIL_TIP_X * a_
            for roll in c["end_rolls"]:
                Rr = Rotation.from_rotvec(math.radians(roll) * a_).as_matrix() @ _rot_align(e0["TRe_R"][:, 0], a_) @ e0["TRe_R"]
                TRe_ = rigid(Rr, tip - (MOUTH_X - ins) * a_)
                XRe2_ = TRe_ @ np.linalg.inv(rel["right"])
                if np.linalg.norm(XRe2_[:3, 3] - XRe[:3, 3]) > c["end_shift_max"]:
                    why_end = "end_shift"
                    continue
                q_, ep_, er_ = arm_r.solve(XRe2_, Q["right"][end], prior=Q["right"][end], mu=1e-7, iters=120, w_pos=10.0)
                if ep_ < 2e-4 and math.degrees(er_) < 0.1:
                    marg = float(np.min(np.minimum(q_ - arm_r.lim[:, 0], arm_r.lim[:, 1] - q_)))
                    dq = float(np.abs(q_ - Q["right"][end]).max())
                    cands.append((min(marg, c["end_margin"]) - 0.1 * dq, (frac, pitch), roll, XLe2_, TLe_, a_, TRe_, XRe2_, e0))
                else:
                    why_end = "R_ik_end"
            if cands and max(x[0] for x in cands) >= c["end_margin"] - 0.03:
                break
        found = None
        if cands:
            _, found, roll_r, XLe2, TLe, a, TRe, XRe2, e0 = max(cands, key=lambda x: x[0])
            turnL, turnR = e0["turnL"], e0["turnR"]
            dv = XRe2[:3, 3] - XRe[:3, 3]
            shift = float(np.linalg.norm(dv))
        if found is None:
            return why_end
        ML_end = XLe2 @ np.linalg.inv(XLe)
        MR_end = XRe2 @ np.linalg.inv(XRe)
        Mg = {s: gr[s][1] @ np.linalg.inv(X[s][kc[s]]) for s in SIDES}
        tk = dict(anchor_tol_rot_deg=c["anchor_tol_rot_deg"], tol_pos=c["track_tol_pos"], tol_rot_deg=c["track_tol_rot_deg"],
                  head_clip=c["head_clip"])
        # ---- left: its demo motion, from the grasp map into the end map
        up = {s_: min(e(f"{P[s_]}_up"), dock - 1) for s_ in SIDES}     # the lift keeps the grasp map (demo lift)
        XLm, _, _ = map_poses(X["left"], [(kc["left"], Mg["left"]), (up["left"], Mg["left"]), (dock, ML_end), (end, ML_end)])
        a0L = self._cart_start(X["left"], cs["left"], kc["left"])
        trL = replay_arm(arm_l, Q["left"], XLm, q0["left"], a0L, end, anchors=(kc["left"], up["left"], dock), mu=self._mu("left"), **tk)
        if not trL:
            return f"L_track_{trL.info['fail']}_{self._phase(ev, trL.info['step'], 'L')}"
        XLt = arm_l.fk_batch(trL.Q)                      # the left hand as tracked
        if not self._grasp_tracked(XLt, XLm, a0L, kc["left"]):
            return "L_grasp_track"
        # ---- right: demo motion from the grasp map into the end map; in the docking phase relative to the tracked
        #      left tube, blended into the axial approach near the end. From the pre-insertion step k_p on (tail tip
        #      `pre_insert` before the mouth) the left hand holds still and the right goes in along the axis only
        #      (never back out); _assemble adds a pause at k_p for the in-hand correction at execution.
        XRm, _, _ = map_poses(X["right"], [(kc["right"], Mg["right"]), (up["right"], Mg["right"]), (dock, MR_end)])
        rel_target = np.linalg.inv(TLe) @ TRe
        xa = rel_target[:3, 0]
        dlog, Rts = [], []
        for t in range(dock, end + 1):
            Rt = np.linalg.inv(XLm[t] @ rel["left"]) @ (XRm[t] @ rel["right"])      # demo relative pose (mapped)
            Rts.append(Rt)
            dlog.append(float((rel_target[:3, 3] - Rt[:3, 3]) @ xa))
        dlog = np.array(dlog)
        win = np.where(dlog <= c["straight_from"] + c["straight_blend"])[0]
        if not len(win):
            return "no_dock_approach"
        k_s = dock + int(win[0])
        pre = np.where(dlog <= ins + c["pre_insert"])[0]
        k_p = dock + int(pre[0]) if len(pre) else end
        QL = trL.Q.copy()
        QL[k_p:] = QL[k_p]
        XLt[k_p:] = XLt[k_p]
        trL.Q = QL
        dmono = np.minimum.accumulate(np.maximum(dlog[k_p - dock:], 0.0))
        for t in range(dock, end + 1):
            dgo = dlog[t - dock] if t < k_p else float(dmono[t - k_p])
            w = float(np.clip((c["straight_from"] + c["straight_blend"] - dgo) / c["straight_blend"], 0.0, 1.0)) if t < k_p else 1.0
            w = w * w * (3 - 2 * w)
            Rt = Rts[t - dock]
            S = rel_target.copy()
            S[:3, 3] = rel_target[:3, 3] - max(dgo, 0.0) * xa
            pos = (1 - w) * Rt[:3, 3] + w * S[:3, 3]
            rot = Slerp([0, 1], Rotation.from_matrix([Rt[:3, :3], S[:3, :3]]))([w]).as_matrix()[0]
            XRm[t] = XLt[t] @ rel["left"] @ rigid(rot, pos) @ np.linalg.inv(rel["right"])
        a0R = self._cart_start(X["right"], cs["right"], kc["right"])
        trR = replay_arm(arm_r, Q["right"], XRm, q0["right"], a0R, end, anchors=(kc["right"], up["right"], dock, k_s), mu=self._mu("right"), **tk)
        if not trR:
            return f"R_track_{trR.info['fail']}_{self._phase(ev, trR.info['step'], 'R')}"
        QR = trR.Q.copy()
        if not self._grasp_tracked(arm_r.fk_batch(QR), XRm, a0R, kc["right"]):
            return "R_grasp_track"
        # exact right joints from the start of the axial approach on (the tracking allows track_tol_* everywhere)
        for t in range(k_s, end + 1):
            q_, ep_, er_ = arm_r.solve(XRm[t], QR[t], prior=QR[t], mu=1e-7, iters=60, w_pos=10.0)
            if ep_ > 2e-4 or math.degrees(er_) > 0.1:
                return "R_refine"
            QR[t] = q_
        if np.abs(np.diff(QR[k_s - 1:], axis=0)).max() > c["max_step"] * 2:
            return "R_refine_jump"
        tr = {"left": trL, "right": trR}
        trR.Q = QR
        # planned docking precision from the final joints
        prec = []
        for t in range(k_s, end + 1):
            TLt = XLt[t] @ rel["left"]
            TRt = arm_r.fk(QR[t]) @ rel["right"]
            prec.append(dock_geometry(TLt, TRt))
        prec = np.array(prec)
        near = prec[:, 0] > -0.012                   # tail tip within 12 mm of the mouth or inside
        if near.any() and (prec[near, 1].max() > c["dock_tol"][0] or prec[near, 2].max() > c["dock_tol"][1]):
            return "dock_precision"
        if abs(prec[-1, 0] - ins) > 0.001:
            return "dock_depth"
        if self.view_check is not None and not self.view_check(XLt[-1], arm_r.fk(QR[-1]), rel):
            return "wrist_view"                      # the wrist images would not show the docking (acceptance)
        gL = gripper_command(G["left"], cs["left"], kc["left"], len(Q["left"]), g_start=g0["left"],
                             ramp=(e("L_ms"), self._cart_start(X["left"], cs["left"], kc["left"])))
        gR = gripper_command(G["right"], cs["right"], kc["right"], len(Q["right"]), g_start=g0["right"],
                             ramp=(e("R_ms"), self._cart_start(X["right"], cs["right"], kc["right"])))
        hold = int(rng.integers(c["hold_end"][0], c["hold_end"][1] + 1))
        params = {"demo": int(self.bank.ep[i]), "grip_left": round(grip["left"], 4), "grip_right": round(grip["right"], 4),
                  "grip_mid": round(gm, 4), "end_turn_left": round(turnL, 2), "end_turn_right": round(turnR, 2),
                  "end_shift": round(shift, 4), "end_shift_axial": round(float(dv @ a), 4), "insertion": ins, "end_roll_right": roll_r,
                  "end_axis": list(found),
                  "grasp_tilt_try": {s: gr[s][3] for s in SIDES}, "grasp_dz": {s: round(dz[s], 4) for s in SIDES},
                  "inhand_tilt": {s: round(math.degrees(math.atan2(rel[s][2, 0], rel[s][0, 0])), 2) for s in SIDES},
                  "inhand_tilt_demo": {s: round(gr[s][4], 2) for s in SIDES},
                  "grip_drawn": {s: round(grip_drawn[s], 4) for s in SIDES},
                  "finger_cap_gap": {s: (None if gr[s][6] is None else round(gr[s][6], 4)) for s in SIDES},
                  "g_pre": {s: round(g_pre[s], 3) for s in SIDES}, "straight_start": int(k_s), "pre_insert_step": int(k_p),
                  "hold_end": hold,
                  "dock_prec_max": [round(float(prec[near, 1].max()) * 1000, 3) if near.any() else None,
                                    round(float(prec[near, 2].max()), 3) if near.any() else None],
                  "time_scale": fac.round(3).tolist()}
        return {"i": i, "ev": ev, "Q": {s: tr[s].Q for s in SIDES}, "g": {"left": gL, "right": gR},
                "track": {s: tr[s].info for s in SIDES}, "params": params, "rel": rel, "k_s": k_s, "k_p": k_p, "hold": hold,
                "rel_target": rel_target, "grasp": {s: gr[s][1] for s in SIDES}, "T0": T,
                "dgo": np.array(dlog), "dock": dock, "end": end}

    @staticmethod
    def _end_nominal(XLe, XRe, rel, ins, frac, pitch_deg):
        """Demo end hands turned about their TCPs so that the tube axes they imply meet on a common axis: the left
        takes `frac` of the angle between them, then the axis is pitched by pitch_deg about the horizontal across it.
        Returns the turned left end pose, the right tube orientation, the turns and the right hand's axial offset from
        the demo's end (for the grip choice)."""
        uL, uR = (XLe @ rel["left"])[:3, 0], (XRe @ rel["right"])[:3, 0]
        ang = math.atan2(np.linalg.norm(np.cross(uL, uR)), float(uL @ uR))
        ax = np.cross(uL, uR)
        ax = ax / max(np.linalg.norm(ax), 1e-12)
        a = Rotation.from_rotvec(frac * ang * ax).as_matrix() @ uL
        if pitch_deg:
            h = np.cross(a, [0.0, 0.0, 1.0])
            a = Rotation.from_rotvec(math.radians(pitch_deg) * h / np.linalg.norm(h)).as_matrix() @ a
        RcL, RcR = _rot_align(uL, a), _rot_align(uR, a)
        XLe2 = rigid(RcL @ XLe[:3, :3], XLe[:3, 3])
        TLe = XLe2 @ rel["left"]
        tip = TLe[:3, 3] + TAIL_TIP_X * a
        TRe_R = RcR @ (XRe @ rel["right"])[:3, :3]
        XRe2 = rigid(TRe_R, tip - (MOUTH_X - ins) * a) @ np.linalg.inv(rel["right"])
        return {"XLe2": XLe2, "TRe_R": TRe_R, "turnL": _ang(RcL), "turnR": _ang(RcR), "dax": float((XRe2[:3, 3] - XRe[:3, 3]) @ a)}

    def _mu(self, side):
        m = self.cfg["track_mu"]
        return m[side] if isinstance(m, dict) else m

    def _grasp_tracked(self, Xt, Xm, a0, kc):
        d = np.linalg.norm(Xt[a0:kc + 3, :3, 3] - Xm[a0:kc + 3, :3, 3], axis=1)
        return float(d.max()) <= self.cfg["grasp_track_tol"]

    def _cart_start(self, X, cs, kc):
        d = np.linalg.norm(X[:cs + 1, :3, 3] - X[kc, :3, 3], axis=1)
        w = np.where(d >= self.cfg["cart_from"])[0]
        return int(w[-1]) if len(w) else 0

    @staticmethod
    def _phase(ev, k, P):
        last = "start"
        for n in (f"{P}_ms", f"{P}_cs", f"{P}_kc", f"{P}_up", "both", "dock", "end"):
            if ev[n] <= k:
                last = n
        return last

    # ---------------------------------------------------------------- both arms
    def _assemble(self, r, q0, g0):
        c = self.cfg
        ev = r["ev"]
        e = lambda n: int(ev[n])  # noqa: E731
        hold = r["hold"]
        kp, npz = r["k_p"], int(self.rng.integers(c["pause"][0], c["pause"][1] + 1))
        ins_ = lambda x: np.concatenate([x[:kp + 1], np.repeat(x[kp:kp + 1], npz, 0), x[kp + 1:]], 0)  # noqa: E731
        QL = np.concatenate([ins_(r["Q"]["left"]), np.repeat(r["Q"]["left"][-1:], hold, 0)])
        QR = np.concatenate([ins_(r["Q"]["right"]), np.repeat(r["Q"]["right"][-1:], hold, 0)])
        gL = np.concatenate([ins_(r["g"]["left"]), np.zeros(hold)])
        gR = np.concatenate([ins_(r["g"]["right"]), np.zeros(hold)])
        sh = lambda k: k + npz if k > kp else k  # noqa: E731
        ev = {k: sh(v) for k, v in ev.items()}
        T = len(QL)
        act = np.zeros((T, 14))
        act[:, 0:6], act[:, 6], act[:, 7:13], act[:, 13] = QL, gL, QR, gR
        B = {}
        for s, P in (("left", "L"), ("right", "R")):
            a0 = self._cart_start(self.arm[s].fk_batch(r["Q"][s]), e(f"{P}_cs"), e(f"{P}_kc"))
            B[s] = {"idle": (0, e(f"{P}_ms")), "approach": (e(f"{P}_ms"), a0), "descend": (a0, e(f"{P}_cs")),
                    "close": (e(f"{P}_cs"), e(f"{P}_kc")), "lift": (e(f"{P}_kc"), e(f"{P}_up")),
                    "transfer": (e(f"{P}_up"), e("dock")), "dock": (e("dock"), e("end") + 1), "hold": (e("end") + 1, T)}
        marks = {"straight": sh(r["k_s"]), "dock": e("dock"), "end": e("end"), "pause": kp + 1, "pause_end": kp + 1 + npz}
        cols = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]
        act, idx = cap_joint_steps(act, cols, c["max_step"])
        T2 = len(act)

        def rm(s_):
            return 0 if s_ <= 0 else (T2 if s_ >= T else int(idx[s_ - 1]) + 1)

        B = {s: {n: [rm(a), rm(b)] for n, (a, b) in bb.items()} for s, bb in B.items()}
        marks = {k: rm(v) for k, v in marks.items()}
        if not (c["total"][0] <= T2 <= c["total"][1]):
            return None, "total_len"
        act = act.astype(np.float32)
        prev = np.concatenate([q0["left"], [g0["left"]], q0["right"], [g0["right"]]])
        steps = np.abs(np.diff(np.concatenate([prev[None], act], 0), axis=0))
        p = r["params"]
        # planned left tube pose sequence and the straightened relative pose (for the in-hand correction at execution)
        meta = {"T": T2, "bounds": B, "marks": marks, "planner": "demo_replay", "style": "demo_replay", "start_mode": "zero",
                "demo": p["demo"], "params": p, "track": r["track"], "rel": {s: r["rel"][s].tolist() for s in SIDES},
                "rel_target": r["rel_target"].tolist(), "grasp_tcp": {s: r["grasp"][s][:3, 3].tolist() for s in SIDES},
                "layout": getattr(self.env, "_ia_layout", {}) if self.env is not None else {},
                "max_planned_step": float(steps[:, cols].max())}
        self._plan_cache = {"rel": r["rel"], "rel_target": r["rel_target"], "T0": r["T0"]}
        if c["clearance"] and self.env is not None:
            cl = self.clearance(act, B, marks, r["rel"], r["T0"])
            meta["clearance"] = cl
            if cl["fail"]:
                return None, "clear_" + "+".join(cl["fail"])
        return act, meta

    # ---------------------------------------------------------------- clearance (work/clearance_standard)
    def clearance(self, act, bounds, marks, rel, T0, held_from=None):
        """Per-step minimum distances of the planned action (thresholds in m): arms 5 cm (tier A, no exception);
        non-finger links to the table and own body 5 cm, fingers to the own body 3 cm; fingers to the table 3 mm
        from the descent to the lift, 3 cm otherwise; each tube (carried rigidly from its close) to the table 3 cm in
        the air, to the other arm 3 cm and to its own non-finger links 3 cm; the two tubes 3 cm until the docking
        approach (the targets of the docking may touch from the axial blend on)."""
        from robosynchallenge.tasks.click_bell.arm_clearance import ArmClearance

        if not hasattr(self, "_clr"):
            self._clr = ArmClearance()
            self._tube_pts = None
        C = self._clr
        tz = self.table_z
        qa = act.copy()
        for s, o in (("left", 0), ("right", 7)):     # held jaws have the tube width although the command is zero
            qa[bounds[s]["close"][0]:, o + 6] = np.maximum(qa[bounds[s]["close"][0]:, o + 6], 2 * BODY_R / 0.1)
        P = C.poses(qa)
        res, fail = {}, []

        def put(name, dk, thr):
            d, k = dk
            res[name] = [round(float(d), 4), int(k)]
            if d < thr:
                fail.append(name)

        n = len(act)
        put("arm_arm", C.arm_arm(P, range(n), 0.05), 0.05)
        objs = {}
        for s, o in (("left", 0), ("right", 7)):
            B = bounds[s]
            near = range(B["descend"][0], B["lift"][1])
            air = [k for k in range(n) if k not in near]
            nf = [f"{s}_{x}" for x in ("link2", "link3", "link4", "link5", "link6", "gripper_base")]
            fi = [f"{s}_link7", f"{s}_link8"]
            put(f"{s}_table_links", C.min_over(P, range(n), nf, lambda p, k: p[:, 2] - tz, 0.05), 0.05)
            put(f"{s}_table_finger_near", C.min_over(P, near, fi, lambda p, k: p[:, 2] - tz, 0.003), 0.003)
            put(f"{s}_table_finger_air", C.min_over(P, air, fi, lambda p, k: p[:, 2] - tz, 0.03), 0.03)
            put(f"{s}_body", C.arm_body(P, s, range(n), ("link3", "link4", "link5", "link6", "gripper_base"), 0.05), 0.05)
            put(f"{s}_body_finger", C.arm_body(P, s, range(n), ("link7", "link8"), 0.03), 0.03)
            tool = self.arm[s].fk_batch(qa[:, o:o + 6].astype(np.float64))
            obj = tool @ rel[s]
            obj[:B["close"][1]] = T0[s]
            if held_from is not None:
                k0, rel_act = held_from[s]
                obj[k0:] = tool[k0:] @ rel_act
            objs[s] = obj
        pts = self._tube_points()
        for s in SIDES:
            other = "right" if s == "left" else "left"
            obj = objs[s]
            k_air = bounds[s]["lift"][1]
            W = np.einsum("kij,nj->kni", obj[k_air:, :3, :3], pts) + obj[k_air:, None, :3, 3]
            low = W[:, :, 2].min(1) - tz
            put(f"{s}_tube_table_air", (float(low.min()), k_air + int(low.argmin())), 0.03)
            links = [f"{other}_{x}" for x in ("link1", "link2", "link3", "link4", "link5", "link6", "gripper_base", "link7", "link8")]
            put(f"{s}_tube_other_arm", C.min_over(P, range(n), links, lambda p, k, s=s: self._tube_dist(objs[s][k], p), 0.03), 0.03)
            own = [f"{s}_{x}" for x in ("link1", "link2", "link3", "link4", "link5", "link6", "gripper_base")]
            put(f"{s}_tube_own_nonfinger", C.min_over(P, range(n), own, lambda p, k, s=s: self._tube_dist(objs[s][k], p), 0.03), 0.03)
        k_t = marks["straight"]
        best = (9.0, -1)
        sub = pts[::3]
        for k in range(min(bounds["left"]["lift"][0], bounds["right"]["lift"][0]), k_t):
            W = sub @ objs["left"][k, :3, :3].T + objs["left"][k, :3, 3]
            dd = float(self._tube_dist(objs["right"][k], W).min())
            if dd < best[0]:
                best = (dd, k)
        put("tube_tube_before_dock", best, 0.03)
        self.last_trajectory = (P, objs)
        return {"min": res, "fail": fail}

    def _tube_points(self):
        if getattr(self, "_tube_pts", None) is None:
            import trimesh

            m = trimesh.load(os.path.join(_HERE, "..", "..", "..", "assets", "item_assembly_real", "tube.ply"), force="mesh")
            pts, _ = trimesh.sample.sample_surface_even(m, 4000, seed=1)
            self._tube_pts = np.asarray(pts, dtype=np.float64)
        return self._tube_pts

    @staticmethod
    def _tube_dist(Tt, W):
        """Signed distance of world points W (N, 3) to the tube's outer profile (surface of revolution) at pose Tt."""
        loc = (W - Tt[:3, 3]) @ Tt[:3, :3]
        x, r = loc[:, 0], np.hypot(loc[:, 1], loc[:, 2])
        prof = np.asarray(TUBE["outer_profile"], dtype=np.float64)
        best = np.full(len(x), np.inf)
        inside = np.zeros(len(x), dtype=bool)
        for (ax, ar), (bx, br) in zip(prof[:-1], prof[1:]):
            vx, vr = bx - ax, br - ar
            den = vx * vx + vr * vr
            if den < 1e-18:
                continue
            t = np.clip(((x - ax) * vx + (r - ar) * vr) / den, 0.0, 1.0)
            best = np.minimum(best, (x - ax - t * vx) ** 2 + (r - ar - t * vr) ** 2)
            if vx != 0:
                inside ^= ((ax > x) != (bx > x)) & (r < ar + (x - ax) * vr / vx)
        out = np.sqrt(best)
        out[inside] *= -1
        return out
