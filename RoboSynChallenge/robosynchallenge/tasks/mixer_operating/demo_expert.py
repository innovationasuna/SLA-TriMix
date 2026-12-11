# ----------------------------------------------------------------------------
# mixer_operating expert that replays the real demos (2026-11-13; motion audit work/motion_audit/mixer_operating/).
# ----------------------------------------------------------------------------
"""mixer_operating expert replaying real demos through the simulated layout (robosynchallenge.tasks.common.demo_replay).

The motion audit of the rule-based expert found its results like the real demos but its motion not: a locked-wrist
straight final approach, the lift twice as slow and the lowering twice as fast as in the real demos, a left wait move
turning all six joints, a push with the wrist locked. Each episode now replays real demos picked near the layout:

Right hand (beaker), one demo: the hand follows the demo's hand trajectory mapped into the layout,
  - zero start -> 6 cm before the grasp: the demo's joint motion, shifted by joint offsets blended from the start
    difference to the offset of the tracked part;
  - final approach, close, hold: the grasp map (demo grasp pose -> simulated grasp pose, rigid). The simulated grasp
    keeps the demo's grasp orientation turned about the vertical by the change of the direction from the right arm
    base to the grasp, the demo's TCP height over the table, the TCP on the beaker axis (grasp_forward);
  - lift, carry, lower: from the grasp map to the release map (demo release pose -> simulated release pose), blended
    along the demo's path. The release puts the beaker bottom on the platform (the demo's height change minus the
    real platform height, within place_dz) with the TCP above the cross, and the hand orientation equal to the grasp
    orientation turned about the vertical only (the beaker stays upright), by the turn of the direction from the arm
    base plus the demo's own deviation from it;
  - opening, exit: the release map (the demo's own opening and exit relative to the release); after the exit the
    joints blend back to the demo's own joints, so the hand ends at the demo's real rest pose.
Left hand (switch), one demo (the same or another one): the demo's hand trajectory from 6 cm before the switch to its
end goes through one rigid map that takes the demo's hand pose at the switch flip (hand label) onto the simulated
flip pose: the demo's hand orientation turned by the mixer yaw, placed so that the closed finger's point deepest
towards the side face is at switch_flip_contact (mixer frame, scaled) moved flip_lead along the push direction.
Along the way that finger point is kept on or outside switch_face_floor (it slides on the side face rather than
pushing the mixer), and after the flip the push along the push direction is capped at post_flip_max (the rest of the
demo's motion is kept). The joint-space part before (the wait, the close) is shifted in time so
the left close starts after the right release by the left demo's own delay (idle steps inserted or removed). Where the
cleaned demo ends with the hand still low it rises to left_lift above its leave height.
Grippers: the demo's readings while closing and opening, 0 while holding (right) and after the close (left), fully
open before; the right one stays at its release opening (>= g_rel_min) until the end.
Each arm's joints track the mapped poses (demo_replay.replay_arm, seeded with the demo's joint velocity). The
assembled episode goes through the joint step cap, the per-step clearance check and the acceptance of the rule-based
expert. Selected with expert "planner": "demo_replay".
"""

from __future__ import annotations

import math
import os

import numpy as np
from scipy.spatial.transform import Rotation

from robosynchallenge.tasks.common.demo_replay import (DemoBank, SerialArm, cap_joint_steps, gripper_command, map_poses,
                                                       replay_arm, rigid, rot_z, solve_anchor, warp_demo)

from .real_aligned_expert import MixerRealAlignedExpert

__all__ = ["DEMO_DEFAULTS", "MixerDemoExpert"]

BASE_XY = {"left": np.array([0.233, 0.30]), "right": np.array([0.233, -0.30])}
CROSS = np.array([0.03, -0.005, 0.0])

DEMO_DEFAULTS = {
    "demo_bank": "demos/mixer_operating_clean60.npz",   # relative to this package
    "demo_k": 5,                  # the first right demo: drawn among the k nearest
    "demo_scale": 0.05,           # then all demos in a random order favouring near ones (weight exp(-d / scale))
    "demo_use_penalty": 1.0,      # down-weights demos already used often by this process
    "demo_force": None,           # real episode index: replay only this demo with both arms (comparison runs)
    "demo_tries": 24,             # demos tried per arm and planning attempt
    "demo_pick": 3,               # successful replays pooled per arm before trying pairs
    "assemble_max": 8,            # pairs assembled and checked per planning attempt
    "same_demo_bonus": 0.05,      # m: pair score bonus for one demo on both arms (its own coordination)
    "demo_time_scale": [0.9, 1.1],
    "demo_w_release": 0.7,        # weight of the release point difference in the right demo distance
    "track_tol_pos": 0.003, "track_tol_rot_deg": 3.0,
    "track_mu": [2e-5, 2e-5, 2e-5, 1e-4, 1e-4, 1e-4],
    "anchor_tol_rot_deg": 5.0,
    "grasp_tol_rot_deg": 3.0,
    "grasp_tilts": [0, 4, -4, 8, -8],        # deg about the closing axis when a grasp is out of reach
    "release_yaws": [0, 5, -5, 10, -10],     # deg about the vertical when a release is out of reach (beaker upright)
    "release_tilt_max": 2.0,      # deg: beaker axis from vertical at the reachable release
    "switch_yaws": [0, 5, -5, 10, -10],      # deg about the vertical for the switch flip pose
    "grasp_height": [0.036, 0.062],          # m: TCP over the table at the grasp (the demo's, clipped)
    "grasp_forward": -0.002,      # m along the approach from the beaker / cross axis
    "place_dz": [-0.002, 0.005],  # m: beaker bottom below / above the platform at the release
    "release_settle": 4,          # steps the right hand holds still after the opening, before backing out
    "real_platform": 0.082,       # m: real platform height over the table
    "cart_from": 0.06,            # m: pose tracking from this far before the grasp / switch on
    "switch_near_from": 0.10,     # m: the left hand is "near the switch" (clearance tier C) from this far on
    "head_clip": 0.005,
    "g_rel_min": 0.95,            # right gripper opening at the release at least (1 = 100 mm)
    # switch (mixer frame, unit scale; work/blender_models_r4/mixer_switch/switch_params.json): at the demo's labelled
    # flip the finger point deepest along -switch_face_normal sits at switch_flip_contact (on the half of the rocker
    # that is raised when off, at its middle height), moved flip_lead along switch_push_dir; that finger point never
    # goes below switch_face_floor along the face normal (the finger slides on the side face instead of pushing the
    # mixer); after the flip the push along switch_push_dir is capped at post_flip_max
    "switch_flip_contact": [-0.058, 0.1006, 0.046],
    "switch_push_dir": [-1.0, 0.0, 0.0],
    "switch_face_normal": [0.0, 1.0, 0.0],
    "switch_face_floor": 0.0996,
    "flip_lead": [0.0, 0.002],
    "post_flip_max": 0.004,
    "left_lift": [0.02, 0.04],    # m: rise above the leave height where the demo ends lower
    "total": [300, 700],
}


def _hd(v):
    return math.atan2(v[1], v[0])


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _u(rng, a, b):
    return float(rng.uniform(a, b))


class MixerDemoExpert(MixerRealAlignedExpert):
    def __init__(self, env, rng, cfg=None):
        super().__init__(env, rng, {**DEMO_DEFAULTS, **(cfg or {})})
        self.cfg = {**self.cfg, **DEMO_DEFAULTS, **(cfg or {})}
        from robosynchallenge.tasks.click_bell.arm_clearance import ROBOT_ORIGIN, default_urdf

        p = self.cfg["demo_bank"]
        self.bank = DemoBank(p if os.path.isabs(p) else os.path.join(os.path.dirname(os.path.abspath(__file__)), p))
        self.real_tz = float(self.bank.meta.get("real_table_z", 0.82))
        self.right_skip = set(int(e) for e in self.bank.meta.get("right_skip", []))
        urdf = default_urdf()
        self.arm = {}
        for s in ("left", "right"):
            lim = env.robot.body_data.qpos_limits[0, self.ids[s]].cpu().numpy().astype(np.float64)
            a = SerialArm(urdf, f"{s}_link6", base=rigid(np.eye(3), ROBOT_ORIGIN), limits=lim)
            self.arm[s] = a.calibrate(lambda q, s=s: self.fk(s, q))
        self.feat = self._features()
        self._uses = {s: np.zeros(len(self.bank)) for s in ("left", "right")}

    # ---------------------------------------------------------------- demo features
    def _features(self):
        """Per demo: right grasp TCP xy, right release TCP xy, left TCP xy at the flip."""
        F = []
        for i in range(len(self.bank)):
            d = self.bank.demo(i)
            e = d["ev"]
            g = self.arm["right"].fk(d["q"][e["R_kc"], 6:12])[:2, 3]
            r = self.arm["right"].fk(d["q"][e["R_ko"], 6:12])[:2, 3]
            f = self.arm["left"].fk(d["q"][e["L_fl"], 0:6])[:2, 3]
            F.append([*g, *r, *f])
        return np.array(F)

    def _order(self, d, side, first_k=None):
        g = -np.log(-np.log(self.rng.uniform(1e-12, 1.0, len(d))))
        logit = -np.asarray(d) / self.cfg["demo_scale"]
        use = self._uses[side]
        if use.sum() > 0:
            logit = logit - self.cfg["demo_use_penalty"] * np.log1p(use / max(use.mean(), 1e-9))
        order = [int(i) for i in np.argsort(-(logit + g))]
        if side == "right":
            order = [i for i in order if int(self.bank.ep[i]) not in self.right_skip]
        if first_k:   # the first demo: among the first_k best by distance and use (as table's demo expert)
            sc = np.asarray(d) / self.cfg["demo_scale"]
            if use.sum() > 0:
                sc = sc + self.cfg["demo_use_penalty"] * np.log1p(use / max(use.mean(), 1e-9))
            near = [i for i in np.argsort(sc) if side != "right" or int(self.bank.ep[i]) not in self.right_skip][:first_k]
            f = int(self.rng.choice(near))
            order = [f] + [i for i in order if i != f]
        return order[: int(self.cfg["demo_tries"])]

    # ---------------------------------------------------------------- layout
    def _scene(self):
        e, c = self.env, self.cfg
        tz = c["table_z"]
        lay = getattr(e, "_mix_layout", {}) or {}
        sm = float(lay.get("mixer_scale", 1.0))
        bp = e.sim.get_rigid_object("beaker").get_local_pose(to_matrix=True)[0].cpu().numpy().astype(np.float64)
        mp = e.sim.get_articulation("beaker_mixer").get_local_pose(to_matrix=True)[0].cpu().numpy().astype(np.float64)
        cross = mp[:3, 3] + mp[:3, :3] @ (CROSS * sm)
        yaw = _hd(mp[:3, 0])
        push = mp[:3, :3] @ np.asarray(c["switch_push_dir"], dtype=np.float64)
        push[2] = 0.0
        push /= np.linalg.norm(push)
        flip = mp[:3, 3] + mp[:3, :3] @ (np.asarray(c["switch_flip_contact"], dtype=np.float64) * sm)
        nrm = mp[:3, :3] @ np.asarray(c["switch_face_normal"], dtype=np.float64)
        floor = float(nrm @ mp[:3, 3] + c["switch_face_floor"] * sm)      # world: n . p >= floor
        return {"bp": bp, "mp": mp, "sm": sm, "tz": tz, "cross": cross, "yaw": yaw, "push": push, "flip": flip,
                "normal": nrm, "floor": floor, "platform": tz + sm * c["platform_height"]}

    def _finger_offset(self, q, normal):
        """TCP -> the closed left finger point deepest along -normal (world vector), at left joints q."""
        from robosynchallenge.tasks.click_bell.arm_clearance import ArmClearance

        if not hasattr(self, "_clr"):
            self._clr = ArmClearance()
        row = np.zeros((1, 14))
        row[0, :6] = q
        P = self._clr.world(self._clr.poses(row), ["left_link7", "left_link8"], 0)
        p = P[int(np.argmin(P @ normal))]
        return p - self.arm["left"].fk(q)[:3, 3]

    # ---------------------------------------------------------------- planning
    def plan(self):
        c, env = self.cfg, self.env
        S = self._scene()
        q_all = env.robot.get_qpos()[0].cpu().numpy().astype(np.float64)
        q0 = {s: q_all[self.ids[s]].copy() for s in ("left", "right")}
        F = self.feat
        dR = np.hypot(F[:, 0] - S["bp"][0, 3], F[:, 1] - S["bp"][1, 3]) + c["demo_w_release"] * np.hypot(F[:, 2] - S["cross"][0], F[:, 3] - S["cross"][1])
        dL = np.hypot(F[:, 4] - S["flip"][0], F[:, 5] - S["flip"][1])
        if c.get("demo_force") is not None:
            hit = [int(i) for i in np.where(self.bank.ep == int(c["demo_force"]))[0]]
            if not hit:
                return None, "demo_force_not_in_bank"
            rights, lefts = hit * 4, hit * 4
        else:
            rights = self._order(dR + dL, "right", int(c["demo_k"]))
            lefts = [rights[0]] + [i for i in self._order(dL, "left") if i != rights[0]]
        fails, why = [], None
        pools = {"right": [], "left": []}
        its = {"right": iter(rights), "left": iter(lefts)}
        warps = {}
        tried, n_asm = set(), 0
        while True:
            grew = False
            for side in ("right", "left"):
                got = 0
                for i in its[side]:
                    if i not in warps or c.get("demo_force") is not None:
                        warps[i] = warp_demo(self.bank.demo(i), self.rng, c["demo_time_scale"])
                    d, _, fac = warps[i]
                    r = (self._replay_right if side == "right" else self._replay_left)(i, d, fac, S, q0[side])
                    if isinstance(r, str):
                        fails.append(f"{r}#d{self.bank.ep[i]}")
                        why = r
                        continue
                    pools[side].append(r)
                    got += 1
                    grew = True
                    if got >= int(c["demo_pick"]):
                        break
            pairs = sorted(((rv["score"] + lv["score"] - (c["same_demo_bonus"] if rv["i"] == lv["i"] else 0.0), a, b)
                            for a, rv in enumerate(pools["right"]) for b, lv in enumerate(pools["left"]) if (a, b) not in tried),
                           key=lambda x: x[0])
            for _, a, b in pairs:
                if n_asm >= int(c["assemble_max"]):
                    break
                tried.add((a, b))
                n_asm += 1
                rv, lv = pools["right"][a], pools["left"][b]
                act, meta = self._assemble(rv, lv, S, q0)
                if act is not None:
                    self._uses["right"][rv["i"]] += 1
                    self._uses["left"][lv["i"]] += 1
                    meta["demo_fails"] = fails[-40:]
                    meta["assemblies"] = n_asm
                    return act, meta
                fails.append(f"{meta}#d{self.bank.ep[rv['i']]}/{self.bank.ep[lv['i']]}")
                why = meta
            if not grew or n_asm >= int(c["assemble_max"]):
                break
        self.last_fails = fails
        return None, why or "no_demo"

    # ---------------------------------------------------------------- right hand
    def _anchor(self, arm, T, prior, tol_rot, turns, axis):
        """solve_anchor for T or T turned about `axis` (world vector, or 'y' = its closing axis) by the given angles."""
        c = self.cfg
        for t in turns:
            if not t:
                Tt = T
            else:
                ax = T[:3, 1] if axis == "y" else np.asarray(axis, dtype=np.float64)
                Tt = rigid(Rotation.from_rotvec(math.radians(t) * ax / np.linalg.norm(ax)).as_matrix() @ T[:3, :3], T[:3, 3])
            r = solve_anchor(arm, Tt, prior, mu=c["track_mu"], tol_pos=c["track_tol_pos"], tol_rot_deg=tol_rot)
            if r is not None:
                return (*r, t)
        return None

    def _replay_right(self, i, d, fac, S, q0):
        c, arm = self.cfg, self.arm["right"]
        ev = {k[2:]: v for k, v in d["ev"].items() if k.startswith("R_")}
        n = ev["end"] + 1                       # up to the demo's last motion (it only idles afterwards)
        Q, G = d["q"][:n, 6:12], d["g"][:n, 1]
        X = arm.fk_batch(Q)
        kc, ko = ev["kc"], ev["ko"]
        Xg, Xr = X[kc], X[ko]
        b0 = BASE_XY["right"]
        bxy = S["bp"][:2, 3]
        # grasp: demo orientation turned by the change of the base -> grasp direction; TCP on the beaker axis
        turn_g = _wrap(_hd(bxy - b0) - _hd(Xg[:2, 3] - b0))
        Rg = rot_z(turn_g) @ Xg[:3, :3]
        h = float(np.clip(Xg[2, 3] - self.real_tz, *c["grasp_height"]))
        ap = Rg[:2, 2] / max(np.linalg.norm(Rg[:2, 2]), 1e-9)
        Pg = np.array([*(bxy + c["grasp_forward"] * ap), S["tz"] + h])
        anc = self._anchor(arm, rigid(Rg, Pg), Q[kc], c["grasp_tol_rot_deg"], c["grasp_tilts"], "y")
        if anc is None:
            return "R_ik_grasp"
        qg, Gs = anc[0], anc[1]
        # release: grasp orientation turned about z (beaker upright) by the base-direction turn plus the demo's own
        # deviation from it; the beaker bottom at the platform
        psi_d = _wrap(_hd(Xr[:3, 2]) - _hd(Xg[:3, 2]))
        rad_d = _wrap(_hd(Xr[:2, 3] - b0) - _hd(Xg[:2, 3] - b0))
        cxy = S["cross"][:2]
        rad_s = _wrap(_hd(cxy - b0) - _hd(bxy - b0))
        dpsi = rad_s + (psi_d - rad_d)
        dz = float(np.clip((Xr[2, 3] - Xg[2, 3]) - c["real_platform"], *c["place_dz"]))
        up_h = Gs[:3, :3].T @ np.array([0.0, 0.0, 1.0])          # beaker axis in the hand frame
        anc_r = None
        for yw in c["release_yaws"]:
            Rr = rot_z(dpsi + math.radians(yw)) @ Gs[:3, :3]
            apr = Rr[:2, 2] / max(np.linalg.norm(Rr[:2, 2]), 1e-9)
            Pr = np.array([*(cxy + c["grasp_forward"] * apr), S["platform"] + (Gs[2, 3] - S["tz"]) + dz])
            r = solve_anchor(arm, rigid(Rr, Pr), Q[ko] + (qg - Q[kc]), mu=c["track_mu"], tol_pos=c["track_tol_pos"],
                             tol_rot_deg=c["anchor_tol_rot_deg"])
            if r is None:
                continue
            tilt = math.degrees(math.acos(np.clip((r[1][:3, :3] @ up_h)[2], -1, 1)))
            if tilt <= c["release_tilt_max"]:
                anc_r = (*r, yw, tilt)
                break
        if anc_r is None:
            return "R_ik_release"
        Th = anc_r[1]
        Mg, Mr = Gs @ np.linalg.inv(Xg), Th @ np.linalg.inv(Xr)
        Xs, _, _ = map_poses(X, [(kc, Mg), (ko, Mr)])
        a = self._cart_start(X, ev["cs"], kc)
        b = min(ev["ex"], len(Q) - 1)
        tr = replay_arm(arm, Q, Xs, q0, a, b, anchors=(kc, ko), end_offset=np.zeros(6), mu=c["track_mu"],
                        anchor_tol_rot_deg=c["anchor_tol_rot_deg"], tol_pos=c["track_tol_pos"],
                        tol_rot_deg=c["track_tol_rot_deg"], head_clip=c["head_clip"])
        if not tr:
            return f"R_track_{tr.info['fail']}_{self._phase(ev, tr.info['step'])}"
        Qs = tr.Q
        g = gripper_command(G, ev["cs"], kc, ko, g_start=1.0, ramp=(0, 1))
        g[: ev["cs"]] = 1.0
        g_rel = float(np.clip(G[ko:ev["oe"] + 1].max(), c["g_rel_min"], 1.0))
        g[ko:ev["oe"] + 1] = np.maximum(np.minimum(g[ko:ev["oe"] + 1], g_rel), 0.0)
        g[ev["oe"]:] = g_rel
        g = g[: len(Qs)]
        # hold still a few steps after the opening (the simulated fingers open slower than the readings of the real
        # ones; backing out with half-open fingers dragged the beaker over)
        n_s = int(c["release_settle"])
        if n_s > 0:
            oe = ev["oe"]
            Qs = np.concatenate([Qs[:oe + 1], np.repeat(Qs[oe:oe + 1], n_s, 0), Qs[oe + 1:]], 0)
            g = np.concatenate([g[:oe + 1], np.repeat(g[oe:oe + 1], n_s), g[oe + 1:]])
            ev = {k: (v + n_s if v > oe else v) for k, v in ev.items()}
            ev["oe"] = oe + n_s
        score = self._offset_score(Qs, Q, a, ko)
        params = {"turn_g_deg": round(math.degrees(turn_g), 2), "grasp_tilt": anc[4], "grasp_h": round(h, 4),
                  "release_yaw_try": anc_r[4], "release_tilt_deg": round(anc_r[5], 2), "dpsi_deg": round(math.degrees(dpsi), 2),
                  "place_dz": round(dz, 4), "g_rel": round(g_rel, 3), "time_scale": fac.round(3).tolist()}
        return {"i": i, "ep": int(self.bank.ep[i]), "Q": Qs, "g": g, "ev": ev, "track": tr.info, "Pg": Gs[:3, 3].copy(),
                "Pp": Th[:3, 3].copy(), "params": params, "score": score, "d": d}

    # ---------------------------------------------------------------- left hand
    def _replay_left(self, i, d, fac, S, q0):
        c, arm = self.cfg, self.arm["left"]
        ev = {k[2:]: v for k, v in d["ev"].items() if k.startswith("L_")}
        n = ev["end"] + 1
        Q, G = d["q"][:n, 0:6], d["g"][:n, 0]
        T = len(Q)
        X = arm.fk_batch(Q)
        fl = ev["fl"]
        lead = _u(self.rng, *c["flip_lead"])
        Cf = S["flip"] + lead * S["push"]                      # target of the deepest finger point at the flip
        anc, f = None, None
        for yw in c["switch_yaws"]:
            Rf = rot_z(S["yaw"] + math.radians(yw)) @ X[fl, :3, :3]
            Rd = X[fl, :3, :3] @ Rf.T                           # world turn from the target orientation to the demo's
            f = Rf @ X[fl, :3, :3].T @ self._finger_offset(Q[fl], Rd @ S["normal"])
            for _ in range(2):         # the finger offset depends a little on the reached joints
                anc = solve_anchor(arm, rigid(Rf, Cf - f), Q[fl], mu=c["track_mu"], tol_pos=c["track_tol_pos"],
                                   tol_rot_deg=c["anchor_tol_rot_deg"])
                if anc is None:
                    break
                f = self._finger_offset(anc[0], S["normal"])
            if anc is not None:
                anc = (*anc, yw)
                break
        if anc is None:
            return "L_ik_flip"
        f_h = anc[1][:3, :3].T @ f                              # the finger point in the hand frame
        M = anc[1] @ np.linalg.inv(X[fl])
        Ms = np.repeat(M[None], T, 0)
        Xm = np.einsum("ij,tjk->tik", M, X)
        # after the flip the push along the push direction is capped at post_flip_max
        s_ = (Xm[:, :3, 3] - Xm[fl, :3, 3]) @ S["push"]
        run = np.maximum.accumulate(np.where(np.arange(T) >= fl, s_, -np.inf))
        excess = np.where(np.arange(T) >= fl, np.maximum(run - (c["post_flip_max"] - lead), 0.0), 0.0)
        Ms[:, :3, 3] -= excess[:, None] * S["push"][None]
        # the finger point stays on or outside the face floor (it slides along the side face)
        cp = Xm[:, :3, 3] - excess[:, None] * S["push"][None] + np.einsum("tij,j->ti", Xm[:, :3, :3], f_h)
        below = np.maximum(S["floor"] - cp @ S["normal"], 0.0)
        below[: ev["a0"]] = 0.0
        Ms[:, :3, 3] += below[:, None] * S["normal"][None]
        Xs, _, _ = map_poses(X, [(0, Ms)])
        a = max(ev["a0"], self._cart_start(X, ev["ce"], ev["ct"]))
        b = min(ev["end"], T - 1)
        tr = replay_arm(arm, Q, Xs, q0, a, b, anchors=(fl,), mu=c["track_mu"], anchor_tol_rot_deg=c["anchor_tol_rot_deg"],
                        tol_pos=c["track_tol_pos"], tol_rot_deg=c["track_tol_rot_deg"], head_clip=c["head_clip"])
        if not tr:
            return f"L_track_{tr.info['fail']}_{self._phase(ev, tr.info['step'])}"
        Qs = tr.Q[: b + 1]
        # near the switch (clearance tier C) from switch_near_from before the flip pose on
        tcp = arm.fk_batch(Qs[ev["ce"]:ev["ct"] + 1])[:, :3, 3]
        w = np.where(np.linalg.norm(tcp - anc[1][:3, 3], axis=1) <= c["switch_near_from"])[0]
        ev = dict(ev, near=ev["ce"] + int(w[0]) if len(w) else ev["a0"])
        Gc = G[: b + 1].copy()
        # the cleaned demo may end with the hand still low: rise to left_lift above the leave height
        Xe = arm.fk(Qs[-1])
        z_up = arm.fk(Qs[ev["lv"]])[2, 3] + _u(self.rng, *c["left_lift"])
        n_up = 0
        if Xe[2, 3] < z_up:
            Tu = Xe.copy()
            Tu[2, 3] = z_up
            r = solve_anchor(arm, Tu, Qs[-1], mu=c["track_mu"], tol_pos=c["track_tol_pos"], tol_rot_deg=c["anchor_tol_rot_deg"])
            if r is None:
                return "L_ik_end_up"
            n_up = 6 + int(math.ceil((z_up - Xe[2, 3]) / 0.005))
            s_ = np.linspace(0, 1, n_up + 1)[1:]
            s_ = 10 * s_ ** 3 - 15 * s_ ** 4 + 6 * s_ ** 5
            Qs = np.concatenate([Qs, Qs[-1] + s_[:, None] * (r[0] - Qs[-1])], 0)
            Gc = np.concatenate([Gc, np.repeat(Gc[-1:], n_up)])
        g = np.ones(len(Qs))
        cs, ce = ev["cs"], ev["ce"]
        g[cs:ce] = np.clip(Gc[cs:ce], 0.0, 1.0)
        g[ce:] = 0.0
        score = self._offset_score(Qs, Q, a, ev["lv"])
        params = {"flip_lead": round(lead, 4), "switch_yaw_try": anc[4], "flip_rot_err": round(anc[3], 2),
                  "finger_offset": np.round(f, 4).tolist(), "post_flip_cut_mm": round(1000 * float(excess.max()), 1),
                  "face_floor_lift_mm": round(1000 * float(below.max()), 1), "end_up_steps": n_up, "time_scale": fac.round(3).tolist()}
        return {"i": i, "ep": int(self.bank.ep[i]), "Q": Qs, "g": g, "ev": ev, "track": tr.info, "Pf": Cf.copy(),
                "params": params, "score": score, "d": d}

    @staticmethod
    def _offset_score(Qs, Q, a, b):
        n = min(len(Qs), len(Q))
        d = np.degrees(np.abs(Qs[a:min(b, n)] - Q[a:min(b, n)]))
        return float((d * np.array([0.5, 0.5, 0.5, 1, 1, 1])).sum(1).mean()) / 1000.0 if len(d) else 0.0

    def _cart_start(self, X, cs, k):
        d = np.linalg.norm(X[:cs + 1, :3, 3] - X[k, :3, 3], axis=1)
        w = np.where(d >= self.cfg["cart_from"])[0]
        return int(w[-1]) if len(w) else 0

    @staticmethod
    def _phase(ev, k):
        last = "start"
        for n, v in sorted(ev.items(), key=lambda x: x[1]):
            if v <= k:
                last = n
        return last

    # ---------------------------------------------------------------- both arms
    def _retime_left(self, lv, shift):
        """Left joints / gripper / events with `shift` idle steps inserted (> 0) or removed (< 0) just before its
        close start (the hand is still there in the real demos); None when there are not enough idle steps."""
        Q, g, ev = lv["Q"], lv["g"], dict(lv["ev"])
        cs = ev["cs"]
        if shift == 0:
            return Q, g, ev
        if shift > 0:
            Q = np.concatenate([Q[:cs], np.repeat(Q[cs - 1:cs], shift, 0), Q[cs:]], 0)
            g = np.concatenate([g[:cs], np.repeat(g[cs - 1:cs], shift), g[cs:]])
        else:
            n = -shift
            still = np.abs(np.diff(Q[: cs + 1], axis=0)).max(1) < 0.002     # step k -> k + 1 idle
            idle = [k for k in range(cs - 1, 0, -1) if still[k]][:n]
            if len(idle) < n:
                return None
            keep = np.setdiff1d(np.arange(len(Q)), idle)
            Q, g = Q[keep], g[keep]
        for k in ev:
            if ev[k] >= cs:
                ev[k] += shift
        return Q, g, ev

    def _assemble(self, rv, lv, S, q0):
        c = self.cfg
        er = rv["ev"]
        # left close after the right release by the left demo's own delay
        rko_l = int(lv["d"]["ev"]["R_ko"])
        shift = int(er["ko"] - rko_l)
        r = self._retime_left(lv, shift)
        if r is None:
            return None, "left_retime"
        QL, gL, el = r
        T = max(len(rv["Q"]), len(QL))

        def pad(x):
            return np.concatenate([x, np.repeat(x[-1:], T - len(x), 0)], 0)

        act = np.zeros((T, 14))
        act[:, 0:6], act[:, 6], act[:, 7:13], act[:, 13] = pad(QL), pad(gL), pad(rv["Q"]), pad(rv["g"])
        nR, nL = len(rv["Q"]), len(QL)
        B = {"right": {"R0_delay": (0, er["ms"]), "R0": (er["ms"], er["a0"]), "R1": (er["a0"], er["cs"]), "R1c": (er["cs"], er["kc"]),
                       "R2_hold": (er["kc"], er["ls"]), "R2": (er["ls"], er["l1"]), "R3": (er["l1"], er["d0"]),
                       "R4": (er["d0"], er["ko"]), "R4_open": (er["ko"], er["oe"]), "R5_exit": (er["oe"], er["ex"]),
                       "R5": (er["ex"], nR), "R_idle": (nR, T)},
             "left": {"L0": (0, el["cs"]), "L1": (el["cs"], el["ce"]), "L2_pre": (el["ce"], el["near"]), "L2": (el["near"], el["ct"]),
                      "L3": (el["ct"], el["fl"]), "L3_follow": (el["fl"], el["lv"]), "L4": (el["lv"], nL), "L_idle": (nL, T)}}
        cols = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]
        act, idx = cap_joint_steps(act, cols, c["max_step"])
        T2 = len(act)

        def remap(b):
            out = {}
            for n, (s, t) in b.items():
                ns = 0 if s <= 0 else (T2 if s >= T else int(idx[s - 1]) + 1)
                nt = 0 if t <= 0 else (T2 if t >= T else int(idx[t - 1]) + 1)
                out[n] = [ns, nt]
            return out

        B = {s: remap(b) for s, b in B.items()}
        T = T2
        if not (c["total"][0] <= T <= c["total"][1]):
            return None, f"total_len_{T}"
        for side, off in (("left", 0), ("right", 7)):
            lim = self.arm[side].lim
            x = act[:, off:off + 6]
            if np.minimum(x - lim[:, 0], lim[:, 1] - x).min() < -1e-5:
                return None, f"{side}_joint_limits"
        act = act.astype(np.float32)
        prev = np.concatenate([q0["left"], [1.0], q0["right"], [1.0]])
        steps = np.abs(np.diff(np.concatenate([prev[None], act], 0), axis=0))
        lay = getattr(self.env, "_mix_layout", {}) or {}
        meta = {"params": {"R": rv["params"], "L": lv["params"], "left_shift": shift,
                           "demo": {"right": rv["ep"], "left": lv["ep"]}},
                "T": T, "bounds": B, "style": "demo_replay", "planner": "demo_replay", "start_mode": "zero",
                "demo": {"right": rv["ep"], "left": lv["ep"]}, "track": {"right": rv["track"], "left": lv["track"]},
                "grasp_tcp": rv["Pg"].tolist(), "place_tcp": rv["Pp"].tolist(), "switch_contact": lv["Pf"].tolist(),
                "cells": lay.get("cells"), "layout": lay, "mixer_scale": S["sm"],
                "max_step_cmd": float(steps[:, cols].max())}
        if c["clearance"]:
            clr = self.check_mixer_clearance(act, B, rv["Pg"], rv["Pp"], S["bp"], S["mp"])
            meta["clearance"] = clr
            if clr["fail"]:
                return None, "clear_" + "+".join(clr["fail"])
        return act, meta
