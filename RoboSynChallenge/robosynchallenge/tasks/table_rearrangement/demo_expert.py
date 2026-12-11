# ----------------------------------------------------------------------------
# table_rearrangement expert that replays the real demos (2026-11-13; motion audit work/motion_audit/table_rearrangement/).
# ----------------------------------------------------------------------------
"""table_rearrangement expert replaying real demos through the simulated layout (robosynchallenge.tasks.common.demo_replay).

Per episode each arm replays a real demo picked near the layout (its utensil's grasp point and heading, its release
point); the two arms may come from different demos and both start at step 0 of their demo, so each keeps the timing of
its own demo (the real arms work independently). Each arm's hand follows its demo's hand trajectory mapped into the
layout:
  - zero start -> 6 cm before the grasp: the demo's joint motion, shifted by joint offsets blended from the start
    difference to the offset of the tracked part;
  - final approach, close, hold: the grasp map (demo grasp pose -> simulated grasp pose, rigid);
  - lift, carry, lower: from the grasp map to the release map (demo release pose -> simulated release pose), blended
    along the demo's own path, so the extra turn and shift of the layout is spread over the transport;
  - after the release: the release map (the demo's own lift-off and retreat relative to the simulated release), then,
    where the cleaned demo ends low, straight up to end_clear above the table.
The simulated grasp follows the rules of the rule-based expert (grasp point at the neck, TCP at the grasp height, the
fork raised by its pad dip; face-up variants) with the demo's grasp orientation turned about the vertical by the
difference of the utensil headings (the real heading at the grasp is the head direction that the demo's hand turns to
+x at its release), then levelled so that the lower fingertip stays within finger_drop_max of the TCP and the tool
axis within tilt_max of vertical. The release keeps the demo's hand orientation, turned about the vertical so that the
utensil ends at the sampled place yaw; its centre goes to the sampled fore-aft offset, its axis (TCP) place_gap
outside the rim, its lowest point release_gap above the table. All six joints track the mapped poses, seeded with the
demo's joint velocity. Timing (each phase x 0.9-1.1), the gripper profile (the release opening capped as before) and
the order of the arms come from the demos. The assembled episode goes through the joint-margin and clearance checks of
the rule-based expert and the same acceptance after execution.
"""

from __future__ import annotations

import math
import os

import numpy as np

from robosynchallenge.tasks.common.demo_replay import (DemoBank, SerialArm, cap_joint_steps, gripper_command, map_poses,
                                                       replay_arm, rigid, rot_z, solve_anchor, warp_demo, yaw_to_align)
from scipy.spatial.transform import Rotation

from .real_aligned_expert import PLATE_HALF_H, PLATE_RADIUS, UTENSIL, TableRealAlignedExpert, _u

__all__ = ["DEMO_DEFAULTS", "TableDemoExpert"]

UT_HALF_LEN = {"spoon": 0.1075, "fork": 0.1090}   # managers/events.py TR_UTENSIL half_len (unit scale)
EVENTS = ("ms", "a0", "cs", "kc", "l1", "d0", "ko", "oe", "up", "end")

DEMO_DEFAULTS = {
    "demo_bank": "demos/table_rearrangement_clean52.npz",   # relative to this package
    "demo_k": 5,                  # the first demo: drawn among the k nearest (both arms)
    "demo_scale": 0.06,           # then all demos in a random order favouring near ones (weight exp(-d / scale))
    "demo_use_penalty": 1.0,      # down-weights demos already used often by this process
    "demo_force": None,           # real episode index: replay only this demo with both arms (comparison runs)
    "demo_tries": 52,             # demos tried per arm and planning attempt
    "demo_pick": 3,               # successful replays pooled per arm before trying pairs
    "assemble_max": 8,            # pairs assembled and checked (clearance) per planning attempt
    "demo_time_scale": [0.9, 1.1],
    "demo_w_angle": 0.15,         # m per rad of utensil heading difference in the demo distance
    "demo_w_release": 0.5,        # weight of the release point difference in the demo distance
    "demo_max_turn": 80.0,        # deg: |simulated - demo utensil heading| at the grasp
    "track_tol_pos": 0.003, "track_tol_rot_deg": 3.0,
    # joint prior of the tracking IK (demo_replay.SerialArm.solve): joints near the demo's plus the key offsets
    "track_mu": [2e-5, 2e-5, 2e-5, 1e-4, 1e-4, 1e-4],
    "anchor_tol_rot_deg": 5.0,    # release pose: reachable next to the demo's joints within this of the rule's
    "anchor_margin": 0.12,        # rad to the joint limits preferred at a grasp / release
    "grasp_tol_rot_deg": 2.0,     # grasp pose: the level closing axis is part of the rule, little deviation allowed
    "grasp_tilts": [0, 3, -3, 6, -6],     # deg about the closing axis tried when a grasp is out of reach
    "grasp_retilts": [0, -5, 5, -10, 10],  # deg about the closing axis when a replay comes near a joint limit
    "release_tilts": [0, 4, -4, 8, -8],
    "tilt_max": {"spoon": 9.0, "fork": 12.0},   # tool axis from vertical at the grasp (pad edge on the table above)
    "release_gap": [0.0, 0.004],  # m: lowest point of the utensil above the table at the release
    "release_yaw_tol": 2.0,       # deg: utensil heading at the reachable release vs the sampled place yaw
    "cart_from": 0.06,            # m: pose tracking from this far before the grasp on
    "head_clip": 0.005,           # rad: the joint-space reach from the zero start kept inside the limits (demo_replay)
    "end_clear": [0.09, 0.11],    # m: TCP above the table at the end (success needs >= 0.08)
    "lift_off_tier": 0.04,        # m above the plate top: near-place clearance tier until the TCP is this high
    "g_open_min": 0.25,           # gripper command after the opening (success: > 0.2)
    "total": [200, 640],
}


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _hdir(v):
    h = np.array([v[0], v[1], 0.0])
    return h / max(np.linalg.norm(h), 1e-9)


def _rot_about(axis, ang):
    return Rotation.from_rotvec(ang * np.asarray(axis, dtype=np.float64) / np.linalg.norm(axis)).as_matrix()


class TableDemoExpert(TableRealAlignedExpert):
    def __init__(self, env, rng, cfg=None):
        super().__init__(env, rng, {**DEMO_DEFAULTS, **(cfg or {})})
        from robosynchallenge.tasks.click_bell.arm_clearance import ROBOT_ORIGIN, default_urdf

        p = self.cfg["demo_bank"]
        self.bank = DemoBank(p if os.path.isabs(p) else os.path.join(os.path.dirname(os.path.abspath(__file__)), p))
        urdf = default_urdf()
        self.arm = {}
        for s in ("left", "right"):
            lim = env.robot.body_data.qpos_limits[0, self.ids[s]].cpu().numpy().astype(np.float64)
            a = SerialArm(urdf, f"{s}_link6", base=rigid(np.eye(3), ROBOT_ORIGIN), limits=lim)
            self.arm[s] = a.calibrate(lambda q, s=s: self.fk(s, q))
        self.demo_feat = self._demo_features()

    # ---------------------------------------------------------------- demo features
    def _demo_features(self):
        """Per demo and arm: grasp TCP xy, utensil heading at the grasp (the head direction that the hand turns to +x
        at its release; the real utensils end along x, head forward), release TCP xy. Rows: [gx, gy, psi, rx, ry]."""
        F = {"left": [], "right": []}
        for i in range(len(self.bank)):
            d = self.bank.demo(i)
            for s, P, c in (("left", "L", slice(0, 6)), ("right", "R", slice(6, 12))):
                Xg = self.arm[s].fk(d["q"][d["ev"][f"{P}_kc"], c])
                Xr = self.arm[s].fk(d["q"][d["ev"][f"{P}_ko"], c])
                F[s].append([Xg[0, 3], Xg[1, 3], self._demo_heading(Xg, Xr), Xr[0, 3], Xr[1, 3]])
        return {s: np.array(v) for s, v in F.items()}

    @staticmethod
    def _demo_heading(Xg, Xr):
        h = Xg[:3, :3] @ (Xr[:3, :3].T @ np.array([1.0, 0.0, 0.0]))
        return math.atan2(h[1], h[0])

    # ---------------------------------------------------------------- layout
    def _scene(self, p):
        """Per arm: the utensil pose and the rule targets (grasp point without the fork raise, utensil heading, place
        targets, release opening cap). Uses the per-arm samples of sample_v2 (neck, lat, place_gap, place_align)."""
        env, c = self.env, self.cfg
        tr = env._tr
        tz = c["table_z"]
        out = {}
        for side in ("left", "right"):
            a = p["arms"][side]
            uid = tr[f"{side}_uid"]
            sc = tr["scales"][uid]
            rim = PLATE_RADIUS * tr["scales"]["plate"]
            a["plate_scale"], a["plate_z_scale"] = tr["scales"]["plate"], tr.get("plate_z_scale", 1.0)
            gap = a.get("place_gap", a.get("place_d", 0.12) - rim)
            a["place_d"] = rim + gap
            a["g_rel_max"] = 2 * (gap - c["release_rim_clear"] - c["finger_t"]) / 0.1
            fu = bool((tr.get("sides") or {}).get(side, {}).get("face_up"))
            a["face_up"] = fu
            if fu and c.get("faceup_neck"):
                a["neck"] = _u(self.rng, *c["faceup_neck"])
            T_obj = env.sim.get_rigid_object(uid).get_local_pose(to_matrix=True)[0].cpu().numpy().astype(np.float64)
            u = _hdir(T_obj[:3, 0])
            n_ = np.array([-u[1], u[0], 0.0])
            g = UTENSIL[uid]
            off = (g["head_x"] - g["head_len"] - a["neck"]) * sc
            Pg = T_obj[:3, 3] + off * u + a["lat"] * n_
            Pg[2] = tz + (c.get("faceup_grasp_dz", c["grasp_dz"]) if fu else c["grasp_dz"])
            sgn = 1.0 if side == "left" else -1.0
            px, py = tr["plate_xy"]
            yaw = a["place_yaw"]
            cdx = a.get("place_cdx", a["place_dx"] - off * math.cos(math.radians(yaw)))
            L = UT_HALF_LEN[uid] * sc
            ends = np.array([T_obj[:3, 3] + t * L * u for t in (-1.0, 1.0)])
            ends[:, 2] = tz
            out[side] = {"uid": uid, "a": a, "T_obj": T_obj, "u": u, "n": n_, "psi": math.atan2(u[1], u[0]), "Pg": Pg,
                         "face_up": fu, "scale": sc, "ends": ends, "yaw": math.radians(yaw),
                         "centre_x": px + cdx, "tcp_y": py + sgn * a["place_d"],
                         "rel_xy": np.array([px + cdx + off * math.cos(math.radians(yaw)), py + sgn * a["place_d"]]),
                         "g_rel_max": a["g_rel_max"]}
        return out

    def _distances(self, S):
        c = self.cfg
        out = {}
        for s in ("left", "right"):
            F, sc = self.demo_feat[s], S[s]
            dg = np.hypot(F[:, 0] - sc["Pg"][0], F[:, 1] - sc["Pg"][1])
            da = np.abs([_wrap(f - sc["psi"]) for f in F[:, 2]])
            dr = np.hypot(F[:, 3] - sc["rel_xy"][0], F[:, 4] - sc["rel_xy"][1])
            out[s] = dg + c["demo_w_angle"] * da + c["demo_w_release"] * dr
        return out["left"], out["right"]

    # ---------------------------------------------------------------- planning
    def plan(self, p=None):
        c, env = self.cfg, self.env
        tr = getattr(env, "_tr", None)
        if tr is None:
            return None, "no_layout"
        p = p or self.sample()
        S = self._scene(p)
        q_all = env.robot.get_qpos()[0].cpu().numpy().astype(np.float64)
        q0 = {s: q_all[self.ids[s]].copy() for s in ("left", "right")}
        g0 = getattr(env, "_tr_g0", {"left": 1.0, "right": 1.0})
        return self._plan(p, S, q0, g0, tr)

    def _plan(self, p, S, q0, g0, tr):
        c = self.cfg
        dL, dR = self._distances(S)
        k = int(c["demo_k"])
        why, fails = None, []
        self.last_stage_tries = {"left": 0, "right": 0}
        if not hasattr(self, "_demo_uses"):
            self._demo_uses = {s_: np.zeros(len(self.bank)) for s_ in ("left", "right")}
        sc = (dL + dR) / c["demo_scale"]
        if c["demo_use_penalty"] and self._demo_uses["left"].sum() > 0:
            u = self._demo_uses["left"] + self._demo_uses["right"]
            sc = sc + c["demo_use_penalty"] * np.log1p(u / max(u.mean(), 1e-9))
        first = int(self.rng.choice(np.argsort(sc)[:k]))
        lefts = self._weighted_order(dL, first, "left")
        rights = self._weighted_order(dR, first, "right")
        if c.get("demo_force") is not None:
            hit = [int(i) for i in np.where(self.bank.ep == int(c["demo_force"]))[0]]
            if not hit:
                return None, "demo_force_not_in_bank"
            lefts, rights = hit * 4, hit * 4      # a few time-scale draws of the same demo
        pools = {"left": [], "right": []}
        it = {"left": iter(lefts), "right": iter(rights)}
        bad_l, bad_r, tried = set(), set(), set()
        n_asm = 0
        while True:
            grew = False
            for side in ("left", "right"):
                got = 0
                for i in it[side]:
                    self.last_stage_tries[side] += 1
                    r = self._replay(side, i, S[side], q0[side], g0[side])
                    if isinstance(r, str):
                        fails.append(f"{r}#d{self.bank.ep[i]}")
                        why = r
                        continue
                    pools[side].append(r)
                    got += 1
                    grew = True
                    if got >= int(c["demo_pick"]):
                        break
            pairs = sorted(((lv["score"] + rv["score"] - (5.0 if lv["i"] == rv["i"] else 0.0), a_, b_)
                            for a_, lv in enumerate(pools["left"]) for b_, rv in enumerate(pools["right"])
                            if a_ not in bad_l and b_ not in bad_r and (a_, b_) not in tried), key=lambda x: x[0])
            for _, a_, b_ in pairs:
                if a_ in bad_l or b_ in bad_r or n_asm >= int(c["assemble_max"]):
                    continue
                lv, rv = pools["left"][a_], pools["right"][b_]
                tried.add((a_, b_))
                n_asm += 1
                act, meta = self._assemble(lv, rv, S, q0, g0, tr, p)
                if act is not None:
                    self._demo_uses["left"][lv["i"]] += 1
                    self._demo_uses["right"][rv["i"]] += 1
                    meta["stage_tries"] = dict(self.last_stage_tries, assemblies=n_asm)
                    meta["demo_fails"] = fails[-40:]
                    return act, meta
                fails.append(f"{meta}#d{self.bank.ep[lv['i']]}/{self.bank.ep[rv['i']]}")
                why = meta
                if meta.startswith("clear_right") or "right_" in meta:
                    bad_r.add(b_)
                else:
                    bad_l.add(a_)
            if not grew or n_asm >= int(c["assemble_max"]):
                break
        self.last_fails = fails
        return None, why or "no_demo"

    def _weighted_order(self, d, first=None, side=None):
        """All demos in a random order favouring near ones (weight exp(-d / demo_scale), divided by
        (1 + uses / mean uses) ** demo_use_penalty for the demos this arm already used; Gumbel sampling)."""
        g = -np.log(-np.log(self.rng.uniform(1e-12, 1.0, len(d))))
        logit = -np.asarray(d) / self.cfg["demo_scale"]
        use = getattr(self, "_demo_uses", {}).get(side)
        if use is not None and use.sum() > 0:
            logit = logit - self.cfg["demo_use_penalty"] * np.log1p(use / max(use.mean(), 1e-9))
        order = [int(i) for i in np.argsort(-(logit + g))]
        if first is not None:
            order = [first] + [i for i in order if i != first]
        return order[: int(self.cfg["demo_tries"])]

    def _anchor(self, arm, T, prior, tilts, tol_rot):
        """solve_anchor for the key pose T or T tilted about its closing axis (tool y) by the given angles (deg): the
        first whose joints keep anchor_margin to the limits, else the one with the largest margin.
        Returns (q, achieved pose, pos_err, rot_err_deg, tilt) or None."""
        c = self.cfg
        best = None
        for t in tilts:
            Tt = T if not t else rigid(_rot_about(T[:3, 1], math.radians(t)) @ T[:3, :3], T[:3, 3])
            r = solve_anchor(arm, Tt, prior, mu=c["track_mu"], tol_pos=c["track_tol_pos"], tol_rot_deg=tol_rot)
            if r is None:
                continue
            m = float(np.min(np.minimum(r[0] - arm.lim[:, 0], arm.lim[:, 1] - r[0])))
            if m >= c["anchor_margin"]:
                return (*r, t)
            if best is None or m > best[0]:
                best = (m, (*r, t))
        return None if best is None else best[1]

    def _level_grasp(self, R, uid, g_pre, fu, frac=0.9):
        """The grasp rotation with the tool axis within tilt_max of vertical and the closing axis level enough that
        the lower fingertip stays within finger_drop_max below the TCP (half opening x |y_z|)."""
        c = self.cfg
        tmax = math.radians(float(c["faceup_tilt_max"]) if fu and c.get("faceup_tilt_max") is not None else c["tilt_max"][uid])
        dmax = c.get("faceup_finger_drop_max", c["finger_drop_max"]) if fu else c["finger_drop_max"]
        ymax = dmax / max(0.05 * g_pre, 1e-6) * frac
        for _ in range(4):
            z = R[:, 2]
            tilt = math.acos(np.clip(-z[2], -1, 1))
            if tilt > tmax:
                ax = np.cross(z, [0.0, 0.0, -1.0])
                R = _rot_about(ax, tilt - tmax) @ R
            yz = R[2, 1]
            if abs(yz) > ymax:     # turn about the tool x axis: y_z' = y_z cos(a) + z_z sin(a), solved for |y_z'| = ymax
                tgt = math.copysign(ymax, yz)
                A, Bz = yz, R[2, 2]
                r_ = math.hypot(A, Bz)
                phi = math.atan2(Bz, A)                  # y_z' = r cos(a - phi)
                c_ = float(np.clip(tgt / r_, -1, 1))
                cands = [phi + math.acos(c_), phi - math.acos(c_)]
                ang = min((_wrap(a_) for a_ in cands), key=abs)
                R = _rot_about(R[:, 0], ang) @ R
        return R

    def _replay(self, side, i, sc, q0, g0):
        """One arm's replay of demo i; where the replayed wrist comes too near a joint limit (the right j5 reaches
        70 deg in the real final approaches) the grasp is tilted about its closing axis by grasp_retilts and tried again."""
        d, _, fac = warp_demo(self.bank.demo(i), self.rng, self.cfg["demo_time_scale"])
        why = None
        for rt in self.cfg["grasp_retilts"]:
            r = self._replay_once(side, i, sc, q0, g0, d, fac, rt)
            if not isinstance(r, str):
                return r
            why = r
            if not (r.endswith("plan_limits") or "_track_" in r):
                break
        return why

    def _replay_once(self, side, i, sc, q0, g0, d, fac, retilt):
        c, tz, arm = self.cfg, self.cfg["table_z"], self.arm[side]
        P = "L" if side == "left" else "R"
        ev = {n: d["ev"][f"{P}_{n}"] for n in EVENTS}
        col = slice(0, 6) if side == "left" else slice(6, 12)
        Q, G = d["q"][:, col], d["g"][:, 0 if side == "left" else 1]
        X = arm.fk_batch(Q)
        kc, ko, cs = ev["kc"], ev["ko"], ev["cs"]
        Xg, Xr = X[kc], X[ko]
        uid, fu = sc["uid"], sc["face_up"]
        # grasp: the demo's grasp orientation turned about z by the heading difference, the closing axis across the
        # utensil, levelled for the finger drop and the pad tilt
        turn = _wrap(sc["psi"] - self._demo_heading(Xg, Xr))
        if abs(math.degrees(turn)) > c["demo_max_turn"]:
            return f"{P}_turn"
        R = rot_z(turn) @ Xg[:3, :3]
        R = rot_z(yaw_to_align(R[:, 1], sc["n"][:2])) @ R
        if retilt:
            R = _rot_about(R[:, 1], math.radians(retilt)) @ R
        g_pre = float(np.clip(G[cs], 0.15, 1.0))
        dmax = c.get("faceup_finger_drop_max", c["finger_drop_max"]) if fu else c["finger_drop_max"]
        anc = None
        for lv in (0.9, 0.6, 0.3):     # the reachable grasp may tilt the closing axis again: level it more
            R = self._level_grasp(R, uid, g_pre, fu, lv)
            Pg = sc["Pg"].copy()
            if uid == "fork" and not fu:
                Pg[2] += min(0.0025, 0.012 * abs(R[2, 0]))
            anc = self._anchor(arm, rigid(R, Pg), Q[kc], c["grasp_tilts"], c["grasp_tol_rot_deg"])
            if anc is None:
                return f"{P}_ik_grasp"
            if 0.05 * g_pre * abs(anc[1][2, 1]) <= dmax + 1e-4:
                break
            R = anc[1][:3, :3]
        else:
            return f"{P}_finger_drop"
        qg, Gs, _, g_err, g_tilt = anc
        Mg = Gs @ np.linalg.inv(Xg)
        # release: the demo's hand orientation (mapped), turned about z so the utensil heads at the place yaw
        obj_h = np.linalg.inv(Gs) @ sc["T_obj"]
        ends_h = (np.linalg.inv(Gs) @ np.c_[sc["ends"], np.ones(2)].T)[:3].T
        head_h = Gs[:3, :3].T @ sc["u"]
        Rr = (Mg @ Xr)[:3, :3]
        gap = _u(self.rng, *c["release_gap"])
        z_min = Pg[2] - 0.002
        Rr = rot_z(_wrap(sc["yaw"] - math.atan2(*(Rr @ head_h)[[1, 0]]))) @ Rr
        anc = None
        for _try in range(4):
            co = Rr @ obj_h[:3, 3]
            low = float((ends_h @ Rr.T)[:, 2].min())
            p = np.array([sc["centre_x"] - co[0], sc["tcp_y"], max(tz + gap - low, z_min)])
            anc = self._anchor(arm, rigid(Rr, p), Q[ko] + (qg - Q[kc]), c["release_tilts"], c["anchor_tol_rot_deg"])
            if anc is None:
                return f"{P}_ik_release"
            Ra = anc[1][:3, :3]
            hd = _wrap(sc["yaw"] - math.atan2(*(Ra @ head_h)[[1, 0]]))
            low_a = float((ends_h @ Ra.T)[:, 2].min()) + anc[1][2, 3]
            if abs(math.degrees(hd)) <= c["release_yaw_tol"] and low_a >= tz + gap - 0.0015:
                break
            Rr = rot_z(hd) @ Ra       # the reachable orientation, heading corrected; height from it next round
        else:
            return f"{P}_release_yaw"
        Th = anc[1]
        Mr = Th @ np.linalg.inv(Xr)
        Xs, _, _ = map_poses(X, [(kc, Mg), (ko, Mr)])
        b = min(ev["up"], len(Q) - 1)
        tr = replay_arm(arm, Q, Xs, q0, self._cart_start(X, cs, kc), b, anchors=(kc, ko), mu=c["track_mu"],
                        anchor_tol_rot_deg=c["anchor_tol_rot_deg"], tol_pos=c["track_tol_pos"],
                        tol_rot_deg=c["track_tol_rot_deg"], head_clip=c["head_clip"])
        if not tr:
            return f"{P}_track_{tr.info['fail']}_{self._phase_name(ev, tr.info['step'])}"
        if c["plan_limit_margin"] is not None:    # same window as the assembled check (final approach .. release)
            x = tr.Q[ev["a0"]:ev["ko"]]
            if len(x) and np.minimum(x - arm.lim[:, 0], arm.lim[:, 1] - x).min() < c["plan_limit_margin"]:
                return f"{P}_plan_limits"
        # where the cleaned demo ends low: straight up (joint min-jerk) until the TCP is end_clear above the table
        Qr = tr.Q
        Xe = arm.fk(Qr[-1])
        z_end = tz + _u(self.rng, *c["end_clear"])
        n_up = 0
        if Xe[2, 3] < z_end:
            Tu = Xe.copy()
            Tu[2, 3] = z_end
            r = solve_anchor(arm, Tu, Qr[-1], mu=c["track_mu"], tol_pos=c["track_tol_pos"], tol_rot_deg=c["anchor_tol_rot_deg"])
            if r is None:
                return f"{P}_ik_end_up"
            n_up = 8 + int(math.ceil((z_end - Xe[2, 3]) / 0.006))
            s_ = np.linspace(0, 1, n_up + 1)[1:]
            s_ = 10 * s_ ** 3 - 15 * s_ ** 4 + 6 * s_ ** 5
            Qr = np.concatenate([Qr, Qr[-1] + s_[:, None] * (r[0] - Qr[-1])], 0)
            G = np.concatenate([G, np.repeat(G[-1:], n_up)])
        g = gripper_command(G, cs, kc, ko, g_start=g0, ramp=(ev["ms"], ev["a0"]))
        g[ko:] = np.minimum(g[ko:], sc["g_rel_max"])
        g[ev["oe"]:] = np.maximum(g[ev["oe"]:], min(c["g_open_min"], sc["g_rel_max"]))
        score = self._offset_score(Qr, Q, ev["a0"], ev["ko"])
        tilt_g = math.degrees(math.acos(np.clip(-Gs[2, 2], -1, 1)))
        params = {"turn_deg": round(math.degrees(turn), 2), "retilt": retilt, "grasp_tilt_deg": round(tilt_g, 2), "grasp_tilt_try": g_tilt,
                  "g_pre": round(g_pre, 3), "finger_drop_mm": round(1000 * 0.05 * g_pre * abs(Gs[2, 1]), 2),
                  "release_gap": round(gap, 4), "release_tcp_z": round(float(Th[2, 3] - tz), 4),
                  "g_rel": round(float(g[ko:].max()), 3), "end_up_steps": n_up, "time_scale": fac.round(3).tolist()}
        tr.info.update(grasp_rot_err=round(g_err, 2), release_rot_err=round(anc[3], 2))
        return {"i": i, "ep": int(self.bank.ep[i]), "Q": Qr, "g": g, "ev": ev, "track": tr.info, "Pg": Gs[:3, 3].copy(),
                "Pp": Th[:3, 3].copy(), "params": params, "score": score, "side": side}

    @staticmethod
    def _offset_score(Qs, Q, a, b):
        n = min(len(Qs), len(Q))
        d = np.degrees(np.abs(Qs[a:min(b, n)] - Q[a:min(b, n)]))
        return float((d * np.array([0.5, 0.5, 0.5, 1, 1, 1])).sum(1).mean()) if len(d) else 0.0

    def _cart_start(self, X, cs, kc):
        d = np.linalg.norm(X[:cs + 1, :3, 3] - X[kc, :3, 3], axis=1)
        w = np.where(d >= self.cfg["cart_from"])[0]
        return int(w[-1]) if len(w) else 0

    @staticmethod
    def _phase_name(ev, k):
        last = "start"
        for n in EVENTS:
            if ev[n] <= k:
                last = n
        return last

    # ---------------------------------------------------------------- both arms
    def _assemble(self, lv, rv, S, q0, g0, tr, p):
        c = self.cfg
        tz = c["table_z"]
        T = max(len(lv["Q"]), len(rv["Q"]))
        if not (c["total"][0] <= T <= c["total"][1]):
            return None, "total_len"

        def pad(x):
            return np.concatenate([x, np.repeat(x[-1:], T - len(x), 0)], 0)

        act = np.zeros((T, 14))
        act[:, 0:6], act[:, 6], act[:, 7:13], act[:, 13] = pad(lv["Q"]), pad(lv["g"]), pad(rv["Q"]), pad(rv["g"])
        plate_top = tz + 2 * PLATE_HALF_H * tr["scales"]["plate"] * tr.get("plate_z_scale", 1.0)
        B = {}
        for side, v, off in (("left", lv, 0), ("right", rv, 7)):
            e = v["ev"]
            Xs = self.arm[side].fk_batch(act[:, off:off + 6])
            above = np.where(Xs[e["oe"]:, 2, 3] >= plate_top + c["lift_off_tier"])[0]
            lo = e["oe"] + int(above[0]) if len(above) else T
            end = len(v["Q"])
            B[side] = {"idle0": (0, e["ms"]), "approach": (e["ms"], e["a0"]), "descend": (e["a0"], e["cs"]),
                       "close": (e["cs"], e["kc"]), "lift": (e["kc"], e["l1"]), "transfer": (e["l1"], e["d0"]),
                       "place": (e["d0"], e["ko"]), "open": (e["ko"], e["oe"]), "lift_off": (e["oe"], lo),
                       "retreat": (lo, max(lo, end)), "idle_end": (max(lo, end), T)}
        cols = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]
        act, idx = cap_joint_steps(act, cols, c["max_step"])
        T2 = len(act)

        def remap(b):
            out = {}
            for n, (s, t) in b.items():
                ns = 0 if s <= 0 else (T2 if s >= T else int(idx[s - 1]) + 1)
                nt = 0 if t <= 0 else (T2 if t >= T else int(idx[t - 1]) + 1)
                out[n] = (ns, nt)
            return out

        B = {s: remap(b) for s, b in B.items()}
        T = T2
        if not (c["total"][0] <= T <= c["total"][1]):
            return None, "total_len"
        if c["plan_limit_margin"] is not None:
            for side, off in (("left", 0), ("right", 7)):
                lim = self.arm[side].lim
                d0, p1 = B[side]["descend"][0], B[side]["place"][1]
                x = act[d0:p1, off:off + 6]
                if len(x) and np.minimum(x - lim[:, 0], lim[:, 1] - x).min() < c["plan_limit_margin"]:
                    return None, f"{side}_plan_limits"
        act = act.astype(np.float32)
        prev = np.concatenate([q0["left"], [g0["left"]], q0["right"], [g0["right"]]])
        steps = np.abs(np.diff(np.concatenate([prev[None], act], 0), axis=0))
        kp = {"left": {"Pp": lv["Pp"], "Pg": lv["Pg"]}, "right": {"Pp": rv["Pp"], "Pg": rv["Pg"]}}
        clr = None
        if c["clearance"]:
            sub = {s_: {n: (-(-a // 3), -(-b // 3)) for n, (a, b) in bb.items()} for s_, bb in B.items()}
            fast = self.check_clearance(act[::3], sub, tr, kp)
            if fast["fail"]:
                return None, "clear_" + "+".join(fast["fail"])
            clr = self.check_clearance(act, B, tr, kp)
            if clr["fail"]:
                return None, "clear_" + "+".join(clr["fail"])
        demo = {"left": lv["ep"], "right": rv["ep"]}
        meta = {"params": {"sample": p, "L": lv["params"], "R": rv["params"], "demo": demo}, "T": T, "bounds": B,
                "style": "demo_replay", "planner": "demo_replay", "start_mode": "zero", "demo": demo,
                "track": {"left": lv["track"], "right": rv["track"]}, "layout": tr["layout"], "sides": tr["sides"],
                "plate_xy": tr["plate_xy"], "scales": tr["scales"], "extra": tr.get("extra"), "cells": tr.get("cells"),
                "max_step_cmd": float(steps[:, cols].max()),
                "grasp_pts": {s: kp[s]["Pg"].tolist() for s in kp}, "place_pts": {s: kp[s]["Pp"].tolist() for s in kp}}
        if clr is not None:
            meta["clearance"] = clr
        return act, meta
