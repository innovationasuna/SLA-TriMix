# ----------------------------------------------------------------------------
# handle_basket expert that replays the real demos (2026-11-13; motion audit work/motion_audit/handle_basket/).
# ----------------------------------------------------------------------------
"""handle_basket expert replaying a real demo through the simulated layout (robosynchallenge.tasks.common.demo_replay).

Per episode a demo is drawn from the k nearest real demos (milk position and closing axis, basket position and
handle axis); each arm's hand follows that demo's hand trajectory mapped into the layout:
  - start -> final approach: the map moves from "demo start pose -> robot start pose" to the grasp map;
  - final approach, close, hold: the grasp map (demo grasp pose -> simulated grasp pose, rigid);
  - lift, carry, lower: from the grasp map to the release map (demo release pose -> simulated release pose);
  - after the release: the release map (left: back to the demo's own poses while parking).
The simulated grasp follows the rules of the rule-based expert (milk centre at the grasp height, closing on the
51 mm faces; handle point, closing across the handle) with the demo's pitch and approach side; the release keeps the
demo's hand orientation relative to the grasp, its position follows the rules (drop point inside the rim, put-down
box, basket bottom 0-5 mm above the table). All six joints track the mapped poses from the zero start, seeded with
the demo's joint velocity. Timing (each phase x 0.9-1.1), the gripper profile and the order of the arms come from the
demo. A failed arm draws another demo for that arm (aligned at the left opening); the assembled episode goes through
the joint-margin and clearance checks of the rule-based expert.
"""

from __future__ import annotations

import math
import os

import numpy as np
from scipy.spatial.transform import Rotation

from robosynchallenge.tasks.common.demo_replay import (DemoBank, SerialArm, angle_mod_pi, cap_joint_steps,
                                                       gripper_command, grasp_like_demo, map_poses, replay_arm, rigid,
                                                       rot_z, solve_anchor, warp_demo, yaw_to_align)

from .real_aligned_expert import BASKET, MILK_HALF, TABLE_Z, HandleBasketRealAlignedExpert, _u

__all__ = ["DEMO_DEFAULTS", "HandleBasketDemoExpert"]

DEMO_DEFAULTS = {
    "demo_bank": "demos/handle_basket_clean59.npz",   # relative to this package
    "demo_k": 5,                  # the first demo: drawn among the k nearest (both arms)
    "demo_scale": 0.06,           # then all demos in a random order favouring near ones (weight exp(-d / scale))
    "demo_use_penalty": 1.0,      # down-weights demos already used often by this process (see _weighted_order)
    "demo_exclude": {},           # {"left": [real episodes], "right": [...]}: demos an arm never replays
    "demo_force": None,           # real episode index: replay only this demo (comparison runs)
    "demo_tries": 58,             # demos tried per arm and planning attempt (a replay takes ~0.05 s)
    "demo_pick": 3,               # successful replays pooled per arm before trying pairs (closest to their demos first)
    "assemble_max": 8,            # pairs assembled and checked (clearance, ~2-5 s each) per planning attempt
    "demo_time_scale": [0.9, 1.1],
    "demo_pitch_jitter": 4.0,     # deg added to the demo's grasp pitch (then clipped to L_pitch / R_pitch)
    "demo_w_angle": 0.15,         # m per rad of axis difference in the demo distance
    "drop_jitter": 0.015,         # m around the demo's mapped drop point
    "put_jitter": 0.02,           # m around the demo's mapped put-down point
    "track_tol_pos": 0.003, "track_tol_rot_deg": 3.0,
    "L_track_tol_rot_deg": 6.0,   # the left wrist passes j5 ~ 0 while lifting the carton: a few deg off, not a j4/j6 swing
    # joint prior of the tracking IK (m^2 per rad^2, j1-j6; demo_replay.SerialArm.solve): keeps the joints near the
    # demo's (plus the offsets solved at the key poses), the wrist most
    "track_mu": [2e-5, 2e-5, 2e-5, 1e-4, 1e-4, 1e-4],
    # left: the carton grasp sits near the wrist singularity (j5 ~ 0); a stiffer wrist prior leaves a few deg of
    # orientation (L_track_tol_rot_deg) instead of swinging j4 / j6 against each other while lifting
    "L_track_mu": [2e-5, 2e-5, 2e-5, 1e-3, 1e-3, 1e-3],
    "wrist_swing_max": 25.0,      # deg: j4 / j6 may turn at most this much more than the demo's up to the release
    "wrist_swing_from_approach": True,   # ... counted from the final approach (10 cm before the grasp); False: grasp
    "anchor_tol_rot_deg": 5.0,    # grasp / release poses: reachable next to the demo's joints within this of the rule's
    "anchor_margin": 0.12,        # rad to the joint limits preferred at a grasp / release (see _anchor)
    "grasp_tilts": [0, 5, -5, 10, -10, 15, -15],   # deg about the closing axis tried when a grasp is out of reach
    "release_tilts": [0, 5, -5, 10, -10],
    "L_close_axis_tol": 3.0,      # deg: closing axis (horizontal) vs the carton's x axis at the grasp
    "L_rel_tcp_max": 0.135,       # m: left TCP at most this above the table when it lets go (real p90 12.9 cm; a carton
                                  # dropped from higher knocks the 25 g basket out of place before the right grasp)
    "L_level_close": True,        # left closing axis made horizontal at the grasp (keeps the demo's pitch and heading)
    "L_hold_extra": 0.002,        # m: closing chord across the carton at most this over its 51 mm (see _replay_left)
    "R_close_elev_max": 40.0,     # deg: closing axis above / below the horizontal at the handle grasp (real p90 47)
    "R_handle_axis_tol": 10.0,    # deg: closing axis (horizontal) vs across the handle at the grasp
    "cart_from": 0.06,            # m: the hand follows the mapped demo poses from this far before the grasp on
    "R_liftoff_clear": 0.04,      # right TCP ends >= this above the handle top (after the demo's own retreat)
    "g_open_min": 0.55,           # gripper command after the opening stays >= this (acceptance: both open at the end)
    "approach_contact": 0.002,    # m: gripper vs carton / basket (handle included) before each close starts
    "milk_basket_clear": 0.004,   # m: carried carton vs the basket mesh before the opening (_carried_milk_clear)
    "total": [200, 620],
}


def _hdir(v):
    h = np.array([v[0], v[1], 0.0])
    return h / max(np.linalg.norm(h), 1e-9)


class HandleBasketDemoExpert(HandleBasketRealAlignedExpert):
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

    def _demo_features(self):
        """Layout features of the demos: left grasp TCP xy and closing axis (= carton x), right grasp TCP xy and the
        handle axis (horizontal, across the closing axis)."""
        F = []
        for i in range(len(self.bank)):
            d = self.bank.demo(i)
            XL = self.arm["left"].fk(d["q"][d["ev"]["L_kc"], 0:6])
            XR = self.arm["right"].fk(d["q"][d["ev"]["R_kc"], 6:12])
            # the real handle lies across the closing axis (checked on the top camera: not along the approach)
            F.append([XL[0, 3], XL[1, 3], math.atan2(XL[1, 1], XL[0, 1]), XR[0, 3], XR[1, 3],
                      math.atan2(XR[1, 1], XR[0, 1]) + math.pi / 2])
        return np.array(F)

    # ---------------------------------------------------------------- demo choice
    def _distances(self, Tm, Tb, sb):
        F, wa = self.demo_feat, self.cfg["demo_w_angle"]
        mx = _hdir(Tm[:3, 0])
        hx = _hdir(Tb[:3, 0])
        Ph = self.handle_point(Tb, sb, 0.0)
        dm = np.hypot(F[:, 0] - Tm[0, 3], F[:, 1] - Tm[1, 3])
        am = np.array([angle_mod_pi(a, math.atan2(mx[1], mx[0])) for a in F[:, 2]])
        db = np.hypot(F[:, 3] - Ph[0], F[:, 4] - Ph[1])
        ab = np.array([angle_mod_pi(a, math.atan2(hx[1], hx[0])) for a in F[:, 5]])
        return dm + wa * am + db, db + wa * ab

    def _order(self, d, first=None):
        k, n = int(self.cfg["demo_k"]), int(self.cfg["demo_tries"])
        idx = [int(i) for i in np.argsort(d)]
        top = [i for i in idx[:max(k, 1)] if i != first]
        out = ([first] if first is not None else []) + [top[i] for i in self.rng.permutation(len(top))]
        out += [i for i in idx[k:] if i not in out]
        return out[:n]

    # ---------------------------------------------------------------- planning
    def plan(self, p=None):
        c = self.cfg
        Tm, Tb, sm, sb, hb = self.scene()
        q_all = self.env.robot.get_qpos()[0].cpu().numpy().astype(np.float64)
        q0 = {s: q_all[self.ids[s]].copy() for s in ("left", "right")}
        g0 = getattr(self.env, "_hb_g0", {"left": 1.0, "right": 1.0})
        dL, dR = self._distances(Tm, Tb, sb)
        k = int(c["demo_k"])
        first = int(self.rng.choice(np.argsort(dL + dR)[:k]))
        why, fails = None, []
        self.last_stage_tries = {"left": 0, "right": 0}
        if not hasattr(self, "_demo_uses"):
            self._demo_uses = {s_: np.zeros(len(self.bank)) for s_ in ("left", "right")}
        if c["demo_use_penalty"] and self._demo_uses["left"].sum() > 0:   # the first demo too: near and little used
            u = self._demo_uses["left"] + self._demo_uses["right"]
            sc = (dL + dR) / c["demo_scale"] + c["demo_use_penalty"] * np.log1p(u / max(u.mean(), 1e-9))
            first = int(self.rng.choice(np.argsort(sc)[:k]))
        lefts = self._weighted_order(dL, first, "left")
        rights = self._weighted_order(dR, first, "right")
        if c.get("demo_force") is not None:      # one given real episode for both arms (side-by-side comparisons)
            hit = [int(i) for i in np.where(self.bank.ep == int(c["demo_force"]))[0]]
            if not hit:
                return None, "demo_force_not_in_bank"
            lefts, rights = hit, hit
        # successful replays are pooled per arm (up to demo_pick more at a time) and the pairs tried in the order of
        # their joint offsets from the demos (the replay closest to its demo's joint motion first)
        pools = {"left": [], "right": []}
        it = {"left": iter(lefts), "right": iter(rights)}
        bad_l, bad_r, tried = set(), set(), set()
        n_asm = 0
        while True:
            grew = False
            for side, fn, q_, g_ in (("left", self._replay_left, q0["left"], g0["left"]),
                                     ("right", self._replay_right, q0["right"], g0["right"])):
                got = 0
                for i in it[side]:
                    self.last_stage_tries[side] += 1
                    r = fn(i, Tm, Tb, sm, sb, q_, g_)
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
                act, meta = self._assemble(lv, rv, Tm, Tb, sm, sb, hb, q0, g0)
                if act is not None:
                    self._demo_uses["left"][lv["i"]] += 1
                    self._demo_uses["right"][rv["i"]] += 1
                    meta["stage_tries"] = dict(self.last_stage_tries, assemblies=n_asm)
                    meta["demo_fails"] = fails
                    return act, meta
                fails.append(f"{meta}#d{self.bank.ep[lv['i']]}/{self.bank.ep[rv['i']]}")
                why = meta
                if self._right_redraw_helps(meta):
                    bad_r.add(b_)
                else:
                    bad_l.add(a_)
            if not grew or n_asm >= int(c["assemble_max"]):
                break
        self.last_fails = fails
        return None, why or "no_demo"

    def _anchor(self, arm, T, prior, tilts):
        """solve_anchor for the key pose T or T tilted about its closing axis (tool y, i.e. a changed pitch) by the
        given angles (deg): the first whose joints keep anchor_margin (rad) to the limits (the tracking around a key
        pose needs room, j5 sits near its limit in many real grasps), else the one with the largest margin.
        Returns (q, achieved pose, pos_err, rot_err_deg, tilt) or None."""
        c = self.cfg
        best = None
        for t in tilts:
            Tt = T if not t else rigid(Rotation.from_rotvec(math.radians(t) * T[:3, 1]).as_matrix() @ T[:3, :3], T[:3, 3])
            r = solve_anchor(arm, Tt, prior, mu=c["track_mu"], tol_pos=c["track_tol_pos"], tol_rot_deg=c["anchor_tol_rot_deg"])
            if r is None:
                continue
            m = float(np.min(np.minimum(r[0] - arm.lim[:, 0], arm.lim[:, 1] - r[0])))
            if m >= c["anchor_margin"]:
                return (*r, t)
            if best is None or m > best[0]:
                best = (m, (*r, t))
        return None if best is None else best[1]

    def _excluded(self, side):
        eps = set(int(e) for e in (self.cfg.get("demo_exclude") or {}).get(side, []))
        return {i for i in range(len(self.bank)) if int(self.bank.ep[i]) in eps}

    def _weighted_order(self, d, first=None, side=None):
        """All demos in a random order that favours the near ones (weight exp(-d / demo_scale), divided by
        (1 + uses / mean uses) ** demo_use_penalty for the demos this arm already used in this process, so that a few
        easy demos do not take most episodes; Gumbel sampling without replacement); `first` (if given) leads."""
        g = -np.log(-np.log(self.rng.uniform(1e-12, 1.0, len(d))))
        logit = -np.asarray(d) / self.cfg["demo_scale"]
        use = getattr(self, "_demo_uses", {}).get(side)
        if use is not None and use.sum() > 0:
            logit = logit - self.cfg["demo_use_penalty"] * np.log1p(use / max(use.mean(), 1e-9))
        bad = self._excluded(side) if side else set()
        order = [int(i) for i in np.argsort(-(logit + g)) if int(i) not in bad]
        if first is not None and first not in bad:
            order = [first] + [i for i in order if i != first]
        return order[: int(self.cfg["demo_tries"])]

    # ---------------------------------------------------------------- left arm (milk)
    def _replay_left(self, i, Tm, Tb, sm, sb, q0, g0):
        c, tz, arm = self.cfg, TABLE_Z, self.arm["left"]
        d, warp, fac = warp_demo(self.bank.demo(i), self.rng, c["demo_time_scale"])
        ev, Q, G = d["ev"], d["q"][:, 0:6], d["g"][:, 0]
        X = arm.fk_batch(Q)
        kc, ko = ev["L_kc"], ev["L_ko"]
        # grasp: milk centre at the grasp height, closing on the 51 mm faces; the demo's grasp orientation turned
        # about z onto the carton (its pitch +- demo_pitch_jitter, roll and approach side kept)
        mx = _hdir(Tm[:3, 0])
        Xg = X[kc]
        gh = float(np.clip(Xg[2, 3] - tz, c["L_grasp_h"][0], min(c["L_grasp_h"][1], 2 * MILK_HALF[2] * sm - 0.016)))
        Pg = np.array([Tm[0, 3], Tm[1, 3], tz + gh])
        jit = math.radians(_u(self.rng, (-c["demo_pitch_jitter"], c["demo_pitch_jitter"])))
        Gd = grasp_like_demo(Xg[:3, :3], Pg, mx[:2], col=1, pitch_jitter=jit)       # closing along the carton x
        if c["L_level_close"]:     # closing axis horizontal (the demo's roll, median 4 deg, turns the carton in hand)
            z = Gd[:3, 2]
            y = np.cross(np.array([0.0, 0.0, 1.0]), z)                # horizontal and across the approach
            y /= np.linalg.norm(y)
            if np.dot(y, Gd[:3, 1]) < 0:
                y = -y
            R_ = np.stack([np.cross(y, z), y, z], 1)
            Gd[:3, :3] = rot_z(yaw_to_align(R_[:, 1], mx[:2])) @ R_                  # back onto the carton x
        anc = self._anchor(arm, Gd, Q[kc], c["grasp_tilts"])
        if anc is None:
            return "L_ik_grasp"
        qg, Gs, _, g_err, g_tilt = anc                        # the reachable grasp next to the rule's (exactly tracked)
        pitch = math.degrees(math.asin(np.clip(-Gs[2, 2], -1, 1)))
        if not c["L_pitch"][0] - 5 <= pitch <= c["L_pitch"][1] + 5:
            return "L_pitch_range"
        if math.degrees(angle_mod_pi(math.atan2(Gs[1, 1], Gs[0, 1]), math.atan2(mx[1], mx[0]))) > c["L_close_axis_tol"]:
            return "L_close_axis"     # a few deg off already reads the carton wider than its 51 mm (hold check)
        # the fingers close along the tool y axis: turned by a (horizontal) and tilted by e they span the carton's
        # 51 x 48 mm section along a longer chord; keep it within L_hold_extra of 51 mm (hold check: +5 mm)
        a = angle_mod_pi(math.atan2(Gs[1, 1], Gs[0, 1]), math.atan2(mx[1], mx[0]))
        e = math.asin(min(1.0, abs(Gs[2, 1])))
        chord = 2 * sm * (MILK_HALF[0] * math.cos(a) + MILK_HALF[1] * math.sin(a)) / math.cos(e)
        if chord > 2 * MILK_HALF[0] * sm + c["L_hold_extra"]:
            return "L_close_chord"
        Mg = Gs @ np.linalg.inv(Xg)
        # release: the demo's hand orientation relative to the grasp; drop point by the rules near the mapped one
        Xr = Mg @ X[ko]
        Rrel = Xr[:3, :3]
        drop = self._drop_point(Xr[:3, 3], Tb, sb, sm, _hdir(Rrel[:, 1]))
        if drop is None:
            return "L_drop_outside_rim"
        milk_in_hand = np.linalg.inv(Gs) @ Tm
        corners = np.array([[sx * MILK_HALF[0], sy * MILK_HALF[1], sz * MILK_HALF[2], 1.0]
                            for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * np.r_[sm, sm, sm, 1.0]
        floor = Tb[2, 3] + c["milk_floor"] * sb + 0.006       # carton bottom 6 mm over the floor (milk_basket_clear 4 mm)
        z_map = float(Xr[2, 3])                               # the demo's release height mapped onto the layout
        z_hi = min(tz + gh + c["L_rel_dz"][1], tz + c["L_rel_tcp_max"])
        z = float(np.clip(z_map, tz + gh + c["L_rel_dz"][0], z_hi))
        z_clip = z
        raise_floor, raise_rim, d_rim = 0.0, 0, None
        g_open = float(G[ko:].max())
        g_cmd = gripper_command(G, ev["L_cs"], kc, ko, g_start=g0, ramp=(ev["L_ms"], ev["L_a0"]))
        for _try in range(8):
            anc = self._anchor(arm, rigid(Rrel, np.array([drop[0], drop[1], z])), Q[ko] + (qg - Q[kc]), c["release_tilts"])
            if anc is None:
                return "L_ik_release"
            Rel = anc[1]
            low = float(((Rel @ milk_in_hand) @ corners.T)[2].min())
            if low < floor - 1e-4:                           # the carton's lowest corner above the basket floor
                raise_floor += floor - low + 0.001
                z += floor - low + 0.001
                continue
            Mr = Rel @ np.linalg.inv(X[ko])
            Xs, _, _ = map_poses(X, [(kc, Mg), (ko, Mr)])
            # zero start -> final approach in joint space, final approach .. lift-off tracked, park back to the demo's joints
            tr = replay_arm(arm, Q, Xs, q0, self._cart_start(X, ev["L_cs"], kc), ev["L_up"], anchors=(kc, ko),
                            end_offset=np.zeros(6), mu=c["L_track_mu"] or c["track_mu"], anchor_mu=c["track_mu"],
                            anchor_tol_rot_deg=c["anchor_tol_rot_deg"],
                            tol_pos=c["track_tol_pos"], tol_rot_deg=c["L_track_tol_rot_deg"])
            if not tr:
                return f"L_track_{tr.info['fail']}_{self._phase_name('L', ev, tr.info['step'])}"
            # the open gripper at the release keeps obj_place + 3 mm from the basket, else release higher
            # the gripper as commanded while it opens and lifts off (the clearance standard's release tier)
            d_rim = (min(self._left_basket_dist(tr.Q[k], float(g_cmd[k]), Tb, sb) for k in range(ko, ev["L_up"] + 1, 2))
                     if c["clearance"] else None)
            if d_rim is None or d_rim >= c["clearance"]["obj_place"] + 0.003:
                break
            if z + 0.015 > z_hi + 1e-9:
                return "L_release_rim"
            raise_rim += 1
            z += 0.015
        else:
            return "L_release_rim"
        tr.info.update(grasp_rot_err=round(g_err, 2), release_rot_err=round(anc[3], 2))
        if self._wrist_swing(tr.Q, Q, ev["L_a0"] if c["wrist_swing_from_approach"] else kc, ko) > c["wrist_swing_max"]:
            return "L_wrist_swing"
        score = self._offset_score(tr.Q, Q, ev["L_a0"], ev["L_up"])
        g = g_cmd
        g[ev["L_oe"]:] = np.maximum(g[ev["L_oe"]:], c["g_open_min"])   # 7/58 real left grippers close again while parking
        params = {"L_pitch": pitch, "L_grasp_h": gh, "L_rel_dz": z - tz - gh, "L_g_rel": g_open,
                  "L_rel_z": {"map": round(z_map - tz, 4), "clip": round(z_clip - tz, 4), "floor_raise": round(raise_floor, 4),
                              "rim_raises": raise_rim, "final": round(z - tz, 4),
                              "rim_dist": None if d_rim is None else round(d_rim, 4)},
                  "L_drop_dx": float(drop[0] - Tb[0, 3]), "L_drop_dy": float(drop[1] - Tb[1, 3]),
                  "time_scale": fac.round(3).tolist()}
        return {"i": i, "ep": int(self.bank.ep[i]), "Q": tr.Q, "g": g, "ev": ev, "track": tr.info, "drop": drop, "Pg": Pg,
                "params": params, "mx": mx, "score": score}

    def _drop_point(self, p_map, Tb, sb, sm, close_dir):
        """A drop point (TCP xy) inside the rim by the rules of the rule-based expert, first near the demo's mapped
        point, then anywhere in the configured drop range."""
        c = self.cfg
        diag = math.hypot(MILK_HALF[0], MILK_HALF[1]) * sm
        hx = _hdir(Tb[:3, 0])
        cd = close_dir[:2]
        perp = np.array([-cd[1], cd[0]])

        def ok(v):
            span = abs(float(np.dot(v, cd))) + c["L_finger_span"]
            return (np.linalg.norm(v) + diag <= BASKET["rim_r"] * sb - c["rim_margin"]
                    and math.hypot(span, float(np.dot(v, perp))) <= BASKET["rim_r"] * sb - 0.01
                    and abs(v[0] * hx[1] - v[1] * hx[0]) >= c["L_drop_handle_clear"])

        v0 = np.asarray(p_map[:2]) - Tb[:2, 3]
        for t in range(30):
            v = v0 + (self.rng.normal(0, c["drop_jitter"], 2) if t else 0.0)
            if ok(v):
                return Tb[:3, 3] + np.array([v[0], v[1], 0.0])
        best = None
        for _ in range(60):
            v = np.array([_u(self.rng, c["L_drop_dx"]), _u(self.rng, c["L_drop_dy"])])
            if ok(v) and (best is None or np.linalg.norm(v - v0) < np.linalg.norm(best - v0)):
                best = v
        return None if best is None else Tb[:3, 3] + np.array([best[0], best[1], 0.0])

    # ---------------------------------------------------------------- right arm (basket)
    def _replay_right(self, j, Tm, Tb, sm, sb, q0, g0):
        c, tz, arm = self.cfg, TABLE_Z, self.arm["right"]
        d, warp, fac = warp_demo(self.bank.demo(j), self.rng, c["demo_time_scale"])
        ev, Q, G = d["ev"], d["q"][:, 6:12], d["g"][:, 1]
        X = arm.fk_batch(Q)
        kc, ko = ev["R_kc"], ev["R_ko"]
        hx = _hdir(Tb[:3, 0])
        Xg = X[kc]
        dx = _u(self.rng, c["R_handle_dx"])
        Ph = self.handle_point(Tb, sb, dx)
        jit = math.radians(_u(self.rng, (-c["demo_pitch_jitter"], c["demo_pitch_jitter"])))
        Gd = grasp_like_demo(Xg[:3, :3], Ph, np.array([-hx[1], hx[0]]), col=1, pitch_jitter=jit)   # closing across the handle
        anc = self._anchor(arm, Gd, Q[kc], c["grasp_tilts"])
        if anc is None:
            return "R_ik_grasp"
        qg, Gs, _, g_err, g_tilt = anc
        pitch = math.degrees(math.asin(np.clip(-Gs[2, 2], -1, 1)))
        if not c["R_pitch"][0] - 5 <= pitch <= c["R_pitch"][1] + 5:
            return "R_pitch_range"
        if math.degrees(angle_mod_pi(math.atan2(Gs[1, 1], Gs[0, 1]), math.atan2(hx[0], -hx[1]))) > c["R_handle_axis_tol"]:
            return "R_handle_axis"
        if math.degrees(math.asin(min(1.0, abs(Gs[2, 1])))) > c["R_close_elev_max"]:
            return "R_close_elev"     # a steeply rolled closing axis slips off the flat simulated handle
        Mg = Gs @ np.linalg.inv(Xg)
        # release: the demo's hand orientation relative to the grasp; basket centre in the put-down box near the
        # demo's mapped release, the lowest bottom point R_release_gap above the table
        Xr = Mg @ X[ko]
        Rrel = Xr[:3, :3]
        rel = np.linalg.inv(Gs) @ Tb                      # basket in the hand frame (hangs rigidly: < 1 deg)
        o = (Rrel @ rel[:3, 3])[:2]                       # basket centre - hand, horizontal, at the release
        cen = self._put_point(Xr[:2, 3] + o, Tb)
        if cen is None:
            return "R_put_no_target"
        hand_xy = cen - o
        a = np.linspace(0, 2 * math.pi, 24, endpoint=False)
        rb = 0.115 * sb
        bot = np.stack([rb * np.cos(a), np.full(24, BASKET.get("bottom_y", -0.0011) * sb), rb * np.sin(a), np.ones(24)], 1)
        gap = _u(self.rng, c.get("R_release_gap", (0.0, 0.005)))
        Th = rigid(Rrel, np.array([hand_xy[0], hand_xy[1], Gs[2, 3]]))
        for _try in range(3):        # the release height from the reachable orientation (the lowest bottom point at gap)
            Th[2, 3] += tz + gap - float(((Th @ rel) @ bot.T)[2].min())
            anc = self._anchor(arm, Th, Q[ko] + (qg - Q[kc]), c["release_tilts"])
            if anc is None:
                return "R_ik_release"
            if abs(float(((anc[1] @ rel) @ bot.T)[2].min()) - tz - gap) < 0.001:
                break
            Th = rigid(anc[1][:3, :3], Th[:3, 3])
        Th = anc[1]
        bottom_open = float(Th[2, 3] - Gs[2, 3])
        lo_h, hi_h = c.get("R_release_h", (0.0, 9.0))
        if not lo_h <= bottom_open <= hi_h:
            return "R_release_height"
        Mr = Th @ np.linalg.inv(X[ko])
        Xs, _, _ = map_poses(X, [(ev["R_l0"], Mg), (ko, Mr)])
        tr = replay_arm(arm, Q, Xs, q0, self._cart_start(X, ev["R_cs"], kc), len(Q) - 1, anchors=(kc, ko), mu=c["track_mu"],
                        anchor_tol_rot_deg=c["anchor_tol_rot_deg"], tol_pos=c["track_tol_pos"],
                        tol_rot_deg=c["track_tol_rot_deg"])
        if not tr:
            return f"R_track_{tr.info['fail']}_{self._phase_name('R', ev, tr.info['step'])}"
        # after the demo's own retreat: up until the TCP is R_liftoff_clear above the handle top (joint min-jerk
        # to the pose straight above; the demos end soon after the opening)
        Qr = tr.Q
        Xe = arm.fk(Qr[-1])
        dz = Tb[2, 3] + BASKET["handle_top"] * sb + c["R_liftoff_clear"] - Xe[2, 3]
        n_up = 0
        if dz > 0:
            Tu = Xe.copy()
            Tu[2, 3] += dz
            r = solve_anchor(arm, Tu, Qr[-1], mu=c["track_mu"], tol_pos=c["track_tol_pos"], tol_rot_deg=c["anchor_tol_rot_deg"])
            if r is None:
                return "R_ik_liftoff"
            n_up = 8 + int(math.ceil(dz / 0.006))
            s_ = np.linspace(0, 1, n_up + 1)[1:]
            s_ = 10 * s_ ** 3 - 15 * s_ ** 4 + 6 * s_ ** 5
            Qr = np.concatenate([Qr, Qr[-1] + s_[:, None] * (r[0] - Qr[-1])], 0)
            G = np.concatenate([G, np.repeat(G[-1:], n_up)])
        tr.Q = Qr
        tr.info.update(grasp_rot_err=round(g_err, 2), release_rot_err=round(anc[3], 2))
        if self._wrist_swing(tr.Q, Q, ev["R_a0"] if c["wrist_swing_from_approach"] else kc, ko) > c["wrist_swing_max"]:
            return "R_wrist_swing"
        score = self._offset_score(tr.Q, Q, ev["R_a0"], ev["R_ko"])
        g = gripper_command(G, ev["R_cs"], kc, ko, g_start=g0, ramp=(ev["R_ms"], ev["R_a0"]))
        g[ev["R_oe"]:] = np.maximum(g[ev["R_oe"]:], c["g_open_min"])
        params = {"R_pitch": pitch, "R_handle_dx": dx, "R_bottom_open": bottom_open, "R_release_gap": gap,
                  "R_g_rel": float(G[ko:].max()), "time_scale": fac.round(3).tolist(), "R_up_steps": n_up}
        return {"i": j, "ep": int(self.bank.ep[j]), "Q": tr.Q, "g": g, "ev": ev, "track": tr.info, "Ph": Ph, "put": cen,
                "d_put": np.array([cen[0] - Tb[0, 3], cen[1] - Tb[1, 3], 0.0]), "params": params, "n_up": n_up,
                "score": score}

    def _approach_contact(self, act, bounds, Tm, Tb, sm, sb):
        """The final approaches must not touch their targets before the close starts (the clearance standard leaves
        the target out there): left gripper (link6, base, fingers at the command) vs the carton box, right gripper vs
        the whole basket mesh, handle included; >= approach_contact. Returns the failure reason or None."""
        from robosynchallenge.tasks.click_bell.arm_clearance import ArmClearance

        thr = self.cfg["approach_contact"]
        if thr is None:
            return None
        if getattr(self, "_clr", None) is None:
            self._clr = ArmClearance()
        C = self._clr
        half = MILK_HALF * sm
        tree = self._basket_pts()
        for side, (k0, k1) in (("left", (bounds["left"]["L1"][0], bounds["left"]["close"][0])),
                               ("right", (bounds["right"]["R1b"][0], bounds["right"]["close"][0]))):
            if k1 <= k0:
                continue
            poses = C.poses(act[k0:k1])
            for k in range(k1 - k0):
                P = C.world(poses, [f"{side}_link6", f"{side}_gripper_base", f"{side}_link7", f"{side}_link8"], k)
                if side == "left":
                    L = (P - Tm[:3, 3]) @ Tm[:3, :3]
                    qd = np.abs(L) - half
                    d = float((np.linalg.norm(np.maximum(qd, 0), axis=1) + np.minimum(qd.max(1), 0)).min())
                else:
                    d = float(tree.query((P - Tb[:3, 3]) @ Tb[:3, :3] / sb)[0].min() * sb)
                if d < thr:
                    return f"{side}_touches_target_on_approach"
        return None

    def _carried_milk_clear(self, act, bounds, Tm, Tb, sm, sb):
        """The carton in the left hand (rigid from the hold to the opening) keeps milk_basket_clear from the basket
        mesh (the clearance standard checks the arms, not the carried carton; a real-like lowering path can clip the
        rim and knock the light basket away). Returns the failure reason or None."""
        thr = self.cfg["milk_basket_clear"]
        if thr is None:
            return None
        k0, k1 = bounds["left"]["close"][1], bounds["left"]["open"][0]
        if k1 <= k0:
            return None
        if getattr(self, "_milk_pts", None) is None:
            g = np.linspace(-1, 1, 7)
            pts = {tuple(np.round(v, 6)) for a in g for b in g for v in
                   ([1, a, b], [-1, a, b], [a, 1, b], [a, -1, b], [a, b, 1], [a, b, -1])}
            self._milk_pts = np.array(sorted(pts)) * MILK_HALF
        P0 = self._milk_pts * sm
        X = self.arm["left"].fk_batch(act[k0 - 1:k1, 0:6].astype(np.float64))
        rel = np.linalg.inv(X[0]) @ Tm
        tree = self._basket_pts()
        for k in range(1, len(X), 2):
            M = X[k] @ rel
            P = P0 @ M[:3, :3].T + M[:3, 3]
            if float(tree.query((P - Tb[:3, 3]) @ Tb[:3, :3] / sb)[0].min() * sb) < thr:
                return "left_milk_hits_basket"
        return None

    @staticmethod
    def _wrist_swing(Qs, Q, a, b):
        """Largest extra turn (deg) of j4 or j6 from step a over [a, b] compared with the demo's own (j4 and j6 swinging
        against each other near the wrist singularity look like a twisted wrist)."""
        d = np.abs(Qs[a:b + 1, [3, 5]] - Qs[a, [3, 5]]) - np.abs(Q[a:b + 1, [3, 5]] - Q[a, [3, 5]])
        return float(np.degrees(d.max())) if len(d) else 0.0

    @staticmethod
    def _offset_score(Qs, Q, a, b):
        """Mean joint offset (deg) of a replay from its demo over [a, b] (wrist joints weighted 1, arm joints 0.5)."""
        n = min(len(Qs), len(Q))
        d = np.degrees(np.abs(Qs[a:min(b, n)] - Q[a:min(b, n)]))
        return float((d * np.array([0.5, 0.5, 0.5, 1, 1, 1])).sum(1).mean()) if len(d) else 0.0

    def _cart_start(self, X, cs, kc):
        """First step of the pose tracking: the last step before the close start whose TCP is >= cart_from (m) from
        the grasp (the reach before it keeps the demo's joint motion with blended offsets)."""
        d = np.linalg.norm(X[:cs + 1, :3, 3] - X[kc, :3, 3], axis=1)
        w = np.where(d >= self.cfg["cart_from"])[0]
        return int(w[-1]) if len(w) else 0

    def _put_point(self, c0, Tb):
        """Basket centre at the put-down: inside the put box (inset R_put_inset), moved R_put_min_disp - R_put_max_disp
        from the start; first near the demo's mapped point c0, else the nearest rule sample."""
        c = self.cfg
        (x0, y0), (x1, y1) = c["R_put_box"]
        ins = c.get("R_put_inset", 0.02)
        b0 = Tb[:2, 3]

        def ok(p):
            dd = float(np.linalg.norm(p - b0))
            return (x0 + ins <= p[0] <= x1 - ins and y0 + ins <= p[1] <= y1 - ins
                    and c["R_put_min_disp"] <= dd <= c.get("R_put_max_disp", 9.0))

        for t in range(30):
            p = np.asarray(c0, dtype=np.float64) + (self.rng.normal(0, c["put_jitter"], 2) if t else 0.0)
            if ok(p):
                return p
        best, far = None, None
        for _ in range(100):
            p = np.array([self.rng.uniform(x0 + ins, x1 - ins), self.rng.uniform(y0 + ins, y1 - ins)])
            if ok(p) and (best is None or np.linalg.norm(p - c0) < np.linalg.norm(best - c0)):
                best = p
            dd = float(np.linalg.norm(p - b0))
            if dd >= c["R_put_min_disp"] and (far is None or dd < far[0]):
                far = (dd, p)
        # far basket starts (no box point within R_put_max_disp): the nearest target, as the rule-based expert
        return best if best is not None else (None if far is None else far[1])

    @staticmethod
    def _phase_name(side, ev, k):
        names = (["L_ms", "L_a0", "L_cs", "L_kc", "L_l1", "L_d0", "L_ko", "L_oe", "L_up", "L_end"] if side == "L" else
                 ["R_ms", "R_a0", "R_cs", "R_kc", "R_l0", "R_l1", "R_d0", "R_ko", "R_oe", "R_end"])
        last = "start"
        for n in names:
            if ev[n] <= k:
                last = n
        return last

    # ---------------------------------------------------------------- both arms
    def _assemble(self, lv, rv, Tm, Tb, sm, sb, hb, q0, g0):
        env, c = self.env, self.cfg
        evL, evR = lv["ev"], dict(rv["ev"])
        QL, gL, QR, gR = lv["Q"], lv["g"], rv["Q"], rv["g"]
        # the two arms are aligned at the left opening (the right demo's own L_ko)
        diff = evL["L_ko"] - evR["L_ko"]
        offL, offR = (0, diff) if diff >= 0 else (-diff, 0)
        # the right arm lifts only after the left fingers are 5 cm above the release (real: always)
        wait = (offL + evL["L_up"]) - (offR + evR["R_l0"])
        if wait > 0:
            k = evR["R_l0"]
            QR = np.concatenate([QR[:k], np.repeat(QR[k:k + 1], wait, 0), QR[k:]], 0)
            gR = np.concatenate([gR[:k], np.repeat(gR[k:k + 1], wait), gR[k:]])
            for n in ("R_l0", "R_l1", "R_d0", "R_ko", "R_oe", "R_end"):
                evR[n] += wait
        if offR + evR["R_cs"] < offL + evL["L_ko"]:
            return None, "R_close_before_left_open"
        T = max(offL + len(QL), offR + len(QR))
        if not (c["total"][0] <= T <= c["total"][1]):
            return None, "total_len"

        def place(Qx, gx, off):
            A = np.concatenate([np.repeat(Qx[:1], off, 0), Qx, np.repeat(Qx[-1:], T - off - len(Qx), 0)], 0)
            g = np.concatenate([np.full(off, gx[0]), gx, np.full(T - off - len(gx), gx[-1])])
            return A, g

        aL, gl = place(QL, gL, offL)
        aR, gr = place(QR, gR, offR)
        act = np.zeros((T, 14))
        act[:, 0:6], act[:, 6], act[:, 7:13], act[:, 13] = aL, gl, aR, gr
        e = {k: v + offL for k, v in evL.items()}
        bL = {"delay": (0, e["L_ms"]), "L0": (e["L_ms"], e["L_a0"]), "L1": (e["L_a0"], e["L_cs"]),
              "close": (e["L_cs"], e["L_kc"]), "L2": (e["L_kc"], e["L_l1"]), "L3": (e["L_l1"], e["L_d0"]),
              "L4": (e["L_d0"], e["L_ko"]), "open": (e["L_ko"], e["L_oe"]),
              "L5up": (e["L_oe"], e["L_up"]), "L5": (e["L_up"], e["L_end"]), "park": (e["L_end"], T)}
        e = {k: v + offR for k, v in evR.items()}
        r_end = offR + len(QR)
        bR = {"delay": (0, e["R_ms"]), "R0": (e["R_ms"], e["R_a0"]), "wait": (e["R_a0"], e["R_a0"]),
              "R1a": (e["R_a0"], e["R_a0"]),
              "R1b": (e["R_a0"], e["R_cs"]), "close": (e["R_cs"], e["R_kc"]), "hold": (e["R_kc"], e["R_l0"]),
              "R2": (e["R_l0"], e["R_l1"]), "R3": (e["R_l1"], e["R_d0"]), "R4": (e["R_d0"], e["R_ko"]),
              "open": (e["R_ko"], e["R_oe"]),
              "R5up": (e["R_oe"], r_end), "R5": (r_end, r_end), "end": (r_end, T)}
        # joint step cap (both arms slowed together where one moves too fast)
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

        bL, bR = remap(bL), remap(bR)
        T = T2
        if not (c["total"][0] <= T <= c["total"][1]):
            return None, "total_len"
        if c["plan_limit_margin"] is not None:
            for side, off, (k0, k1) in (("left", 0, (bL["L1"][0], bL["L5up"][1])), ("right", 7, (bR["R1b"][0], bR["R5up"][1]))):
                lim = env.robot.body_data.qpos_limits[0, self.ids[side]].cpu().numpy()
                x = act[k0:k1, off:off + 6]
                if len(x) and np.minimum(x - lim[:, 0], lim[:, 1] - x).min() < c["plan_limit_margin"]:
                    return None, f"{side}_plan_limits"
        act = act.astype(np.float32)
        prev = np.concatenate([q0["left"], [g0["left"]], q0["right"], [g0["right"]]])
        steps = np.abs(np.diff(np.concatenate([prev[None], act], 0), axis=0))
        bounds = {"left": bL, "right": bR}
        drop, put, Pg, Ph = lv["drop"], rv["put"], lv["Pg"], rv["Ph"]
        geo = {"Tm": Tm, "Tb": Tb, "sm": sm, "sb": sb, "drop": drop, "put": put, "Pg": Pg, "Ph": Ph, "t_grasp_L": bL["close"][0],
               "t_open_L": bL["open"][0], "t_grasp_R": bR["close"][0], "t_open_R": bR["open"][0]}
        bad = self._approach_contact(act, bounds, Tm, Tb, sm, sb) or self._carried_milk_clear(act, bounds, Tm, Tb, sm, sb)
        if bad:
            return None, bad
        clr = None
        if c["clearance"]:
            # every 3rd step first: its minima are >= the full minima, so a failure there is a failure (3x cheaper)
            sub = {s_: {n: (-(-a // 3), -(-b // 3)) for n, (a, b) in bb.items()} for s_, bb in bounds.items()}
            fast = self.check_clearance(act[::3], sub, geo)
            if fast["fail"]:
                return None, "clear_" + "+".join(fast["fail"])
            clr = self.check_clearance(act, bounds, geo)
            self.last_clearance = {"clr": clr, "bounds": bounds, "kind": "normal", "T": T, "act": act, "geo": geo}
            if clr["fail"]:
                return None, "clear_" + "+".join(clr["fail"])
        R = dict(rv["params"])
        p = {"L": dict(lv["params"]), "R": R,
             "demo": {"left": lv["ep"], "right": rv["ep"], "offsets": [offL, offR], "wait": max(0, wait)}}
        meta = {"params": p, "T": T, "bounds": bounds, "kind": "normal", "corr": None, "planner": "demo_replay",
                "demo": p["demo"], "track": {"left": lv["track"], "right": rv["track"]},
                "max_step_cmd": float(steps[:, cols].max()),
                "milk_xy": Tm[:2, 3].tolist(), "basket_xy": Tb[:2, 3].tolist(), "drop_xy": np.asarray(drop)[:2].tolist(),
                "put_xy": np.asarray(put).tolist(), "grasp_pt": {"left": Pg.tolist(), "right": Ph.tolist()},
                "scales": {"milk": sm, "basket": sb}, "cells": hb.get("cells"), "layout": hb.get("layout")}
        if clr is not None:
            meta["clearance"] = clr
        return act, meta
