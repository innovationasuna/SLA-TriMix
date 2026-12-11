# ----------------------------------------------------------------------------
# drawer_open_place expert that replays the real demos (2026-11-13; tasks/common/demo_replay.py).
# ----------------------------------------------------------------------------
"""drawer_open_place expert replaying real demos through the simulated layout.

Per episode the right arm replays one real demo (picked near the layout's handle) and the left arm one (picked near
the tomato; often the same demo). The right arm keeps its demo's timing; the left arm keeps its own, with its waiting
at the start shortened or lengthened so that it leaves its waiting pose as long after the right hand starts opening
as in its own demo (real 18-36 steps). Each hand follows its demo's hand trajectory mapped into the layout
(demo_replay.map_poses / replay_arm):
  right: approach and final descent mapped by the grasp map (demo grasp pose -> simulated grasp at the closed handle
    beam: the demo's orientation turned about the vertical so the closing axis lies along the drawer axis); during the
    hold and the pull the fingertip point moves exactly along the drawer axis by the demo's pull (as a fraction of its
    own, clipped to pull_min-pull_max), the orientation blended from the grasp to the release map; opening, lift-off
    and retreat are the demo's relative to the release (the pulled handle);
  left: zero start -> waiting pose -> approach in joint space (the demo's joints shifted), then the grasp map
    (demo grasp -> simulated grasp above the tomato centre, the demo's orientation turned about the vertical by the
    change of the tomato's bearing from the left shoulder, the demo's grasp height), the carry blended into the
    release map (the demo's release pose relative to its pulled handle -> the same relative to the simulated pulled
    handle, height kept above the table; the release point is moved, if needed, so that the tomato's collision
    cylinder drops inside the open part of the drawer), then the demo's opening and its still end.
All six joints track the mapped poses, seeded with the demo's joint velocity. Gripper commands are the demo readings
(closing profiles, the release openings) with the right opening capped while the right fingertips are below the
drawer panel top (the back finger goes down between the beam and the panel, 15.9 mm). Every step is checked by
DrawerClearance before the episode is executed.
"""

from __future__ import annotations

import math
import os

import numpy as np
from scipy.spatial.transform import Rotation

from robosynchallenge.tasks.common.demo_replay import (DemoBank, SerialArm, cap_joint_steps, gripper_command,
                                                       map_poses, replay_arm, rigid, rot_z, solve_anchor, warp_demo,
                                                       yaw_to_align)
from robosynchallenge.tasks.table_rearrangement.real_aligned_expert import TableRealAlignedExpert

from .drawer_layout import BEAM, BEAM_X, FLOOR_TOP, HANDLE_H_DEFAULT, POST_LEN, TOMATO_H, WALL_TOP, Z_SCALE, beam_zc

__all__ = ["DEFAULTS", "DrawerDemoExpert"]

EV_R = ("ms", "cs", "kc", "p0", "ko", "oe", "up", "end")
EV_L = ("ms", "go", "cs", "kc", "l0", "ko", "oe", "end")
TOMATO_COL_R = 0.0194      # collision cylinder radius at unit tomato scale (assets/drawer_grid9/tomato_cylinder35_collision.obj)

DEFAULTS = {
    "table_z": 0.825, "max_step": 0.05, "total": [250, 660],
    "clearance": True, "tomato_hold_width": 0.040, "handle_hold_width": 0.006,
    "right_finger_drawer_min": 0.003,   # right fingers to the drawer it pulls (the panel behind the beam), near phases
    # right fingers to the upper drawer's panel and the cabinet front from the descent to the lift-off: the real handle
    # stands only ~2 cm off the panel, so the fingers that reach behind the beam come within millimetres; exception like
    # the pipette press (user 11-12: as the real demos, only no contact): >= 3 mm (main conversation 11-13)
    "right_finger_cabinet_min": 0.003,
    # right gripper base to the cabinet (its top's front edge) and to the upper drawer's panel over the same phases: the
    # real grasp at the real handle height brings it 5-15 mm over them (exception, main conversation 11-13, awaiting the
    # user); links 2-6 keep 1.5 cm
    "right_gripper_base_cabinet_min": 0.005,
    "held_tomato_clear": 0.008,         # carried tomato (collision cylinder) to the cabinet and drawer until the release
    "demo_bank": "demos/drawer_open_place_clean60.npz",
    "demo_k": 4,                  # the first demo: drawn among the k nearest
    "demo_scale": 0.05,           # then the demos in a random order favouring near ones (weight exp(-d / scale))
    "demo_use_penalty": 1.0,
    "demo_force": None,           # real episode index: replay only this demo with both arms (comparison runs)
    "right_tries": 12, "left_tries": 10, "pairs_max": 6,
    "demo_time_scale": [0.9, 1.1],
    "track_tol_pos": 0.003, "track_tol_rot_deg": 3.0,
    "track_mu": [2e-5, 2e-5, 2e-5, 1e-4, 1e-4, 1e-4],
    "anchor_tol_rot_deg": 5.0, "anchor_margin": 0.10, "plan_limit_margin": 0.02,
    "grasp_tol_rot_deg": 3.0,
    "cart_from": 0.08, "head_clip": 0.005,
    # right hand / handle
    # fingertip point above the beam centre: 2-3.5 mm below it (the beam is 8 mm high), so the finger pads hold the
    # whole beam; with the tips at the centre the grip slipped off the beam's top edge in 5 of 31 runs
    "handle_dz": [-0.0035, -0.002],
    "r_pitch_offset_deg": 0.0,      # right grasp tool axis turned flatter (deg; the grasp follows the real demos: 0)
    "handle_shift_z": 0.0,          # handle moved along the drawer's local z (test parameter; the asset is official)
    "pull_min": 0.072, "pull_max": 0.092,   # slide travel ends at 0.10
    # right gripper command while its fingertips are near the panel (below its top + r_cap_clear, not holding): the
    # demo's own opening (1.0 = no cap) first; only where the fingers then come within the finger threshold of the
    # panel or the cabinet, the next smaller caps (the back finger goes down between the beam and the panel)
    "r_g_caps": [1.0, 0.30, 0.22, 0.14],
    "r_g_close_floor": 0.09,      # right command while closing on the handle, until 2 steps before the hold
    "r_cap_clear": 0.015,
    "grasp_tilts": [0, 3, -3, 6, -6],
    "grasp_retilts": [0, -6, 6, -12, 12],   # deg about the closing axis when a replay runs into a joint limit
    # left hand / tomato
    "tomato_grasp_h": [0.016, 0.032],   # fingertip point above the table at the grasp (real 1.5-3.4 cm)
    "release_h": [0.150, 0.190],        # fingertip point above the table at the release (real 15.3-18.6 cm)
    "release_window_margin": 0.008,     # tomato collision cylinder to the open part's edges at the drop
    "release_finger_clear": 0.018,      # open left fingers above the cabinet top at the release (1.5 cm + sampling margin)
    "release_tilts": [0, 4, -4, 8, -8],
    "l_g_open_min": 0.60,         # left command after the opening (end check >= 58 mm)
    # left fingers at the tomato's height and further than l_close_near off its axis along the closing axis: opening
    # at least the collision cylinder + that offset + l_side_clear on each side
    "l_close_near": 0.004, "l_side_clear": 0.004,
    "go_gap": [15, 39],           # left leaves its waiting pose this long after the right opening starts
}


def _u(rng, a, b):
    return float(rng.uniform(a, b))


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _rot_about(axis, ang):
    return Rotation.from_rotvec(ang * np.asarray(axis, dtype=np.float64) / np.linalg.norm(axis)).as_matrix()


class DrawerDemoExpert(TableRealAlignedExpert):
    def __init__(self, env, rng, cfg=None):
        super().__init__(env, rng, {**DEFAULTS, **(cfg or {})})
        from robosynchallenge.tasks.click_bell.arm_clearance import ROBOT_ORIGIN, default_urdf

        p = self.cfg["demo_bank"]
        self.bank = DemoBank(p if os.path.isabs(p) else os.path.join(os.path.dirname(os.path.abspath(__file__)), p))
        urdf = default_urdf()
        self.arm = {}
        for s in ("left", "right"):
            lim = env.robot.body_data.qpos_limits[0, self.ids[s]].cpu().numpy().astype(np.float64)
            a = SerialArm(urdf, f"{s}_link6", base=rigid(np.eye(3), ROBOT_ORIGIN), limits=lim)
            self.arm[s] = a.calibrate(lambda q, s=s: self.fk(s, q))
        self._init_demo_features()

    # ---------------------------------------------------------------- demo features
    def _init_demo_features(self):
        """Per demo: right grasp TCP, right TCP at its opening (the pulled handle), its pull, left grasp TCP, left
        release TCP (world, simulator kinematics)."""
        self.shoulder = {s: (self.arm[s].base @ self.arm[s].fixed[0])[:3, 3].copy() for s in ("left", "right")}
        F = []
        for i in range(len(self.bank)):
            d = self.bank.demo(i)
            e = d["ev"]
            Rg = self.arm["right"].fk(d["q"][e["R_kc"], 6:12])[:3, 3]
            Rr = self.arm["right"].fk(d["q"][e["R_ko"], 6:12])[:3, 3]
            Lg = self.arm["left"].fk(d["q"][e["L_kc"], 0:6])[:3, 3]
            Lr = self.arm["left"].fk(d["q"][e["L_ko"], 0:6])[:3, 3]
            F.append(np.concatenate([Rg, Rr, Lg, Lr]))
        self.feat = np.array(F)

    # ---------------------------------------------------------------- scene
    def scene(self):
        """Simulated layout: closed beam centre, drawer axis (towards the robot), cabinet yaw and scale, tomato pose
        and centre, the pull-independent drawer numbers."""
        e, tz = self.env, self.cfg["table_z"]
        lay = getattr(e, "_drawer_layout", {})
        s = float(lay.get("cabinet_scale", 1.0))
        T_root = e.sim.get_articulation("drawer").get_link_pose("outer_box", to_matrix=True)[0].cpu().numpy().astype(np.float64)
        zc = beam_zc(float(lay.get("handle_h_cm", HANDLE_H_DEFAULT))) + self.cfg.get("handle_shift_z", 0.0)
        bx = BEAM_X - POST_LEN + float(lay.get("handle_post_m", POST_LEN))
        beam = (T_root @ np.array([bx * s, 0.0, zc * Z_SCALE * s, 1.0]))[:3]
        axis = T_root[:3, 0].copy()           # drawer local +x: the pull direction (towards the robot)
        T_tom = e.sim.get_articulation("duck").get_local_pose(to_matrix=True)[0].cpu().numpy().astype(np.float64)
        ts = float(lay.get("tomato_scale", 0.9))
        centre = T_tom[:3, :3] @ np.array([0.0, 0.0, 0.035 * ts]) + T_tom[:3, 3]
        return {"s": s, "T_root": T_root, "beam": beam, "axis": axis, "into": -axis, "lat": np.cross([0.0, 0.0, 1.0], -axis),
                "yaw": math.atan2(-axis[1], -axis[0]), "T_tom": T_tom, "centre": centre, "ts": ts,
                "panel_top": T_root[2, 3] + WALL_TOP * Z_SCALE * s, "floor_top": T_root[2, 3] + FLOOR_TOP * Z_SCALE * s,
                "beam_top": T_root[2, 3] + (zc + BEAM["half_z"]) * Z_SCALE * s, "outer_top": T_root[2, 3] + 0.2 * Z_SCALE * s,
                "tz": tz, "layout": lay, "bx": bx}

    # ---------------------------------------------------------------- planning
    def plan(self):
        sc = self.scene()
        q_all = self.env.robot.get_qpos()[0].cpu().numpy().astype(np.float64)
        q0 = {s: q_all[self.ids[s]].copy() for s in ("left", "right")}
        g0 = getattr(self.env, "_tr_g0", {"left": 1.0, "right": 1.0})
        return self._plan(sc, q0, g0)

    def _order(self, d, first_k=None):
        g = -np.log(-np.log(self.rng.uniform(1e-12, 1.0, len(d))))
        logit = -np.asarray(d) / self.cfg["demo_scale"]
        if getattr(self, "_uses", None) is not None and self._uses.sum() > 0:
            logit = logit - self.cfg["demo_use_penalty"] * np.log1p(self._uses / max(self._uses.mean(), 1e-9))
        order = [int(i) for i in np.argsort(-(logit + g))]
        if first_k:
            first = int(self.rng.choice(np.argsort(d)[:first_k]))
            order = [first] + [i for i in order if i != first]
        return order

    def _plan(self, sc, q0, g0):
        c = self.cfg
        if getattr(self, "_uses", None) is None:
            self._uses = np.zeros(len(self.bank))
        F = self.feat
        dR = np.hypot(F[:, 0] - sc["beam"][0], F[:, 1] - sc["beam"][1])
        dL = np.hypot(F[:, 6] - sc["centre"][0], F[:, 7] - sc["centre"][1])
        fails, why = [], None
        self.last_stage_tries = {"right": 0, "left": 0, "pairs": 0}
        if c.get("demo_force") is not None:
            hit = [int(i) for i in np.where(self.bank.ep == int(c["demo_force"]))[0]]
            if not hit:
                return None, {"fail": "demo_force_not_in_bank"}
            rights, lefts_all = hit * 4, hit * 4
        else:
            rights = self._order(dR + 0.3 * dL, c["demo_k"])[: int(c["right_tries"])]
            lefts_all = None
        pairs = 0
        for i in rights:
            self.last_stage_tries["right"] += 1
            dr = warp_demo(self.bank.demo(i), self.rng, c["demo_time_scale"])
            r = self._replay_right(i, dr[0], dr[2], sc, q0["right"], g0["right"])
            if isinstance(r, str):
                fails.append(f"{r}#d{self.bank.ep[i]}"); why = r
                continue
            if lefts_all is not None:
                lefts = lefts_all
            else:       # the same demo first (keeps the real coordination of the two hands), then near ones
                lefts = [i] + [j for j in self._order(dL) if j != i][: int(c["left_tries"]) - 1]
            for j in lefts:
                self.last_stage_tries["left"] += 1
                dl = dr if j == i else warp_demo(self.bank.demo(j), self.rng, c["demo_time_scale"])
                lv = self._replay_left(j, dl[0], dl[2], sc, q0["left"], g0["left"], r)
                if isinstance(lv, str):
                    fails.append(f"{lv}#d{self.bank.ep[j]}"); why = lv
                    continue
                pairs += 1
                self.last_stage_tries["pairs"] = pairs
                act, meta = self._assemble(r, lv, sc, q0, g0)
                for cap in c["r_g_caps"][1:]:      # the demo's opening only where it really touches: smaller caps
                    if act is not None or not any(k in str(meta) for k in ("right_cabinet_fingers", "right_drawer_fingers")):
                        break
                    r = dict(r, g=self._cap_right(r["g_raw"], r["cap_mask"], r["k_free"], cap, r["ev"]["cs"], r["ev"]["kc"]),
                             params=dict(r["params"], g_cap=cap))
                    act, meta = self._assemble(r, lv, sc, q0, g0)
                if act is not None:
                    self._uses[i] += 1
                    self._uses[j] += 1
                    meta["stage_tries"] = dict(self.last_stage_tries)
                    meta["demo_fails"] = fails[-40:]
                    return act, meta
                fails.append(f"{meta}#d{self.bank.ep[i]}/{self.bank.ep[j]}"); why = meta
                if pairs >= int(c["pairs_max"]):
                    break
                if str(meta).startswith(("clear_right", "right_")):
                    break
            if pairs >= int(c["pairs_max"]):
                break
        self.last_fails = fails
        return None, {"fail": why or "no_demo", "demo_fails": fails[-40:], "stage_tries": dict(self.last_stage_tries)}

    # ---------------------------------------------------------------- helpers
    def _anchor(self, arm, T, prior, tilts, tol_rot):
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

    def _cart_start(self, X, cs, kc):
        d = np.linalg.norm(X[:cs + 1, :3, 3] - X[kc, :3, 3], axis=1)
        w = np.where(d >= self.cfg["cart_from"])[0]
        return int(w[-1]) if len(w) else 0

    def _limits_ok(self, arm, Q, a, b):
        m = self.cfg["plan_limit_margin"]
        if m is None:
            return True
        x = Q[a:b]
        return not len(x) or np.minimum(x - arm.lim[:, 0], arm.lim[:, 1] - x).min() >= m

    @staticmethod
    def _phase(ev, names, k):
        last = "start"
        for n in names:
            if ev[n] <= k:
                last = n
        return last

    # ---------------------------------------------------------------- right arm
    def _replay_right(self, i, d, fac, sc, q0, g0):
        """Where the replayed wrist runs into a joint limit (the right j5 reaches its 75 deg limit in some lift-offs
        from the higher simulated handle) the grasp is tilted about its closing axis by grasp_retilts and tried again."""
        why = None
        for rt in self.cfg["grasp_retilts"]:
            r = self._replay_right_once(i, d, fac, sc, q0, g0, rt)
            if not isinstance(r, str):
                return r
            why = r
            if not (r.endswith("plan_limits") or "_track_" in r):
                break
        return why

    def _replay_right_once(self, i, d, fac, sc, q0, g0, retilt):
        c, arm, tz = self.cfg, self.arm["right"], sc["tz"]
        ev = {n: d["ev"][f"R_{n}"] for n in EV_R}
        Q, G = d["q"][:, 6:12], d["g"][:, 1]
        X = arm.fk_batch(Q)
        kc, ko, cs = ev["kc"], ev["ko"], ev["cs"]
        Xg, Xr = X[kc], X[ko]
        pull_d = float(Xg[0, 3] - Xr[0, 3])            # real drawer opens towards -x
        if pull_d < 0.03:
            return "R_no_pull"
        pull = float(np.clip(pull_d, c["pull_min"], c["pull_max"]))
        axis = sc["axis"]
        # grasp: the demo's hand turned about z by the cabinet yaw, then its closing axis onto the drawer axis
        R = rot_z(sc["yaw"]) @ Xg[:3, :3]
        R = rot_z(yaw_to_align(R[:, 1], axis[:2])) @ R
        if c.get("r_pitch_offset_deg"):       # tool axis turned towards the cabinet about the horizontal cross axis
            lat = np.cross([0.0, 0.0, 1.0], sc["into"])
            Rp = _rot_about(lat, math.radians(c["r_pitch_offset_deg"]))
            if (Rp @ R[:, 2]) @ sc["into"] < R[:, 2] @ sc["into"]:
                Rp = Rp.T
            R = Rp @ R
        if retilt:
            R = _rot_about(R[:, 1], math.radians(retilt)) @ R
        Pg = sc["beam"] + np.array([0.0, 0.0, _u(self.rng, *c["handle_dz"])])
        anc = self._anchor(arm, rigid(R, Pg), Q[kc], c["grasp_tilts"], c["grasp_tol_rot_deg"])
        if anc is None:
            return "R_ik_grasp"
        qg, Gs, _, g_err, g_tilt = anc
        if np.linalg.norm(Gs[:3, 3] - Pg) > 0.002:
            return "R_grasp_pos"
        Mg = Gs @ np.linalg.inv(Xg)
        # release (opening starts): the mapped demo orientation, the fingertip point pulled along the drawer axis
        Tr = Mg @ Xr
        Tr[:3, 3] = Gs[:3, 3] + pull * axis
        Mr = Tr @ np.linalg.inv(Xr)
        Xs, _, _ = map_poses(X, [(kc, Mg), (ko, Mr)])
        # hold and pull: the fingertip point on the drawer axis, at the demo's fraction of its own pull
        frac = np.clip((Xg[0, 3] - X[kc:ko + 1, 0, 3]) / pull_d, 0.0, 1.0)
        frac = np.maximum.accumulate(frac)
        Xs[kc:ko + 1, :3, 3] = Gs[:3, 3] + (frac * pull)[:, None] * axis[None]
        a = self._cart_start(X, cs, kc)
        b = min(ev["up"], len(Q) - 1)
        tr = replay_arm(arm, Q, Xs, q0, a, b, anchors=(kc, ko), mu=c["track_mu"], anchor_tol_rot_deg=c["anchor_tol_rot_deg"],
                        tol_pos=c["track_tol_pos"], tol_rot_deg=c["track_tol_rot_deg"], head_clip=c["head_clip"])
        if not tr:
            return f"R_track_{tr.info['fail']}_{self._phase(ev, EV_R, tr.info['step'])}"
        if not self._limits_ok(arm, tr.Q, a, ko):
            return "R_plan_limits"
        Qr = tr.Q
        # drawer opening per step (follows the hand during the pull)
        dq = np.zeros(len(Qr))
        dq[kc:ko + 1] = frac * pull
        dq[ko + 1:] = pull
        # gripper: demo readings; capped while the fingertips are below the panel top (+ clearance)
        g = gripper_command(G, cs, kc, ko, g_start=g0, ramp=(ev["ms"], a))
        tip_z = arm.fk_batch(Qr)[:, 2, 3]
        low = tip_z < sc["panel_top"] + c["r_cap_clear"]
        above = np.where(~low[ko:])[0]
        k_free = ko + int(above[0]) if len(above) else len(Qr)
        cap = np.zeros(len(Qr), dtype=bool)
        cap[a:k_free] = low[a:k_free]
        cap[kc:ko] = False                                      # holding: the command is 0 anyway
        g_raw = g.copy()
        g = self._cap_right(g_raw, cap, k_free, c["r_g_caps"][0], cs, kc)
        clear_k = k_free
        params = {"pull_demo": round(pull_d, 4), "pull": round(pull, 4), "grasp_tilt_try": g_tilt, "retilt": retilt, "time_scale": fac.round(3).tolist(),
                  "grasp_dz": round(float(Gs[2, 3] - sc["beam"][2]), 4), "g_pre": round(float(G[cs]), 3),
                  "grasp_pitch_deg": round(math.degrees(math.asin(np.clip(-Gs[2, 2], -1, 1))), 2)}
        tr.info.update(grasp_rot_err=round(g_err, 2))
        params["g_cap"] = c["r_g_caps"][0]
        return {"i": i, "ep": int(self.bank.ep[i]), "Q": Qr, "g": g, "g_raw": g_raw, "cap_mask": cap, "k_free": k_free,
                "ev": dict(ev, a0=a, clear=clear_k), "track": tr.info,
                "pull": pull, "drawer_q": dq, "Pg": Gs[:3, 3].copy(), "Pr": Tr[:3, 3].copy(), "params": params,
                "score": float(np.degrees(np.abs(Qr[a:ko] - Q[a:ko])).mean()) if ko > a else 0.0}

    def _cap_right(self, g_raw, mask, k_free, cap, cs=None, kc=None):
        """Right gripper command capped at cap where mask (fingertips near the panel, not holding); eased back over 3
        steps after k_free. While closing around the 3 mm beam the command stays at least r_g_close_floor until 2 steps
        before the hold (real readings 5 steps before the hold: 9-17 mm), so the fingers do not shut above the beam."""
        g = np.where(mask, np.minimum(g_raw, cap), g_raw)
        for t in range(k_free, min(k_free + 3, len(g))):
            w = (t - k_free + 1) / 4.0
            g[t] = (1 - w) * min(g_raw[t], cap) + w * g_raw[t]
        if cs is not None and kc is not None and kc - 2 > cs:
            g[cs:kc - 2] = np.maximum(g[cs:kc - 2], self.cfg["r_g_close_floor"])
        return g

    # ---------------------------------------------------------------- left arm
    def _shift_wait(self, d, delta):
        """The left part of demo d with its waiting before L_go lengthened (delta > 0: the frame at L_go repeated)
        or shortened (delta < 0: still frames before L_go dropped). Returns (q (T, 6), g (T,), events) or None."""
        e = {n: d["ev"][f"L_{n}"] for n in EV_L}
        q, g = d["q"][:, 0:6], d["g"][:, 0]
        go = e["go"]
        if delta == 0:
            return q.copy(), g.copy(), e
        if delta > 0:
            idx = np.concatenate([np.arange(go), np.full(delta, go), np.arange(go, len(q))])
        else:
            sp = np.abs(np.diff(q, axis=0)).max(1)
            still = [k for k in range(max(e["ms"], 1), go) if sp[k - 1] < 0.003 and abs(g[k] - g[k - 1]) < 0.003]
            if len(still) < -delta:
                return None
            drop = set(still[len(still) + delta:])          # the last still frames before leaving
            idx = np.array([k for k in range(len(q)) if k not in drop])
        rem = {k: int(np.searchsorted(idx, v, side="right")) - 1 for k, v in e.items()}   # last copy of the frame
        return q[idx].copy(), g[idx].copy(), rem

    def _replay_left(self, j, d, fac, sc, q0, g0, rv):
        c, arm, tz = self.cfg, self.arm["left"], sc["tz"]
        # timing: leave the waiting pose (L_go) as long after the right opening as in demo j
        gap = d["ev"]["L_go"] - d["ev"]["R_ko"]
        gap_t = int(np.clip(gap, *c["go_gap"]))
        delta = int(rv["ev"]["ko"] + gap_t - d["ev"]["L_go"])
        sh = self._shift_wait(d, delta)
        if sh is None:
            return "L_wait_short"
        Q, G, ev = sh
        X = arm.fk_batch(Q)
        kc, ko, cs = ev["kc"], ev["ko"], ev["cs"]
        Xg, Xr = X[kc], X[ko]
        # grasp: above the tomato centre at the demo's height, the demo's hand turned by the change of bearing
        sh0 = self.shoulder["left"]
        turn = _wrap(math.atan2(sc["centre"][1] - sh0[1], sc["centre"][0] - sh0[0]) - math.atan2(Xg[1, 3] - sh0[1], Xg[0, 3] - sh0[0]))
        R = rot_z(turn) @ Xg[:3, :3]
        Pg = np.array([sc["centre"][0], sc["centre"][1], tz + float(np.clip(Xg[2, 3] - tz, *c["tomato_grasp_h"]))])
        anc = self._anchor(arm, rigid(R, Pg), Q[kc], c["grasp_tilts"], c["grasp_tol_rot_deg"])
        if anc is None:
            return "L_ik_grasp"
        qg, Gs, _, g_err, g_tilt = anc
        if np.linalg.norm(Gs[:3, 3] - Pg) > 0.002:
            return "L_grasp_pos"
        Mg = Gs @ np.linalg.inv(Xg)
        T_tom_h = np.linalg.inv(Gs) @ sc["T_tom"]                   # tomato frame in the hand
        cen_h = np.linalg.inv(Gs) @ np.append(sc["centre"], 1.0)
        # release: demo j's release relative to its pulled handle, in the simulated drawer's frame
        Xh = self.arm["right"].fk(d["q"][d["ev"]["R_ko"], 6:12])
        o = Xr[:3, 3] - Xh[:3, 3]
        Pb = sc["beam"] + rv["pull"] * sc["axis"]
        Rz = rot_z(sc["yaw"])
        Rr = Rz @ Xr[:3, :3]
        p = Pb + Rz @ o
        p[2] = tz + float(np.clip(Xr[2, 3] - tz, *c["release_h"]))
        g_half = 0.05 * float(np.clip(G[ko:].max(), 0.0, 1.0)) + 0.0065     # half the opening after the release + finger

        def finger_floor(R):
            """Lowest fingertip point below the TCP (finger 28 mm wide along tool x, spread along the closing axis y)
            -> the TCP height that keeps the open fingers release_finger_clear above the cabinet top."""
            return sc["outer_top"] + c["release_finger_clear"] + 0.014 * abs(R[2, 0]) + g_half * abs(R[2, 1])
        s, rc = sc["s"], TOMATO_COL_R * sc["ts"]
        m = c["release_window_margin"]
        lo_in, hi_in = (sc["bx"] - 0.08) * s + rc + m, (sc["bx"] - 0.1) * s + rv["pull"] - rc - m   # panel inner face, cabinet lip
        lat_max = 0.08 * s - rc - m
        if hi_in < lo_in:
            return "L_drawer_too_short"
        anc, shift = None, np.zeros(3)
        for _ in range(3):
            p[2] = max(p[2], finger_floor(Rr))
            cen = (rigid(Rr, p) @ cen_h)[:3]
            v = cen - Pb
            din, dlat = float(v @ sc["into"]), float(v @ sc["lat"])
            corr = (np.clip(din, lo_in, hi_in) - din) * sc["into"] + (np.clip(dlat, -lat_max, lat_max) - dlat) * sc["lat"]
            p = p + corr
            shift = shift + corr
            anc = self._anchor(arm, rigid(Rr, p), Q[ko] + (qg - Q[kc]), c["release_tilts"], c["anchor_tol_rot_deg"])
            if anc is None:
                return "L_ik_release"
            cen_a = (anc[1] @ cen_h)[:3] - Pb
            if (lo_in - 1e-3 <= cen_a @ sc["into"] <= hi_in + 1e-3 and abs(cen_a @ sc["lat"]) <= lat_max + 1e-3
                    and anc[1][2, 3] >= finger_floor(anc[1][:3, :3]) - 1e-3):
                break
            Rr = anc[1][:3, :3]
        else:
            return "L_release_window"
        Th = anc[1]
        Tt = Th @ T_tom_h                        # tomato at the release; its local y is the cylinder axis
        cz = abs(float(Tt[2, 1]))
        bottom = float((Th @ cen_h)[2]) - sc["ts"] * (0.0259 * cz + TOMATO_COL_R * math.sqrt(max(0.0, 1 - cz * cz)))
        if bottom < sc["floor_top"] + 0.01:
            return "L_release_low"
        Mr = Th @ np.linalg.inv(Xr)
        Xs, _, _ = map_poses(X, [(kc, Mg), (ko, Mr)])
        a = self._cart_start(X, cs, kc)
        b = len(Q) - 1
        tr = replay_arm(arm, Q, Xs, q0, a, b, anchors=(kc, ko), mu=c["track_mu"], anchor_tol_rot_deg=c["anchor_tol_rot_deg"],
                        tol_pos=c["track_tol_pos"], tol_rot_deg=c["track_tol_rot_deg"], head_clip=c["head_clip"])
        if not tr:
            return f"L_track_{tr.info['fail']}_{self._phase(ev, EV_L, tr.info['step'])}"
        if not self._limits_ok(arm, tr.Q, a, ko):
            return "L_plan_limits"
        g = gripper_command(G, cs, kc, ko, g_start=g0, ramp=(ev["ms"], max(ev["ms"] + 1, ev["go"])))
        g[ev["oe"]:] = np.maximum(g[ev["oe"]:], c["l_g_open_min"])
        # fingertips at the tomato's height but off its axis along the closing axis: open at least wide enough for the
        # collision cylinder to pass between the fingers (some real hands come in sideways or still slide while
        # closing on the soft tomato; the rigid collision would be pushed over)
        k0 = ev["go"]
        Xt = arm.fk_batch(tr.Q[k0:kc])
        v = Xt[:, :3, 3] - sc["centre"]
        off = np.abs(np.einsum("ij,ij->i", v[:, :2], Xt[:, :2, 1]))
        low = Xt[:, 2, 3] < tz + TOMATO_H * sc["ts"] + 0.005
        need = np.where(low & (off > c["l_close_near"]), (TOMATO_COL_R * sc["ts"] + off + c["l_side_clear"]) / 0.05, 0.0)
        g[k0:kc] = np.maximum(g[k0:kc], np.minimum(need, 1.0))
        n_wide = int((need > 0).sum())
        cen_rel = (Th @ cen_h)[:3] - Pb
        params = {"turn_deg": round(math.degrees(turn), 2), "grasp_tilt_try": g_tilt, "time_scale": fac.round(3).tolist(),
                  "wait_shift": delta, "go_gap": gap_t, "wide_steps": n_wide,
                  "grasp_h": round(float(Gs[2, 3] - tz), 4),
                  "grasp_pitch_deg": round(math.degrees(math.asin(np.clip(-Gs[2, 2], -1, 1))), 2),
                  "release_h": round(float(Th[2, 3] - tz), 4), "release_shift_cm": (100 * shift).round(2).tolist(),
                  "release_pitch_deg": round(math.degrees(math.asin(np.clip(-Th[2, 2], -1, 1))), 2),
                  "drop_in_cm": round(100 * float(cen_rel @ sc["into"]), 2), "drop_lat_cm": round(100 * float(cen_rel @ sc["lat"]), 2),
                  "demo_rel_cm": (100 * o).round(2).tolist(), "release_bottom_cm": round(100 * (bottom - tz), 2),
                  "release_tilt_deg": round(math.degrees(math.acos(min(1.0, cz))), 2)}
        tr.info.update(grasp_rot_err=round(g_err, 2), release_rot_err=round(anc[3], 2))
        return {"i": j, "ep": int(self.bank.ep[j]), "Q": tr.Q, "g": g, "ev": dict(ev, a0=a), "track": tr.info,
                "Pg": Gs[:3, 3].copy(), "Pr": Th[:3, 3].copy(), "params": params}

    # ---------------------------------------------------------------- both arms
    def _assemble(self, rv, lv, sc, q0, g0):
        c = self.cfg
        er, el = rv["ev"], lv["ev"]
        T = max(len(lv["Q"]), er["end"] + 1)
        if not (c["total"][0] <= T <= c["total"][1]):
            return None, f"total_len_{T}"

        def pad(x):
            x = x[:T]
            return np.concatenate([x, np.repeat(x[-1:], T - len(x), 0)], 0)

        act = np.zeros((T, 14))
        act[:, 0:6], act[:, 6], act[:, 7:13], act[:, 13] = pad(lv["Q"]), pad(lv["g"]), pad(rv["Q"]), pad(rv["g"])
        dq = pad(rv["drawer_q"])
        B = {"right": {"idle": (0, er["ms"]), "approach": (er["ms"], er["a0"]), "descend": (er["a0"], er["cs"]),
                       "close": (er["cs"], er["kc"]), "hold": (er["kc"], er["p0"]), "pull": (er["p0"], er["ko"]),
                       "open": (er["ko"], er["oe"]), "lift_off": (er["oe"], max(er["oe"], er["clear"])),
                       "retreat": (max(er["oe"], er["clear"]), er["end"] + 1), "end": (er["end"] + 1, T)},
             "left": {"idle": (0, el["ms"]), "wait": (el["ms"], el["go"]), "approach": (el["go"], el["a0"]),
                      "descend": (el["a0"], el["cs"]), "close": (el["cs"], el["kc"]), "hold": (el["kc"], el["l0"]),
                      "transfer": (el["l0"], el["ko"]), "open": (el["ko"], el["oe"]), "settle": (el["oe"], T)}}
        cols = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]
        act, idx = cap_joint_steps(act, cols, c["max_step"])
        T2 = len(act)

        def rm(k):
            return 0 if k <= 0 else (T2 if k >= T else int(idx[k - 1]) + 1)

        B = {s: {n: (rm(a), rm(b)) for n, (a, b) in bb.items()} for s, bb in B.items()}
        if T2 != T:
            dq = np.interp(np.arange(T2), idx, dq)
        T = T2
        if not (c["total"][0] <= T <= c["total"][1]):
            return None, f"total_len_{T}"
        for side, off, (a, b) in (("left", 0, (B["left"]["descend"][0], B["left"]["open"][0])),
                                  ("right", 7, (B["right"]["descend"][0], B["right"]["open"][0]))):
            if not self._limits_ok(self.arm[side], act[:, off:off + 6], a, b):
                return None, f"{side}_plan_limits"
        act = act.astype(np.float32)
        prev = np.concatenate([q0["left"], [g0["left"]], q0["right"], [g0["right"]]])
        steps = np.abs(np.diff(np.concatenate([prev[None], act], 0), axis=0))
        lay = sc["layout"]
        meta = {"T": T, "bounds": B, "style": "demo_replay", "planner": "demo_replay", "start_mode": "zero",
                "demo": {"left": lv["ep"], "right": rv["ep"]}, "parameters": {"R": rv["params"], "L": lv["params"]},
                "track": {"left": lv["track"], "right": rv["track"]}, "layout": lay, "cells": lay.get("cells", {}),
                "pull": rv["pull"], "drawer_q": dq.tolist(), "max_step_cmd": float(steps[:, cols].max()),
                "handle": sc["beam"].tolist(), "right_grasp_tcp": rv["Pg"].tolist(), "tomato_center": sc["centre"].tolist(),
                "release_tcp": lv["Pr"].tolist()}
        if c["clearance"]:
            from .drawer_clearance import DrawerClearance
            if not hasattr(self, "_clr"):
                self._clr = DrawerClearance(self.env)
            pre = self._clr.check(act, meta, c, stride=3)
            if pre["fail"]:
                self.last_clearance = {"demo": meta["demo"], "fail": pre["fail"], "min": pre["min"], "bounds": B, "stride": 3}
                return None, "clear_" + "+".join(pre["fail"])
            chk = self._clr.check(act, meta, c)
            meta["clearance"] = chk
            self.last_clearance = {"demo": meta["demo"], "fail": chk["fail"], "min": chk["min"], "bounds": B}
            if chk["fail"]:
                return None, "clear_" + "+".join(chk["fail"])
        return act, meta
