# ----------------------------------------------------------------------------
# sample_loading expert that replays the real demos (2026-11-13; motion audit work/motion_audit/, real demos clean59).
# ----------------------------------------------------------------------------
"""sample_loading expert replaying a real demo through the simulated layout (robosynchallenge.tasks.common.demo_replay).

Both arms replay the same real demo (the take-over couples their timing). Each hand follows its demo trajectory mapped
into the layout by rigid maps that are exact at the key steps and blended along the demo's path in between:
  right: zero start -> 6 cm before the grasp in joint space (the demo's joint motion with blended offsets); the grasp
         map (the demo's grasp turned about the vertical so the closing axis lies across the tube, at the demo's own
         distance below the tube mouth); by the upright blended into the take-over map, which keeps the demo's hand at
         the take-over turned about its fingertips so the tube in it stands vertical; the demo's opening, withdrawal
         and rest relative to it.
  left:  zero start -> 10 cm before the take-over in joint space; the take-over map (the left grasp on the vertical
         tube grip_gap below the right grip, the tube axis left_depth behind the fingertips, the hand turned to hold the
         tube as the demo's hand does at the release); kept until the right hand has opened, then blended into the
         release map (the demo's release pose, rolled so the tube stands vertical and turned with the rack, placed so
         the tube axis passes through the hole the demo's tube went into, at the demo's release height). From
         insert_upright_from above the rack top the hand turns into the release orientation, from insert_straight above
         it the tube axis is kept through the hole centre; after the release the hand keeps off the standing tube.
The tube is rigid in a hand from its close to its opening, held where a closed gripper centres it (grip_centre_*). The
grip gap follows from the demo's release height and release_bottom (as small as the bottom allows). Timing (each phase
x 0.9-1.1, steps capped at max_step) and the gripper profile come from the demo. The assembled episode goes through
the clearance check of the rule-based expert (take-over exception) and the strict acceptance after execution.
"""

from __future__ import annotations

import math
import os

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from robosynchallenge.tasks.common.demo_replay import (DemoBank, SerialArm, cap_joint_steps, gripper_command,
                                                       map_poses, replay_arm, rigid, rot_z, smoothstep, solve_anchor, track,
                                                       warp_demo, yaw_to_align)

from .real_aligned_expert import SampleLoadingExpert

__all__ = ["DEMO_DEFAULTS", "SampleLoadingDemoExpert"]

TUBE_HALF = 0.10351046      # half length of the tube (geometry.json tube_bounds)
TUBE_R = 0.0118
REAL_TZ = 0.82              # table height of the real demos' world frame
EVENTS_R = ("R_ms", "R_a0", "R_cs", "R_kc", "R_l5", "R_up", "R_ko", "R_oe", "R_w5", "R_end")
EVENTS_L = ("L_ms", "L_a0", "L_cs", "L_kc", "L_d0", "L_in", "L_ko", "L_oe", "L_end")

DEMO_DEFAULTS = {
    "demo_bank": "demos/sample_loading_clean59.npz",   # relative to this package
    "demo_k": 4,                  # the first demo: drawn among the k nearest
    "demo_scale": 0.05,           # then the others in a random order favouring near ones (weight exp(-d / scale))
    "demo_use_penalty": 1.0,      # down-weights demos already used often by this process
    "demo_force": None,           # real episode index: replay only this demo (comparison runs)
    "demo_tries": 16,             # demos tried per planning attempt
    "demo_w_release": 1.0,        # weight of the tube-at-release distance in the demo distance (grasp: 1)
    "demo_nominal_grip": 0.055,   # m from the tube centre towards the mouth: grasp point used to rank the demos
    # the hole: the one nearest to where the demo's tube went relative to its rack (the left wrist then sees the rack
    # as in the demo), if within hole_snap; else the real rule's candidates (-y side, centred in x)
    "hole_from_demo": True, "hole_snap": 0.02,
    "demo_time_scale": [0.9, 1.1],
    "track_tol_pos": 0.003, "track_tol_rot_deg": 3.0,
    "track_mu": [2e-5, 2e-5, 2e-5, 1e-4, 1e-4, 1e-4],
    "anchor_tol_rot_deg": 5.0,
    "grasp_tol_rot_deg": 2.0,
    "grasp_tilts": [0, 3, -3, 6, -6],     # deg about the closing axis tried when the grasp is out of reach
    "grasp_tcp_dz": [0.006, 0.008],  # m: lower fingertip above the table at the grasp
    "head_clip": 0.005,
    "right_turned_by": "R_up",    # event by which the right map has turned from the grasp map into the take-over map
    "takeover_tilt_max": 20.0,    # deg: tube tilt in the demo's right hand at the take-over that is corrected
    "left_turn_max": 15.0,        # deg: turn of the demo's left hand at the take-over to hold the tube as at the release
    "rack_turn_max": 15.0,        # deg: the release turned about the vertical by the rack heading difference (clipped)
    # where a closed gripper holds the tube axis, in its TCP frame (measured on executed episodes: the fingers centre
    # the tube 2.7-2.9 mm off the TCP line along the closing axis, the left 1.2 mm deeper)
    "grip_centre_right": [0.0, -0.0027, 0.0], "grip_centre_left": [0.0, -0.0029, -0.0012],
    # m: tube axis behind the left fingertips (real wrist views -5..+5 mm; closer than 5 mm the pads hold the tube by
    # their edges and it tilts or slips)
    "left_depth": [0.005, 0.009],
    "grip_mouth_default": 0.04,   # m: right grip below the tube mouth where the bank has no estimate
    "grip_mouth_jitter": [-0.003, 0.003],
    "right_grip_max": 0.188,      # m from the tube bottom: the right fingers stay on the tube
    "right_grip_min": 0.110,
    # m: left grip below the right grip, drawn in grip_gap and widened up to grip_gap_max only as far as the tube bottom
    # needs to reach release_bottom
    "grip_gap": [0.050, 0.055], "grip_gap_min": 0.050, "grip_gap_max": 0.090,
    # m: tube bottom above the table at the release, 0.4-1.4 cm into the rack (top 0.07); it then drops onto the tray.
    # The tube sits 1-3 deg tilted in the left hand (a few mm off at the top grid) and catches the grid, sliding in the
    # hand, when pushed deeper (tried at 0.016, 0.03, 0.042, 0.05)
    "release_bottom": [0.056, 0.066],
    "release_dz_max": 0.025,      # m: the release height may move this much from the demo's when the gap limits bind
    "insert_straight": 0.015,     # m above the rack top (tube bottom): from here the tube axis is kept through the hole
    "insert_blend": 6,            # steps to blend into that
    # m above the rack top (tube bottom): the hand turns from the demo's orientation into the release one in between
    # (gradually: a late turn tilts the tube 3 deg at the hole)
    "insert_upright_from": 0.05, "insert_upright_at": 0.015,
    "g_open_min": 0.7,            # left gripper command after its opening (release check: finger-tube > 1 cm)
    "settle_after_open": [15, 30],  # steps from the end of the left opening to the episode end, at least
    "clearance_plan_margin": 0.002,  # m added to every clearance threshold when planning (executed motion deviates ~1 mm)
    # correction episodes (EXPERT_SPEC section 7): A the right hand stops 2-5 cm beside the pre-grasp point (6 cm above
    # the grasp), B the left hand stops 2-4 cm above or below its take-over approach (4 cm before the grasp); both hover,
    # then move to the demo's pose and go on. Kind from the layout's balanced request, else drawn with these weights.
    "correction_p": {"A": 0.1, "B": 0.1},
    "correction_offset": {"A": [0.02, 0.05], "B": [0.02, 0.04]},
    "correction_blend": 12, "correction_hover": [3, 8], "correction_move": [8, 15], "correction_b_dist": 0.04,
    "total": [300, 760],          # planned episode length (real demos 321-656 steps, x 0.9-1.1, plus the hold)
    # joint step cap of the planned commands (rad per 10 Hz step) and the acceptance limit on the executed steps: the real
    # demos move faster than the 0.05 of the other experts (per-demo max step p50 0.076, p90 0.088); at 0.05 the cap
    # inserted about 30 steps around the upright, 3 s behind the real timing
    "max_step": 0.09, "max_step_accept": 0.10,
}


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


def _fold90(a):
    """Angle (deg) folded to (-90, 90]: the rack looks the same turned by 180 deg."""
    return (a + 90.0) % 180.0 - 90.0


def _u(g, lo_hi):
    return float(g.uniform(lo_hi[0], lo_hi[1]))


class SampleLoadingDemoExpert(SampleLoadingExpert):
    def __init__(self, env, rng, cfg=None, arms=None):
        super().__init__(env, rng, {**DEMO_DEFAULTS, **(cfg or {})})
        p = self.cfg["demo_bank"]
        self.bank = DemoBank(p if os.path.isabs(p) else os.path.join(os.path.dirname(os.path.abspath(__file__)), p))
        if arms is None:
            from robosynchallenge.tasks.click_bell.arm_clearance import ROBOT_ORIGIN, default_urdf

            urdf = default_urdf()
            arms = {}
            for s in ("left", "right"):
                lim = env.robot.body_data.qpos_limits[0, self.ids[s]].cpu().numpy().astype(np.float64)
                a = SerialArm(urdf, f"{s}_link6", base=rigid(np.eye(3), ROBOT_ORIGIN), limits=lim)
                arms[s] = a.calibrate(lambda q, s=s: self.fk(s, q))
        self.arm = arms
        self.demo_feat = self._demo_features()

    # ---------------------------------------------------------------- demo features
    def _demo_features(self):
        """Per demo: right grasp TCP xy, the tube axis xy at the left release (nominal depth), the real rack (x, y, yaw)
        and the release point relative to the rack centre."""
        racks = self.bank.meta.get("rack_first_frame", {})
        self.grip_mouth = {int(k): float(v) for k, v in self.bank.meta.get("right_grip_from_mouth", {}).items()}
        F = []
        for i in range(len(self.bank)):
            d = self.bank.demo(i)
            Xg = self.arm["right"].fk(d["q"][d["ev"]["R_kc"], 6:12])
            Xr = self.arm["left"].fk(d["q"][d["ev"]["L_ko"], 0:6])
            ax = Xr[:3, 3] - 0.003 * Xr[:3, 2]
            rk = racks.get(str(int(self.bank.ep[i])))
            rk = [np.nan] * 3 if rk is None else rk
            F.append([Xg[0, 3], Xg[1, 3], ax[0], ax[1], rk[0], rk[1], rk[2]])
        return np.array(F)

    # ---------------------------------------------------------------- layout
    def scene(self):
        env = self.env
        T_tube = env.sim.get_rigid_object("cube").get_local_pose(to_matrix=True)[0].cpu().numpy().astype(np.float64)
        T_rack = env.sim.get_rigid_object("rack").get_local_pose(to_matrix=True)[0].cpu().numpy().astype(np.float64)
        return T_tube, T_rack

    def candidate_holes(self, T_rack):
        """Real rule (EXPERT_SPEC section 3): holes on the -y side, centred in x. Returns (indices, world xyz at the
        top of the rack)."""
        geo = self.geometry
        H = np.array(geo["holes"], dtype=np.float64)
        hs = np.c_[H, np.full(len(H), geo["top"]), np.ones(len(H))] @ T_rack.T
        dx = np.abs(hs[:, 0] - T_rack[0, 3])
        cand = np.flatnonzero(dx <= np.partition(dx, 7)[7] + 1e-7)
        cand = cand[np.argsort(hs[cand, 1])]
        cand = cand[2:6] if abs(T_rack[1, 0]) > 0.7 else cand[:2]
        return cand, hs[:, :3]

    def plan(self):
        T_tube, T_rack = self.scene()
        q_all = self.env.robot.get_qpos()[0].cpu().numpy().astype(np.float64)
        q0 = {s: q_all[self.ids[s]].copy() for s in ("left", "right")}
        return self._plan(T_tube, T_rack, q0, {"left": 1.0, "right": 1.0})

    def _demo_order(self, T_tube, T_rack):
        c = self.cfg
        F = self.demo_feat
        u = T_tube[:3, 2].copy()
        u[2] = 0.0
        u /= np.linalg.norm(u)
        pg = T_tube[:2, 3] + c["demo_nominal_grip"] * u[:2]
        yaw = math.degrees(math.atan2(T_rack[1, 0], T_rack[0, 0]))
        cand, hs = self.candidate_holes(T_rack)
        dist, holes = np.full(len(F), np.inf), np.zeros(len(F), dtype=int)
        for i, f in enumerate(F):
            dg = math.hypot(f[0] - pg[0], f[1] - pg[1])
            if np.isnan(f[6]):
                h = int(self.rng.choice(cand))
                dist[i], holes[i] = dg + c["demo_w_release"] * 0.05, h
                continue
            dpsi = _fold90(yaw - f[6])
            if abs(dpsi) > 45.0:        # other rack heading class
                continue
            off = rot_z(math.radians(dpsi))[:2, :2] @ (f[2:4] - f[4:6])
            tgt = T_rack[:2, 3] + off
            dall = np.linalg.norm(hs[:, :2] - tgt, axis=1)
            if c["hole_from_demo"] and dall.min() <= c["hole_snap"]:
                h = int(np.argmin(dall))     # the hole the demo's tube went into (rack-relative)
            else:
                h = int(cand[int(np.argmin(dall[cand]))])
            dr = math.hypot(f[2] - hs[h, 0], f[3] - hs[h, 1])
            dist[i], holes[i] = dg + c["demo_w_release"] * dr, h
        ok = np.flatnonzero(np.isfinite(dist))
        if c.get("demo_force") is not None:
            hit = [int(i) for i in np.where(self.bank.ep == int(c["demo_force"]))[0]]
            return [(i, int(holes[i]) if np.isfinite(dist[i]) else int(self.rng.choice(cand))) for i in hit] * 4, dist
        if not len(ok):
            return [], dist
        logit = -dist[ok] / c["demo_scale"]
        use = getattr(self, "_demo_uses", None)
        if use is not None and use.sum() > 0:
            logit = logit - c["demo_use_penalty"] * np.log1p(use[ok] / max(use.mean(), 1e-9))
        first = int(ok[int(self.rng.choice(np.argsort(-logit)[: int(c["demo_k"])]))])
        g = -np.log(-np.log(self.rng.uniform(1e-12, 1.0, len(ok))))
        order = [int(ok[j]) for j in np.argsort(-(logit + g))]
        order = [first] + [i for i in order if i != first]
        return [(i, int(holes[i])) for i in order[: int(c["demo_tries"])]], dist

    # ---------------------------------------------------------------- planning
    def _plan(self, T_tube, T_rack, q0, g0):
        if not hasattr(self, "_demo_uses"):
            self._demo_uses = np.zeros(len(self.bank))
        order, _ = self._demo_order(T_tube, T_rack)
        fails, why = [], "no_demo"
        for i, hole in order:
            r = self._replay(i, hole, T_tube, T_rack, q0, g0)
            if isinstance(r, str):
                fails.append(f"{r}#d{self.bank.ep[i]}")
                why = r
                continue
            act, meta = self._assemble(r, T_rack, q0, g0)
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
            r = solve_anchor(arm, Tt, prior, mu=c["track_mu"], tol_pos=c["track_tol_pos"], tol_rot_deg=tol_rot)
            if r is not None:
                return (*r, t)
        return None

    def _replay(self, i, hole, T_tube, T_rack, q0, g0):
        """One replay of demo i; the release is turned about the vertical by the rack heading difference, else by the
        turn of the left arm towards the simulated hole (the wrist keeps its joints: the real left wrist releases near
        its j4 limit), else halfway between."""
        c = self.cfg
        d = self.bank.demo(i)
        rk = self.demo_feat[i, 6]
        yaw_sim = math.degrees(math.atan2(T_rack[1, 0], T_rack[0, 0]))
        rack_turn = 0.0 if np.isnan(rk) else float(_fold90(yaw_sim - rk))
        Xr_d = self.arm["left"].fk(d["q"][d["ev"]["L_ko"], 0:6])
        sh = np.array([0.233, 0.30])
        hole_xy = (T_rack @ np.r_[self.geometry["holes"][hole], self.geometry["top"], 1.0])[:2]
        arm_turn = math.degrees(math.atan2(*(hole_xy - sh)[::-1]) - math.atan2(*(Xr_d[:2, 3] - sh)[::-1]))
        why = None
        for turn in (rack_turn, arm_turn, 0.5 * (rack_turn + arm_turn)):
            turn = float(np.clip(turn, -c["rack_turn_max"], c["rack_turn_max"]))
            r = self._replay_once(i, hole, T_tube, T_rack, q0, g0, turn)
            if not isinstance(r, str):
                return r
            why = r
            if not r.startswith("L_"):
                break
        return why

    def _replay_once(self, i, hole, T_tube, T_rack, q0, g0, dpsi):
        c, rng = self.cfg, self.rng
        tz = self.cfg["table_z"]
        geo = self.geometry
        d, _, fac = warp_demo(self.bank.demo(i), rng, c["demo_time_scale"])
        ev = d["ev"]
        QL, QR = d["q"][:, 0:6], d["q"][:, 6:12]
        GL, GR = d["g"][:, 0], d["g"][:, 1]
        armL, armR = self.arm["left"], self.arm["right"]
        XL, XR = armL.fk_batch(QL), armR.fk_batch(QR)
        e = lambda n: int(ev[n])  # noqa: E731

        # ---- release geometry (decides the grip points)
        Xr_d = XL[e("L_ko")]
        R_rel = rot_z(math.radians(dpsi)) @ Xr_d[:3, :3]
        a_loc = Xr_d[:3, :3].T @ np.array([0.0, 0.0, 1.0])     # tube direction in the left hand (as at the release)
        a_loc[1] = 0.0                                          # across the closing axis
        a_loc /= np.linalg.norm(a_loc)
        R_rel = _rot_align(R_rel @ a_loc, np.array([0.0, 0.0, 1.0])) @ R_rel   # tube vertical: undo the demo's roll
        a_rel = R_rel @ a_loc
        dL = _u(rng, c["left_depth"])
        off_rel = R_rel @ np.array([0.0, 0.0, dL])             # TCP - tube axis point at the grip
        z_tcp = tz + (Xr_d[2, 3] - REAL_TZ)
        # right grip: the demo's own distance from the tube mouth (real right-wrist views), the left grip grip_gap
        # below; the tube bottom at the release then follows from the demo's release height
        m = self.grip_mouth.get(int(self.bank.ep[i]), c["grip_mouth_default"]) + _u(rng, c["grip_mouth_jitter"])
        hR = float(np.clip(2 * TUBE_HALF - m, c["right_grip_min"], c["right_grip_max"]))
        gap = _u(rng, c["grip_gap"])
        bottom = lambda hl: (z_tcp - off_rel[2] - hl * a_rel[2]) - tz  # noqa: E731
        lo, hi = c["release_bottom"]
        dz = 0.0
        if bottom(hR - gap) < lo:            # tube bottom too low: wider gap, then a higher release
            gap = min(c["grip_gap_max"], gap + (lo - bottom(hR - gap)) / a_rel[2])
            dz = max(0.0, lo - bottom(hR - gap))
        elif bottom(hR - gap) > hi:          # too high: narrower gap, then a lower release
            gap = max(c["grip_gap_min"], gap - (bottom(hR - gap) - hi) / a_rel[2])
            dz = min(0.0, hi - bottom(hR - gap))
        if abs(dz) > c["release_dz_max"]:
            return "grip_range"
        hL = hR - gap
        b = bottom(hL) + dz
        # ---- right grasp
        u = T_tube[:3, 2] / np.linalg.norm(T_tube[:3, 2])        # tube axis, towards the mouth
        A = T_tube[:3, 3] + (hR - TUBE_HALF) * u                   # grip point on the axis
        n_xy = np.array([-u[1], u[0]])
        Xg_d = XR[e("R_kc")]
        R = rot_z(yaw_to_align(Xg_d[:3, 1], n_xy)) @ Xg_d[:3, :3]
        zt = R[:, 2]
        drop = 0.05 * float(np.clip(GR[e("R_cs")], 0.0, 1.0)) * abs(R[2, 1])   # lower fingertip below the TCP
        gz = tz + _u(rng, c["grasp_tcp_dz"]) + drop
        Pg = A + (gz - A[2]) / zt[2] * zt - R @ np.asarray(c["grip_centre_right"])   # the fingers' centre on the axis
        anc = self._anchor(armR, rigid(R, Pg), QR[e("R_kc")], c["grasp_tilts"], c["grasp_tol_rot_deg"])
        if anc is None:
            return "R_ik_grasp"
        qg, Gs, _, g_err, g_tilt = anc
        Mg = Gs @ np.linalg.inv(Xg_d)
        rel_R = np.linalg.inv(Gs) @ T_tube
        # ---- take-over: the demo's right hand turned about its TCP so the tube stands vertical
        Xh_d = XR[e("L_kc")]
        a0 = (Xh_d @ rel_R)[:3, 2]
        tilt_h = math.degrees(math.acos(float(np.clip(a0[2], -1, 1))))
        if tilt_h > c["takeover_tilt_max"]:
            return "takeover_tilt"
        Rc = _rot_align(a0, np.array([0.0, 0.0, 1.0]))
        p = Xh_d[:3, 3]
        Mh_R = rigid(Rc, p - Rc @ p)
        Th = Mh_R @ Xh_d @ rel_R                                  # vertical tube at the take-over
        bottom_h = Th[:3, 3] - TUBE_HALF * Th[:3, 2]
        # left hand at the take-over: turned to hold the tube as at the release, at the grip gap below the right
        XLh_d = XL[e("L_kc")]
        RcL = _rot_align(XLh_d[:3, :3] @ a_loc, Th[:3, 2])
        turnL = _ang(RcL)
        if turnL > c["left_turn_max"]:
            return "left_turn"
        R_Lh = RcL @ XLh_d[:3, :3]
        P_Lh = bottom_h + hL * Th[:3, 2] + R_Lh @ (np.array([0.0, 0.0, dL]) - np.asarray(c["grip_centre_left"]))
        Mh_L = rigid(R_Lh, P_Lh) @ np.linalg.inv(XLh_d)
        rel_L = np.linalg.inv(rigid(R_Lh, P_Lh)) @ Th              # tube in the left hand
        # ---- release: tube axis through the hole centre at the rack top, bottom b above the table
        hole_top = np.array([*((T_rack @ np.r_[geo["holes"][hole], geo["top"], 1.0])[:2]), tz + geo["top"]])
        a_r = (R_rel @ rel_L[:3, :3])[:, 2]
        B = hole_top - (hole_top[2] - (tz + b)) / a_r[2] * a_r
        X_rel = rigid(R_rel @ rel_L[:3, :3], B + TUBE_HALF * a_r) @ np.linalg.inv(rel_L)   # TCP for that tube pose
        P_rel = X_rel[:3, 3]
        Mr_L = X_rel @ np.linalg.inv(Xr_d)
        # ---- maps
        XRm, _, _ = map_poses(XR, [(e("R_kc"), Mg), (e(c["right_turned_by"]), Mh_R)])
        XLm, _, _ = map_poses(XL, [(e("L_kc"), Mh_L), (e("R_oe"), Mh_L), (e("L_in"), Mr_L), (e("L_ko"), Mr_L)])
        # straight descent into the hole: from the tube bottom insert_straight above the rack top to the release
        bot = np.array([(X @ rel_L @ np.array([0, 0, -TUBE_HALF, 1.0]))[2] for X in XLm])
        top_z = tz + geo["top"]
        ko = e("L_ko")
        k_s = ko
        while k_s > e("L_d0") and bot[k_s - 1] <= top_z + c["insert_straight"]:
            k_s -= 1
        # the hand turns from the demo's (mapped) orientation into the release one while the tube bottom comes down from
        # insert_upright_from to insert_upright_at above the rack top; from insert_straight above it the tube axis is
        # kept through the hole centre (the hand goes straight down)
        k_u = ko
        while k_u > e("L_d0") and bot[k_u - 1] <= top_z + c["insert_upright_from"]:
            k_u -= 1
        nb = int(c["insert_blend"])
        t_loc = rel_L[:3, 3]; a_loc_t = rel_L[:3, 2]
        for t in range(max(e("L_d0"), min(k_u, k_s - nb)), ko + 1):
            w = 1.0 if t >= k_s else max(0.0, (t - (k_s - nb)) / nb)
            wr = float(np.clip((top_z + c["insert_upright_from"] - bot[t]) / (c["insert_upright_from"] - c["insert_upright_at"]), 0.0, 1.0))
            Rt = Slerp([0, 1], Rotation.from_matrix([XLm[t, :3, :3], R_rel]))([wr]).as_matrix()[0]
            P = XLm[t, :3, 3].copy()
            a_t = Rt @ a_loc_t
            c_t = P + Rt @ t_loc                                  # tube centre for this TCP
            s_ = (hole_top[2] - c_t[2]) / a_t[2]
            pierce = c_t + s_ * a_t                               # where the axis crosses the rack top
            P_pv = P + np.r_[hole_top[:2] - pierce[:2], 0.0]
            P[:2] = (1 - w) * P[:2] + w * P_pv[:2]
            XLm[t] = rigid(Rt, P)
        # after the release the hand keeps off the standing tube: its motion along the closing axis is removed (some real
        # hands slide 2-4 cm sideways after opening, which the simulated fingers do not survive)
        Rt_ = R_rel.T
        for t in range(ko + 1, len(XLm)):
            dp = Rt_ @ (XLm[t, :3, 3] - P_rel)
            dp[1] = 0.0
            XLm[t, :3, 3] = P_rel + R_rel @ dp
        # ---- track
        tk = dict(mu=c["track_mu"], anchor_tol_rot_deg=c["anchor_tol_rot_deg"], tol_pos=c["track_tol_pos"],
                  tol_rot_deg=c["track_tol_rot_deg"], head_clip=c["head_clip"])
        trR = replay_arm(armR, QR, XRm, q0["right"], e("R_a0"), len(QR) - 1, anchors=(e("R_kc"), e("L_kc")), **tk)
        if not trR:
            return f"R_track_{trR.info['fail']}_{self._phase(ev, trR.info['step'], EVENTS_R)}"
        trL = replay_arm(armL, QL, XLm, q0["left"], e("L_a0"), len(QL) - 1, anchors=(e("L_kc"), e("L_ko")), **tk)
        if not trL:
            return f"L_track_{trL.info['fail']}_{self._phase(ev, trL.info['step'], EVENTS_L)}"
        gR = gripper_command(GR, e("R_cs"), e("R_kc"), e("R_ko"), g_start=g0["right"], ramp=(e("R_ms"), e("R_a0")))
        gL = gripper_command(GL, e("L_cs"), e("L_kc"), e("L_ko"), g_start=g0["left"], ramp=(e("L_ms"), e("L_a0")))
        gL[e("L_oe"):] = np.maximum(gL[e("L_oe"):], c["g_open_min"])
        params = {"demo": int(self.bank.ep[i]), "hole": int(hole), "release_turn_deg": round(dpsi, 2), "left_depth": round(dL, 4),
                  "release_bottom": round(b, 4), "grip_gap": round(gap, 4), "grip_left": round(hL, 4), "grip_right": round(hR, 4),
                  "release_dz": round(dz, 4), "release_tcp_z": round(float(P_rel[2] - tz), 4),
                  "demo_release_tcp_z": round(float(Xr_d[2, 3] - REAL_TZ), 4), "takeover_tilt_deg": round(tilt_h, 2),
                  "left_turn_deg": round(turnL, 2),
                  "release_roll_fix_deg": round(_ang(R_rel @ Xr_d[:3, :3].T @ rot_z(math.radians(dpsi)).T), 2),
                  "grasp_rot_err": round(g_err, 2), "grasp_tilt_try": g_tilt,
                  "straight_from": int(k_s), "time_scale": fac.round(3).tolist()}
        return {"i": i, "ev": ev, "QL": trL.Q, "QR": trR.Q, "gL": gL, "gR": gR, "track": {"left": trL.info, "right": trR.info},
                "params": params, "hole": hole, "hole_top": hole_top, "X_rel": X_rel, "tube_rel": X_rel @ rel_L,
                "Gs": Gs, "rel_R": rel_R, "rel_L": rel_L, "tube_u": u}

    # ---------------------------------------------------------------- corrections
    def _correction_kind(self):
        req = (getattr(self.env, "_sl_layout", None) or {}).get("correction_requested") if self.env is not None else None
        if req in ("none", "A", "B"):
            return req
        p = self.cfg["correction_p"]
        x = float(self.rng.uniform())
        return "A" if x < p["A"] else ("B" if x < p["A"] + p["B"] else "none")

    def _correction(self, act, ev, kind, u):
        """Detour of one arm at step k: the arm's pose moves by an offset over correction_blend steps before k (tracked
        with the demo's joints as prior), hovers there, then returns to the demo's joints at k; the other arm holds
        meanwhile. Returns (act, events shifted, info) or a failure reason."""
        c, rng = self.cfg, self.rng
        side, cols, gcol = ("right", slice(7, 13), 13) if kind == "A" else ("left", slice(0, 6), 6)
        arm = self.arm[side]
        Q = act[:, cols].astype(np.float64)
        if kind == "A":
            k = int(ev["R_a0"])
            n = np.array([-u[1], u[0], 0.0]); n /= np.linalg.norm(n)
            d = n * _u(rng, c["correction_offset"]["A"]) * (1 if rng.uniform() < 0.5 else -1)
        else:
            X = arm.fk_batch(Q[: int(ev["L_cs"]) + 1])
            dist = np.linalg.norm(X[:, :3, 3] - arm.fk(Q[int(ev["L_kc"])])[:3, 3], axis=1)
            w = np.where(dist >= c["correction_b_dist"])[0]
            if not len(w):
                return "corr_B_start"
            k = int(w[-1])
            d = np.array([0.0, 0.0, _u(rng, c["correction_offset"]["B"]) * (1 if rng.uniform() < 0.5 else -1)])
        nb = int(c["correction_blend"])
        a = max(1, k - nb)
        Xs = arm.fk_batch(Q[a:k + 1])
        w = smoothstep(np.linspace(0, 1, k + 1 - a))
        Xs[:, :3, 3] += w[:, None] * d[None]
        tr = track(arm, Xs, Q[a], Q_ref=Q[a:k + 1], Q_prior=Q[a:k + 1], mu=c["track_mu"], tol_pos=c["track_tol_pos"],
                   tol_rot_deg=c["track_tol_rot_deg"])
        if not tr:
            return f"corr_{kind}_ik"
        h = int(rng.integers(c["correction_hover"][0], c["correction_hover"][1] + 1))
        m = int(rng.integers(c["correction_move"][0], c["correction_move"][1] + 1))
        s_ = np.linspace(0, 1, m + 1)[1:]
        s_ = 10 * s_ ** 3 - 15 * s_ ** 4 + 6 * s_ ** 5
        back = tr.Q[-1] + s_[:, None] * (Q[k] - tr.Q[-1])
        ins = np.repeat(act[k:k + 1], h + m, 0)                      # the other arm and both grippers hold
        ins[:, cols] = np.concatenate([np.repeat(tr.Q[-1:], h, 0), back], 0)
        ins[-1, cols] = Q[k]
        new = act.copy()
        new[a:k + 1, cols] = tr.Q
        new = np.concatenate([new[:k + 1], ins, new[k + 1:]], 0)
        new[k + h + m, cols] = Q[k]                                   # back on the demo, continue with k + 1
        ev2 = {n_: (v + h + m if v > k else v) for n_, v in ev.items()}
        return new, ev2, {"kind": kind, "step": k, "offset_m": np.round(d, 4).tolist(), "hover": h, "move": m}

    @staticmethod
    def _phase(ev, k, names):
        last = "start"
        for n in names:
            if ev[n] <= k:
                last = n
        return last

    # ---------------------------------------------------------------- both arms
    def _assemble(self, r, T_rack, q0, g0):
        c = self.cfg
        ev = r["ev"]
        T = max(len(r["QL"]), len(r["QR"]))

        def pad(x):
            return np.concatenate([x, np.repeat(x[-1:], T - len(x), 0)], 0)

        act = np.zeros((T, 14))
        act[:, 0:6], act[:, 6], act[:, 7:13], act[:, 13] = pad(r["QL"]), pad(r["gL"]), pad(r["QR"]), pad(r["gR"])
        settle = int(ev["L_oe"]) + int(self.rng.integers(c["settle_after_open"][0], c["settle_after_open"][1] + 1))
        if T < settle + 1:     # the cleaned demos may end a few steps after the opening: hold (acceptance needs 8 still steps)
            act = np.concatenate([act, np.repeat(act[-1:], settle + 1 - T, 0)], 0)
            T = len(act)
        kind = self._correction_kind()
        corr = None
        if kind != "none":
            got = self._correction(act, ev, kind, r["tube_u"])
            if isinstance(got, str):
                corr, kind = {"failed": got}, "none"
            else:
                act, ev, corr = got
                T = len(act)
        e = lambda n: int(ev[n])  # noqa: E731
        B = {"right": {"idle": (0, e("R_ms")), "approach": (e("R_ms"), e("R_a0")), "descend": (e("R_a0"), e("R_cs")),
                       "close": (e("R_cs"), e("R_kc")), "lift": (e("R_kc"), e("R_l5")), "upright": (e("R_l5"), e("R_up")),
                       "present": (e("R_up"), e("L_kc")), "hold_both": (e("L_kc"), e("R_ko")), "open": (e("R_ko"), e("R_oe")),
                       "withdraw": (e("R_oe"), e("R_w5")), "park": (e("R_w5"), T)},
             "left": {"idle": (0, e("L_ms")), "wait": (e("L_ms"), e("L_a0")), "approach_handover": (e("L_a0"), e("L_cs")),
                      "close": (e("L_cs"), e("L_kc")), "hold": (e("L_kc"), e("L_d0")), "transfer": (e("L_d0"), e("L_in")),
                      "insert": (e("L_in"), e("L_ko")), "open": (e("L_ko"), e("L_oe")), "settle": (e("L_oe"), T)}}
        win = (e("L_a0"), e("R_w5"))
        cols = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]
        act, idx = cap_joint_steps(act, cols, c["max_step"])
        T2 = len(act)

        def rm(s):
            return 0 if s <= 0 else (T2 if s >= T else int(idx[s - 1]) + 1)

        B = {s: {n: [rm(a), rm(b)] for n, (a, b) in bb.items()} for s, bb in B.items()}
        win = [rm(win[0]), rm(win[1])]
        if not (c["total"][0] <= T2 <= c["total"][1]):
            return None, "total_len"
        act = act.astype(np.float32)
        prev = np.concatenate([q0["left"], [g0["left"]], q0["right"], [g0["right"]]])
        steps = np.abs(np.diff(np.concatenate([prev[None], act], 0), axis=0))
        p = r["params"]
        meta = {"T": T2, "bounds": B, "handover_window": win, "planner": "demo_replay", "style": "demo_replay",
                "start_mode": "zero", "demo": p["demo"], "params": p, "track": r["track"], "hole": int(r["hole"]),
                "hole_world": r["hole_top"].tolist(), "correction": kind, "correction_info": corr, "release_tcp": r["X_rel"][:3, 3].tolist(),
                "release_tube": r["tube_rel"].tolist(), "rel_right": r["rel_R"].tolist(), "rel_left": r["rel_L"].tolist(),
                "grasp_tcp": r["Gs"][:3, 3].tolist(), "grip_gap": p["grip_gap"],
                "layout": getattr(self.env, "_sl_layout", {}) if self.env is not None else {},
                "max_planned_step": float(steps[:, cols].max())}
        if c["clearance"]:
            # every third step first (cheap rejection), then every step
            sub = dict(meta, bounds={s: {n: [-(-a // 3), -(-b // 3)] for n, (a, b) in bb.items()} for s, bb in B.items()},
                       handover_window=[-(-win[0] // 3), -(-win[1] // 3)])
            mg = c["clearance_plan_margin"]
            fast = self.check_sl_clearance(act[::3], sub, T_rack, margin=mg)
            if fast["fail"]:
                return None, "clear_" + "+".join(fast["fail"])
            cl = self.check_sl_clearance(act, meta, T_rack, margin=mg)
            meta["clearance"] = cl
            if cl["fail"]:
                return None, "clear_" + "+".join(cl["fail"])
        return act, meta
