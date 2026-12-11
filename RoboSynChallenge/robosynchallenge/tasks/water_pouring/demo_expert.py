# ----------------------------------------------------------------------------
# water_pouring expert that replays the real demos (2026-11-13; robosynchallenge.tasks.common.demo_replay).
# ----------------------------------------------------------------------------
"""water_pouring expert replaying a real demo through the simulated layout.

Per episode both arms replay one real demo picked near the layout (the cup's and the bottle's grasp points; the pour
couples the two hands, so they come from the same demo and share its timing). Each hand follows its demo's hand
trajectory mapped into the layout with rigid maps that are exact at key steps and blended along the demo's path in
between (demo_replay.map_poses):
  - zero start -> 6 cm before the grasp: the demo's joint motion with blended joint offsets;
  - grasp: the demo's grasp orientation turned about the vertical by the change of the object's bearing from the arm
    base, at the simulated object: its axis grasp_offset behind the TCP along the horizontal approach (the same rule
    is used to place the real objects), the TCP at the demo's grasp height above the table, for the bottle kept
    inside its grip band;
  - pour (from the bottle passing 45 deg until it is back below 45 deg): both hands take the right grasp map, so the
    two hands keep the demo's relative pose, and each takes a tool-frame offset that carries its real object's
    mouth (the real cup modelled by the simulated cup, the real bottle by the Ganten bottle of the library, both
    standing where the grasp rule puts them) onto the simulated object's mouth: the simulated bottle mouth then
    meets the simulated cup mouth as the real ones did (pour_anchor "demo": the real pours hold the mouth 2.5-4.9 cm
    short of the cup centre along the pour direction; only the expected executed drift is taken off by shifting the
    bottle hand). pour_anchor "centre": where the mouth would be more than mouth_xy_max off the cup mouth
    horizontally or outside mouth_z above it, the bottle is taken as grasped lower, then the bottle hand is shifted;
  - set-down: the object's displacement from its pick point and its turn about the vertical as in the demo, upright,
    bottom release_gap above the table;
  - after the release: the demo's opening, withdrawal and retreat relative to the simulated release.
All six joints track the mapped poses seeded with the demo's joint velocity (demo_replay.replay_arm). Timing (each
phase x demo_time_scale), the gripper profile and the order of the hands come from the demo. The planned episode is
checked for the pour geometry, joint margins and the per-step clearance (grid9_clearance) before it is executed.
"""

from __future__ import annotations

import math
import os

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from robosynchallenge.tasks.common.demo_replay import (DemoBank, SerialArm, cap_joint_steps, gripper_command, map_poses,
                                                       replay_arm, rigid, rot_z, solve_anchor, warp_demo)

from .grid9_scene import geometry

__all__ = ["DEMO_DEFAULTS", "WaterDemoExpert", "pour_frame"]

ARM_EV = ("ms", "a0", "cs", "kc", "lf", "dn", "ko", "oe", "up", "end")

DEMO_DEFAULTS = {
    "demo_bank": "demos/water_pouring_clean59.npz",   # relative to this package
    "demo_k": 4,                  # the first demo: drawn among the k nearest
    "demo_scale": 0.05,           # then all demos in a random order favouring near ones (weight exp(-d / scale))
    "demo_use_penalty": 1.0,      # down-weights demos already used often by this process
    # demos whose real arms came closer than demo_gap_min (bank meta real_arm_gap_cm) are tried later: their pour is
    # replayed with the demo's relative hand pose, so they mostly fail the arm-arm clearance (saves planning time)
    "demo_gap_min": 0.05, "demo_gap_penalty": 3.0,
    "demo_force": None,           # real episode index: replay only this demo (comparison runs)
    # real episodes never replayed: their cup release drags the cup in sim (3: 0 of 4 executions saved, 7: 0 of 2,
    # both moved the cup 12-126 mm at the release)
    "demo_exclude": [3, 7],
    "demo_tries": 12,             # demos tried per planning attempt
    "demo_time_scale": [0.9, 1.1],
    "max_step": 0.055,
    "table_z": 0.825,
    "real_table_z": 0.82,         # table height of the real demos in the simulator's robot frame (camgeo)
    # object axis this far behind the TCP along the horizontal approach (sim and real; the previous grid9 expert's values)
    "grasp_offset": {"left": 0.005, "right": 0.005},
    "cup_grasp_h": [0.03, 0.055],   # TCP above the table at the cup grasp
    "grip_margin": 0.005,         # bottle grasp height kept this far inside the bottle's grip band
    "real_bottle": "ganten",      # library bottle that stands for the real one
    "yaw_follow": 1.0,            # grasp heading turned by this fraction of the object's bearing change
    "track_tol_pos": 0.004, "track_tol_rot_deg": 5.0, "track_max_dq": 0.3,
    "track_mu": [2e-5, 2e-5, 2e-5, 1e-4, 1e-4, 1e-4],
    "track_mu_retry": [[2e-5, 2e-5, 2e-5, 1e-3, 1e-3, 1e-3], [1e-4, 1e-4, 1e-4, 1e-2, 1e-2, 1e-2]],
    "anchor_tol_rot_deg": 5.0,
    "anchor_margin": 0.10,        # rad to the joint limits preferred at a grasp / release
    "grasp_tol_rot_deg": 2.0,
    "grasp_tilts": [0, 4, -4, 8, -8],       # deg about the closing axis tried when a grasp is out of reach
    "release_yaws": [0, 6, -6, 12, -12],    # deg about the vertical tried when a release is out of reach
    "cart_from": 0.06,            # m: pose tracking from this far before the grasp on
    "head_clip": 0.005,
    "release_gap": [0.0, 0.0015],  # m: object bottom above the table at the release (a 4 mm drop pushed the light cup 8-10 mm)
    "pour_anchor_deg": 85.0,
    # where the bottle mouth goes relative to the cup mouth while pouring (mean over the steps tilted >= pour_anchor_deg):
    #   "demo": the demo's own offset (the real pours, no water at the evaluation: the mouth 2.5-4.9 cm short of the cup
    #           centre along the pour direction, p10-p90), less the expected executed drift pour_exec_drift;
    #   "centre": pulled to within mouth_xy_max of the cup centre and mouth_z above it (grasp lowering, then the bottle
    #           hand shifted)
    "pour_anchor": "demo",
    "pour_exec_drift": [0.001, 0.008, -0.005],   # m (along the pour direction, lateral, up): executed - planned mouth offset
                                                 # (bottle turning in the hand; 10 executions of the unanchored replay)
    # "demo": mouth targets tried first so that the cap end shows in the left wrist view (the real demos where it shows
    # pour with the mouth 1.3-4.6 cm above the rim, median 3.0, about 0.5 cm inside it): the mean mouth height above
    # the cup mouth lowered to dz (never raised) and the mouth moved along the pour direction to at least along_min
    # (never away from the cup), both inside the real p10-p90 (3.4-7.9 cm; -4.9..-2.5 cm); a target is used when the
    # planned cap end is in the view (margin cap_view_margin_px) for cap_view_steps consecutive pour steps and every
    # other check passes, else the demo's own offset is planned as usual
    "cap_view_targets": [{"name": "low", "dz": 0.034, "along_min": -0.033}, {"name": "mid", "dz": 0.045, "along_min": -0.038}],
    "cap_view_margin_px": 20, "cap_view_steps": 10,
    # planned bottle vs cup in the pour window required for a cap-view target, by bottle (default: the pour tier): the
    # executed distance differs from the plan by up to about 5 mm, and the square bottle's corners and the squat
    # bottle's wide shoulder come nearest the rim when the mouth is lowered
    "cap_view_bc_min": {"square": 0.010, "squat": 0.010},
    # planned bottle vs cup in the pour window required where the demo's own offset is planned (no cap-view target):
    # those pours gain nothing by passing closer than the 0.5 cm tier plus the usual 5 mm for the executed drift
    "demo_bc_min": 0.010,
    "cap_end": 0.005,             # m beyond the mouth centre along the bottle axis: the cap end's centre
    "grasp_lower_max": 0.04,      # m ("centre"): the bottle may be grasped this much lower than the demo's height (grip band)
    "mouth_xy_max": 0.010,        # m ("centre"): mean bottle mouth vs cup mouth centre, horizontal, while pouring (cup mouth
                                  # r 3.8 cm; executed, the bottle turning in the hand adds about 2 cm)
    "mouth_z": [0.055, 0.10],     # m ("centre"): mean bottle mouth height above the cup mouth while pouring (real 3-8 cm)
    "pour_check": {"angle_deg": 87.0, "mouth_xy_m": 0.015, "steps": 12},   # planned pour ("centre"), margin over the acceptance
    # planned pour ("demo"): per step tilt, mouth above the cup mouth, horizontal distance, along the pour direction (+ =
    # past the cup centre) and lateral, each with a margin over the acceptance
    "pour_check_demo": {"angle_deg": 87.0, "mouth_xy_m": 0.055, "along_max_m": 0.005, "lateral_m": 0.025, "steps": 12},
    "pour_window_pad": 10, "pour_window_d": 0.22,   # steps around the > 45 deg stretch; m between the two TCPs
    "cup_tilt_max": 20.0,         # deg, planned cup tilt during the pour (real demos: <= 19.4 at the deepest tilt)
    "g_open_min": 0.75,           # gripper command after the opening (end check: > 65 mm)
    "g_pre_min": 0.95,            # gripper command before the close (the open fingers pass the object with some room)
    "lift_tier_dz": 0.04,         # m above the grasp height: the lift phase (near tier) ends there
    "end_hold": 14,               # steps held at the end (stable check >= 10)
    "release_back": 0.04, "release_back_up": 0.005,   # m: after the opening, back along the tool axis (and up)
    "release_clear_r": 0.06, "release_clear_up": 0.04,   # m: TCP clear of a released object (fingers >= 3 cm)
    "withdraw_r": 0.08,           # m: at the end the TCP at least this far beyond the released object's radius (horizontal)
    "withdraw_up": 0.03,          # m: ... and this much higher than where the demo ends
    "cup_first_margin": 5,        # demo steps: cup lifted at least this much earlier -> the cup-first check applies
    "plan_limit_margin": 0.01,    # rad to the joint limits from the final approach to the release (real j5 to 1.29)
    "total": [300, 960],
    "clearance": True,
}


def _hdir(v):
    h = np.array([v[0], v[1], 0.0])
    n = np.linalg.norm(h)
    return h / n if n > 1e-9 else np.array([1.0, 0.0, 0.0])


CAM_W, CAM_H = 640, 480
# left wrist camera on left_link6 as fitted to the real views (work/wrist_cam_fit; the grid9 sensor's mount), camera
# axes OpenGL (x right, y up, looking along -z); the TCP is link6 turned half about z, 0.143 m out
LEFT_CAM_MOUNT = {"pos": [-0.0758, 0.0097, 0.0339], "quat_wxyz": [0.11256, 0.68549, -0.70524, -0.14167],
                  "intrinsics": [603.117, 602.419, 326.727, 251.934]}
TCP_IN_LINK6 = np.array([[-1.0, 0, 0, 0], [0, -1.0, 0, 0], [0, 0, 1.0, 0.143], [0, 0, 0, 1.0]])


def pour_frame(d, axis):
    """Mouth offsets d (n x 3, bottle mouth - cup mouth) split along the pour direction (the bottle axis, horizontal,
    bottom -> mouth; + = past the cup centre) and laterally (to its left)."""
    d, axis = np.atleast_2d(d), np.atleast_2d(axis)
    h = axis[:, :2] / np.maximum(np.linalg.norm(axis[:, :2], axis=1, keepdims=True), 1e-9)
    return (d[:, :2] * h).sum(1), d[:, 1] * h[:, 0] - d[:, 0] * h[:, 1]


def _yaw_of(R):
    """Turn about the vertical of a rotation that is close to a pure yaw (the tool x axis' heading change)."""
    x = R[:, 0]
    return math.atan2(x[1], x[0]) if abs(x[2]) < 0.9 else math.atan2(-R[0, 1], R[1, 1])


def _trans(d):
    T = np.eye(4)
    T[:3, 3] = d
    return T


def _u(rng, a, b):
    return float(rng.uniform(a, b))


class WaterDemoExpert:
    def __init__(self, env, rng, cfg=None):
        self.env, self.rng = env, rng
        self.cfg = {**DEMO_DEFAULTS, **(cfg or {})}
        r = env.robot
        self.ids = {s: r.get_joint_ids(f"{s}_arm", remove_mimic=True) for s in ("left", "right")}
        self.dev = env.device
        from robosynchallenge.tasks.click_bell.arm_clearance import ROBOT_ORIGIN, default_urdf

        p = self.cfg["demo_bank"]
        self.bank = DemoBank(p if os.path.isabs(p) else os.path.join(os.path.dirname(os.path.abspath(__file__)), p))
        urdf = default_urdf()
        self.arm = {}
        for s in ("left", "right"):
            lim = r.body_data.qpos_limits[0, self.ids[s]].cpu().numpy().astype(np.float64)
            a = SerialArm(urdf, f"{s}_link6", base=rigid(np.eye(3), ROBOT_ORIGIN), limits=lim)
            self.arm[s] = a.calibrate(lambda q, s=s: self.fk(s, q))
        self.demo_feat = self._demo_features()
        self._demo_uses = np.zeros(len(self.bank))
        self.last_fails = []
        gaps = self.bank.meta.get("real_arm_gap_cm", {})
        self.demo_gap = np.array([gaps.get(str(int(e)), 99.0) / 100 for e in self.bank.ep])

    # ---------------------------------------------------------------- kinematics (simulator)
    def fk(self, side, q):
        qt = torch.as_tensor(np.asarray(q, dtype=np.float32), device=self.dev)[None]
        return self.env.robot.compute_fk(qpos=qt, name=f"{side}_arm", to_matrix=True)[0].cpu().numpy()

    # ---------------------------------------------------------------- real objects of the demos
    def _axis_xy(self, X, side):
        """Object axis (xy) of a grasp TCP pose by the grasp rule."""
        return X[:2, 3] - self.cfg["grasp_offset"][side] * _hdir(X[:3, 2])[:2]

    def _demo_features(self):
        F = []
        for i in range(len(self.bank)):
            d = self.bank.demo(i)
            ev = d["ev"]
            XL = self.arm["left"].fk(d["q"][ev["L_kc"], :6])
            XR = self.arm["right"].fk(d["q"][ev["R_kc"], 6:])
            F.append([*self._axis_xy(XL, "left"), *self._axis_xy(XR, "right")])
        return np.array(F)

    # ---------------------------------------------------------------- layout
    def _scene(self):
        env, g = self.env, geometry(self.env)
        S = {"g": g, "bottle_id": getattr(env, "_water_geometry_key", None)}
        for uid in ("cup", "bottle"):
            T = env.sim.get_rigid_object(uid).get_local_pose(to_matrix=True)[0].cpu().numpy().astype(np.float64)
            v = g[uid]["vertices"] @ T[:3, :3].T + T[:3, 3]
            c = np.array([(v[:, 0].min() + v[:, 0].max()) / 2, (v[:, 1].min() + v[:, 1].max()) / 2, v[:, 2].min()])
            mouth = T[:3, :3] @ g[uid]["mouth"] + T[:3, 3]
            S[uid] = {"T": T, "c": c, "mouth": mouth, "mouth_rel": mouth - c, "bottom": float(v[:, 2].min())}
        # the real objects: the real cup = the simulated cup, the real bottle = the library bottle real_bottle
        ent = next((b for b in getattr(env, "_water_bottle_entries", []) if b["id"] == self.cfg["real_bottle"]), None)
        S["real_mouth_rel"] = {"cup": S["cup"]["mouth_rel"],
                               "bottle": np.array(ent["mouth"]["center_m"], dtype=np.float64) if ent else S["bottle"]["mouth_rel"]}
        grip = g["bottle"].get("grip", {}).get("z_range_m")
        m = self.cfg["grip_margin"]
        S["bottle_h"] = (grip[0] + m, grip[1] - m) if grip else (0.07, 0.12)
        S["cup_h"] = tuple(self.cfg["cup_grasp_h"])
        for uid in ("cup", "bottle"):
            v = g[uid]["vertices"]
            S[uid + "_r"] = float(max(v[:, 0].max() - v[:, 0].min(), v[:, 1].max() - v[:, 1].min()) / 2)
            S[uid + "_height"] = float(v[:, 2].max() - v[:, 2].min())
        return S

    # ---------------------------------------------------------------- planning
    def plan(self):
        c, env = self.cfg, self.env
        S = self._scene()
        q_all = env.robot.get_qpos()[0].cpu().numpy().astype(np.float64)
        q0 = {s: q_all[self.ids[s]].copy() for s in ("left", "right")}
        d = (np.hypot(*(self.demo_feat[:, 0:2] - S["cup"]["c"][:2]).T)
             + np.hypot(*(self.demo_feat[:, 2:4] - S["bottle"]["c"][:2]).T))
        order = self._weighted_order(d)
        excl = set(int(e) for e in (c.get("demo_exclude") or []))
        order = [i for i in order if int(self.bank.ep[i]) not in excl]
        if c.get("demo_force") is not None:
            hit = [int(i) for i in np.where(self.bank.ep == int(c["demo_force"]))[0]]
            if not hit:
                return None, {"fail": "demo_force_not_in_bank"}
            order = hit * 3
        fails, why = [], None
        self._lcam = self._left_cam(q0["left"])
        # pour_anchor "demo": each demo is planned with its own mouth offset first; once that plan passes, the same demo is
        # replanned with the mouth targets that bring the cap end into the left wrist view (cap_view_targets, in order),
        # and the first that passes is used, else the demo's own plan (the targets cost at most two more replays a plan)
        targets = list(c["cap_view_targets"]) if c["pour_anchor"] != "centre" and c.get("cap_view_targets") else []
        for i in order[: int(c["demo_tries"])]:
            r = self._replay(i, S, q0)
            if isinstance(r, str):
                res = r
            else:
                act, meta = self._assemble(r, S, q0)
                res = meta if act is None else None
            if res is not None:
                fails.append(f"{res}#d{self.bank.ep[i]}")
                why = res
                continue
            tried = []
            for tg in targets:
                r2 = self._replay(i, S, q0, target=tg)
                if isinstance(r2, str):
                    tried.append(f"{tg['name']}:{r2}"); continue
                act2, meta2 = self._assemble(r2, S, q0, need_cap_view=True)
                if act2 is None:
                    tried.append(f"{tg['name']}:{meta2}"); continue
                act, meta = act2, meta2
                break
            self._demo_uses[i] += 1
            meta["left_cap"]["target_fails"] = tried
            meta["demo_fails"] = fails[-40:]
            self.last_fails = fails
            return act, meta
        self.last_fails = fails
        return None, {"fail": why or "no_demo", "demo_fails": fails[-40:], "arm_gaps": getattr(self, "_gaps", [])[-40:]}

    def _left_cam(self, q_left):
        """Left wrist camera relative to the left TCP (OpenCV axes) and its intrinsics: the episode's camera as
        randomised at the reset, else the fitted mount on left_link6 (work/wrist_cam_fit)."""
        try:
            cam = self.env.sim.get_sensor("cam_left_wrist")
            T = cam.get_arena_pose(to_matrix=True)[0].cpu().numpy().astype(np.float64).copy()
            T[:3, 1:3] *= -1
            K = cam.get_intrinsics()[0].cpu().numpy().astype(np.float64)
            return np.linalg.inv(self.fk("left", q_left)) @ T, K
        except Exception:
            m = LEFT_CAM_MOUNT
            w, x, y, z = m["quat_wxyz"]
            Tl = rigid(Rotation.from_quat([x, y, z, w]).as_matrix() @ np.diag([1.0, -1.0, -1.0]), np.array(m["pos"]))
            fx, fy, cx, cy = m["intrinsics"]
            return np.linalg.inv(TCP_IN_LINK6) @ Tl, np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])

    def _cap_view(self, XL, cap, sel):
        """Cap-end centre in the left wrist image at the steps sel: (u, v, in view) per step."""
        Tc, K = self._lcam
        out = []
        for k in np.where(sel)[0]:
            T = XL[k] @ Tc
            p = (cap[k] - T[:3, 3]) @ T[:3, :3]
            if p[2] <= 1e-6:
                out.append((np.nan, np.nan, False)); continue
            u, v = (K @ p)[:2] / p[2]
            m = self.cfg["cap_view_margin_px"]
            out.append((float(u), float(v), bool(m <= u <= CAM_W - 1 - m and m <= v <= CAM_H - 1 - m)))
        return out

    def _weighted_order(self, d):
        c = self.cfg
        g = -np.log(-np.log(self.rng.uniform(1e-12, 1.0, len(d))))
        logit = -np.asarray(d) / c["demo_scale"]
        if c.get("demo_gap_min"):
            logit = logit - c["demo_gap_penalty"] * (getattr(self, "demo_gap", np.full(len(d), 99.0)) < c["demo_gap_min"])
        u = self._demo_uses
        if c["demo_use_penalty"] and u.sum() > 0:
            logit = logit - c["demo_use_penalty"] * np.log1p(u / max(u.mean(), 1e-9))
        first = int(self.rng.choice(np.argsort(-logit)[: int(c["demo_k"])]))
        order = [int(i) for i in np.argsort(-(logit + g))]
        return [first] + [i for i in order if i != first]

    def _anchor(self, arm, T, prior, alts, tol_rot, about):
        """solve_anchor for T or T turned by the angles alts (deg) about the axis about(T) through the TCP: the first
        whose joints keep anchor_margin to the limits, else the one with the largest margin."""
        c = self.cfg
        best = None
        for a in alts:
            Tt = T if not a else rigid(Rotation.from_rotvec(math.radians(a) * about(T)).as_matrix() @ T[:3, :3], T[:3, 3])
            r = solve_anchor(arm, Tt, prior, mu=c["track_mu"], tol_pos=c["track_tol_pos"], tol_rot_deg=tol_rot)
            if r is None:
                continue
            m = float(np.min(np.minimum(r[0] - arm.lim[:, 0], arm.lim[:, 1] - r[0])))
            if m >= c["anchor_margin"]:
                return (*r, a)
            if best is None or m > best[0]:
                best = (m, (*r, a))
        return None if best is None else best[1]

    def _grasp(self, side, X, Q, kc, S, h_override=None):
        """Simulated grasp of one hand: (achieved pose, joints, grasp height, info) or a failure string."""
        c, arm = self.cfg, self.arm[side]
        uid = "cup" if side == "left" else "bottle"
        P = "L" if side == "left" else "R"
        Xg = X[kc]
        cd = self._axis_xy(Xg, side)
        cs = S[uid]["c"][:2]
        base = arm.base[:2, 3] + (np.array([0.233, 0.30]) if side == "left" else np.array([0.233, -0.30]))
        turn = c["yaw_follow"] * (math.atan2(*(cs - base)[::-1]) - math.atan2(*(cd - base)[::-1]))
        R = rot_z(turn) @ Xg[:3, :3]
        h_demo = Xg[2, 3] - c["real_table_z"]
        lo, hi = S["cup_h"] if side == "left" else S["bottle_h"]
        h = float(np.clip(h_demo if h_override is None else h_override, lo, hi))
        p = np.r_[cs + c["grasp_offset"][side] * _hdir(R[:, 2])[:2], S[uid]["bottom"] + h]
        anc = self._anchor(arm, rigid(R, p), Q[kc], c["grasp_tilts"], c["grasp_tol_rot_deg"], lambda T: T[:3, 1])
        if anc is None:
            return f"{P}_ik_grasp"
        q, G = anc[0], anc[1]
        return G, q, h, {"turn_deg": round(math.degrees(turn), 2), "h_demo": round(float(h_demo), 4), "h": round(h, 4),
                         "grasp_tilt": anc[4], "grasp_rot_err": round(anc[3], 2)}

    def _release(self, side, X, Q, kc, ko, G, qg, S):
        """Simulated release: the object moved from its pick point and turned about the vertical as in the demo, upright,
        its bottom release_gap above the table. Returns (achieved pose, joints, info) or a failure string."""
        c, arm = self.cfg, self.arm[side]
        uid = "cup" if side == "left" else "bottle"
        P = "L" if side == "left" else "R"
        Rd = X[ko][:3, :3] @ X[kc][:3, :3].T
        psi = _yaw_of(Rd)
        Mg_yaw = _yaw_of(G[:3, :3] @ X[kc][:3, :3].T)
        move = self._axis_xy(X[ko], side) - self._axis_xy(X[kc], side)
        move = rot_z(Mg_yaw)[:2, :2] @ move
        c_new = S[uid]["c"][:2] + move
        R = rot_z(psi) @ G[:3, :3]
        off = rot_z(psi)[:2, :2] @ (G[:2, 3] - S[uid]["c"][:2])
        gap = _u(self.rng, *c["release_gap"])
        p = np.r_[c_new + off, G[2, 3] + gap]
        anc = self._anchor(arm, rigid(R, p), Q[ko] + (qg - Q[kc]), c["release_yaws"], 1.0, lambda T: np.array([0.0, 0.0, 1.0]))
        if anc is None:
            return f"{P}_ik_release"
        return anc[1], anc[0], {"move_cm": round(100 * float(np.linalg.norm(move)), 2), "turn_deg": round(math.degrees(psi), 2),
                                "gap": round(gap, 4), "release_yaw_try": anc[4]}, c_new

    def _replay(self, i, S, q0, target=None):
        c = self.cfg
        d, _, fac = warp_demo(self.bank.demo(i), self.rng, c["demo_time_scale"])
        ev = d["ev"]
        Qs = {"left": d["q"][:, :6], "right": d["q"][:, 6:]}
        Gr = {"left": d["g"][:, 0], "right": d["g"][:, 1]}
        X = {s: self.arm[s].fk_batch(Qs[s]) for s in Qs}
        e = {s: {n: ev[f"{'L' if s == 'left' else 'R'}_{n}"] for n in ARM_EV} for s in Qs}
        ps, pp, pe = ev["ps"], ev["pp"], ev["pe"]
        gr = {}
        for s in ("left", "right"):
            r = self._grasp(s, X[s], Qs[s], e[s]["kc"], S)
            if isinstance(r, str):
                return r
            gr[s] = r
        T_len = len(Qs["left"])
        bax = np.einsum("tij,j->ti", X["right"][:, :3, :3], X["right"][e["right"]["kc"], :3, :3].T @ np.array([0.0, 0.0, 1.0]))
        btl = np.degrees(np.arccos(np.clip(bax[:, 2], -1, 1)))
        Wp = [k for k in range(ps, pe + 1) if btl[k] >= c["pour_anchor_deg"]] or [pp]
        centre = c["pour_anchor"] == "centre"
        h_low = 0.0
        for _round in range(2 if centre else 1):
            Mg = {s: gr[s][0] @ np.linalg.inv(X[s][e[s]["kc"]]) for s in Qs}
            # pour: the right grasp map for both hands, plus tool-frame offsets real mouth -> simulated mouth
            Mp = Mg["right"]
            Pm, tool_off, ms = {}, {}, {}
            for s, uid in (("left", "cup"), ("right", "bottle")):
                Xk = X[s][e[s]["kc"]]
                cd = self._axis_xy(Xk, s)
                real_mouth = np.r_[cd, c["real_table_z"]] + S["real_mouth_rel"][uid]
                mr = (np.linalg.inv(Xk) @ np.r_[real_mouth, 1.0])[:3]
                if s == "right":   # the real bottle taken as held h_low lower too: its mouth further out along its axis
                    mr = mr + h_low * (Xk[:3, :3].T @ np.array([0.0, 0.0, 1.0]))
                ms[s] = (np.linalg.inv(gr[s][0]) @ np.r_[S[uid]["mouth"], 1.0])[:3]
                tool_off[s] = mr - ms[s]
                Pm[s] = np.einsum("ij,tjk,kl,tlm->tim", Mp, X[s], _trans(tool_off[s]), np.linalg.inv(X[s]))
            # the bottle mouth relative to the cup mouth: mean offset over the steps the bottle is tilted >=
            # pour_anchor_deg (as mapped, it is the demo's own offset of the real mouths, turned into the layout)
            dms = np.array([(Pm["right"][k] @ X["right"][k] @ np.r_[ms["right"], 1.0])[:3]
                            - (Pm["left"][k] @ X["left"][k] @ np.r_[ms["left"], 1.0])[:3] for k in Wp])
            dm = dms.mean(0)
            if not centre or _round or float(np.linalg.norm(dm[:2])) <= c["mouth_xy_max"]:
                break
            # first by taking the bottle as grasped lower, in the real demo and in sim alike (the mouth moves out along
            # the bottle axis while the hands keep the demo's relative pose), within the bottle's grip band; the rest
            # by shifting the bottle hand
            axp = Pm["right"][pp][:3, :3] @ bax[pp]
            a2 = float(axp[:2] @ axp[:2])
            if a2 < 0.05:
                break
            h_low = float(np.clip(-(dm[:2] @ axp[:2]) / a2, 0.0, c["grasp_lower_max"]))
            if h_low < 0.003:
                break
            r = self._grasp("right", X["right"], Qs["right"], e["right"]["kc"], S, h_override=gr["right"][2] - h_low)
            if isinstance(r, str):
                return r
            h_low = gr["right"][2] - r[2]
            gr["right"] = r
        shift = np.zeros(3)
        axw = np.mean([Pm["right"][k][:3, :3] @ bax[k] for k in Wp], 0)
        a_d, l_d = pour_frame(dm, axw)
        mouth_demo = [round(float(a_d[0]), 4), round(float(l_d[0]), 4), round(float(dm[2]), 4)]
        if centre:
            nxy = float(np.linalg.norm(dm[:2]))
            if nxy > c["mouth_xy_max"]:
                shift[:2] = dm[:2] * (c["mouth_xy_max"] / nxy - 1.0)
            zlo, zhi = c["mouth_z"]
            shift[2] = min(max(dm[2], zlo), zhi) - dm[2]
        else:
            # keep the demo's offset; only take off the drift expected in execution, in the frame of the pour direction
            # (the mapped bottle axis, horizontal, bottom -> mouth)
            ph = _hdir(axw)
            lat = np.array([-ph[1], ph[0], 0.0])
            a_, l_, z_ = c["pour_exec_drift"]
            shift = -(a_ * ph + l_ * lat + np.array([0.0, 0.0, z_]))
            if target is not None:
                # towards the cap-in-view pose of the real pours: lower the mouth, move it along towards the cup
                shift += min(0.0, target["dz"] - float(dm[2])) * np.array([0.0, 0.0, 1.0])
                shift += max(0.0, target["along_min"] - float(a_d[0])) * ph
        if np.any(shift):
            Pm["right"] = np.einsum("ij,tjk->tik", _trans(shift), Pm["right"])
        rel = {}
        for s in Qs:
            r = self._release(s, X[s], Qs[s], e[s]["kc"], e[s]["ko"], gr[s][0], gr[s][1], S)
            if isinstance(r, str):
                return r
            rel[s] = r
        out = {}
        for s in ("left", "right"):
            P = "L" if s == "left" else "R"
            kc, ko = e[s]["kc"], e[s]["ko"]
            Mr = rel[s][0] @ np.linalg.inv(X[s][ko])
            Xs, _, _ = map_poses(X[s], [(kc, Mg[s]), (ps, Pm[s]), (pe, Pm[s]), (ko, Mr)])
            Xs[kc] = gr[s][0]
            Xs[ko] = rel[s][0]
            a = self._cart_start(X[s], e[s]["cs"], kc)
            b = min(e[s]["up"], T_len - 1)
            for mu in [c["track_mu"]] + list(c["track_mu_retry"]):
                # near the wrist singularity a branch flip shows as a joint jump: retry with a stiffer joint prior
                tr = replay_arm(self.arm[s], Qs[s], Xs, q0[s], a, b, anchors=(kc, ps, pe, ko), mu=mu,
                                anchor_tol_rot_deg=c["anchor_tol_rot_deg"], tol_pos=c["track_tol_pos"],
                                tol_rot_deg=c["track_tol_rot_deg"], head_clip=c["head_clip"], max_dq=c["track_max_dq"])
                if tr or tr.info.get("fail") not in ("jump", "ik"):
                    break
            if not tr:
                return f"{P}_track_{tr.info['fail']}_{self._phase_name(e[s], ps, pe, tr.info['step'])}"
            if c["plan_limit_margin"] is not None:
                x = tr.Q[e[s]["a0"]:ko]
                if len(x) and np.minimum(x - self.arm[s].lim[:, 0], self.arm[s].lim[:, 1] - x).min() < c["plan_limit_margin"]:
                    return f"{P}_plan_limits"
            g = gripper_command(Gr[s], e[s]["cs"], kc, ko, g_start=1.0, ramp=(e[s]["ms"], e[s]["a0"]))
            g[e[s]["oe"]:] = np.maximum(g[e[s]["oe"]:], c["g_open_min"])
            g[:e[s]["cs"]] = np.maximum(g[:e[s]["cs"]], c["g_pre_min"])
            # release (sim): the hand stays still while the gripper opens as in the demo (the real hands drift 6-15 mm
            # meanwhile, which drags the light objects in sim), backs off release_back along the tool axis, then
            # rejoins the demo's retreat where the demo's TCP comes nearest, the joint offset fading out
            Qr, g, e_s = self._release_back(s, tr.Q, g, dict(e[s]))
            if isinstance(Qr, str):
                return f"{P}_{Qr}"
            e[s] = e_s
            # where the cleaned demo ends with the hand still near the released object: move the TCP away from the
            # object's axis (horizontally) to withdraw_r beyond its radius and up by withdraw_up (joint min-jerk)
            n_w = 0
            uid = "cup" if s == "left" else "bottle"
            oxy = rel[s][3]
            Xe = self.arm[s].fk(Qr[-1])
            v = Xe[:2, 3] - oxy
            dist = float(np.linalg.norm(v))
            need = S[uid + "_r"] + c["withdraw_r"] - dist
            if need > 0:
                for up_f, rot_f in ((1.0, 1.0), (0.5, 2.0), (0.0, 3.0)):   # less lift / more tool turn where out of reach
                    Tw = Xe.copy()
                    Tw[:2, 3] += need * v / max(dist, 1e-6)
                    Tw[2, 3] += up_f * c["withdraw_up"]
                    rw = solve_anchor(self.arm[s], Tw, Qr[-1], mu=c["track_mu"], tol_pos=c["track_tol_pos"],
                                      tol_rot_deg=rot_f * c["anchor_tol_rot_deg"])
                    if rw is not None:
                        break
                if rw is None:
                    return f"{P}_ik_withdraw"
                n_w = 8 + int(math.ceil(float(np.linalg.norm(Tw[:3, 3] - Xe[:3, 3])) / 0.006))
                s_ = np.linspace(0, 1, n_w + 1)[1:]
                s_ = 10 * s_ ** 3 - 15 * s_ ** 4 + 6 * s_ ** 5
                Qr = np.concatenate([Qr, Qr[-1] + s_[:, None] * (rw[0] - Qr[-1])], 0)
                g = np.concatenate([g, np.repeat(g[-1:], n_w)])
            out[s] = {"Q": Qr, "g": g, "ev": e[s], "track": tr.info, "G": gr[s][0], "Rel": rel[s][0], "withdraw_steps": n_w,
                      "obj_xy": np.asarray(rel[s][3], dtype=np.float64),
                      "params": {**gr[s][3], "release": rel[s][2], "tool_off_mm": np.round(1000 * tool_off[s], 1).tolist()}}
        return {"i": i, "ep": int(self.bank.ep[i]), "arms": out, "ps": ps, "pp": pp, "pe": pe, "ms": ms,
                "mouth_delta_plan": dm.round(4).tolist(), "mouth_shift_mm": np.round(1000 * shift, 1).tolist(),
                "mouth_demo": mouth_demo, "bottle_grasp_lower_mm": round(1000 * h_low, 1),
                "pour_target": target["name"] if target else "demo",
                "time_scale": fac.round(3).tolist(),
                "cup_first_margin": int(ev["R_lf"] - ev["L_lf"])}

    def _release_back(self, side, Q, g, e):
        c, arm = self.cfg, self.arm[side]
        ko, oe = e["ko"], e["oe"]
        n_open = max(1, oe - ko) + 2
        hold = np.repeat(Q[ko:ko + 1], n_open, 0)
        g_open = np.concatenate([g[ko:oe], np.repeat(g[oe:oe + 1], n_open - (oe - ko), 0)])
        Xk = arm.fk(Q[ko])
        Tb = Xk.copy()
        Tb[:3, 3] -= c["release_back"] * Xk[:3, 2]
        Tb[2, 3] += c["release_back_up"]
        rb = solve_anchor(arm, Tb, Q[ko], mu=c["track_mu"], tol_pos=c["track_tol_pos"], tol_rot_deg=c["anchor_tol_rot_deg"])
        if rb is None:
            return "ik_release_back", None, None
        n_b = 8 + int(math.ceil(float(np.linalg.norm(Tb[:3, 3] - Xk[:3, 3])) / 0.005))
        s_ = np.linspace(0, 1, n_b + 1)[1:]
        s_ = 10 * s_ ** 3 - 15 * s_ ** 4 + 6 * s_ ** 5
        back = Q[ko] + s_[:, None] * (rb[0] - Q[ko])
        # then the demo's own retreat (its joint motion after the opening) from the backed-off pose: the hand keeps
        # the back-off distance instead of returning towards the released object
        j = oe + 1
        rest = np.clip(Q[j:] - Q[oe] + rb[0], arm.lim[:, 0] + 0.005, arm.lim[:, 1] - 0.005)
        Qn = np.concatenate([Q[:ko], hold, back, rest], 0)
        gn = np.concatenate([g[:ko], g_open, np.repeat(g_open[-1:], n_b + len(rest), 0)])
        gn[ko + n_open:] = np.maximum(gn[ko + n_open:], c["g_open_min"])
        sh = ko + n_open + n_b - j
        e["oe"] = ko + n_open
        e["up"] = ko + n_open + n_b    # backed off: from here on the released object is checked like any other (B tier)
        e["end"] = max(e["up"], e["end"] + sh)
        return Qn, gn, e

    def _cart_start(self, X, cs, kc):
        dd = np.linalg.norm(X[:cs + 1, :3, 3] - X[kc, :3, 3], axis=1)
        w = np.where(dd >= self.cfg["cart_from"])[0]
        return int(w[-1]) if len(w) else 0

    @staticmethod
    def _phase_name(e, ps, pe, k):
        marks = sorted([(e[n], n) for n in ARM_EV] + [(ps, "ps"), (pe, "pe")])
        last = "start"
        for v, n in marks:
            if v <= k:
                last = n
        return last

    # ---------------------------------------------------------------- both arms
    def _assemble(self, r, S, q0, need_cap_view=False):
        c = self.cfg
        L, R = r["arms"]["left"], r["arms"]["right"]
        T = max(len(L["Q"]), len(R["Q"])) + int(c["end_hold"])

        def pad(x):
            return np.concatenate([x, np.repeat(x[-1:], T - len(x), 0)], 0)

        act = np.zeros((T, 14))
        act[:, 0:6], act[:, 6], act[:, 7:13], act[:, 13] = pad(L["Q"]), pad(L["g"]), pad(R["Q"]), pad(R["g"])
        # the planned pour: bottle tilt and mouth over the cup mouth, cup tilt
        XL = self.arm["left"].fk_batch(act[:, 0:6])
        XR = self.arm["right"].fk_batch(act[:, 7:13])
        kcL, kcR = L["ev"]["kc"], R["ev"]["kc"]
        bax = np.einsum("tij,j->ti", XR[:, :3, :3], XR[kcR, :3, :3].T @ np.array([0.0, 0.0, 1.0]))
        cax = np.einsum("tij,j->ti", XL[:, :3, :3], XL[kcL, :3, :3].T @ np.array([0.0, 0.0, 1.0]))
        btilt = np.degrees(np.arccos(np.clip(bax[:, 2], -1, 1)))
        ctilt = np.degrees(np.arccos(np.clip(cax[:, 2], -1, 1)))
        cm = np.einsum("tij,j->ti", XL, np.r_[r["ms"]["left"], 1.0])[:, :3]
        bm = np.einsum("tij,j->ti", XR, np.r_[r["ms"]["right"], 1.0])[:, :3]
        dmo = bm - cm
        if c["pour_anchor"] == "centre":
            pc = c["pour_check"]
            ok = (btilt >= pc["angle_deg"]) & (np.linalg.norm(dmo[:, :2], axis=1) <= pc["mouth_xy_m"]) & (dmo[:, 2] > 0)
        else:
            pc = c["pour_check_demo"]
            along, lat = pour_frame(dmo, bax)
            ok = ((btilt >= pc["angle_deg"]) & (np.linalg.norm(dmo[:, :2], axis=1) <= pc["mouth_xy_m"]) & (dmo[:, 2] > 0)
                  & (along <= pc["along_max_m"]) & (np.abs(lat) <= pc["lateral_m"]))
        run, best = 0, 0
        for v in ok:
            run = run + 1 if v else 0
            best = max(best, run)
        held = slice(r["ps"], r["pe"] + 1)
        # planned mouth offset (mean over the steps tilted >= pour_anchor_deg): along the pour direction, lateral, up
        w85 = btilt >= c["pour_anchor_deg"]
        pour_mouth = None
        if w85.any():
            a85, l85 = pour_frame(dmo[w85], bax[w85])
            pour_mouth = [round(float(a85.mean()), 4), round(float(l85.mean()), 4), round(float(dmo[w85, 2].mean()), 4)]
        # the cap end in the left wrist view (this episode's camera) over the pour steps
        cv = self._cap_view(XL, bm + c["cap_end"] * bax, w85) if hasattr(self, "_lcam") else []
        vis = [x[2] for x in cv]
        run_v = 0; best_v = 0
        for x in vis:
            run_v = run_v + 1 if x else 0
            best_v = max(best_v, run_v)
        near = min((x for x in cv if np.isfinite(x[0])), key=lambda x: (x[0] - CAM_W / 2) ** 2 + (x[1] - CAM_H / 2) ** 2, default=None)
        left_cap = {"target": r.get("pour_target", "demo"), "plan_steps_in_view": int(sum(vis)), "plan_longest_in_view": int(best_v),
                    "plan_px_nearest_centre": None if near is None else [round(near[0], 1), round(near[1], 1)]}
        if need_cap_view and best_v < c["cap_view_steps"]:
            return None, f"cap_view_{best_v}"
        if best < pc["steps"]:
            return None, f"pour_short_{best}"
        if ctilt[held].max() > c["cup_tilt_max"]:
            return None, "cup_tilt"
        B = {}
        for side, v, X in (("left", L, XL), ("right", R, XR)):
            e = v["ev"]
            zg = X[e["kc"], 2, 3]
            w = np.where(X[e["lf"]:r["ps"], 2, 3] >= zg + c["lift_tier_dz"])[0]
            l1 = e["lf"] + int(w[0]) if len(w) else r["ps"]
            # the released object stays the current target until the fingers are clear of it (standard: >= 3 cm), taken
            # as the TCP release_clear_r beyond its radius horizontally or release_clear_up above its top
            uid = "cup" if side == "left" else "bottle"
            dh = np.linalg.norm(X[:, :2, 3] - v["obj_xy"], axis=1)
            clear = (dh >= S[uid + "_r"] + c["release_clear_r"]) | (X[:, 2, 3] >= c["table_z"] + S[uid + "_height"] + c["release_clear_up"])
            w = np.where(clear[e["up"]:len(v["Q"])])[0]
            wd = e["up"] + int(w[0]) if len(w) else len(v["Q"])
            b = {"idle0": (0, e["ms"]), "approach": (e["ms"], e["a0"]), "near": (e["a0"], e["cs"]), "close": (e["cs"], e["kc"]),
                 "hold": (e["kc"], e["lf"]), "lift": (e["lf"], l1), "transfer": (l1, r["ps"])}
            if side == "right":
                b.update(pour=(r["ps"], r["pp"]), upright=(r["pp"], r["pe"]))
            else:
                b.update(pour_hold=(r["ps"], r["pe"]))
            b.update(back=(r["pe"], e["dn"]), place=(e["dn"], e["ko"]), open=(e["ko"], e["oe"]), retreat=(e["oe"], wd),
                     idle_end=(wd, T))
            B[side] = b
        cols = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]
        act, idx = cap_joint_steps(act, cols, c["max_step"])
        T2 = len(act)

        def remap(bb):
            o = {}
            for n, (s_, t_) in bb.items():
                ns = 0 if s_ <= 0 else (T2 if s_ >= T else int(idx[s_ - 1]) + 1)
                nt = 0 if t_ <= 0 else (T2 if t_ >= T else int(idx[t_ - 1]) + 1)
                o[n] = [ns, nt]
            return o

        B = {s_: remap(bb) for s_, bb in B.items()}
        T = T2
        if not (c["total"][0] <= T <= c["total"][1]):
            return None, "total_len"
        # pour window (clearance: hands vs the other object and bottle vs cup in the C tier there, see grid9_clearance):
        # from the hands starting to come together to their parting = the stretch around the pour with the two TCPs
        # closer than pour_window_d, and at least the bottle's > 45 deg stretch +- pour_window_pad steps
        XL2 = self.arm["left"].fk_batch(act[:, 0:6]); XR2 = self.arm["right"].fk_batch(act[:, 7:13])
        dh = np.linalg.norm(XL2[:, :3, 3] - XR2[:, :3, 3], axis=1)
        p0, p1 = B["right"]["pour"][0], B["right"]["upright"][1]
        w0, w1 = max(0, p0 - c["pour_window_pad"]), min(T, p1 + c["pour_window_pad"])
        while w0 > 0 and dh[w0 - 1] < c["pour_window_d"]:
            w0 -= 1
        while w1 < T and dh[w1] < c["pour_window_d"]:
            w1 += 1
        act = act.astype(np.float32)
        initial = {u: S[u]["T"] for u in ("cup", "bottle")}
        demo = r["ep"]
        meta = {"planner": "demo_replay", "demo": demo, "T": T, "bounds": B, "layout": getattr(self.env, "_water_layout", None),
                "initial": {u: initial[u].tolist() for u in initial},
                "grasp": {"left": L["G"].tolist(), "right": R["G"].tolist()},
                "release": {"left": L["Rel"].tolist(), "right": R["Rel"].tolist()},
                "params": {"L": L["params"], "R": R["params"], "time_scale": r["time_scale"],
                           "mouth_delta_plan": r["mouth_delta_plan"], "mouth_shift_mm": r["mouth_shift_mm"],
                           "mouth_demo": r["mouth_demo"], "pour_anchor": c["pour_anchor"],
                           "bottle_grasp_lower_mm": r["bottle_grasp_lower_mm"]},
                "track": {"left": L["track"], "right": R["track"]},
                "pour_window": [int(w0), int(w1)],
                "pour_plan": {"steps": int(best), "btilt_max": round(float(btilt.max()), 2), "ctilt_max": round(float(ctilt[held].max()), 2),
                              "mouth": pour_mouth},
                "cup_first_required": bool(r["cup_first_margin"] >= c["cup_first_margin"]),
                "cup_first_margin_demo": r["cup_first_margin"],
                "max_step_cmd": float(np.abs(np.diff(act[:, cols], axis=0)).max()),
                "correction": "none", "bottle": S["bottle_id"], "left_cap": left_cap}
        if c["clearance"]:
            from .grid9_clearance import WaterClearance
            if not hasattr(self, "_water_clr"):
                self._water_clr = WaterClearance(self.env)
            clr = self._water_clr.check(act, meta, initial)
            meta["clearance"] = clr
            gaps = getattr(self, "_gaps", [])
            gaps.append([demo, clr["min"].get("arm_arm", {}).get("m"), clr["min"].get("arm_arm", {}).get("step")])
            self._gaps = gaps[-200:]
            if clr["fail"]:
                return None, "clear_" + "+".join(clr["fail"])
            bmin = (c.get("cap_view_bc_min") or {}).get(S["bottle_id"]) if need_cap_view else c.get("demo_bc_min")
            bc = clr["min"].get("bottle_cup_pour", {}).get("m")
            if bmin is not None and bc is not None and bc < bmin:
                return None, f"{'cap_view_' if need_cap_view else ''}bottle_cup_{1000 * bc:.0f}mm"
        return act, meta
