# ----------------------------------------------------------------------------
# Real-aligned click_bell expert: phase structure, timing, press pose and gripper
# behaviour sampled from the distributions measured on the 60 official real demos.
# ----------------------------------------------------------------------------
"""Real-aligned click_bell expert.

One episode = idle -> lift -> hover above the bell -> slow approach to 2 cm above -> press ->
hold -> lift off -> (80%) return near the start pose -> idle, with every duration and pose
offset sampled per episode. 85% of the episodes open the right gripper during the first second
and close it before the descent; 15% first press next to the button (on the static dome),
lift, re-centre and press again.

All targets are TCP poses in the arena frame (the right arm solver's TCP is link6 + 0.143 m
along z). Segments are planned with TOPP-RA through IK waypoints and resampled to the sampled
number of 10 Hz steps; a segment is stretched when it would exceed the per-step joint limit.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from scipy.spatial.transform import Rotation, Slerp

from embodichain.lab.sim.planners import (
    MotionGenCfg,
    MotionGenerator,
    MotionGenOptions,
    MoveType,
    PlanState,
    ToppraPlannerCfg,
    ToppraPlanOptions,
)
from embodichain.utils import logger

__all__ = ["DEFAULTS", "RealAlignedExpert"]

DEFAULTS = {
    # TCP height above the bell root (z = 0.83) when the button is pressed to the bottom, per
    # unit bell scale; calibrated in simulation (see tools: cb_calib_press.py).
    "z_full_coef": 0.0282,
    "max_step": 0.055,  # rad per 10 Hz step, right arm (real max 0.060-0.082, q99 <= 0.048)
    "p_open": 0.85,
    "p_miss": 0.15,
    "p_return": 0.80,
    "p_noise": 0.30,
    "p_corr_b": 0.0,  # correction type B (off-target descent, re-centre above the button, then press)
    "corr_b_off": (0.02, 0.05),
    "left_settle": True,
}


def _u(rng, lo, hi):
    return float(rng.uniform(lo, hi))


def _ui(rng, lo, hi):
    """Integer uniform on [lo, hi]."""
    return int(rng.integers(lo, hi + 1))


def _min_rot(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Rotation matrix taking unit vector a to unit vector b."""
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    v, c = np.cross(a, b), float(np.dot(a, b))
    if np.linalg.norm(v) < 1e-9:
        return np.eye(3) if c > 0 else Rotation.from_rotvec(np.pi * np.array([1.0, 0, 0])).as_matrix()
    return Rotation.from_rotvec(v / np.linalg.norm(v) * math.atan2(np.linalg.norm(v), c)).as_matrix()


class RealAlignedExpert:
    def __init__(self, env, rng: np.random.Generator, cfg: dict | None = None):
        self.env = env
        self.rng = rng
        self.cfg = {**DEFAULTS, **(cfg or {})}
        r = env.robot
        self.rid = r.get_joint_ids("right_arm", remove_mimic=True)
        self.lid = r.get_joint_ids("left_arm", remove_mimic=True)
        self.dev = env.device

    # ------------------------------------------------------------------ kinematics
    def fk(self, q6) -> np.ndarray:
        q = torch.as_tensor(np.asarray(q6, dtype=np.float32), device=self.dev)[None]
        return self.env.robot.compute_fk(qpos=q, name="right_arm", to_matrix=True)[0].cpu().numpy()

    # mean right-arm joints at the press in the real demos (j1 is replaced by the aim yaw)
    PRESS_SEED = np.array([0.59, 2.00, -1.41, 0.14, 1.10, -0.20])

    def _ik1(self, T, seed6):
        ok, q = self.env.robot.compute_ik(
            pose=torch.as_tensor(T, dtype=torch.float32, device=self.dev)[None],
            joint_seed=torch.as_tensor(np.asarray(seed6, dtype=np.float32), device=self.dev)[None],
            name="right_arm",
        )
        if not bool(ok.reshape(-1)[0]):
            return None, "noik"
        q = q.reshape(-1, 6)[0].cpu().numpy().astype(np.float64)
        # no wrist flip relative to the seed (same rule as the official expert, joints 4/5)
        if np.any(np.abs(q[3:5] - np.asarray(seed6)[3:5]) > 3.4557):
            return None, "flip"
        return q, "ok"

    def PRESS_SEED_AIM(self, yaw):
        s = self.PRESS_SEED.copy()
        s[0] = yaw
        return s

    def ik(self, T: np.ndarray, seed6, extra_seeds: bool = False) -> np.ndarray | None:
        seeds = [np.asarray(seed6, dtype=np.float64)]
        if extra_seeds and not np.allclose(seeds[0], self.PRESS_SEED_AIM(getattr(self, "_aim_j1", self.PRESS_SEED[0]))):
            ps = self.PRESS_SEED.copy()
            ps[0] = getattr(self, "_aim_j1", ps[0])
            seeds.append(ps)
        for sd in seeds:
            q, why = self._ik1(T, sd)
            if q is not None:
                return q
        self.last_fail = why
        return None

    def ik_line(self, Ta: np.ndarray, Tb: np.ndarray, seed6, step=0.01):
        """IK waypoints along the straight TCP line Ta -> Tb (orientation slerped), seeded in turn."""
        n = max(2, int(math.ceil(np.linalg.norm(Tb[:3, 3] - Ta[:3, 3]) / step)) + 1)
        sl = Slerp([0, 1], Rotation.from_matrix([Ta[:3, :3], Tb[:3, :3]]))
        qs, seed = [], np.asarray(seed6, dtype=np.float64)
        for s in np.linspace(0, 1, n)[1:]:
            T = np.eye(4)
            T[:3, :3] = sl([s]).as_matrix()[0]
            T[:3, 3] = (1 - s) * Ta[:3, 3] + s * Tb[:3, 3]
            q = self.ik(T, seed)
            if q is None or np.abs(q - seed).max() > 0.6:
                return None
            qs.append(q)
            seed = q
        return qs

    def _reach(self, q_mid, target, free=(0, 1, 2, 4), tol=0.01):
        """Move the TCP of joint config q_mid to target by adjusting only joints `free` (j1, j2, j3, j5); the wrist
        roll joints j4/j6 keep their blended values. Damped least squares on a numerical Jacobian."""
        lim = self.env.robot.body_data.qpos_limits[0, self.rid].cpu().numpy()
        q = np.asarray(q_mid, dtype=np.float64).copy()
        for _ in range(30):
            e = target - self.fk(q)[:3, 3]
            if np.linalg.norm(e) < tol * 0.2:
                break
            J = np.zeros((3, len(free)))
            for c, j in enumerate(free):
                dq = q.copy()
                dq[j] += 1e-3
                J[:, c] = (self.fk(dq)[:3, 3] - self.fk(q)[:3, 3]) / 1e-3
            step = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(3), e)
            q[list(free)] += np.clip(step, -0.2, 0.2)
            q = np.clip(q, lim[:, 0] + 0.02, lim[:, 1] - 0.02)
        return q if np.linalg.norm(target - self.fk(q)[:3, 3]) < tol else None

    # ------------------------------------------------------------------ planning
    def _toppra(self, qs: list, n: int) -> np.ndarray:
        """TOPP-RA through joint waypoints, resampled to n samples (first = qs[0], last = qs[-1])."""
        mg = MotionGenerator(cfg=MotionGenCfg(planner_cfg=ToppraPlannerCfg(robot_uid=self.env.robot.uid)))
        states = [PlanState.single(qpos=torch.as_tensor(q, dtype=torch.float32), move_type=MoveType.JOINT_MOVE) for q in qs]
        ret = mg.generate(
            target_states=states,
            options=MotionGenOptions(control_part="right_arm", plan_opts=ToppraPlanOptions(sample_interval=int(n))),
        )
        out = ret.positions[0].cpu().numpy().astype(np.float64)
        if out.shape[0] != n:  # resample to exactly n samples
            t0, t1 = np.linspace(0, 1, out.shape[0]), np.linspace(0, 1, n)
            out = np.stack([np.interp(t1, t0, out[:, j]) for j in range(out.shape[1])], 1)
        return out

    def segment(self, qs: list, n: int) -> np.ndarray:
        """Samples of one rest-to-rest segment without its first sample (the previous end)."""
        qs = [np.asarray(q, dtype=np.float64) for q in qs]
        if max(np.abs(b - a).max() for a, b in zip(qs, qs[1:])) < 1e-4:
            return np.repeat(qs[-1][None], n, 0)
        while True:
            tr = self._toppra(qs, n + 1)
            step = np.abs(np.diff(tr, axis=0)).max()
            if step <= self.cfg["max_step"] or n > 600:
                return tr[1:]
            n = int(math.ceil(n * step / self.cfg["max_step"])) + 1
            self.stretched = True

    # ------------------------------------------------------------------ sampling
    def sample(self) -> dict:
        g = self.rng
        p = {
            "open": bool(g.random() < self.cfg["p_open"]),
            "miss": bool(g.random() < self.cfg["p_miss"]),
            "ret": bool(g.random() < self.cfg["p_return"]),
            "noise": bool(g.random() < self.cfg["p_noise"]),
            "tilt_deg": _u(g, 3.0, 13.0),
            "azim_deg": float(np.clip(g.normal(139.0, 22.0), 95.0, 185.0)),
            "wrist": float(np.clip(g.normal(-0.20, 0.12), -0.60, 0.05)),
            "r_off": _u(g, 0.0, float(self.cfg.get("r_off_max", 0.008))),  # press point off the button centre
            "a_off": _u(g, 0.0, 2 * math.pi),
            "h_hover": _u(g, 0.08, 0.14),
            "k_hover": _u(g, 0.2, 0.7),
            "dz_lift": _u(g, 0.04, 0.10),
            "f_lift": _u(g, 0.25, 0.40),
            "drift": _u(g, 0.0, 0.015),
            "a_drift": _u(g, 0.0, 2 * math.pi),
            "d_over": _u(g, *self.cfg.get("d_over_range", (0.004, 0.010))),  # target below the full-press height
            "h_retreat": _u(g, 0.08, 0.16),
            "f_back": _u(g, 0.0, 0.30),
            "home_noise": g.normal(0.0, 0.03, 6).tolist(),
            "n": {
                "idle0": _ui(g, 2, 12), "lift": _ui(g, 15, 30), "hover": _ui(g, 35, 60),
                "near": _ui(g, 20, 40), "press": _ui(g, 10, 20), "hold": _ui(g, 8, 20),
                "retreat": _ui(g, 20, 45), "home": _ui(g, 20, 50), "idle_end": _ui(g, 2, 6),
                "miss_press": _ui(g, 10, 20), "miss_hold": _ui(g, 3, 8), "miss_up": _ui(g, 5, 10),
                "miss_to_near": _ui(g, 8, 15),
            },
            "grip": {
                "t_open": _ui(g, 0, 15), "n_open": _ui(g, 6, 12), "g_open": _u(g, 0.50, 0.85),
                "dt_close": _ui(g, 0, 20), "n_close": _ui(g, 8, 15),
            },
            "miss_r": _u(g, 0.015, 0.025), "miss_a": _u(g, 0.0, 2 * math.pi),
            "miss_dz": _u(g, 0.005, 0.010), "miss_up": _u(g, 0.02, 0.04),
            "noise_amp": _u(g, 0.005, 0.015), "noise_hz": _u(g, 1.0, 2.0),
            "noise_phase": g.uniform(0, 2 * math.pi, 6).tolist(),
        }
        # type B is exclusive with type A: P(B) = p_corr_b overall
        pb = self.cfg["p_corr_b"] / max(1e-9, 1.0 - self.cfg["p_miss"])
        p["corr_b"] = bool(g.random() < pb) and not p["miss"]
        p["cb_off"] = _u(g, *self.cfg["corr_b_off"])
        p["cb_dir"] = _u(g, 0.0, 2 * math.pi)
        p["n"]["corr_hold"] = _ui(g, 3, 10)
        p["n"]["corr_move"] = _ui(g, 8, 20)
        # zero start mode (used only when env._cb_start_mode == "zero")
        p["n"]["zero_to_start"] = _ui(g, 12, 25)
        p["n"]["idle0_zero"] = _ui(g, 0, 6)
        p["n_left_close"] = _ui(g, 5, 15)
        # press pose uniform in ranges (grid9: tilt U(0, 20), azimuth U(60, 220), wrist U(-0.6, 0.2))
        for k, (lo, hi) in (self.cfg.get("pose_uniform") or {}).items():
            p[k] = _u(g, lo, hi)
        return p

    def relax(self, p: dict, spec: dict) -> dict:
        """Override the press pose of a sampled parameter set with uniform draws from ``spec``
        ({"tilt_deg": [lo, hi], "azim_deg": [lo, hi], "wrist": [lo, hi]}, any subset); marks p["relaxed"]."""
        for k, (lo, hi) in spec.items():
            p[k] = _u(self.rng, lo, hi)
        p["relaxed"] = True
        return p

    # ------------------------------------------------------------------ main
    def plan(self, p: dict | None = None):
        """Return (actions (T, 14) in active-joint order, meta) or (None, reason)."""
        env, p = self.env, p or self.sample()
        self.stretched = False
        q_all = env.robot.get_qpos()[0].cpu().numpy().astype(np.float64)
        q0 = q_all[self.rid]
        ql = q_all[self.lid]
        zero = getattr(env, "_cb_start_mode", "official") == "zero"
        q_first = q0.copy()  # actual joint state at the first step
        if zero:  # plan everything from the sampled start pose; a first segment brings the arm there from zero
            q0 = np.asarray(env._cb_start_target, dtype=np.float64)
        bell = env.sim.get_articulation("button").get_local_pose(to_matrix=True)[0].cpu().numpy()
        base = env.robot.get_link_pose("right_arm_base", to_matrix=True)[0].cpu().numpy()
        s = float(getattr(env, "button_body_scale", 1.0))
        bx, by, bz = bell[:3, 3]

        # press orientation: aim at the bell from the arm base, tool z down, then tilt the tool z
        # axis by tilt_deg towards azimuth azim_deg (world frame), then turn about the tool axis.
        yaw = math.atan2(by - base[1, 3], bx - base[0, 3])
        R_aim = Rotation.from_euler("z", yaw).as_matrix() @ Rotation.from_euler("x", math.pi).as_matrix()
        th, ph = math.radians(p["tilt_deg"]), math.radians(p["azim_deg"])
        d = np.array([math.sin(th) * math.cos(ph), math.sin(th) * math.sin(ph), -math.cos(th)])
        R_tilt = _min_rot(R_aim[:, 2], d) @ R_aim

        def pose(xyz, R=None):
            T = np.eye(4)
            T[:3, :3], T[:3, 3] = (R_press if R is None else R), xyz
            return T

        z_full = bz + self.cfg["z_full_coef"] * s
        P = np.array([bx + p["r_off"] * math.cos(p["a_off"]), by + p["r_off"] * math.sin(p["a_off"]), z_full - p["d_over"]])


        # roll about the tool axis: the one whose IK has j6 closest to the sampled wrist joint (real j6 = -0.20
        # +- 0.12 at the press) and j4 near the real 0.14; this keeps the sideways tilt of the real demos reachable.
        self._aim_j1 = yaw
        best = None

        def try_roll(roll):
            nonlocal best
            R = R_tilt @ Rotation.from_euler("z", roll).as_matrix()
            q = self.ik(pose(P, R), self.PRESS_SEED_AIM(yaw))
            if q is None:
                return
            cost = abs(q[5] - p["wrist"]) + 0.5 * abs(q[3] - 0.14)
            if best is None or cost < best[0]:
                best = (cost, R, q, roll)

        for roll in np.linspace(-math.pi, math.pi, 12, endpoint=False):  # coarse 30 deg, then +-15 deg in 5 deg steps
            try_roll(roll)
        if best is None:
            return None, "ik_press_orient"
        for droll in np.radians([-15, -10, -5, 5, 10, 15]):
            try_roll(best[3] + droll)
        R_press = best[1]
        p["roll"], p["press_j"] = float(np.arctan2(R_press[1, 0], R_press[0, 0])), best[2].tolist()

        T0 = self.fk(q0)
        q_press = best[2]
        u = np.array([bx - base[0, 3], by - base[1, 3]])
        u /= np.linalg.norm(u)
        up = np.array([0.0, 0.0, 1.0])
        # Above the press the real demos keep the wrist (j4, j5, j6) almost fixed and move the TCP with j1-j3 (10 cm
        # above the press j5 is within 0.01 rad of its press value); holding the press orientation instead would need
        # j5 ~1.5 > limit 1.309. So every point above the press is reached from the press joints with j1-j3 only.
        # hover: h_hover above the press, offset towards the arm base by k_hover * h_hover (real demos: 10 cm above
        # the press the TCP is 4.6 cm (median) off, almost all radially towards the base; quartiles 2.2-6.7 cm)
        x_hover = P + (p["h_hover"] + p["d_over"]) * up
        x_hover[:2] -= p["k_hover"] * p["h_hover"] * u
        drift = 0.0 if p.get("corr_b") else p["drift"]  # B: the off-target point replaces the drift
        x_near = P + (0.02 + p["d_over"]) * up + drift * np.array([math.cos(p["a_drift"]), math.sin(p["a_drift"]), 0.0])

        def path(xa, xb, qa, step):
            """Waypoints xa -> xb (straight TCP line) reached from qa with j1-j3, seeded in turn."""
            nwp = max(1, int(math.ceil(np.linalg.norm(xb - xa) / step)))
            qs, q = [], qa
            for s_ in np.linspace(0, 1, nwp + 1)[1:]:
                q = self._reach(q, (1 - s_) * xa + s_ * xb, free=(0, 1, 2), tol=0.002)
                if q is None:
                    return None
                qs.append(q)
            return qs

        up_path = path(P, x_near, q_press, 0.01)  # press -> near, then near -> hover (built upwards from the press)
        up_path2 = up_path and path(x_near, x_hover, up_path[-1], 0.02)
        if not up_path2:
            return None, "reach_hover"
        q_near, q_hover = up_path[-1], up_path2[-1]
        down_hover_near = [q_hover] + up_path2[::-1][1:] + [q_near]
        down_near_press = [q_near] + up_path[::-1][1:] + [q_press]
        if np.any(np.abs(q_hover[3:5] - q0[3:5]) > 3.4557):
            return None, "hover_flip_vs_start"
        # lift keypose: joint-space blend start -> hover (wrist turns monotonically, as in the real demos), TCP raised
        # by dz_lift and moved f_lift of the way towards the hover point, using j1, j2, j3, j5
        q_mid = q0 + p["f_lift"] * (q_hover - q0)
        lift_xy = T0[:2, 3] + p["f_lift"] * (x_hover[:2] - T0[:2, 3])
        q_lift = self._reach(q_mid, np.array([lift_xy[0], lift_xy[1], T0[2, 3] + p["dz_lift"]]))
        if q_lift is None:
            return None, "lift_reach"
        n = dict(p["n"])
        segs = []  # (name, samples)
        if zero:
            segs.append(("zero_to_start", self.segment([q_first, q0], n["zero_to_start"])))
            n["idle0"] = n["idle0_zero"]

        segs.append(("idle0", np.repeat(q0[None], n["idle0"], 0)))
        lift_hover = self.segment([q0, q_lift, q_hover], n["lift"] + n["hover"])
        if p["noise"]:
            t = np.arange(len(lift_hover)) / 10.0
            win = np.sin(np.pi * np.linspace(0, 1, len(lift_hover))) ** 2
            noise = np.stack([p["noise_amp"] * np.sin(2 * np.pi * p["noise_hz"] * t + ph_j) for ph_j in p["noise_phase"]], 1)
            lift_hover = lift_hover + win[:, None] * noise
        segs.append(("lift_hover", lift_hover))

        meta = {"params": p, "scale": s, "bell_xy": [float(bx), float(by)], "z_full": float(z_full)}
        if p["miss"]:
            # first press 1.5-2.5 cm off the button, 0.5-1 cm above the full-press height (lands on the static dome)
            dm = p["miss_r"] * np.array([math.cos(p["miss_a"]), math.sin(p["miss_a"]), 0.0])
            x_miss = P + dm + (p["d_over"] + p["miss_dz"]) * up
            l1 = path(x_hover, x_miss + 0.02 * up, q_hover, 0.02)
            l2 = l1 and path(x_miss + 0.02 * up, x_miss, l1[-1], 0.01)
            l3 = l2 and path(x_miss, x_miss + p["miss_up"] * up, l2[-1], 0.01)
            l4 = l3 and path(x_miss + p["miss_up"] * up, x_near, l3[-1], 0.01)
            if not l4:
                return None, "reach_miss"
            segs.append(("near", self.segment([q_hover] + l1, n["near"])))
            segs.append(("miss_press", self.segment([l1[-1]] + l2, n["miss_press"])))
            segs.append(("miss_hold", np.repeat(l2[-1][None], n["miss_hold"], 0)))
            segs.append(("miss_up", self.segment([l2[-1]] + l3, n["miss_up"])))
            segs.append(("miss_to_near", self.segment([l3[-1]] + l4, n["miss_to_near"])))
            segs.append(("press", self.segment([l4[-1]] + down_near_press[1:], n["press"])))
        elif p.get("corr_b"):
            # descend to a point cb_off off the button at the near height, stay, move back above the centre, press
            x_off = x_near + p["cb_off"] * np.array([math.cos(p["cb_dir"]), math.sin(p["cb_dir"]), 0.0])
            l1 = path(x_hover, x_off, q_hover, 0.02)
            l2 = l1 and path(x_off, x_near, l1[-1], 0.01)
            if not l2:
                return None, "reach_corr_b"
            segs.append(("near", self.segment([q_hover] + l1, n["near"])))
            segs.append(("corr_hold", np.repeat(l1[-1][None], n["corr_hold"], 0)))
            segs.append(("corr_move", self.segment([l1[-1]] + l2, n["corr_move"])))
            segs.append(("press", self.segment([l2[-1]] + down_near_press[1:], n["press"])))
        else:
            segs.append(("near", self.segment(down_hover_near, n["near"])))
            segs.append(("press", self.segment(down_near_press, n["press"])))
        segs.append(("hold", np.repeat(q_press[None], n["hold"], 0)))

        back = T0[:2, 3] - P[:2]
        x_ret = P + p["h_retreat"] * up
        x_ret[:2] += p["f_back"] * back
        l6 = path(P, x_ret, q_press, 0.02)
        if not l6:
            return None, "reach_retreat"
        segs.append(("retreat", self.segment([q_press] + l6, n["retreat"])))
        q_end = l6[-1]
        if p["ret"]:
            q_home = q0 + np.asarray(p["home_noise"])
            segs.append(("home", self.segment([q_end, q_home], n["home"])))
            q_end = q_home
        segs.append(("idle_end", np.repeat(q_end[None], n["idle_end"], 0)))

        arm = np.concatenate([x for _, x in segs], 0)
        T = len(arm)
        bounds, k = {}, 0
        for name, x in segs:
            bounds[name] = (k, k + len(x))  # action indices [start, end)
            k += len(x)
        # joint-limit margin over the whole approach / press / hold (acceptance checks it on the measured state)
        lim = self.env.robot.body_data.qpos_limits[0, self.rid].cpu().numpy()
        ph = arm[bounds["near"][0] : bounds["hold"][1]]
        margin = np.minimum(ph - lim[:, 0], lim[:, 1] - ph).min(0)
        if margin.min() < self.cfg.get("press_limit_margin", 0.085):
            return None, f"press_limit_j{int(np.argmin(margin)) + 1}"

        # gripper (right): optional open in the first second(s), close during the transfer
        grip = np.zeros(T)
        if zero:
            # right gripper: fully open from the zero pose, one closing inside lift_hover (start by the usual rule,
            # n_close steps), done before the descent; if it does not fit, start earlier, then shorten (>= 8 steps)
            gp = p["grip"]
            lh0, t_near = bounds["lift_hover"][0], bounds["near"][0]
            t_c = lh0 + int(round(len(lift_hover) * n["lift"] / (n["lift"] + n["hover"]))) + gp["dt_close"]
            n_c = gp["n_close"]
            if t_c + n_c > t_near:
                t_c = t_near - n_c
            if t_c < lh0:
                t_c = lh0
                n_c = max(8, t_near - lh0)
            p["open"] = True
            grip[:t_c] = 1.0
            grip[t_c : t_c + n_c] = np.linspace(1.0, 0.0, n_c + 1)[1:]
            grip_close = [int(t_c), int(t_c + n_c - 1)]
        elif p["open"]:
            gp = p["grip"]
            t_o, n_o = gp["t_open"], gp["n_open"]
            t_near = bounds["near"][0]
            t_c = bounds["lift_hover"][0] + int(round(len(lift_hover) * n["lift"] / (n["lift"] + n["hover"]))) + gp["dt_close"]
            n_c = gp["n_close"]
            t_c = max(t_o + n_o + 1, min(t_c, t_near - n_c - 1))
            if t_c + n_c < t_near and t_c > t_o + n_o:
                grip[t_o : t_o + n_o] = np.linspace(gp["g_open"] / n_o, gp["g_open"], n_o)
                grip[t_o + n_o : t_c] = gp["g_open"]
                grip[t_c : t_c + n_c] = np.linspace(gp["g_open"], 0.0, n_c + 1)[1:]
            else:
                p["open"] = False

        act = np.zeros((T, 14), dtype=np.float32)
        act[:, 0:6] = ql
        act[:, 6] = 0.0
        if zero:  # left gripper: fully open at zero -> closed within the first n_left_close steps, then held
            k = min(int(self.cfg.get("left_close_steps") or p["n_left_close"]), T)
            act[:k, 6] = np.linspace(1.0, 0.0, k + 1)[1:]
        act[:, 7:13] = arm
        act[:, 13] = grip

        steps = np.abs(np.diff(np.concatenate([q_first[None], arm], 0), axis=0)).max(1)
        meta.update({
            "T": T, "bounds": bounds, "stretched": bool(self.stretched), "max_step_cmd": float(steps.max()),
            "press_window": (bounds["press"][0], bounds["hold"][1]),
            "press_phase": (bounds["near"][0], bounds["hold"][1]),
            "miss_window": (bounds["miss_press"][0], bounds["miss_to_near"][1]) if p["miss"] else None,
            "q_press": q_press.tolist(),
        })
        meta["start_mode"] = "zero" if zero else "official"
        if zero:
            meta["grip_close"] = grip_close
            meta["left_grip_close_steps"] = k
        if zero:
            z0, z1 = bounds["zero_to_start"]
            tcp_z, wrist_z = [], []
            for q in [q_first] + list(arm[z0:z1]):
                Tq = self.fk(q)
                tcp_z.append(float(Tq[2, 3]))
                wrist_z.append(float(Tq[2, 3] - 0.143 * Tq[2, 2]))  # link6 origin (TCP = link6 + 0.143 m along tool z)
            meta["zero_seg"] = {"bounds": [z0, z1], "min_tcp_z": min(tcp_z), "min_wrist_z": min(wrist_z),
                                "q_zero": q_first.tolist(), "q_start": q0.tolist()}
        if p["miss"]:
            meta["corr"] = {"kind": "A", "offset_m": p["miss_r"], "dir_deg": math.degrees(p["miss_a"]) % 360,
                            "frame_deviate": bounds["near"][0], "frame_correct": bounds["miss_press"][1] - 1}
        elif p.get("corr_b"):
            meta["corr"] = {"kind": "B", "offset_m": p["cb_off"], "dir_deg": math.degrees(p["cb_dir"]) % 360,
                            "frame_deviate": bounds["near"][0], "frame_correct": bounds["near"][1] - 1}
        else:
            meta["corr"] = None
        return act, meta
