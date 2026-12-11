# ----------------------------------------------------------------------------
# Real-aligned handle_basket expert (spec: work/next_task_plan/handle_basket/EXPERT_SPEC.zh-CN.md, 2026-11-11/12).
# ----------------------------------------------------------------------------
"""Real-aligned handle_basket expert (dual arm, zero start).

Left arm puts the milk carton into the basket, then the right arm carries the basket by its handle towards the middle
of the view and puts it down. Phases, ranges and the order of the two arms follow the 59 cleaned real demos; every
parameter is drawn uniformly in its range; the arms are timed independently and the required order (milk first, then
the basket) is enforced by conditions. Every planned episode is checked step by step against the clearance standard
(work/clearance_standard/STANDARD.zh-CN.md) before it is executed.

Left : L0 zero -> pre-grasp (backed off along the approach) | [corr A] | L1 straight approach | close | L2 lift
       | L3 move above the drop point | L4 lower, open while still lowering | L5 lift above rim/handle, retreat, park
Right: R0 zero -> wait pose (handle grasp backed off and raised) | wait | R1 to pre-grasp | [corr B] | straight approach
       | close | [overlap: hold until the left arm is clear] | R2 lift | R3 move to the put-down point
       | R4 lower, open while still lowering | R5 lift above the handle, retreat -> end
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

__all__ = ["DEFAULTS", "HandleBasketRealAlignedExpert", "MILK_HALF", "BASKET"]

TABLE_Z = 0.825
ARM_BASE = {"left": np.array([0.233, 0.30]), "right": np.array([0.233, -0.30])}
# milk carton (assets/MilkBox/real/milk_box_official_no_cap.glb, official body without cap, sized to the measured
# 50.9 x 48.1 x 103.6 mm carton rounded to 51 x 48 x 104 mm): local x 51 mm (the pair of
# faces the real gripper closes on: reading 50.8 mm), y 48 mm, z 104 mm (up); origin at the box centre
MILK_HALF = np.array([0.0255, 0.024, 0.052])
# basket kago3_deform.obj at body scale [1, 0.5, 1.0] (round like the real basket; 11-11 render check). Pose frame:
# local x = handle direction, local y = up (init_rot [90, 0, 0]), origin at the bottom centre. Measured on the mesh:
BASKET = {
    "body_scale": (1.0, 0.5, 1.0),
    "rim_h": 0.112, "rim_r": 0.167,          # rim height, outer radius (away from the handle ends)
    "handle_top": 0.1840,                    # top surface of the handle at the centre
    "handle_c": [(-0.04, 0.1780), (-0.02, 0.1799), (0.0, 0.1806), (0.02, 0.1806), (0.04, 0.1784)],  # (x, centre y)
    "handle_w": 0.015, "handle_t": 0.007,    # handle width (across), thickness (up-down)
}
# mean real joints at the grasps (IK seeds; j1 replaced by the direction to the target)
GRASP_SEED = {"left": np.array([-0.048, 1.535, -0.560, -0.452, 0.030, 0.382]),
              "right": np.array([0.508, 1.584, -1.252, 0.017, 0.888, -0.175])}
RELEASE_SEED = {"left": np.array([-0.580, 1.759, -1.115, -0.705, 0.288, 0.708]),
                "right": np.array([0.945, 1.930, -1.732, 0.198, 0.908, -0.152])}

DEFAULTS = {
    "max_step": 0.05,           # max joint change per step of a planned segment (rad)
    # left arm (milk)
    "L_delay": [0, 10], "L0_n": [45, 85], "L_back": [0.05, 0.08], "L1_n": [12, 25],
    "L_grasp_h": [0.040, 0.075], "L_pitch": [25.0, 75.0], "L_g_pre": [0.80, 1.00], "L_close_n": [4, 14],
    "L_lift_h": [0.20, 0.30], "L2_n": [15, 30], "L3_n": [25, 60],
    "L_drop_dy": [0.045, 0.15], "L_drop_dx": [-0.04, 0.08], "L4_n": [8, 20], "L_rel_dz": [0.025, 0.12],
    "L_open_n": [5, 12], "L_g_rel": [0.80, 1.00], "L_open_down": [0.0, 0.02],
    "L5_n": [18, 35],
    # (11-12) park in joint space: forearm raised from zero (TCP ~0.36-0.42 m ahead, 0.34-0.45 m above the table), hand
    # looking down; the spec park (x 0.40-0.55, y 0.22-0.34, 18-28 cm up) is where the basket is put down (arm-arm < 5 cm)
    "L_park_q": [[0.0, 0.0, -0.60, -0.10, 0.30, -0.10], [0.35, 0.25, -0.30, 0.10, 0.60, 0.10]],   # j1 > 0: swung outwards
    "L_finger_span": 0.055,       # half span of the open left fingers along the closing direction (world y at the drop)
    "L_drop_handle_clear": 0.06,   # drop point (TCP) >= this from the handle centre line: lifting straight up must not hit the handle
    "L_sum234": [48, 135],
    # right arm (basket)
    "R_delay": [5, 25], "R0_n": [30, 60], "R_wait_back": [0.10, 0.18], "R_wait_up": [0.03, 0.08],
    "R1a_n": [25, 50], "R_back": [0.05, 0.08], "R1b_n": [10, 20], "R_pitch": [30.0, 80.0], "R_g_pre": [0.60, 1.00],
    "R_handle_dx": [-0.02, 0.02], "R_close_n": [4, 14], "R_lift": [0.05, 0.10], "R2_n": [10, 20],
    "R_put_box": [[0.42, 0.05], [0.60, 0.22]], "R_put_min_disp": 0.17,   # success needs >= 0.15 (11-12 trial: 2/190 ended at 0.14-0.149)
    "R_bottom_open": [0.005, 0.035], "R4_n": [10, 25], "R_open_n": [4, 10], "R_g_rel": [0.60, 1.00],
    "R_open_down": [0.003, 0.010], "R5_n": [15, 30], "R_sum234": [42, 80],
    # order of the arms: right departs (left open start + dep_off); p_overlap of the episodes: right grasps and holds
    # the handle overlap_lead steps before the left arm opens (real: 6/59), lifts once the left arm is clear
    "dep_off": [15, 55], "p_overlap": 0.0, "overlap_lead": [63, 103], "overlap_after": [0, 10],   # (11-12 user: no overlap episodes; branch kept, off)
    "total": [260, 450],
    "plan_limit_margin": 0.075,   # planned joints keep this margin to the limits near the objects (accept: 0.07 executed)
    # correction episodes: A left / B right, lateral offset at the pre-grasp, hover, then correct
    "p_corr_a": 0.10, "p_corr_b": 0.10, "corr_off": [0.02, 0.05], "corr_hover": [3, 8], "corr_n": [8, 15],
    "milk_floor": 0.012,        # basket floor height (m) above its origin: the milk bottom stays above it at the release
    "rim_margin": 0.012,        # drop point + milk half diagonal inside rim_r - this
    # clearance standard thresholds (m); None disables the check
    "clearance": {"arm_arm": 0.05, "body_link": 0.05, "body_finger": 0.03, "table_link": 0.05, "table_link_near": 0.015,
                  "table_finger_air": 0.03, "obj_air": 0.03, "obj_near": 0.015, "obj_place": 0.010},
}
# clearance tier per phase: B = in the air, Cg = near a grasp, Cp = near a place / release
PHASE_TIER = {"delay": "B", "L0": "B", "corr": "B", "L1": "Cg", "close": "Cg", "L2": "Cg", "L3": "B", "L4": "Cp",
              "open": "Cp", "L5up": "Cp", "L5": "B", "park": "B",
              "R0": "B", "wait": "B", "R1a": "B", "R1b": "Cg", "hold": "Cg", "R2": "Cg", "R3": "B", "R4": "Cp",
              "R5up": "Cp", "R5": "B", "end": "B"}


def _u(g, ab):
    return float(g.uniform(ab[0], ab[1]))


def _ui(g, ab):
    return int(g.integers(int(ab[0]), int(ab[1]) + 1))


def _tool_R(z_dir, y_dir):
    """Rotation with tool z = z_dir and tool y (the closing direction) along +-y_dir. Of the two signs (the gripper
    turned by 180 deg about its approach axis) the one with tool x pointing up is taken, as in all real grasps
    (left milk grasp: x ~ (0.79, 0.03, 0.61)); the other one puts j6 near its limit."""
    z = z_dir / np.linalg.norm(z_dir)
    y = y_dir - np.dot(y_dir, z) * z
    y /= np.linalg.norm(y)
    x = np.cross(y, z)
    if x[2] < 0:
        x, y = -x, -y
    return np.stack([x, y, z], 1)


def _approach(h_dir, pitch_deg):
    """Approach direction: horizontal h_dir tilted down by pitch."""
    p = math.radians(pitch_deg)
    h = np.array([h_dir[0], h_dir[1], 0.0])
    h /= np.linalg.norm(h)
    return math.cos(p) * h + np.array([0.0, 0.0, -math.sin(p)])


def _T(R, p):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, p
    return T


class HandleBasketRealAlignedExpert:
    def __init__(self, env, rng, cfg=None):
        self.env, self.rng = env, rng
        self.cfg = {**DEFAULTS, **(cfg or {})}
        if cfg and "clearance" in cfg and cfg["clearance"] is not None:
            self.cfg["clearance"] = {**DEFAULTS["clearance"], **cfg["clearance"]}
        r = env.robot
        self.ids = {s: r.get_joint_ids(f"{s}_arm", remove_mimic=True) for s in ("left", "right")}
        self.dev = env.device

    # ---------------------------------------------------------------- kinematics (per arm)
    def fk(self, side, q):
        qt = torch.as_tensor(np.asarray(q, dtype=np.float32), device=self.dev)[None]
        return self.env.robot.compute_fk(qpos=qt, name=f"{side}_arm", to_matrix=True)[0].cpu().numpy()

    def ik(self, side, T, seed):
        ok, q = self.env.robot.compute_ik(
            pose=torch.as_tensor(T, dtype=torch.float32, device=self.dev)[None],
            joint_seed=torch.as_tensor(np.asarray(seed, dtype=np.float32), device=self.dev)[None],
            name=f"{side}_arm")
        if not bool(ok.reshape(-1)[0]):
            return None
        q = q.reshape(-1, 6)[0].cpu().numpy().astype(np.float64)
        if np.any(np.abs(q[3:5] - np.asarray(seed)[3:5]) > 3.4557):
            return None
        return q

    def ik_seeded(self, side, T, seeds):
        for s in seeds:
            q = self.ik(side, T, s)
            if q is not None:
                return q
        return None

    def seed_towards(self, side, p, base_seed):
        s = np.asarray(base_seed, dtype=np.float64).copy()
        s[0] = math.atan2(p[1] - ARM_BASE[side][1], p[0] - ARM_BASE[side][0])
        return s

    def fk_pos_batch(self, side, Q):
        """TCP positions for a batch of joint vectors: the URDF chain of the clearance module (CPU, batched; the
        simulator FK only takes one vector per call) with the link6 -> TCP transform calibrated once against the
        simulator's FK."""
        from robosynchallenge.tasks.click_bell.arm_clearance import ArmClearance

        if getattr(self, "_clr", None) is None:
            self._clr = ArmClearance()
        if not hasattr(self, "_tcp_X"):
            self._tcp_X = {}
        off = 0 if side == "left" else 7
        Q = np.asarray(Q, dtype=np.float64)
        act = np.zeros((len(Q), 14))
        act[:, off:off + 6] = Q
        M = self._clr.poses_of(act, f"{side}_link6") if hasattr(self._clr, "poses_of") else self._clr.poses(act)[f"{side}_link6"]
        if side not in self._tcp_X:   # calibrate at a non-singular pose
            q_c = np.array([0.1, 0.8, -0.8, 0.1, 0.3, 0.1])
            a_c = np.zeros((1, 14)); a_c[0, off:off + 6] = q_c
            Mc = self._clr.poses(a_c)[f"{side}_link6"][0]
            self._tcp_X[side] = np.linalg.inv(Mc) @ self.fk(side, q_c)
            chk = (self._clr.poses(a_c)[f"{side}_link6"][0] @ self._tcp_X[side])[:3, 3] - self.fk(side, q_c)[:3, 3]
            assert np.linalg.norm(chk) < 1e-5
        return (M @ self._tcp_X[side])[:, :3, 3]

    def fk_batch(self, side, Q):
        """Full TCP poses (N, 4, 4) for a batch of joint vectors (same chain and calibration as fk_pos_batch)."""
        self.fk_pos_batch(side, np.asarray(Q, dtype=np.float64)[:1])   # makes sure the chain is calibrated
        off = 0 if side == "left" else 7
        Q = np.asarray(Q, dtype=np.float64)
        act = np.zeros((len(Q), 14))
        act[:, off:off + 6] = Q
        M = self._clr.poses_of(act, f"{side}_link6") if hasattr(self._clr, "poses_of") else self._clr.poses(act)[f"{side}_link6"]
        return M @ self._tcp_X[side]

    def reach_pose(self, side, q_from, T, tol=0.004, tol_deg=1.0, w_rot=0.15):
        """Damped least squares on the full TCP pose (position and orientation) with all six joints, from q_from
        (small steps keep the IK branch). w_rot (m/rad) weighs the orientation error against the position error."""
        lim = self.env.robot.body_data.qpos_limits[0, self.ids[side]].cpu().numpy()
        q = np.asarray(q_from, dtype=np.float64).copy()
        R_t, p_t = T[:3, :3], T[:3, 3]

        def err(M):
            dR = R_t @ M[:3, :3].T
            ang = math.acos(float(np.clip((np.trace(dR) - 1) / 2, -1, 1)))
            ax = np.array([dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]])
            rv = ax * (ang / (2 * math.sin(ang))) if ang > 1e-6 else 0.5 * ax
            return np.concatenate([p_t - M[:3, 3], w_rot * rv]), ang

        best, stall = 9.0, 0
        for _ in range(60):
            Q = np.repeat(q[None], 7, 0)
            for j in range(6):
                Q[j + 1, j] += 1e-3
            M = self.fk_batch(side, Q)
            e0, ang = err(M[0])
            if np.linalg.norm(e0[:3]) < tol * 0.2 and math.degrees(ang) < tol_deg * 0.2:
                break
            n = float(np.linalg.norm(e0))
            if n > best * 0.995:
                stall += 1
                if stall >= 10:
                    break
            else:
                stall = 0
            best = min(best, n)
            J = np.stack([(err(M[j + 1])[0] - e0) / -1e-3 for j in range(6)], 1)   # d(pose)/dq
            step = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), e0)
            q += np.clip(step, -0.1, 0.1)
            q = np.clip(q, lim[:, 0] + 0.02, lim[:, 1] - 0.02)
        M = self.fk_batch(side, q[None])[0]
        e, ang = err(M)
        return q if np.linalg.norm(e[:3]) < tol and math.degrees(ang) < tol_deg else None

    def path_pose(self, side, q_a, Ta, xb, Rb=None, step=0.01, tol_deg=1.0):
        """Joint waypoints moving the TCP on the straight line Ta -> xb with the orientation interpolated from Ta's to
        Rb (kept when Rb is None), all six joints (the hand does not turn with the shoulder and elbow); each waypoint
        may miss the orientation by tol_deg (a joint at its limit)."""
        from scipy.spatial.transform import Rotation, Slerp
        xa, Ra = Ta[:3, 3], Ta[:3, :3]
        Rb = Ra if Rb is None else Rb
        sl = Slerp([0, 1], Rotation.from_matrix([Ra, Rb]))
        n = max(1, int(math.ceil(np.linalg.norm(np.asarray(xb) - xa) / step)))
        qs, q = [], np.asarray(q_a, dtype=np.float64)
        for s_ in np.linspace(0, 1, n + 1)[1:]:
            T = np.eye(4); T[:3, :3] = sl(s_).as_matrix(); T[:3, 3] = (1 - s_) * xa + s_ * np.asarray(xb)
            q = self.reach_pose(side, q, T, tol_deg=tol_deg)
            if q is None:
                return None
            qs.append(q)
        return qs

    def reach(self, side, q_from, target, free=(0, 1, 2), tol=0.004):
        """Damped least squares on the TCP position moving only the joints in `free`. The Jacobian comes from one
        batched FK call per iteration; gives up early when the error stops shrinking (unreachable targets used to run
        all iterations and cost 20-40 s per failed plan)."""
        if not self.cfg.get("reach_fast", True):
            return self._reach_slow(side, q_from, target, free, tol)
        lim = self.env.robot.body_data.qpos_limits[0, self.ids[side]].cpu().numpy()
        q = np.asarray(q_from, dtype=np.float64).copy()
        free = list(free)
        best, stall = 9.0, 0
        for _ in range(40):
            Q = np.repeat(q[None], len(free) + 1, 0)
            for c, j in enumerate(free):
                Q[c + 1, j] += 1e-3
            P = self.fk_pos_batch(side, Q)
            e = target - P[0]
            err = float(np.linalg.norm(e))
            if err < tol * 0.2:
                break
            if err > best * 0.995:
                stall += 1
                if stall >= 10:
                    break
            else:
                stall = 0
            best = min(best, err)
            J = ((P[1:] - P[0]) / 1e-3).T
            step = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(3), e)
            q[free] += np.clip(step, -0.2, 0.2)
            q = np.clip(q, lim[:, 0] + 0.02, lim[:, 1] - 0.02)
        return q if np.linalg.norm(target - self.fk(side, q)[:3, 3]) < tol else None

    def _reach_slow(self, side, q_from, target, free=(0, 1, 2), tol=0.004):
        """The first version (simulator FK per Jacobian column, 40 iterations, no early stop); for comparisons."""
        lim = self.env.robot.body_data.qpos_limits[0, self.ids[side]].cpu().numpy()
        q = np.asarray(q_from, dtype=np.float64).copy()
        for _ in range(40):
            p0 = self.fk(side, q)[:3, 3]
            e = target - p0
            if np.linalg.norm(e) < tol * 0.2:
                break
            J = np.zeros((3, len(free)))
            for c, j in enumerate(free):
                dq = q.copy()
                dq[j] += 1e-3
                J[:, c] = (self.fk(side, dq)[:3, 3] - p0) / 1e-3
            step = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(3), e)
            q[list(free)] += np.clip(step, -0.2, 0.2)
            q = np.clip(q, lim[:, 0] + 0.02, lim[:, 1] - 0.02)
        return q if np.linalg.norm(target - self.fk(side, q)[:3, 3]) < tol else None

    def ik_line(self, side, Ta, Tb, seed, step=0.01):
        """Joint waypoints along the straight Cartesian line Ta -> Tb (orientation slerped), every `step` m."""
        n = max(2, int(math.ceil(max(np.linalg.norm(Tb[:3, 3] - Ta[:3, 3]) / step, 1))) + 1)
        sl = Slerp([0, 1], Rotation.from_matrix([Ta[:3, :3], Tb[:3, :3]]))
        qs, q = [], np.asarray(seed, dtype=np.float64)
        for s in np.linspace(0, 1, n)[1:]:
            T = _T(sl([s]).as_matrix()[0], (1 - s) * Ta[:3, 3] + s * Tb[:3, 3])
            qn = self.ik(side, T, q)
            if qn is None or np.abs(qn - q).max() > 0.5:
                return None
            qs.append(qn)
            q = qn
        return qs

    def path(self, side, q_a, xa, xb, step=0.01):
        """Joint waypoints moving the TCP on the straight line xa -> xb with j1-j3 only (wrist joints fixed, as in the
        real demos and the table expert): the IK solver does not keep its branch between nearby poses."""
        n = max(1, int(math.ceil(np.linalg.norm(np.asarray(xb) - np.asarray(xa)) / step)))
        qs, q = [], np.asarray(q_a, dtype=np.float64)
        for s_ in np.linspace(0, 1, n + 1)[1:]:
            q = self.reach(side, q, (1 - s_) * np.asarray(xa) + s_ * np.asarray(xb))
            if q is None:
                return None
            qs.append(q)
        return qs

    def approach_path(self, side, q_g, Tg, Tpre):
        """[q_pre, ..., q_g]: the pre-grasp by IK (exact orientation) when it stays on q_g's branch (joint interpolation
        to the grasp, 5-8 cm, nearly straight), else the straight j1-j3 path."""
        qp = self.ik(side, Tpre, q_g)
        if qp is not None and np.abs(qp - q_g).max() < 0.6:
            return [qp, q_g]
        line = self.path(side, q_g, Tg[:3, 3], Tpre[:3, 3], 0.01)
        if not line:
            return None
        return line[::-1] + [q_g]

    def toppra(self, side, qs, n):
        mg = MotionGenerator(cfg=MotionGenCfg(planner_cfg=ToppraPlannerCfg(robot_uid=self.env.robot.uid)))
        st = [PlanState.single(qpos=torch.as_tensor(q, dtype=torch.float32), move_type=MoveType.JOINT_MOVE) for q in qs]
        ret = mg.generate(target_states=st, options=MotionGenOptions(control_part=f"{side}_arm", plan_opts=ToppraPlanOptions(sample_interval=int(n))))
        out = ret.positions[0].cpu().numpy().astype(np.float64)
        if out.shape[0] != n:
            t0, t1 = np.linspace(0, 1, out.shape[0]), np.linspace(0, 1, n)
            out = np.stack([np.interp(t1, t0, out[:, j]) for j in range(out.shape[1])], 1)
        return out

    def segment(self, side, qs, n):
        """Samples of a rest-to-rest segment through qs (first sample = qs[0] excluded), stretched if too fast."""
        qs = [np.asarray(q, dtype=np.float64) for q in qs]
        if max(np.abs(b - a).max() for a, b in zip(qs, qs[1:])) < 1e-4:
            return np.repeat(qs[-1][None], max(1, int(n)), 0)
        n = max(2, int(n))
        while True:
            tr = self.toppra(side, qs, n + 1)
            stp = np.abs(np.diff(tr, axis=0)).max()
            if stp <= self.cfg["max_step"] or n > 900:
                return tr[1:]
            n = int(math.ceil(n * stp / self.cfg["max_step"])) + 1

    def segment_smooth(self, side, qs, n):
        """Like segment, but timed with a quintic (minimum-jerk) profile along the joint-space polyline through qs:
        zero velocity and acceleration at both ends, so a hanging basket is not jerked into swinging."""
        qs = np.array([np.asarray(q, dtype=np.float64) for q in qs])
        dl = np.linalg.norm(np.diff(qs, axis=0), axis=1)
        if dl.sum() < 1e-4:
            return np.repeat(qs[-1][None], max(1, int(n)), 0)
        cum = np.concatenate([[0.0], np.cumsum(dl)]) / dl.sum()
        n = max(2, int(n))
        while True:
            tau = np.linspace(0.0, 1.0, n + 1)
            sv = 10 * tau ** 3 - 15 * tau ** 4 + 6 * tau ** 5
            tr = np.stack([np.interp(sv, cum, qs[:, j]) for j in range(qs.shape[1])], 1)
            stp = np.abs(np.diff(tr, axis=0)).max()
            if stp <= self.cfg["max_step"] or n > 900:
                return tr[1:]
            n = int(math.ceil(n * stp / self.cfg["max_step"])) + 1

    # ---------------------------------------------------------------- sampling
    def sample(self):
        g, c = self.rng, self.cfg
        L = {k: (_ui(g, c[k]) if k.endswith("_n") or k in ("L_delay", "L_close_n") else _u(g, c[k]))
             for k in ("L_delay", "L0_n", "L_back", "L1_n", "L_grasp_h", "L_pitch", "L_g_pre", "L_close_n", "L_lift_h",
                       "L2_n", "L3_n", "L_drop_dy", "L_drop_dx", "L4_n", "L_rel_dz", "L_open_n", "L_g_rel", "L_open_down",
                       "L5_n")}
        L["park_q"] = [_u(g, (c["L_park_q"][0][i], c["L_park_q"][1][i])) for i in range(6)]
        R = {k: (_ui(g, c[k]) if k.endswith("_n") or k in ("R_delay", "R_close_n") else _u(g, c[k]))
             for k in ("R_delay", "R0_n", "R_wait_back", "R_wait_up", "R1a_n", "R_back", "R1b_n", "R_pitch", "R_g_pre",
                       "R_handle_dx", "R_close_n", "R_lift", "R2_n", "R_bottom_open", "R4_n", "R_open_n", "R_g_rel",
                       "R_open_down", "R5_n")}
        # mass A/B (11-12 v4): group B (light 25 g basket) releases 2.0-3.5 cm up, group A in the real 0.5-3.5 cm
        grp = ((getattr(self.env, "_hb", None) or {}).get("mass") or {}).get("group")
        if grp == "B" and c.get("R_bottom_open_B"):
            R["R_bottom_open"] = _u(g, c["R_bottom_open_B"])
        R["mass_group"] = grp
        if c.get("R_carry_v"):
            R["R_carry_v"] = _u(g, c["R_carry_v"])
        if c.get("R_release_gap"):
            R["R_release_gap"] = _u(g, c["R_release_gap"])
        # A/B trial (11-12): the carry changes (put distance cap, time from distance, quintic timing) only in a random
        # share p_carry_fix of the episodes; R["carry_fix"] goes to the ledger with the other parameters
        R["carry_fix"] = bool(g.random() < c["p_carry_fix"]) if "p_carry_fix" in c else True
        p = {"L": L, "R": R, "dep_off": _ui(g, c["dep_off"]),
             "overlap": bool(g.random() < c["p_overlap"]), "overlap_lead": _ui(g, c["overlap_lead"]),
             "overlap_after": _ui(g, c["overlap_after"])}
        u = g.random()
        p["corr"] = "A" if u < c["p_corr_a"] else ("B" if u < c["p_corr_a"] + c["p_corr_b"] else None)
        if p["corr"]:
            p["corr_off"] = _u(g, c["corr_off"]) * (1 if g.random() < 0.5 else -1)
            p["corr_hover"], p["corr_n"] = _ui(g, c["corr_hover"]), _ui(g, c["corr_n"])
        return p

    # ---------------------------------------------------------------- scene
    def scene(self):
        env = self.env
        hb = getattr(env, "_hb", None) or {}
        Tm = env.sim.get_rigid_object("milk").get_local_pose(to_matrix=True)[0].cpu().numpy().astype(np.float64)
        Tb = env.sim.get_rigid_object("basket").get_local_pose(to_matrix=True)[0].cpu().numpy().astype(np.float64)
        return Tm, Tb, float(hb.get("milk_scale", 1.0)), float(hb.get("basket_scale", 1.0)), hb

    @staticmethod
    def handle_point(Tb, sb, dx):
        """World point on the handle centre line at dx (m, along the handle) from the middle."""
        # BASKET values are already in the pose frame at body scale [1, 0.5, 1] (x 1, y up); only the +-5% layout scale sb
        xs, ys = zip(*BASKET["handle_c"])
        y = float(np.interp(dx / sb, xs, ys))
        return Tb[:3, :3] @ np.array([dx, y * sb, 0.0]) + Tb[:3, 3]

    # ---------------------------------------------------------------- layout pre-check
    def precheck(self, n=None):
        """Quick test of the current layout before the full planning (~13 s per attempt). Each arm is tested on its
        own over a fixed grid of grasp pitches (precheck_pitches values across the configured range), so the layout
        is only rejected when no pitch works for an arm:
        left: grasp IK, then the release point above the drop (position only, wrist locked, via the point above it as
        plan() goes); right: handle grasp IK (handle offsets -1.5 / 0 / +1.5 cm), then the lift as in plan().
        Returns (ok, info): info["fails"] lists the failing check per arm, info["margin"] the joint margin of the
        accepted solutions (smallest over both arms)."""
        c, tz = self.cfg, TABLE_Z
        k = int(n or c.get("precheck_pitches", 6))
        Tm, Tb, sm, sb, _ = self.scene()
        lim = {s: self.env.robot.body_data.qpos_limits[0, self.ids[s]].cpu().numpy() for s in ("left", "right")}
        marg = lambda s, q: float(np.min(np.minimum(q - lim[s][:, 0], lim[s][:, 1] - q)))
        mid = lambda key: 0.5 * (c[key][0] + c[key][1])
        fails, ms = [], []
        # ---- left: milk grasp, then the release above the drop point
        mx = Tm[:3, 0].copy(); mx[2] = 0; mx /= np.linalg.norm(mx)
        my = np.array([-mx[1], mx[0], 0.0])
        to_milk = Tm[:2, 3] - ARM_BASE["left"]
        gh = min(mid("L_grasp_h"), 2 * MILK_HALF[2] * sm - 0.016)
        Pg = np.array([Tm[0, 3], Tm[1, 3], tz + gh])
        hx = Tb[:3, 0].copy(); hx[2] = 0; hx /= np.linalg.norm(hx)
        drop = self._precheck_drop(Tb, sb, sm, mx, my, hx)
        left, why = None, "L_ik_grasp"
        for pitch in np.linspace(c["L_pitch"][0], c["L_pitch"][1], k):
            for h in sorted([my, -my], key=lambda h: -np.dot(h[:2], to_milk)):
                Rg = _tool_R(_approach(h, pitch), mx)
                qg = self.ik_seeded("left", _T(Rg, Pg), [self.seed_towards("left", Pg, GRASP_SEED["left"]), GRASP_SEED["left"]])
                if qg is None:
                    continue
                if drop is None:                       # no drop point inside the rim found: not judged here
                    left = [qg]
                    break
                why = "L_ik_release"
                qa = self.reach("left", qg, np.array([drop[0], drop[1], tz + mid("L_lift_h")]))
                qrel = self.reach("left", qa, np.array([drop[0], drop[1], tz + gh + mid("L_rel_dz")])) if qa is not None else None
                if qrel is not None:
                    left = [qg, qrel]
                    break
            if left:
                break
        if left is None:
            fails.append(why)
        else:
            ms += [marg("left", q) for q in left]
        # ---- right: handle grasp, then the lift
        right, why = None, "R_ik_grasp"
        for pitch in np.linspace(c["R_pitch"][0], c["R_pitch"][1], k):
            for dx in (0.0, -0.015, 0.015):
                Ph = self.handle_point(Tb, sb, dx)
                to_b = Ph[:2] - ARM_BASE["right"]
                for h in sorted([hx, -hx], key=lambda h: -np.dot(h[:2], to_b)):
                    Rr = _tool_R(_approach(h, pitch), np.array([-h[1], h[0], 0.0]))
                    qr = self.ik_seeded("right", _T(Rr, Ph), [self.seed_towards("right", Ph, GRASP_SEED["right"]), GRASP_SEED["right"]])
                    if qr is None:
                        continue
                    why = "R_ik_lift"
                    lift = mid("R_lift")
                    if c.get("lift_keep_pose"):
                        Tq = self.fk_batch("right", np.asarray(qr)[None])[0]
                        ql = self.path_pose("right", qr, Tq, Tq[:3, 3] + np.array([0, 0, lift]), None, 0.025,
                                            tol_deg=c.get("lift_rot_tol", 3.0))
                        ql = ql[-1] if ql else None
                    else:
                        ql = self.reach("right", qr, Ph + np.array([0, 0, lift]))
                    if ql is not None:
                        right = [qr, np.asarray(ql)]
                        break
                if right:
                    break
            if right:
                break
        if right is None:
            fails.append(why)
        else:
            ms += [marg("right", q) for q in right]
        m = round(min(ms), 3) if ms else None
        ok = not fails and (m is None or m >= c.get("precheck_margin", 0.0))
        return ok, {"fails": fails, "margin": m}

    def _precheck_drop(self, Tb, sb, sm, mx, my, hx):
        """A drop point inside the rim by the rule of plan() (None if 50 draws find none)."""
        c = self.cfg
        diag = math.hypot(MILK_HALF[0], MILK_HALF[1]) * sm
        for _ in range(50):
            dx, dy = _u(self.rng, c["L_drop_dx"]), _u(self.rng, c["L_drop_dy"])
            v = np.array([dx, dy])
            span = abs(float(np.dot(v, mx[:2]))) + c["L_finger_span"]
            if (np.linalg.norm(v) + diag <= BASKET["rim_r"] * sb - c["rim_margin"]
                    and math.hypot(span, float(np.dot(v, my[:2]))) <= BASKET["rim_r"] * sb - 0.01
                    and abs(v[0] * hx[1] - v[1] * hx[0]) >= c["L_drop_handle_clear"]):
                return Tb[:3, 3] + np.array([dx, dy, 0.0])
        return None

    # ---------------------------------------------------------------- planning
    def plan(self, p=None):
        """One planning attempt. With stage_retries > 1 (config) a failed arm stage draws only that arm's parameters
        again (left: milk grasp .. lift-off; right: handle grasp .. retreat, also after a right-side failure of the
        assembly and its checks), up to stage_retries times each; the parameters keep their configured ranges and
        rejected draws are dropped, as when the whole attempt is drawn again. The assembled episode is always checked
        in full (timing, joint margins, clearance at every step)."""
        p = p or self.sample()
        env, c = self.env, self.cfg
        Tm, Tb, sm, sb, hb = self.scene()
        q_all = env.robot.get_qpos()[0].cpu().numpy().astype(np.float64)
        q0 = {s: q_all[self.ids[s]].copy() for s in ("left", "right")}
        g0 = getattr(env, "_hb_g0", {"left": 1.0, "right": 1.0})
        n_st = max(1, int(c.get("stage_retries", 1)))
        self.last_stage_tries = {"left": 0, "right": 0}
        for i in range(n_st):
            self.last_stage_tries["left"] += 1
            lv = self._plan_left(p["L"], Tm, Tb, sm, sb)
            if isinstance(lv, dict):
                break
            if i + 1 < n_st:
                p["L"] = self.sample()["L"]
        else:
            return None, lv
        why = None
        for j in range(n_st):
            self.last_stage_tries["right"] += 1
            rv = self._plan_right(p["R"], Tb, sb, lv["hx"], p.get("put_xy"))
            if isinstance(rv, dict):
                act, meta = self._plan_assemble(p, Tm, Tb, sm, sb, hb, q0, g0, lv, rv)
                if act is not None:
                    meta["stage_tries"] = dict(self.last_stage_tries)
                    return act, meta
                why = meta
                if not self._right_redraw_helps(why):
                    return None, why
            else:
                why = rv
            if j + 1 < n_st:
                p["R"] = self.sample()["R"]
        return None, why

    @staticmethod
    def _right_redraw_helps(why):
        """Assembly failures a new right-arm draw can fix: right-arm limits and timing, clearance failures that involve
        the right arm or both arms (not left-only ones)."""
        if why.startswith(("right_", "R_")):
            return True
        if why.startswith("clear_"):
            return any(not x.startswith("left_") for x in why[6:].split("+"))
        return False

    def _plan_left(self, L, Tm, Tb, sm, sb):
        """Left arm geometry (milk grasp .. lift-off): dict of the planned values, or the failure reason."""
        c, tz = self.cfg, TABLE_Z
        # ---------------- left: milk grasp
        mx = Tm[:3, 0].copy(); mx[2] = 0; mx /= np.linalg.norm(mx)           # closing direction (51 mm faces)
        my = np.array([-mx[1], mx[0], 0.0])
        to_milk = Tm[:2, 3] - ARM_BASE["left"]
        Pg = np.array([Tm[0, 3], Tm[1, 3], tz + L["L_grasp_h"]])
        if Pg[2] > tz + 2 * MILK_HALF[2] * sm - 0.015:
            return "L_grasp_above_box"
        cands = sorted([my, -my], key=lambda h: -np.dot(h[:2], to_milk))   # approach from the arm side first
        best = None
        for h in cands:
            z = _approach(h, L["L_pitch"])
            Rg = _tool_R(z, mx)
            Tg = _T(Rg, Pg)
            qg = self.ik_seeded("left", Tg, [self.seed_towards("left", Pg, GRASP_SEED["left"]), GRASP_SEED["left"]])
            if qg is not None:
                best = (Rg, Tg, qg)
                break
        if best is None:
            return "L_ik_grasp"
        Rg, Tg, qg = best
        Tpre = _T(Rg, Pg - L["L_back"] * Rg[:, 2])
        appr = self.approach_path("left", qg, Tg, Tpre)
        if not appr:
            return "L_ik_approach"
        qpre = appr[0]
        appr = appr[1:]                                     # pre-grasp -> grasp (qpre excluded)
        # lift, move above the drop point, lower
        Tlift = _T(Rg, np.array([Pg[0], Pg[1], tz + L["L_lift_h"]]))
        lift = self.path("left", qg, Tg[:3, 3], Tlift[:3, 3], 0.01)
        if not lift:
            return "L_ik_lift"
        hx = Tb[:3, 0].copy(); hx[2] = 0; hx /= np.linalg.norm(hx)
        # drop point: real offsets are relative to the right hand's handle grasp, not always the basket centre; redraw
        # until the carton fits inside the rim
        diag = math.hypot(MILK_HALF[0], MILK_HALF[1]) * sm
        for _ in range(50):
            drop = Tb[:3, 3] + np.array([L["L_drop_dx"], L["L_drop_dy"], 0.0])
            v = drop[:2] - Tb[:2, 3]
            off_handle = abs(v[0] * hx[1] - v[1] * hx[0])            # distance to the handle line (through the centre)
            # the open fingers reach L_finger_span along the closing direction (mx): keep them 1 cm inside the rim
            span = abs(float(np.dot(v, mx[:2]))) + c["L_finger_span"]
            if (np.linalg.norm(v) + diag <= BASKET["rim_r"] * sb - c["rim_margin"]
                    and math.hypot(span, float(np.dot(v, my[:2]))) <= BASKET["rim_r"] * sb - 0.01
                    and off_handle >= c["L_drop_handle_clear"]):
                break
            L["L_drop_dx"], L["L_drop_dy"] = _u(self.rng, c["L_drop_dx"]), _u(self.rng, c["L_drop_dy"])
        else:
            return "L_drop_outside_rim"
        # release height: the spec value first; raised in 1.5 cm steps (up to the spec maximum) while the open gripper
        # at the release would come closer than obj_place + 3 mm to the basket (the gripper's back half rests on the rim
        # when the TCP is below the rim)
        Tabove = _T(Rg, np.array([drop[0], drop[1], tz + L["L_lift_h"]]))
        move = self.path("left", lift[-1], Tlift[:3, 3], Tabove[:3, 3], 0.015)
        if not move:
            return "L_ik_move"
        floor_tcp = Tb[2, 3] + c["milk_floor"] * sb + 0.003 + L["L_grasp_h"]
        open_down0 = L["L_open_down"]
        for _try in range(8):
            rel_z = tz + L["L_grasp_h"] + L["L_rel_dz"]         # TCP height when the opening starts
            # lowering while opening stops with the milk bottom >= 3 mm above the basket floor
            L["L_open_down"] = max(0.0, min(open_down0, rel_z - floor_tcp))
            open_z = rel_z - L["L_open_down"]
            if open_z - L["L_grasp_h"] < Tb[2, 3] + c["milk_floor"] * sb + 0.003:
                return "L_release_below_floor"
            Trel = _T(Rg, np.array([drop[0], drop[1], rel_z]))
            down = self.path("left", move[-1], Tabove[:3, 3], Trel[:3, 3], 0.01)
            if not down:
                return "L_ik_down"
            Topen = _T(Rg, np.array([drop[0], drop[1], open_z]))
            odown = self.path("left", down[-1], Trel[:3, 3], Topen[:3, 3], 0.005) if L["L_open_down"] > 1e-3 else [down[-1]]
            if not odown:
                return "L_ik_open_down"
            d_rel = self._left_basket_dist(odown[-1], L["L_g_rel"], Tb, sb)
            if not c["clearance"] or d_rel >= c["clearance"]["obj_place"] + 0.003:
                break
            if L["L_rel_dz"] + 0.015 > c["L_rel_dz"][1]:
                return "L_release_rim"
            L["L_rel_dz"] += 0.015
        else:
            return "L_release_rim"
        # lift-off: straight up until the fingertip is 3 cm above the rim and the handle
        top = Tb[2, 3] + max(BASKET["rim_h"], BASKET["handle_top"]) * sb + 0.03
        Tup = _T(Rg, np.array([drop[0], drop[1], max(top, open_z + 0.03)]))
        up = self.path("left", odown[-1], Topen[:3, 3], Tup[:3, 3], 0.01)
        if not up:
            return "L_ik_liftoff"
        qpark = np.array(L["park_q"], dtype=np.float64)
        return {k: v for k, v in locals().items() if k != "self"}

    def _plan_right(self, R, Tb, sb, hx, put_xy=None):
        """Right arm geometry (handle grasp .. retreat): dict of the planned values, or the failure reason."""
        c = self.cfg
        # ---------------- right: handle grasp
        Ph = self.handle_point(Tb, sb, R["R_handle_dx"])
        to_b = Ph[:2] - ARM_BASE["right"]
        hcands = sorted([hx, -hx], key=lambda h: -np.dot(h[:2], to_b))        # approach along the handle, away from the arm
        best = None
        for h in hcands:
            z = _approach(h, R["R_pitch"])
            ycl = np.array([-h[1], h[0], 0.0])                                 # close across the handle
            Rr = _tool_R(z, ycl)
            Tr = _T(Rr, Ph)
            qr = self.ik_seeded("right", Tr, [self.seed_towards("right", Ph, GRASP_SEED["right"]), GRASP_SEED["right"]])
            if qr is not None:
                best = (Rr, Tr, qr)
                break
        if best is None:
            return "R_ik_grasp"
        Rr, Tr, qr = best
        Trpre = _T(Rr, Ph - R["R_back"] * Rr[:, 2])
        rappr = self.approach_path("right", qr, Tr, Trpre)
        if not rappr:
            return "R_ik_approach"
        qrpre = rappr[0]
        rappr = rappr[1:]
        hb_back = Rr[:, 2].copy(); hb_back[2] = 0; hb_back /= np.linalg.norm(hb_back)
        Pw = Ph - R["R_wait_back"] * hb_back + np.array([0, 0, R["R_wait_up"]])
        qwait = self.path("right", qrpre, Trpre[:3, 3], Pw, 0.015)
        qwait = qwait[-1] if qwait else None
        if qwait is None:
            return "R_ik_wait"
        # lift, move to the put-down point (basket translated, same yaw), lower until the bottom is R_bottom_open up
        Trl = _T(Rr, Ph + np.array([0, 0, R["R_lift"]]))
        if c.get("lift_keep_pose"):   # 11-12: the lift keeps the hand's orientation (real: 2 deg median 1 s after the close)
            Tq = self.fk_batch("right", np.asarray(qr)[None])[0]
            # up to lift_rot_tol deg of turn allowed (real: 1.6 deg median, 3.3 p90 1 s after the close); exact
            # orientation failed whenever j5 sat near its limit at the grasp, and the layout then failed all attempts
            rlift = self.path_pose("right", qr, Tq, Tq[:3, 3] + np.array([0, 0, R["R_lift"]]), None, 0.01,
                                   tol_deg=c.get("lift_rot_tol", 3.0))
            if rlift:
                Trl = _T(Rr, self.fk_batch("right", np.asarray(rlift[-1])[None])[0][:3, 3])
        else:
            rlift = self.path("right", qr, Tr[:3, 3], Trl[:3, 3], 0.01)
        if not rlift:
            return "R_ik_lift"
        bx0, by0 = Tb[0, 3], Tb[1, 3]
        (x0, y0), (x1, y1) = self.cfg["R_put_box"]
        put = np.array(put_xy, dtype=np.float64) if put_xy is not None else None   # range scans
        best = None
        for _ in range(0 if put is not None else 60):
            # targets 2 cm inside the put box (acceptance keeps the box + 2 cm; 11-12 trial: 10/190 landed outside)
            ins = self.cfg.get("R_put_inset", 0.02)
            cand = np.array([self.rng.uniform(x0 + ins, x1 - ins), self.rng.uniform(y0 + ins, y1 - ins)])
            dd = float(np.linalg.norm(cand - np.array([bx0, by0])))
            if dd < self.cfg["R_put_min_disp"]:
                continue
            # real carries 0.15-0.34 m (right grasp to release, 59 demos); far basket starts take the nearest target
            if dd <= (self.cfg.get("R_put_max_disp", 9.0) if R.get("carry_fix", True) else 9.0):
                put = cand
                break
            if best is None or dd < best[0]:
                best = (dd, cand)
        if put is None and best is not None:
            put = best[1]
        if put is None:
            return "R_put_no_target"
        d_put = np.array([put[0] - bx0, put[1] - by0, 0.0])
        Tabv = _T(Rr, Trl[:3, 3] + d_put)
        if c.get("carry_rot") and c.get("lift_keep_pose"):
            # 11-12: the hand turns as in a real demo (rotation from the close to the release, applied 85 % by the end
            # of the carry, all by the release) and the release height puts the basket's lowest bottom point
            # R_release_gap above the table; the basket hangs rigidly in the hand (measured: < 1 deg relative turn)
            from scipy.spatial.transform import Rotation as _Ro
            bank = c["carry_rot"]
            ri = int(self.rng.integers(len(bank)))
            w = np.asarray(bank[ri], dtype=np.float64)
            R["carry_rot_idx"], R["carry_rot_deg"] = ri, float(np.degrees(np.linalg.norm(w)))
            Tg = self.fk_batch("right", np.asarray(qr)[None])[0]          # hand at the close (basket on the table)
            Tl = self.fk_batch("right", np.asarray(rlift[-1])[None])[0]   # after the lift (same orientation)
            R3e = _Ro.from_rotvec(0.85 * w).as_matrix() @ Tl[:3, :3]
            Re = _Ro.from_rotvec(w).as_matrix() @ Tl[:3, :3]
            rmove = self.path_pose("right", rlift[-1], Tl, Tl[:3, 3] + d_put, R3e, 0.015)
            if not rmove:
                return "R_ik_move"
            rel = np.linalg.inv(Tg) @ Tb                                    # basket in the hand frame
            a = np.linspace(0, 2 * math.pi, 24, endpoint=False)
            rb = 0.115 * sb                                                 # bottom rim radius (kago3, body x/z scale 1)
            bot = np.stack([rb * np.cos(a), np.full(24, BASKET.get("bottom_y", -0.0011) * sb), rb * np.sin(a), np.ones(24)], 1)
            Th = np.eye(4); Th[:3, :3] = Re; Th[:3, 3] = Tg[:3, 3] + d_put  # hand at the grasp height, release pose
            low0 = float(((Th @ rel) @ bot.T)[2].min())
            gap = float(R.get("R_release_gap", 0.0))
            Th[2, 3] += TABLE_Z + gap - low0
            R["R_bottom_open"] = float(Th[2, 3] - Tg[2, 3])                 # hand height above the grasp height
            lo_h, hi_h = c.get("R_release_h", (0.0, 9.0))                   # real 0.7-3.4 cm (59 demos)
            if not lo_h <= R["R_bottom_open"] <= hi_h:
                return "R_release_height"
            Tmv = np.eye(4); Tmv[:3, :3] = R3e; Tmv[:3, 3] = Tl[:3, 3] + d_put   # hand above the put point (not the milk pose Tm)
            rdown = self.path_pose("right", rmove[-1], Tmv, Th[:3, 3], Re, 0.01)
            if not rdown:
                return "R_ik_down"
            Tro = Th
            Trod = Th.copy(); Trod[2, 3] -= min(R["R_open_down"], gap)
            rodown = self.path_pose("right", rdown[-1], Th, Trod[:3, 3], None, 0.004)
            if not rodown:
                return "R_ik_open_down"
        else:
            rmove = self.path("right", rlift[-1], Trl[:3, 3], Tabv[:3, 3], 0.015)
            if not rmove:
                return "R_ik_move"
            Tro = _T(Rr, Ph + d_put + np.array([0, 0, R["R_bottom_open"]]))
            rdown = self.path("right", rmove[-1], Tabv[:3, 3], Tro[:3, 3], 0.01)
            if not rdown:
                return "R_ik_down"
            Trod = _T(Rr, Tro[:3, 3] - np.array([0, 0, min(R["R_open_down"], R["R_bottom_open"])]))
            rodown = self.path("right", rdown[-1], Tro[:3, 3], Trod[:3, 3], 0.004)
            if not rodown:
                return "R_ik_open_down"
        Tru = _T(Rr, Trod[:3, 3] + np.array([0, 0, (BASKET["handle_top"] - BASKET["handle_c"][2][1]) * sb + 0.05 + 0.02]))
        rup = self.path("right", rodown[-1], Trod[:3, 3], Tru[:3, 3], 0.01)
        if not rup:
            return "R_ik_liftoff"
        Pret = Tru[:3, 3] - 0.06 * hb_back + np.array([0, 0, 0.06])
        qret = self.reach("right", rup[-1], Pret, free=(0, 1, 2), tol=0.01)
        if qret is None:
            return "R_ik_retreat"
        return {k: v for k, v in locals().items() if k != "self"}

    def _plan_assemble(self, p, Tm, Tb, sm, sb, hb, q0, g0, lv, rv):
        """Timing of both arms, grippers, joint margins and the clearance check of the whole episode."""
        env, c = self.env, self.cfg
        L, R = p["L"], p["R"]
        mx, Rg, Tpre, qpre, appr, qg, lift, move, down, odown, up, qpark, drop, Pg = (lv[k] for k in (
            "mx", "Rg", "Tpre", "qpre", "appr", "qg", "lift", "move", "down", "odown", "up", "qpark", "drop", "Pg"))
        Rr, Trpre, qrpre, rappr, qwait, qr, rlift, rmove, rdown, rodown, rup, qret, d_put, put, Ph = (rv[k] for k in (
            "Rr", "Trpre", "qrpre", "rappr", "qwait", "qr", "rlift", "rmove", "rdown", "rodown", "rup", "qret", "d_put",
            "put", "Ph"))
        # ---------------- timing (left)
        A, GA = [], []                                 # (name, joints) parts and gripper per part
        g_pre_L, g_rel_L = L["L_g_pre"], L["L_g_rel"]

        def add(parts, name, x):
            parts.append((name, np.asarray(x, dtype=np.float64).reshape(-1, 6)))

        add(A, "delay", np.repeat(q0["left"][None], max(1, L["L_delay"]), 0))
        corr = {}
        if p["corr"] == "A":
            Toff = _T(Rg, Tpre[:3, 3] + p["corr_off"] * mx)
            qoff = self.reach("left", qpre, Toff[:3, 3])
            if qoff is None:
                return None, "L_ik_corr"
            add(A, "L0", self.segment("left", [q0["left"], qoff], L["L0_n"]))
            add(A, "corr", np.concatenate([np.repeat(qoff[None], p["corr_hover"], 0),
                                           self.segment("left", [qoff, qpre], p["corr_n"])]))
        else:
            add(A, "L0", self.segment("left", [q0["left"], qpre], L["L0_n"]))
        add(A, "L1", self.segment("left", [qpre] + appr, L["L1_n"]))
        add(A, "close", np.repeat(qg[None], L["L_close_n"], 0))
        add(A, "L2", self.segment("left", [qg] + lift, L["L2_n"]))
        add(A, "L3", self.segment("left", [lift[-1]] + move, L["L3_n"]))
        add(A, "L4", self.segment("left", [move[-1]] + down, L["L4_n"]))
        add(A, "open", self.segment("left", [down[-1]] + odown, L["L_open_n"]) if len(odown) > 1 or L["L_open_down"] > 1e-3
            else np.repeat(down[-1][None], L["L_open_n"], 0))
        add(A, "L5up", self.segment("left", [odown[-1]] + up, max(6, L["L5_n"] // 2)))
        add(A, "L5", self.segment("left", [up[-1], qpark], L["L5_n"]))
        bL = self._bounds(A)
        s234 = sum(bL[n][1] - bL[n][0] for n in ("L2", "L3", "L4"))
        if not (c["L_sum234"][0] <= s234 <= c["L_sum234"][1]):
            return None, "L_sum234"
        t_open_L = bL["open"][0]
        t_clear_L = bL["L5up"][1]                       # left fingers above the rim and the handle
        # ---------------- timing (right)
        B = []
        add(B, "delay", np.repeat(q0["right"][None], max(1, R["R_delay"]), 0))
        add(B, "R0", self.segment("right", [q0["right"], qwait], R["R0_n"]))
        arr = sum(len(x) for _, x in B)
        r1 = []
        if p["corr"] == "B":
            Toff = _T(Rr, Trpre[:3, 3] + p["corr_off"] * Rr[:, 1])
            qoff = self.reach("right", qrpre, Toff[:3, 3])
            if qoff is None:
                return None, "R_ik_corr"
            r1 += [("R1a", self.segment("right", [qwait, qoff], R["R1a_n"])),
                   ("corr", np.concatenate([np.repeat(qoff[None], p["corr_hover"], 0), self.segment("right", [qoff, qrpre], p["corr_n"])]))]
        else:
            r1 += [("R1a", self.segment("right", [qwait, qrpre], R["R1a_n"]))]
        r1 += [("R1b", self.segment("right", [qrpre] + rappr, R["R1b_n"]))]
        n_r1 = sum(len(x) for _, x in r1)
        kind = "normal"
        if p["overlap"]:
            dep = t_open_L - p["overlap_lead"] - R["R_close_n"] - n_r1
            if dep >= arr:
                kind = "overlap"
        if kind == "normal":
            dep = max(arr, t_open_L + p["dep_off"])
        add(B, "wait", np.repeat(qwait[None], max(0, dep - arr), 0))
        for nm, x in r1:
            add(B, nm, x)
        add(B, "close", np.repeat(qr[None], R["R_close_n"], 0))
        t_hold_end = sum(len(x) for _, x in B)
        if kind == "overlap":
            t_hold_end = max(t_hold_end, t_clear_L + p["overlap_after"])
        add(B, "hold", np.repeat(qr[None], max(0, t_hold_end - sum(len(x) for _, x in B)), 0))
        nR2 = R["R2_n"]
        nR4 = R["R4_n"]
        lo3, hi3 = max(10, c["R_sum234"][0] - nR2 - nR4), c["R_sum234"][1] - nR2 - nR4
        if hi3 < lo3:
            return None, "R_sum234"
        if c.get("R_carry_v") and R.get("carry_fix", True):   # real: 0.0038-0.0054 m/step (p25-p75) from grasp to release
            n3 = int(round(float(np.linalg.norm(d_put[:2])) / R["R_carry_v"])) - nR2 - nR4
            n3 = int(np.clip(n3, lo3, hi3))
        else:
            n3 = _ui(self.rng, (lo3, hi3))
        seg = self.segment_smooth if c.get("carry_smooth") and R.get("carry_fix", True) else self.segment
        add(B, "R2", seg("right", [qr] + rlift, nR2))
        add(B, "R3", seg("right", [rlift[-1]] + rmove, n3))
        add(B, "R4", seg("right", [rmove[-1]] + rdown, nR4))
        add(B, "open", self.segment("right", [rdown[-1]] + rodown, R["R_open_n"]))
        add(B, "R5up", self.segment("right", [rodown[-1]] + rup, max(5, R["R5_n"] // 2)))
        add(B, "R5", self.segment("right", [rup[-1], qret], R["R5_n"]))
        bR = self._bounds(B)
        s234 = sum(bR[n][1] - bR[n][0] for n in ("R2", "R3", "R4"))
        if not (c["R_sum234"][0] <= s234 <= c["R_sum234"][1] + 10):   # segments may be stretched by max_step
            return None, "R_sum234_after_stretch"
        T = bR["R5"][1]
        if T < bL["L5"][1]:
            return None, "left_not_done"
        if not (c["total"][0] <= T <= c["total"][1]):
            return None, "total_len"
        if bR["R2"][0] < t_clear_L:
            return None, "right_lifts_before_left_clear"
        armL = self._concat(A, T)
        armR = self._concat(B, T)
        bL["park"] = (bL["L5"][1], T)
        bR["end"] = (T, T)
        # grippers
        gL = np.full(T, float(g0["left"]))
        a0, a1 = bL["L0"]
        gL[a0:a1] = np.linspace(g0["left"], g_pre_L, a1 - a0)
        gL[a1:] = g_pre_L
        c0, c1 = bL["close"]
        gL[c0:c1] = np.linspace(g_pre_L, 0.0, c1 - c0 + 1)[1:]
        gL[c1:] = 0.0
        o0, o1 = bL["open"]
        gL[o0:o1] = np.linspace(0.0, g_rel_L, o1 - o0 + 1)[1:]
        gL[o1:] = g_rel_L
        gR = np.full(T, float(g0["right"]))
        a0, a1 = bR["R0"]
        gR[a0:a1] = np.linspace(g0["right"], R["R_g_pre"], a1 - a0)
        gR[a1:] = R["R_g_pre"]
        c0, c1 = bR["close"]
        gR[c0:c1] = np.linspace(R["R_g_pre"], 0.0, c1 - c0 + 1)[1:]
        gR[c1:] = 0.0
        o0, o1 = bR["open"]
        gR[o0:o1] = np.linspace(0.0, R["R_g_rel"], o1 - o0 + 1)[1:]
        gR[o1:] = R["R_g_rel"]
        act = np.zeros((T, 14), dtype=np.float32)
        act[:, 0:6], act[:, 6], act[:, 7:13], act[:, 13] = armL, gL, armR, gR
        # joint-limit margin near the objects (left: approach .. lift-off, right: approach .. lift-off); the zero start
        # itself sits on j2's lower limit, so the whole episode is not checked
        if c["plan_limit_margin"] is not None:
            for side, off, (k0, k1) in (("left", 0, (bL["L1"][0], bL["L5up"][1])), ("right", 7, (bR["R1b"][0], bR["R5up"][1]))):
                lim = env.robot.body_data.qpos_limits[0, self.ids[side]].cpu().numpy()
                x = act[k0:k1, off:off + 6].astype(np.float64)
                if np.minimum(x - lim[:, 0], lim[:, 1] - x).min() < c["plan_limit_margin"]:
                    return None, f"{side}_plan_limits"
        prev = np.concatenate([q0["left"], [g0["left"]], q0["right"], [g0["right"]]])
        steps = np.abs(np.diff(np.concatenate([prev[None], act], 0), axis=0))
        bounds = {"left": bL, "right": bR}
        geo = {"Tm": Tm, "Tb": Tb, "sm": sm, "sb": sb, "drop": drop, "put": put, "Pg": Pg, "Ph": Ph, "t_grasp_L": bL["close"][0],
               "t_open_L": t_open_L, "t_grasp_R": bR["close"][0], "t_open_R": bR["open"][0]}
        clr = None
        if c["clearance"]:
            clr = self.check_clearance(act, bounds, geo)
            self.last_clearance = {"clr": clr, "bounds": bounds, "kind": kind, "T": T, "act": act, "geo": geo}
            if clr["fail"]:
                return None, "clear_" + "+".join(clr["fail"])
        meta = {"params": p, "T": T, "bounds": bounds, "kind": kind, "corr": p["corr"],
                "max_step_cmd": float(steps[:, [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]].max()),
                "milk_xy": Tm[:2, 3].tolist(), "basket_xy": Tb[:2, 3].tolist(), "drop_xy": drop[:2].tolist(),
                "put_xy": put.tolist(), "grasp_pt": {"left": Pg.tolist(), "right": Ph.tolist()},
                "scales": {"milk": sm, "basket": sb}, "cells": hb.get("cells"), "layout": hb.get("layout")}
        if clr is not None:
            meta["clearance"] = clr
        return act, meta

    @staticmethod
    def _bounds(parts):
        b, t = {}, 0
        for name, x in parts:
            b[name] = (t, t + len(x))
            t += len(x)
        return b

    @staticmethod
    def _concat(parts, T):
        x = np.concatenate([x for _, x in parts], 0)
        if len(x) < T:
            x = np.concatenate([x, np.repeat(x[-1:], T - len(x), 0)], 0)
        return x[:T]

    # ---------------------------------------------------------------- clearance standard (per episode)
    def _basket_pts(self):
        if getattr(self, "_bpts", None) is None:
            import trimesh
            from embodichain.data.dataset import get_data_path
            from scipy.spatial import cKDTree

            path = getattr(self.env, "_hb_basket_mesh", None) or get_data_path("assets/Basket/kago3_deform.obj")
            m = trimesh.load(path, force="mesh")
            m.apply_scale(np.array(BASKET["body_scale"]))
            pts, _ = trimesh.sample.sample_surface_even(m, 40000, seed=0)
            self._bpts = np.asarray(pts)
            self._btree = cKDTree(self._bpts)
            self._bhandle = np.abs(self._bpts[:, 1] - BASKET["handle_c"][2][1]) < 0.03   # (not used: handle points by distance below)
        return self._btree

    def _left_basket_dist(self, q, g, Tb, sb):
        """Distance (m) of the left gripper (link6, gripper base, fingers at opening g) to the basket at its start pose."""
        from robosynchallenge.tasks.click_bell.arm_clearance import ArmClearance

        if getattr(self, "_clr", None) is None:
            self._clr = ArmClearance()
        tree = self._basket_pts()
        act = np.zeros((1, 14))
        act[0, 0:6], act[0, 6] = q, g
        poses = self._clr.poses(act)
        P = self._clr.world(poses, ["left_link6", "left_gripper_base", "left_link7", "left_link8"], 0)
        Lp = (P - Tb[:3, 3]) @ Tb[:3, :3] / sb
        return float(tree.query(Lp)[0].min() * sb)

    def check_clearance(self, act, B, geo):
        """Minimum distances along the planned trajectory, every step (see PHASE_TIER and cfg['clearance']):
        arm-arm; each arm vs both arm bases; links vs the table; each arm vs the basket (its sampled mesh surface,
        moving with the right gripper from the grasp to the release) and vs the milk carton (box, moving with the left
        gripper from its grasp to its release; after the release a 6 cm sphere on the basket floor at the drop point).
        Contacts that are the task (the closing gripper on its target, the right gripper on the handle while holding)
        are excluded. Returns {"min": {item: [mm, step, phase]}, "fail": [items below their threshold]}."""
        from robosynchallenge.tasks.click_bell.arm_clearance import ArmClearance

        th = self.cfg["clearance"]
        if getattr(self, "_clr", None) is None:
            self._clr = ArmClearance()
        C = self._clr
        poses = C.poses(act)
        T = len(act)
        tree = self._basket_pts()
        Tb0, sb, Tm0, sm = geo["Tb"], geo["sb"], geo["Tm"], geo["sm"]

        def phase(side, k):
            for name, (s, e) in B[side].items():
                if s <= k < e:
                    return name
            return "end"

        ph = {s: [phase(s, k) for k in range(T)] for s in ("left", "right")}
        tier = {s: [PHASE_TIER.get(ph[s][k], "B") for k in range(T)] for s in ("left", "right")}
        # object poses per step: basket carried rigidly by the right gripper base between its close and its open end
        gbR = poses["right_gripper_base"]
        kRc, kRo = B["right"]["close"][1], B["right"]["open"][1]
        TbK = []
        for k in range(T):
            if kRc <= k < kRo:
                M = gbR[k] @ np.linalg.inv(gbR[kRc - 1]) @ Tb0
            elif k >= kRo:
                M = gbR[kRo - 1] @ np.linalg.inv(gbR[kRc - 1]) @ Tb0
                M = M.copy(); M[2, 3] = Tb0[2, 3]
            else:
                M = Tb0
            TbK.append(M)
        gbL = poses["left_gripper_base"]
        kLc, kLo = B["left"]["close"][1], B["left"]["open"][0]
        TmK = []
        for k in range(T):
            if kLc <= k < kLo:
                TmK.append(gbL[k] @ np.linalg.inv(gbL[kLc - 1]) @ Tm0)
            else:
                TmK.append(Tm0 if k < kLc else None)
        half = MILK_HALF * sm
        drop_c = np.array([geo["drop"][0], geo["drop"][1], Tb0[2, 3] + self.cfg["milk_floor"] * sb + 0.055])   # top of a lying carton
        bscale = np.full(3, sb)
        Ph_local = None

        def d_basket(P, k, skip_handle=False):
            M = TbK[k]
            Lp = (P - M[:3, 3]) @ M[:3, :3] / bscale
            d = tree.query(Lp, distance_upper_bound=0.3)[0] * sb
            if skip_handle:   # points of the handle near the grasp are the target
                nonlocal Ph_local
                if Ph_local is None:
                    Ph_local = (geo["Ph"] - Tb0[:3, 3]) @ Tb0[:3, :3] / bscale
                near = np.linalg.norm(Lp - Ph_local, axis=1) < 0.03
                d = np.where(near, 0.3, d)
            return np.minimum(d, 0.3)

        def d_milk(P, k):
            M = TmK[k]
            if M is None:   # released: lies on the basket floor at the drop point (cylinder r 6 cm, top 5.5 cm up)
                rh = np.linalg.norm(P[:, :2] - drop_c[:2], axis=1) - 0.06
                dz = P[:, 2] - drop_c[2]
                return np.where((rh > 0) | (dz > 0), np.hypot(np.maximum(rh, 0), np.maximum(dz, 0)), np.maximum(rh, dz))
            Lp = (P - M[:3, 3]) @ M[:3, :3]
            q = np.abs(Lp) - half
            out = np.linalg.norm(np.maximum(q, 0), axis=1)
            inside = np.minimum(q.max(1), 0)
            return out + inside

        res, fail = {}, []

        def put(item, d, k, thr, side=None):
            p_ = (ph[side][k] if side else f"L:{ph['left'][k]} R:{ph['right'][k]}") if k >= 0 else "-"
            res[item] = [round(1000 * d, 1), int(k), p_]
            if thr is not None and d < thr:
                fail.append(item)

        d, k = C.arm_arm(poses, range(T), th["arm_arm"])
        put("arm_arm", d, k, th["arm_arm"])
        tz = TABLE_Z
        allL = ("link1", "link2", "link3", "link4", "link5", "link6", "gripper_base", "link7", "link8")
        for side in ("left", "right"):
            links = [f"{side}_{n}" for n in allL]
            nf = [f"{side}_{n}" for n in ("link2", "link3", "link4", "link5", "link6", "gripper_base")]
            fing = [f"{side}_link7", f"{side}_link8"]
            d, k = C.arm_body(poses, side, range(T), ("link3", "link4", "link5", "link6", "gripper_base"), th["body_link"])
            put(f"{side}_body_link", d, k, th["body_link"], side)
            d, k = C.arm_body(poses, side, range(T), ("link7", "link8"), th["body_finger"])
            put(f"{side}_body_finger", d, k, th["body_finger"], side)
            stB = [k for k in range(T) if tier[side][k] == "B"]
            stC = [k for k in range(T) if tier[side][k] != "B"]
            d, k = C.min_over(poses, stB, nf, lambda P, k: P[:, 2] - tz, th["table_link"])
            put(f"{side}_table_link", d, k, th["table_link"], side)
            d, k = C.min_over(poses, stC, nf, lambda P, k: P[:, 2] - tz, th["table_link_near"])
            put(f"{side}_table_link_near", d, k, th["table_link_near"], side)
            d, k = C.min_over(poses, stB, fing, lambda P, k: P[:, 2] - tz, th["table_finger_air"])
            put(f"{side}_table_finger_air", d, k, th["table_finger_air"], side)
            # basket
            if side == "left":
                for t_, key in (("B", "obj_air"), ("Cg", "obj_near"), ("Cp", "obj_place")):
                    st = [k for k in range(T) if tier[side][k] == t_]
                    if st:
                        d, k = C.min_over(poses, st, links, lambda P, k: d_basket(P, k), th[key])
                        put(f"left_basket_{t_}", d, k, th[key], side)
            else:
                hold = range(B["right"]["close"][0], B["right"]["open"][1])
                st = [k for k in range(T) if tier[side][k] == "B" and k not in hold]
                d, k = C.min_over(poses, st, nf, lambda P, k: d_basket(P, k), th["obj_air"])
                put("right_basket_B_links", d, k, th["obj_air"], side)
                # fingers in the air: the handle near the grasp point is the target (pre-grasp 5-8 cm from it)
                d, k = C.min_over(poses, st, fing, lambda P, k: d_basket(P, k, skip_handle=True), th["obj_air"])
                put("right_basket_B_fingers", d, k, th["obj_air"], side)
                st = [k for k in range(T) if tier[side][k] != "B" and k not in hold]
                if st:
                    d, k = C.min_over(poses, st, nf, lambda P, k: d_basket(P, k), th["obj_near"])
                    put("right_basket_C_links", d, k, th["obj_near"], side)
                    d, k = C.min_over(poses, st, fing, lambda P, k: d_basket(P, k, skip_handle=True), th["obj_place"])
                    put("right_basket_C_fingers", d, k, th["obj_place"], side)
            # milk
            if side == "left":   # the milk is the target: up to the pre-grasp the near-operation tier applies
                st = [k for k in range(T) if k < B["left"]["L1"][0]]
                d, k = C.min_over(poses, st, links, d_milk, th["obj_near"])
                put("left_milk_pre", d, k, th["obj_near"], side)
            else:
                st = [k for k in range(T) if tier[side][k] == "B"]
                d, k = C.min_over(poses, st, links, d_milk, th["obj_air"])
                put("right_milk_B", d, k, th["obj_air"], side)
                st = [k for k in range(T) if tier[side][k] != "B"]
                if st:
                    d, k = C.min_over(poses, st, links, d_milk, th["obj_near"])
                    put("right_milk_C", d, k, th["obj_near"], side)
        return {"min": res, "fail": fail}
