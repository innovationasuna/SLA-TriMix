# ----------------------------------------------------------------------------
# Real-aligned table_rearrangement expert: both arms in parallel, phase timing, grasp point, gripper behaviour
# and placement geometry sampled from the distributions measured on the 60 official real demos.
# ----------------------------------------------------------------------------
"""Real-aligned table_rearrangement expert (dual arm).

Each arm takes the utensil on its side: idle -> up and over the utensil (tool vertical, x along the utensil) ->
vertical descent -> grasp at the neck with the fingertips at the table -> close -> hold -> lift -> transfer and
descend to the place pose beside the plate -> open -> retreat -> idle. Durations, offsets and gripper openings are
sampled per arm; grasp / release times of the two arms are synchronised like the real demos.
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

from robosynchallenge.tasks.click_bell.real_aligned_expert import _min_rot

__all__ = ["DEFAULTS", "TableRealAlignedExpert"]

PLATE_RADIUS = 0.090  # 3_center.ply at body scale 0.001
UTENSIL = {  # local frame, unit scale; +x = head
    # remodelled utensils (assets/tableware_real, 11-11): real length and outline, lying upside down
    "spoon": {"head_x": 0.1075, "head_len": 0.0600},
    "fork": {"head_x": 0.1090, "head_len": 0.0720},
}
# real mean joints at the grasp (IK seeds; j1 replaced by the direction to the grasp point)
GRASP_SEED = {"left": np.array([-0.147, 1.736, -0.809, -0.105, 0.630, -0.190]),
              "right": np.array([0.358, 1.771, -0.870, 0.097, 0.737, 0.477])}
DEFAULTS = {
    "table_z": 0.825,
    "grasp_dz": -0.004,  # TCP height at the grasp relative to the table (calibrated)
    "max_step": 0.05,
    "finger_drop_max": 0.0015,  # lower fingertip below the TCP at the grasp (smokes: >= 2 mm stalls, < 1.8 mm fine)
    "p_adjust1": 0.5, "p_adjust2": 0.2,
    # "v1": the 11-05 real-aligned sampling. "v2" (user, 11-10): every parameter uniform in a range (no normal draws),
    # same approach range for both arms, no pauses, no gripper adjustments, one gripper pattern
    # (fully open from the zero pose -> narrow to g_pre near the end of the descent -> close), start from the zero pose
    # (env._tr_start_target set by the tr_start_zero event; a zero_to_start segment comes first).
    "style": "v1",
    # clearance standard (work/clearance_standard/STANDARD.zh-CN.md, 11-11); all None/False = the d6226dcc behaviour.
    # place_gap: utensil axis (TCP) at the place point this far outside the plate rim, uniform [lo, hi] (was 1.5-4.5 cm)
    "place_gap": None,
    # release opening capped so the plate-side finger's outer face stays >= release_rim_clear outside the rim;
    # finger_t = finger thickness beside the inner face over the rim height (V100 collision mesh: 0.6-1.3 cm)
    "finger_t": 0.013, "release_rim_clear": 0.010,
    # after the release first lift straight up until the TCP is lift_off_above [lo, hi] above the plate top, then retreat
    "lift_off_above": None, "n_lift_off": [10, 18],
    # ... while moving this far [lo, hi] away from the plate centre (the hull flares outwards with height, so a
    # straight lift drags the open plate-side finger along the rim)
    "lift_off_out": [0.0, 0.0],
    # planned joints keep this margin to the limits from the descent to the place (accept check is 0.07 when executed)
    "plan_limit_margin": None,
    # (user 11-11 23:1x "摆放得不是很齐") place_align: both utensils share one place yaw and one fore-aft position of
    # their CENTRES (real demos: axes within 5 deg of x, centres within 1.1 cm fore-aft). dict(dx=[lo, hi] centre offset
    # from the plate centre, dx_jit=per-arm +-, yaw=[lo, hi] deg, yaw_jit=per-arm +-); None = independent per arm
    "place_align": None,
    # per-episode clearance check of the planned trajectory (thresholds in m), see check_clearance
    "clearance": None,
}
PLATE_HALF_H = 0.0169  # 3_center.ply at body scale 0.001 (hull height 0.0338)
PLATE_MESH = "TableWare/tableware/plate/3_center.ply"
PLATE_BODY_SCALE = 0.001
# tiers of the clearance standard per expert phase: B = in the air, Cg = near the grasp, Cp = near the place / release
PHASE_TIER = {"zero_to_start": "B", "idle0": "B", "approach": "B", "descend": "Cg", "to_grasp": "Cg", "wait_settle": "Cg",
              "close": "Cg", "hold": "Cg", "lift": "Cg", "transfer": "B", "place": "Cp", "open": "Cp", "lift_off": "Cp",
              "retreat": "B", "idle_end": "B", "end": "B"}


def _u(g, a, b):
    return float(g.uniform(a, b))


def _ui(g, a, b):
    return int(g.integers(a, b + 1))


class TableRealAlignedExpert:
    def __init__(self, env, rng, cfg=None):
        self.env, self.rng = env, rng
        self.cfg = {**DEFAULTS, **(cfg or {})}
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

    def reach(self, side, q_from, target, free=(0, 1, 2), tol=0.002):
        lim = self.env.robot.body_data.qpos_limits[0, self.ids[side]].cpu().numpy()
        q = np.asarray(q_from, dtype=np.float64).copy()
        for _ in range(30):
            e = target - self.fk(side, q)[:3, 3]
            if np.linalg.norm(e) < tol * 0.2:
                break
            J = np.zeros((3, len(free)))
            p0 = self.fk(side, q)[:3, 3]
            for c, j in enumerate(free):
                dq = q.copy()
                dq[j] += 1e-3
                J[:, c] = (self.fk(side, dq)[:3, 3] - p0) / 1e-3
            step = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(3), e)
            q[list(free)] += np.clip(step, -0.2, 0.2)
            q = np.clip(q, lim[:, 0] + 0.02, lim[:, 1] - 0.02)
        return q if np.linalg.norm(target - self.fk(side, q)[:3, 3]) < tol else None

    def ik_line(self, side, Ta, Tb, seed, step=0.01):
        n = max(2, int(math.ceil(np.linalg.norm(Tb[:3, 3] - Ta[:3, 3]) / step)) + 1)
        sl = Slerp([0, 1], Rotation.from_matrix([Ta[:3, :3], Tb[:3, :3]]))
        qs, q = [], np.asarray(seed, dtype=np.float64)
        for s in np.linspace(0, 1, n)[1:]:
            T = np.eye(4)
            T[:3, :3] = sl([s]).as_matrix()[0]
            T[:3, 3] = (1 - s) * Ta[:3, 3] + s * Tb[:3, 3]
            qn = self.ik(side, T, q)
            if qn is None or np.abs(qn - q).max() > 0.5:
                return None
            qs.append(qn)
            q = qn
        return qs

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
            return np.repeat(qs[-1][None], n, 0)
        n = max(2, int(n))
        while True:
            tr = self.toppra(side, qs, n + 1)
            stp = np.abs(np.diff(tr, axis=0)).max()
            if stp <= self.cfg["max_step"] or n > 900:
                return tr[1:]
            n = int(math.ceil(n * stp / self.cfg["max_step"])) + 1

    @staticmethod
    def with_pauses(x, pauses):
        """Insert holds (index fraction, length) into a segment array."""
        for frac, ln in sorted(pauses, reverse=True):
            k = int(np.clip(frac * len(x), 1, len(x) - 1))
            x = np.concatenate([x[:k], np.repeat(x[k - 1 : k], ln, 0), x[k:]], 0)
        return x

    # ---------------------------------------------------------------- sampling
    def sample(self):
        if self.cfg["style"] == "v2":
            return self.sample_v2()
        g = self.rng
        p = {"speed": _u(g, 0.7, 1.0), "arms": {}}
        first_diff = int(np.clip(round(g.normal(2, 6)), -12, 12))
        base_idle = _ui(g, 1, 14)
        idle = {"left": int(np.clip(base_idle + max(0, first_diff), 1, 20)), "right": int(np.clip(base_idle + max(0, -first_diff), 1, 20))}
        for side in ("left", "right"):
            a = {
                "idle0": idle[side],
                "n1": _ui(g, 90, 150) if side == "left" else _ui(g, 55, 90),
                "pauses1": [(_u(g, 0.2, 0.8), _ui(g, 5, 20)) for _ in range(1 if g.random() < 0.6 else 0) for _ in range(_ui(g, 1, 2))],
                "h1": _u(g, 0.10, 0.25), "d1": _u(g, 0.0, 0.04),
                "h2": _u(g, 0.015, 0.03), "n2": _ui(g, 40, 80),
                "pauses2": [(_u(g, 0.2, 0.8), _ui(g, 5, 15))] if g.random() < 0.5 else [],
                "n3": _ui(g, 8, 20), "settle": _ui(g, 2, 14),
                "n_close": _ui(g, 4, 25) if side == "left" else _ui(g, 3, 10),
                "hold": _ui(g, 11, 30), "lift": _u(g, 0.045, 0.085), "n6": _ui(g, 30, 50), "n7": _ui(g, 8, 20),
                "n8": _ui(g, 55, 85), "n_open": _ui(g, 4, 10), "post_open": _ui(g, 0, 4),
                "retreat_dz": _u(g, 0.11, 0.22), "retreat_dist": _u(g, 0.15, 0.28),
                "retreat_tilt": _u(g, 25, 45) if side == "left" else _u(g, 15, 30), "n11": _ui(g, 38, 60),
                "idle_end": _ui(g, 4, 14),
                "neck": _u(g, 0.02, 0.03), "lat": float(g.normal(0, 0.004)),
                "tilt": _u(g, 2, 12), "tilt_dir": _u(g, -40, 40), "xyaw": float(g.normal(0, 5)),
                "g_pre_d": float(g.normal(0, 0.12)), "g_rel_d": float(g.normal(0, 0.10)),
                "adjust": [(_u(g, 0.1, 0.9), float(g.choice([-1, 1]) * _u(g, 0.05, 0.2)), _ui(g, 3, 10))
                           for _ in range(2 if g.random() < self.cfg["p_adjust2"] else (1 if g.random() < self.cfg["p_adjust1"] / (1 - self.cfg["p_adjust2"]) else 0))],
                "place_dx": _u(g, -0.02, 0.03), "place_d": _u(g, 0.105, 0.135), "place_dz": _u(g, -0.003, 0.012),
                "place_yaw": float(np.clip(g.normal(0, 3), -8, 8)),
            }
            p["arms"][side] = a
        if abs(p["arms"]["left"]["place_d"] - p["arms"]["right"]["place_d"]) > 0.02:
            p["arms"]["right"]["place_d"] = p["arms"]["left"]["place_d"] + float(np.clip(p["arms"]["right"]["place_d"] - p["arms"]["left"]["place_d"], -0.02, 0.02))
        if abs(p["arms"]["left"]["place_yaw"] - p["arms"]["right"]["place_yaw"]) > 8:
            p["arms"]["right"]["place_yaw"] = p["arms"]["left"]["place_yaw"]
        p["close_diff"] = int(np.clip(round(g.normal(0, 8)), -20, 20))
        p["open_diff"] = int(np.clip(round(g.normal(-1, 8)), -18, 18))
        return p

    def sample_v2(self):
        """v2 (user, 11-10): uniform ranges only; same approach range for both arms; no pauses; no gripper adjustments."""
        g = self.rng
        # (user, 11-11) both arms fully independent: own start delay, own durations and speed from the same ranges,
        # no synchronised grasp / release, so the data has "left first", "right first" and "together"
        p = {"speed": 1.0, "arms": {}, "style": "v2", "independent": True}
        for side in ("left", "right"):
            a = {
                "speed": _u(g, 0.7, 1.0),
                "zero_to_start": _ui(g, 12, 25),
                "idle0": _ui(g, 1, 14),
                "n1": _ui(g, 55, 150), "pauses1": [],
                "h1": _u(g, 0.10, 0.25), "d1": _u(g, 0.0, 0.04),
                "h2": _u(g, 0.015, 0.03), "n2": _ui(g, 40, 80), "pauses2": [],
                "n3": _ui(g, 8, 20), "settle": _ui(g, 2, 14),
                "n_close": _ui(g, 3, 25),
                "hold": _ui(g, 11, 30), "lift": _u(g, 0.045, 0.085), "n6": _ui(g, 30, 50), "n7": _ui(g, 8, 20),
                "n8": _ui(g, 55, 85), "n_open": _ui(g, 4, 10), "post_open": _ui(g, 0, 4),
                "retreat_dz": _u(g, 0.11, 0.22), "retreat_dist": _u(g, 0.15, 0.28),
                "retreat_tilt": _u(g, 15, 45), "n11": _ui(g, 38, 60),
                "idle_end": _ui(g, 4, 14),
                "neck": _u(g, 0.02, 0.03), "lat": _u(g, -0.006, 0.006),
                "tilt": _u(g, 2, 12), "tilt_dir": _u(g, -40, 40), "xyaw": _u(g, -10, 10),
                "g_pre_v2": _u(g, 0.30, 0.70), "g_rel_v2": _u(g, 0.25, 0.60),
                "adjust": [],
                "place_dx": _u(g, -0.02, 0.03), "place_d": _u(g, 0.105, 0.135), "place_dz": _u(g, -0.003, 0.012),
                "place_yaw": _u(g, -8, 8),
            }
            if self.cfg["place_gap"]:
                a["place_gap"] = _u(g, *self.cfg["place_gap"])
            if self.cfg["lift_off_above"]:
                a["lift_off_above"] = _u(g, *self.cfg["lift_off_above"])
                a["n_lift_off"] = _ui(g, *self.cfg["n_lift_off"])
                a["lift_off_out"] = _u(g, *self.cfg["lift_off_out"])
            p["arms"][side] = a
        key = "place_gap" if self.cfg["place_gap"] else "place_d"  # the two place points differ by <= 2 cm, as before
        L, R = p["arms"]["left"], p["arms"]["right"]
        if abs(L[key] - R[key]) > 0.02:
            R[key] = L[key] + float(np.clip(R[key] - L[key], -0.02, 0.02))
        if abs(p["arms"]["left"]["place_yaw"] - p["arms"]["right"]["place_yaw"]) > 8:
            p["arms"]["right"]["place_yaw"] = p["arms"]["left"]["place_yaw"]
        pa = self.cfg.get("place_align")
        if pa:
            cdx, yaw = _u(g, *pa["dx"]), _u(g, *pa["yaw"])
            for side in ("left", "right"):
                p["arms"][side]["place_cdx"] = cdx + _u(g, -pa["dx_jit"], pa["dx_jit"])
                p["arms"][side]["place_yaw"] = yaw + _u(g, -pa["yaw_jit"], pa["yaw_jit"])
        p["close_diff"] = 0
        p["open_diff"] = 0
        return p

    # ---------------------------------------------------------------- per-arm geometry
    def _tool_R(self, z_dir, x_hint):
        """Rotation with tool z = z_dir and tool x as close as possible to x_hint."""
        z = z_dir / np.linalg.norm(z_dir)
        x = x_hint - np.dot(x_hint, z) * z
        x /= np.linalg.norm(x)
        y = np.cross(z, x)
        return np.stack([x, y, z], 1)

    def _tilt_dir(self, tilt_deg, dir_xy):
        th = math.radians(tilt_deg)
        d = dir_xy / (np.linalg.norm(dir_xy) + 1e-9)
        return np.array([math.sin(th) * d[0], math.sin(th) * d[1], -math.cos(th)])

    def arm_keyposes(self, side, a, uid, T_obj, scale, plate_xy, q0):
        env, c = self.env, self.cfg
        u = T_obj[:3, 0].copy()
        u[2] = 0
        u /= np.linalg.norm(u)
        n_ = np.array([-u[1], u[0], 0.0])
        g = UTENSIL[uid]
        center = T_obj[:3, 3]
        Pg = center + (g["head_x"] - g["head_len"] - a["neck"]) * scale * u + a["lat"] * n_
        fu = bool(a.get("face_up"))  # face up the whole handle lies 0-5 mm above the table: grasp lower, keep the tips off it
        Pg[2] = c["table_z"] + (c.get("faceup_grasp_dz", c["grasp_dz"]) if fu else c["grasp_dz"])
        to_plate = np.array(plate_xy) - Pg[:2]
        ang = math.atan2(to_plate[1], to_plate[0]) + math.radians(a["tilt_dir"])
        xh = Rotation.from_euler("z", math.radians(a["xyaw"])).apply(u)
        # a tilt across the closing direction (tool y) puts one fingertip below the TCP by half opening x |y_z|
        # (V100: reading 1 = 100 mm). With the TCP 3 mm above the table a drop >= 2 mm presses that finger on the
        # table and the gripper stalls open; raising the TCP instead misses the spoon neck (5-7 mm above the table).
        # Keep the tilt angle, turn its direction towards the utensil axis until the drop is <= finger_drop_max.
        ax = math.atan2(u[1], u[0])
        tgt = min((ax, ax + math.pi), key=lambda t: abs(math.remainder(t - ang, 2 * math.pi)))
        delta = math.remainder(tgt - ang, 2 * math.pi)
        for f in np.linspace(0.0, 1.0, 21):
            ang_f = ang + f * delta
            zdir = self._tilt_dir(a["tilt"], np.array([math.cos(ang_f), math.sin(ang_f)]))
            drop = 0.05 * a["g_pre"] * abs(self._tool_R(zdir, xh)[2, 1])
            if drop <= (c.get("faceup_finger_drop_max", c["finger_drop_max"]) if fu else c["finger_drop_max"]):
                break
        a["finger_drop"], a["tilt_dir_turn"] = drop, math.degrees(f * delta)
        # a tilt along the utensil axis dips the front/back edge of the finger pads (smokes: stalls from ~8 deg, 3/4
        # on the fork). The fork neck is 9-12 mm above the table (spoon 5-7 mm), so raise the fork grasp by that dip
        # (pad half length ~12 mm, at most 2.5 mm; fork grasps raised 2.1-2.5 mm were fine).
        # not for a face-up fork: its neck is only 1-4 mm above the table, the raise made the fingers slip off (11-11)
        a["fork_raise"] = min(0.0025, 0.012 * abs(self._tool_R(zdir, xh)[2, 0])) if uid == "fork" and not a.get("face_up") else 0.0
        Pg[2] += a["fork_raise"]
        seed = GRASP_SEED[side].copy()
        seed[0] = math.atan2(Pg[1] - (0.30 if side == "left" else -0.30), Pg[0] - 0.233)
        best = None
        for sgn in (1.0, -1.0):  # tool x along the utensil head direction (real), else reversed
            R = self._tool_R(zdir, sgn * xh)
            T = np.eye(4); T[:3, :3] = R; T[:3, 3] = Pg
            q = self.ik(side, T, seed)
            if q is not None:
                best = (R, q)
                break
        if best is None:
            return None, "ik_grasp"
        R_g, q_g = best
        Tg = np.eye(4); Tg[:3, :3] = R_g; Tg[:3, 3] = Pg
        base = np.array([0.233, 0.30 if side == "left" else -0.30])
        tb = base - Pg[:2]; tb /= np.linalg.norm(tb)
        up = np.array([0.0, 0.0, 1.0])

        def path(xa, xb, qa, step):
            # points above a pose are reached from its joints with j1-j3 only (wrist fixed, as in the real demos)
            nwp = max(1, int(math.ceil(np.linalg.norm(xb - xa) / step)))
            qs, q = [], qa
            for s_ in np.linspace(0, 1, nwp + 1)[1:]:
                q = self.reach(side, q, (1 - s_) * xa + s_ * xb)
                if q is None:
                    return None
                qs.append(q)
            return qs

        x2 = Pg + a["h2"] * up
        x1 = Pg + a["h1"] * up
        x1[:2] += a["d1"] * tb
        u2 = path(Pg, x2, q_g, 0.005)
        u1 = u2 and path(x2, x1, u2[-1], 0.02)
        if not u1:
            return None, "reach_above"
        q1 = u1[-1]
        down = u1[::-1][1:] + [u2[-1]]          # W1 -> W2
        last = u2[::-1][1:] + [q_g]              # W2 -> grasp
        upl = path(Pg, Pg + a["lift"] * up, q_g, 0.01)
        if not upl:
            return None, "reach_lift"
        TL_pos = Pg + a["lift"] * up
        side_sign = 1.0 if side == "left" else -1.0
        pdx = a["place_dx"]
        if "place_cdx" in a:  # place_align: the TCP sits at the grasp point, (head_x - head_len - neck) * scale ahead of the centre
            pdx = a["place_cdx"] + (g["head_x"] - g["head_len"] - a["neck"]) * scale * math.cos(math.radians(a["place_yaw"]))
        Pp = np.array([plate_xy[0] + pdx, plate_xy[1] + side_sign * a["place_d"], c["table_z"] + a["place_dz"]])
        tilt_p = a["place_tilt"]
        zdir_p = self._tilt_dir(tilt_p, np.array([0.0, -side_sign]))
        Rp = self._tool_R(zdir_p, Rotation.from_euler("z", math.radians(a["place_yaw"])).apply(np.array([1.0, 0, 0])) * np.sign(np.dot(R_g[:, 0], u)))
        Tp = np.eye(4); Tp[:3, :3] = Rp; Tp[:3, 3] = Pp
        q_p = self.ik(side, Tp, upl[-1])
        if q_p is None:
            sd = GRASP_SEED[side].copy(); sd[0] = math.atan2(Pp[1] - base[1], Pp[0] - base[0])
            q_p = self.ik(side, Tp, sd)
        if q_p is None:
            return None, "ik_place"
        P7 = TL_pos + 0.4 * (Pp - TL_pos); P7[2] = TL_pos[2]
        u7 = path(Pp, P7, q_p, 0.01)
        if not u7:
            return None, "reach_place"
        mv = [u7[-1]]                             # lift top -> above-place point (joint space)
        dn = u7[::-1][1:] + [q_p]                 # above-place -> place
        # lift-off (clearance standard): after the release straight up (wrist fixed) until the TCP is lift_off_above over
        # the plate top, so the open fingers leave the rim before the arm moves back
        up_q = []
        if "lift_off_above" in a:
            z_up = c["table_z"] + 2 * PLATE_HALF_H * a["plate_scale"] * a["plate_z_scale"] + a["lift_off_above"]
            if z_up > Pp[2] + 0.005:
                out = Pp[:2] - np.asarray(plate_xy); out /= np.linalg.norm(out) + 1e-9
                tgt = np.array([*(Pp[:2] + a.get("lift_off_out", 0.0) * out), z_up])
                up_q = path(Pp, tgt, q_p, 0.005)
                if not up_q:
                    return None, "reach_lift_off"
        q_up = up_q[-1] if up_q else q_p
        # retreat: up and back towards the base, tilted
        PR = Pp.copy(); PR[2] += a["retreat_dz"]
        vb = PR[:2] - base
        PR[:2] = base + vb / np.linalg.norm(vb) * a["retreat_dist"]
        zr = self._tilt_dir(a["retreat_tilt"], base - PR[:2])
        TR = np.eye(4); TR[:3, :3] = self._tool_R(zr, Rp[:, 0]); TR[:3, 3] = PR
        q_r = self.ik(side, TR, q_up)
        if q_r is None:
            q_r = self.reach(side, q_up, PR, free=(0, 1, 2, 4), tol=0.01)
        if q_r is None:
            return None, "ik_retreat"
        return {"q1": q1, "down": down, "last": last, "q_g": q_g, "upl": upl, "mv": mv, "dn": dn, "q_p": q_p, "up": up_q,
                "q_up": q_up, "q_r": q_r, "Pg": Pg, "Pp": Pp}, "ok"

    # ---------------------------------------------------------------- main
    def plan(self, p=None):
        env = self.env
        p = p or self.sample()
        tr = getattr(env, "_tr", None)
        if tr is None:
            return None, "no_layout"
        q_all = env.robot.get_qpos()[0].cpu().numpy().astype(np.float64)
        g0 = getattr(env, "_tr_g0", {"left": 0.0, "right": 0.0})
        sp = p["speed"]
        v2 = p.get("style") == "v2"
        # zero start (v2): the arms are at the zero pose now; everything is planned from the sampled start pose
        # (env._tr_start_target) and a zero_to_start segment is put in front
        zero = v2 and getattr(env, "_tr_start_mode", None) == "zero"
        q_first = {s: q_all[self.ids[s]].copy() for s in ("left", "right")}
        q_start = {s: (np.asarray(env._tr_start_target[s], dtype=np.float64) if zero else q_first[s]) for s in ("left", "right")}
        kp, segs = {}, {}
        for side in ("left", "right"):
            a = p["arms"][side]
            uid = tr[f"{side}_uid"]
            a["place_tilt"] = _u(self.rng, 10, 24) if uid == "spoon" else _u(self.rng, 7, 14)
            if v2:
                a["g_pre"] = a["g_pre_v2"]
            else:
                a["g_pre"] = float(np.clip(g0[side] + a["g_pre_d"], 0.25, 0.70))  # opening before the close
            if uid == "spoon":  # spoon grasps tilted >= 10 deg stall (pad edge on the table; the spoon cannot be raised)
                a["tilt"] = 2.0 + (a["tilt"] - 2.0) * 0.75
            # release: the finger on the plate side opens towards the plate; keep it >= 2 mm outside the rim
            # (production 11-05: the plate was pushed whenever this clearance was < 0)
            rim = PLATE_RADIUS * tr["scales"]["plate"]
            a["plate_scale"], a["plate_z_scale"] = tr["scales"]["plate"], tr.get("plate_z_scale", 1.0)
            if "place_gap" in a:  # clearance standard: place 3.5-6 cm outside the rim, outer finger face >= 1 cm outside
                a["place_d"] = rim + a["place_gap"]
                a["g_rel_max"] = 2 * (a["place_gap"] - self.cfg["release_rim_clear"] - self.cfg["finger_t"]) / 0.1
            else:
                a["place_d"] = max(a["place_d"], rim + 0.015)
                a["g_rel_max"] = 2 * (a["place_d"] - rim - 0.002) / 0.1
            a["face_up"] = bool((tr.get("sides") or {}).get(side, {}).get("face_up"))
            if a["face_up"] and self.cfg.get("faceup_neck"):  # grasp nearer the head, where the face-up neck is highest
                a["neck"] = _u(self.rng, *self.cfg["faceup_neck"])
            if a["face_up"] and self.cfg.get("faceup_tilt_max") is not None:
                # nearly vertical for a face-up utensil: a tilt along the axis dips the pad edges onto the table (the
                # neck is 1-4 mm up) and the gripper stalls open at ~32 mm (11-12 diag); across the axis it drops a tip
                a["tilt"] = min(a["tilt"], float(self.cfg["faceup_tilt_max"]))
            if a["face_up"]:
                # face up the neck is only 1-4 mm above the table, so the fingers are near the table already: placing
                # lower than the grasp height pressed the pads on the table and pried the gripper open (hold readings
                # 9-23 mm at the touchdown, 11-12). Keep the TCP at or above the grasp height; the utensil drops <= ~8 mm.
                a["place_dz"] = max(a["place_dz"], self.cfg.get("faceup_grasp_dz", self.cfg["grasp_dz"]))
            obj = env.sim.get_rigid_object(uid)
            T_obj = obj.get_local_pose(to_matrix=True)[0].cpu().numpy()
            k, why = self.arm_keyposes(side, a, uid, T_obj, tr["scales"][uid], tr["plate_xy"], q_start[side])
            if k is None:
                return None, f"{side}_{why}"
            kp[side] = k
        # per-arm phase samples (before synchronisation)
        for side in ("left", "right"):
            a, k = p["arms"][side], kp[side]
            sp = a.get("speed", p["speed"])
            q0 = q_start[side]
            S = {}
            S["zero_to_start"] = self.segment(side, [q_first[side], q0], a["zero_to_start"]) if zero else np.zeros((0, 6))
            S["idle0"] = np.repeat(q0[None], a["idle0"], 0)
            S["approach"] = self.with_pauses(self.segment(side, [q0, k["q1"]], a["n1"] * sp), a["pauses1"])
            S["descend"] = self.with_pauses(self.segment(side, [k["q1"]] + k["down"], a["n2"] * sp), a["pauses2"])
            S["to_grasp"] = self.segment(side, [k["down"][-1]] + k["last"], a["n3"])
            S["lift"] = self.segment(side, [k["q_g"]] + k["upl"], a["n6"] * sp)
            S["transfer"] = self.segment(side, [k["upl"][-1]] + k["mv"], a["n7"] * sp)
            S["place"] = self.segment(side, [k["mv"][-1]] + k["dn"], a["n8"] * sp)
            S["lift_off"] = self.segment(side, [k["q_p"]] + k["up"], a["n_lift_off"]) if k["up"] else np.zeros((0, 6))
            S["retreat"] = self.segment(side, [k["q_up"], k["q_r"]], a["n11"] * sp)
            segs[side] = S
        # synchronise: both arms close at max(arrival) + settle, differing by close_diff
        arrive = {s: sum(len(segs[s][n]) for n in ("zero_to_start", "idle0", "approach", "descend", "to_grasp")) for s in ("left", "right")}
        base_c = max(arrive.values())
        cd = p["close_diff"]
        if p.get("independent"):  # each arm closes when it has arrived and settled; no waiting for the other arm
            close_t = {s: arrive[s] + p["arms"][s]["settle"] for s in ("left", "right")}
        else:
            close_t = {"left": base_c + p["arms"]["left"]["settle"] + max(0, cd), "right": base_c + p["arms"]["right"]["settle"] + max(0, -cd)}
        # release: close + n_close + hold + lift + transfer + place; pad the hold of the earlier arm to match open_diff
        rel = {s: close_t[s] + p["arms"][s]["n_close"] + p["arms"][s]["hold"] + sum(len(segs[s][n]) for n in ("lift", "transfer", "place")) for s in ("left", "right")}
        od = p["open_diff"]  # target rel_L - rel_R
        diff = (rel["left"] - rel["right"]) - od
        pad = {"left": max(0, -diff), "right": max(0, diff)}
        if p.get("independent"):
            pad = {"left": 0, "right": 0}
        A, G, B = {}, {}, {}
        for side in ("left", "right"):
            a, k, S = p["arms"][side], kp[side], segs[side]
            wait = close_t[side] - arrive[side]
            q_g = k["q_g"]
            parts = ([("zero_to_start", S["zero_to_start"])] if zero else []) + [("idle0", S["idle0"]), ("approach", S["approach"]), ("descend", S["descend"]), ("to_grasp", S["to_grasp"]),
                     ("wait_settle", np.repeat(q_g[None], wait, 0)), ("close", np.repeat(q_g[None], a["n_close"], 0)),
                     ("hold", np.repeat(q_g[None], a["hold"] + pad[side], 0)), ("lift", S["lift"]), ("transfer", S["transfer"]),
                     ("place", S["place"]), ("open", np.repeat(k["q_p"][None], a["n_open"] + a["post_open"], 0))]
            parts += ([("lift_off", S["lift_off"])] if len(S["lift_off"]) else []) + [
                     ("retreat", S["retreat"]), ("idle_end", np.repeat(S["retreat"][-1][None], a["idle_end"], 0))]
            arm = np.concatenate([x for _, x in parts], 0)
            bounds, t = {}, 0
            for name, x in parts:
                bounds[name] = (t, t + len(x)); t += len(x)
            # gripper
            T = len(arm)
            gr = np.full(T, g0[side])
            g_pre = a["g_pre"]
            if v2:
                g_rel = min(a["g_rel_v2"], a["g_rel_max"])
            else:
                g_rel = min(float(np.clip(g_pre + a["g_rel_d"], 0.25, 0.60)), a["g_rel_max"])
            ap0, ap1 = bounds["approach"][0], bounds["descend"][1]
            cur = g0[side]
            # adjustments during approach/descent, then reach g_pre before the end of the descent
            evs = sorted(a["adjust"])
            for frac, dg, ln in evs:
                t0 = ap0 + int(frac * 0.8 * (ap1 - ap0))
                tgt = float(np.clip(cur + dg, 0.1, 0.8))
                gr[t0 : t0 + ln] = np.linspace(cur, tgt, ln + 1)[1:]
                gr[t0 + ln :] = tgt
                cur = tgt
            tp = max(ap0, ap1 - 15)
            gr[tp : tp + 10] = np.linspace(cur, g_pre, 11)[1:]
            gr[tp + 10 :] = g_pre
            c0, c1 = bounds["close"]
            gr[c0:c1] = np.linspace(g_pre, 0.0, c1 - c0 + 1)[1:]
            gr[c1:] = 0.0
            o0 = bounds["open"][0]
            no = a["n_open"]
            gr[o0 : o0 + no] = np.linspace(0.0, g_rel, no + 1)[1:]
            gr[o0 + no :] = g_rel
            A[side], G[side], B[side] = arm, gr, bounds
            a["g_pre"], a["g_rel"] = g_pre, g_rel
        T = max(len(A["left"]), len(A["right"]))
        act = np.zeros((T, 14), dtype=np.float32)
        for side, off in (("left", 0), ("right", 7)):
            arm, gr = A[side], G[side]
            if len(arm) < T:
                arm = np.concatenate([arm, np.repeat(arm[-1:], T - len(arm), 0)], 0)
                gr = np.concatenate([gr, np.repeat(gr[-1:], T - len(gr), 0)], 0)
            act[:, off : off + 6] = arm
            act[:, off + 6] = gr
        steps = np.abs(np.diff(np.concatenate([np.concatenate([q_all[self.ids["left"]], [g0["left"]], q_all[self.ids["right"]], [g0["right"]]])[None], act], 0), axis=0))
        if self.cfg["plan_limit_margin"] is not None:  # same window as the executed limits check (descend .. place)
            for side, off in (("left", 0), ("right", 7)):
                lim = self.env.robot.body_data.qpos_limits[0, self.ids[side]].cpu().numpy()
                d0, p1 = B[side]["descend"][0], B[side]["place"][1]
                x = act[d0:p1, off : off + 6].astype(np.float64)
                if np.minimum(x - lim[:, 0], lim[:, 1] - x).min() < self.cfg["plan_limit_margin"]:
                    return None, f"{side}_plan_limits"
        clr = None
        if self.cfg["clearance"]:
            clr = self.check_clearance(act, B, tr, kp)
            if clr["fail"]:
                return None, "clear_" + "+".join(clr["fail"])
        meta = {"params": p, "T": T, "bounds": B, "style": p.get("style", "v1"), "start_mode": "zero" if zero else "official",
                "start_target": {s: q_start[s].tolist() for s in q_start}, "layout": tr["layout"], "sides": tr["sides"], "plate_xy": tr["plate_xy"],
                "scales": tr["scales"], "extra": tr["extra"], "cells": tr.get("cells"), "max_step_cmd": float(steps[:, [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]].max()),
                "grasp_pts": {s: kp[s]["Pg"].tolist() for s in kp}, "place_pts": {s: kp[s]["Pp"].tolist() for s in kp}}
        if clr is not None:
            meta["clearance"] = clr
        return act, meta

    # ---------------------------------------------------------------- clearance standard (per episode)
    def check_clearance(self, act, B, tr, kp):
        """Minimum distances along the planned trajectory, every step, against the thresholds in cfg["clearance"]:
        arm_arm (all links incl. fingers, any phase); each arm vs the plate's collision hull by tier (B in the air,
        Cg near the grasp, Cp near the place / release / lift-off; see PHASE_TIER); vs the other utensil while it
        lies at its start pose or after it is put down (capsule); non-finger links 2-6 + gripper base vs the table;
        fingers vs the table in B phases; links 3-6 + gripper base and the fingers vs both arm bases.
        Returns {"min": {item: [mm, step, phase]}, "fail": [items below their threshold]}."""
        from robosynchallenge.tasks.click_bell.arm_clearance import ArmClearance, ConvexBody, capsule_dist

        th = self.cfg["clearance"]
        if getattr(self, "_clr", None) is None:
            import trimesh
            from embodichain.data.dataset import get_data_path

            self._plate_verts = np.asarray(trimesh.load(get_data_path(PLATE_MESH), force="mesh").vertices) * PLATE_BODY_SCALE
            self._clr = ArmClearance()
        C = self._clr
        poses = C.poses(act)
        T = len(act)
        # the simulator's collision shape: one convex hull of the plate mesh at its body scale (x, y: s; z: s * plate_z_scale)
        s_p, kz = tr["scales"]["plate"], tr.get("plate_z_scale", 1.0)
        plate = ConvexBody(self._plate_verts * np.array([s_p, s_p, s_p * kz])).place(
            self.env.sim.get_rigid_object("plate").get_local_pose(to_matrix=True)[0].cpu().numpy(), 1.0)
        tz = self.cfg["table_z"]

        def phase(side, k):
            for name, (s, e) in B[side].items():
                if s <= k < e:
                    return name
            return "end"

        tier = {s: [PHASE_TIER.get(phase(s, k), "B") for k in range(T)] for s in ("left", "right")}
        res, fail = {}, []

        def put(item, d, k, thr, side=None):
            ph = (phase(side, k) if side else f"L:{phase('left', k)} R:{phase('right', k)}") if k >= 0 else "-"
            res[item] = [round(1000 * d, 1), int(k), ph]
            if d < thr:
                fail.append(item)

        d, k = C.arm_arm(poses, range(T), th["arm_arm"])
        put("arm_arm", d, k, th["arm_arm"])
        all_links = [f"{n}" for n in ("link1", "link2", "link3", "link4", "link5", "link6", "gripper_base", "link7", "link8")]
        objs = {u: self.env.sim.get_rigid_object(u).get_local_pose(to_matrix=True)[0].cpu().numpy() for u in ("spoon", "fork")}
        for side in ("left", "right"):
            links = [f"{side}_{n}" for n in all_links]
            for t_, key in (("B", "plate_air"), ("Cg", "plate_grasp"), ("Cp", "plate_place")):
                st = [k for k in range(T) if tier[side][k] == t_]
                if st:
                    d, k = C.min_over(poses, st, links, lambda P, k: plate.dist(P), th[key])
                    put(f"{side}_{key}", d, k, th[key], side)
            # the other arm's utensil: at its start pose until that arm closes, at that arm's place point after it opens
            oside = "right" if side == "left" else "left"
            ouid = tr[f"{oside}_uid"]
            half = UTENSIL[ouid]["head_x"] * tr["scales"][ouid]
            Tu = objs[ouid]
            c0, o0 = B[oside]["close"][0], B[oside]["open"][0]
            Pp = kp[oside]["Pp"]

            def du(P, k):
                if k < c0:
                    return capsule_dist(P, Tu[:2, 3], math.atan2(Tu[1, 0], Tu[0, 0]), half, 0.01, tz + 0.01)
                return capsule_dist(P, Pp[:2], 0.0, half, 0.01, tz + 0.01)

            st = [k for k in range(T) if k < c0 or k >= o0]
            d, k = C.min_over(poses, st, links, du, th["utensil"])
            put(f"{side}_utensil", d, k, th["utensil"], side)
            # non-finger links vs the table: 5 cm in the air (B); near the grasp / place the gripper base is low by design,
            # there the near-operation tier applies (table_link_near)
            nf = [f"{side}_{n}" for n in ("link2", "link3", "link4", "link5", "link6", "gripper_base")]
            for t_, key in (("B", "table_link"), ("C", "table_link_near")):
                st = [k for k in range(T) if (tier[side][k] == "B") == (t_ == "B")]
                d, k = C.min_over(poses, st, nf, lambda P, k: P[:, 2] - tz, th[key])
                put(f"{side}_{key}", d, k, th[key], side)
            st = [k for k in range(T) if tier[side][k] == "B"]
            d, k = C.min_over(poses, st, [f"{side}_link7", f"{side}_link8"], lambda P, k: P[:, 2] - tz, th["table_finger_air"])
            put(f"{side}_table_finger_air", d, k, th["table_finger_air"], side)
            d, k = C.arm_body(poses, side, range(T), ("link3", "link4", "link5", "link6", "gripper_base"), th["body_link"])
            put(f"{side}_body_link", d, k, th["body_link"], side)
            d, k = C.arm_body(poses, side, range(T), ("link7", "link8"), th["body_finger"])
            put(f"{side}_body_finger", d, k, th["body_finger"], side)
        return {"min": res, "fail": fail}
