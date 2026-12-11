# ----------------------------------------------------------------------------
# Real-aligned items_handover expert: phase timing, grasp points, handover and placing geometry sampled from the
# distributions measured on the 60 official real demos (work/next_task_plan/items_handover/EXPERT_SPEC.zh-CN.md).
# ----------------------------------------------------------------------------
"""Real-aligned items_handover expert (dual arm).

Right arm: zero -> above the lying pen (tool down, tool x towards the thick cap) -> vertical descent -> close on the
shaft -> lift -> hand-over pose (pen tilted 37-58 deg from vertical, thick cap up and forward) -> wait for the left
grasp -> open -> back off along the tool axis -> rest.
Left arm: zero -> waiting pose on the left -> pre-takeover -> straight approach (near-horizontal tool) -> close on the
thick cap -> after the right opens: lift, carry above the holder, pen 10-25 deg from vertical -> straight descent
into the holder -> open -> straight lift.

Simulator tool frame: compute_fk gives the TCP (flange + 0.143 m on the tool z); its x and y are the real-robot
(PiPER) x and y turned by 180 deg about z, so the pen's upper end at the hand-over is +x for both hands.
"""

from __future__ import annotations

import math

import numpy as np

from robosynchallenge.tasks.table_rearrangement.real_aligned_expert import TableRealAlignedExpert, _u, _ui

__all__ = ["IH_DEFAULTS", "IHRealAlignedExpert", "PEN", "HOLDER"]

# pen_real.ply (unit scale): origin at the bounding-box centre, +x = thick cap end
PEN = {"half": 0.070, "r_shaft": 0.0102, "r_thick": 0.0119, "thick_from": 0.0264, "shaft_from": -0.0394, "lying_z": 0.012}
# PenHolder at body scale [0.56, 0.45, 0.56], upright (init_rot [90, 0, 0]); origin at the bottom
HOLDER = {"h": 0.0964, "r_out": 0.0462, "r_in": 0.043}
# real mean joints at the events (clean60 medians, simulator joint order); IK seeds
SEED = {"R_grasp": [0.525, 1.76, -0.841, 0.121, 0.798, 0.273], "R_ho": [0.598, 1.631, -1.014, 1.502, 0.896, -1.206],
        "R_end": [0.333, 1.37, -1.015, 1.082, 0.879, -0.866], "L_wait": [0.002, 0.679, -0.58, -0.692, 0.585, 0.642],
        "L_take": [-0.095, 1.468, -0.767, -1.727, 1.199, 1.458], "L_place": [0.038, 1.942, -1.009, -1.727, 1.211, 2.179],
        "L_maxz": [-0.021, 1.478, -0.875, -1.726, 1.207, 1.834]}
IH_DEFAULTS = {
    "table_z": 0.825,
    "max_step": 0.05,
    "plan_limit_margin": None,
    # ranges (10-90% of the real demos widened by 15% on both sides; spec section 3)
    "R_delay": [0, 30], "R_start_to_close": [66, 151], "R_pre_h": [0.05, 0.08], "R_n_desc": [10, 25],
    "R_pitch_grasp": [79.0, 87.0], "R_g_pre": [0.42, 0.58], "R_n_close": [9, 58], "R_depth": [0.005, 0.009],
    "R_lift_h": [0.08, 0.15], "R_close_to_arrive": [65, 142],
    "ho_x": [0.40, 0.52], "ho_y": [0.03, 0.11], "ho_z": [0.16, 0.30], "R_pitch_ho": [13.0, 32.0],
    # hand-over point vs holder (real demos: holder x - hand-over x >= 6.2 cm, p10 9.1 cm; distance p10 11.7 cm):
    # with the holder close, move the hand-over point toward the robot (x down to x_min) and then sideways (<= dy_max)
    "ho_holder_gap": {"enabled": True, "dx_min": 0.09, "dist_min": 0.12, "x_min": 0.37, "dy_max": 0.02, "dy_gate": 0.12},
    "pen_tilt_ho": [37.0, 58.0], "pen_az_ho": [10.0, 35.0], "R_z_az": 90.0,
    "R_open_delay": [6, 10], "R_n_open": [4, 10], "R_g_rel": [0.56, 0.75], "R_back": [0.06, 0.12], "R_n_back": [10, 18],
    "R_rest_x": [0.43, 0.58], "R_rest_y": [-0.13, 0.04], "R_rest_z": [0.18, 0.32], "R_n_rest": [15, 30],
    "R_rest_real": True, "rest_jitter": 0.03,
    "L_delay": [0, 25], "L_n_wait": [35, 80], "L_wait_x": [0.42, 0.57], "L_wait_y": [0.17, 0.27], "L_wait_z": [0.21, 0.31],
    "L_wait_dist": [0.13, 0.23], "L_g_pre": [0.49, 0.62], "L_back": [0.05, 0.08], "L_n_wp": [12, 30], "L_n_pg": [6, 14],
    "L_contact_after_R": [2, 20], "L_n_close": [5, 11], "L_close_after_R": [7, 31], "L_pitch_ho": [0.0, 11.0], "L_z_az": -73.0,
    "L_depth": [0.006, 0.015], "L_above_R": [0.025, 0.07],
    # grasp points on the pen (pen local x, unit scale): left on the thick cap, right on the shaft, d = 5.5-8 cm apart (★)
    "L_on_pen": [0.030, 0.050], "grip_sep": [0.055, 0.080], "R_on_pen": [-0.035, 0.022],
    "L_carry_after_open": [2, 5], "L_lift_up": [0.03, 0.08], "L_n_up": [8, 15], "R_open_to_L_open": [52, 99],
    "L_n_desc": [22, 48], "pen_tilt_place": [10.0, 25.0], "pen_az_place": [-45.0, 0.0], "L_pitch_place": [7.0, 21.0],
    "L_z_az_place": -65.0, "pen_in_holder": [0.04, 0.07], "above_rim": [0.03, 0.06], "place_jitter": 0.008, "desc_wall_margin": 0.004,
    # release pose: real demos tried (the hand-over demo first), rolls about the pen axis scanned; the carry is a
    # joint-space move, so the wrist (j4 / j5) change from the take-over is capped (real carry: p90 4.6 / 11 deg)
    # descent (real last 10 cm: median 33 steps, pen tilt change p25-p90 +0.8..+12.4 deg, j6 turns ~8 deg)
    "desc_tilt_change": [1.0, 12.0], "desc_j6_grid": [-36, -30, -24, -18, -12, -6, 0, 6, 12, 18, 24, 30, 36], "desc_tries": 4,
    # release pose with the take-over wrist (j4, j5) kept, as in the real demos; the roll scan below is the fallback
    "place_same_wrist": True, "place_tilt_jitter": 2.0, "place_tilt_ok": [12.0, 31.0],
    "place_draws": 4, "place_rolls": [0, 6, -6, 12, -12, 18, -18, 24, -24, 30, -30], "carry_wrist_ok_deg": 8.0, "carry_wrist_max_deg": 30.0,
    "L_n_open": [4, 8], "L_g_rel": [0.50, 0.70], "L_lift_off": [0.03, 0.06], "L_n_lift_off": [8, 20], "L_end_idle": [0, 5],
    "total_len": [290, 440], "L_maxz": [0.20, 0.45], "rot_jitter": 3.0, "rel_jitter": 0.005, "ho_jitter": 0.03, "roll_tries": [0, 8, -8, 16, -16, 24, -24],
    # correction episodes (spec 3): A right pre-grasp offset 2-4 cm, B left pre-takeover offset 2-3 cm along the pen
    "p_corr_A": 0.10, "p_corr_B": 0.10, "corr_A_off": [0.02, 0.04], "corr_B_off": [0.02, 0.03], "corr_hover": [3, 8], "corr_n": [8, 15],
    # clearance standard (STANDARD.zh-CN.md; hand-over exception agreed by the user 11-12)
    "clearance": None,
}
import json as _json
import os as _os

with open(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "real_poses.json")) as _f:
    REAL = _json.load(_f)  # real hand-over / release poses (simulator tool convention), see the file's "note"
# right-arm joints at the end of each real demo (after its retreat): the rest pose of the right arm
with open(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "real_rest.json")) as _f:
    REAL_REST = {int(x["ep"]): x for x in _json.load(_f)["episodes"]}


def _rot_about(axis, deg):
    from scipy.spatial.transform import Rotation

    return Rotation.from_rotvec(_unit(axis) * math.radians(deg)).as_matrix()


def _jitter_R(rng, R, deg):
    """R turned by a random rotation of at most deg degrees about a random axis."""
    from scipy.spatial.transform import Rotation

    ax = rng.normal(size=3); ax /= np.linalg.norm(ax)
    return Rotation.from_rotvec(ax * math.radians(float(rng.uniform(0, deg)))).as_matrix() @ np.asarray(R, dtype=np.float64)


# expert phase -> clearance tier: B in the air, Cg near the pen grasp (table), Cp near the holder
PHASE_TIER = {"idle0": "B", "to_pre": "B", "corrA": "B", "descend": "Cg", "close": "Cg", "hold0": "Cg", "lift": "Cg",
              "to_ho": "B", "wait_ho": "B", "open": "B", "back": "B", "to_rest": "B", "idle_end": "B",
              "to_wait": "B", "wait": "B", "to_pre_take": "B", "corrB": "B", "approach": "B", "hold": "B", "up": "B",
              "carry": "B", "descend_h": "Cp", "release": "Cp", "lift_off": "Cp", "end": "B"}


def _unit(v):
    v = np.asarray(v, dtype=np.float64)
    return v / (np.linalg.norm(v) + 1e-12)


def _dir(tilt_deg, az_deg):
    t, a = math.radians(tilt_deg), math.radians(az_deg)
    return np.array([math.sin(t) * math.cos(a), math.sin(t) * math.sin(a), math.cos(t)])


def _z_perp(a, pitch_deg, az_deg):
    """Unit z perpendicular to a with z_z = -sin(pitch) (pitch = angle below horizontal), the branch whose azimuth is
    closest to az_deg. None if the pitch is not reachable."""
    u = _unit(np.cross(a, [0.0, 0.0, 1.0]) if abs(a[2]) < 0.999 else [1.0, 0.0, 0.0])
    v = np.cross(a, u)
    phi = np.linspace(0, 2 * math.pi, 1441)[:-1]
    Z = np.cos(phi)[:, None] * u + np.sin(phi)[:, None] * v
    err = np.abs(Z[:, 2] + math.sin(math.radians(pitch_deg)))
    if err.min() > 0.01:
        return None
    cand = Z[err < err.min() + 0.004]
    az = np.degrees(np.arctan2(cand[:, 1], cand[:, 0]))
    return _unit(cand[int(np.argmin(np.abs((az - az_deg + 180) % 360 - 180)))])


def _frame(x, z):
    z = _unit(z)
    x = _unit(x - np.dot(x, z) * z)
    return np.stack([x, np.cross(z, x), z], 1)


def _T(R, p):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, p
    return T


class IHRealAlignedExpert(TableRealAlignedExpert):
    def __init__(self, env, rng, cfg=None):
        super().__init__(env, rng, None)
        self.cfg = {**IH_DEFAULTS, **(cfg or {})}

    # ---------------------------------------------------------------- sampling
    def sample(self):
        g, c = self.rng, self.cfg
        U = lambda k: _u(g, *c[k])  # noqa: E731
        I = lambda k: _ui(g, *c[k])  # noqa: E731
        p = {k: U(k) for k in ("R_pre_h", "R_pitch_grasp", "R_g_pre", "R_depth", "R_lift_h", "ho_x", "ho_y", "ho_z", "R_pitch_ho",
                               "pen_tilt_ho", "pen_az_ho", "R_g_rel", "R_back", "R_rest_x", "R_rest_y", "R_rest_z", "L_wait_x",
                               "L_wait_y", "L_wait_z", "L_g_pre", "L_back", "L_pitch_ho", "L_depth", "L_on_pen", "grip_sep",
                               "L_lift_up", "pen_tilt_place", "pen_az_place", "L_pitch_place", "pen_in_holder", "above_rim",
                               "L_g_rel", "L_lift_off")}
        p.update({k: I(k) for k in ("R_delay", "R_start_to_close", "R_n_desc", "R_n_close", "R_close_to_arrive", "R_open_delay",
                                    "R_n_open", "R_n_back", "R_n_rest", "L_delay", "L_n_wait", "L_n_wp", "L_n_pg",
                                    "L_contact_after_R", "L_n_close", "L_carry_after_open", "L_n_up", "R_open_to_L_open",
                                    "L_n_desc", "L_n_open", "L_n_lift_off", "L_end_idle")})
        p["R_tilt_dir"] = _u(g, -180, 180)
        # right grip = left grip - separation, both inside their sections: draw the separation from the feasible part
        lo = max(c["grip_sep"][0], p["L_on_pen"] - c["R_on_pen"][1]); hi = min(c["grip_sep"][1], p["L_on_pen"] - c["R_on_pen"][0])
        p["grip_sep"] = _u(g, lo, hi) if hi > lo else 0.5 * (c["grip_sep"][0] + c["grip_sep"][1])
        p["R_on_pen"] = p["L_on_pen"] - p["grip_sep"]
        j = c["place_jitter"]
        p["place_dxy"] = [_u(g, -j, j), _u(g, -j, j)]
        p["corr"] = None
        r = g.random()
        if r < c["p_corr_A"]:
            p["corr"] = {"kind": "A", "off": _u(g, *c["corr_A_off"]), "dir": float(g.choice([-1, 1])), "hover": _ui(g, *c["corr_hover"]), "n": _ui(g, *c["corr_n"])}
        elif r < c["p_corr_A"] + c["p_corr_B"]:
            p["corr"] = {"kind": "B", "off": _u(g, *c["corr_B_off"]), "dir": float(g.choice([-1, 1])), "hover": _ui(g, *c["corr_hover"]), "n": _ui(g, *c["corr_n"])}
        return p

    # ---------------------------------------------------------------- helpers
    @staticmethod
    def _flip(q):
        """Equivalent wrist configuration (j4 + pi, -j5, j6 + pi), wrapped to (-pi, pi]."""
        f = np.asarray(q, dtype=np.float64).copy()
        f[3] = math.remainder(f[3] + math.pi, 2 * math.pi); f[4] = -f[4]; f[5] = math.remainder(f[5] + math.pi, 2 * math.pi)
        return f

    def _ik_any(self, side, T, seeds):
        seeds = [np.asarray(s_, dtype=np.float64) for s_ in seeds if s_ is not None]
        for s_ in seeds + [self._flip(x) for x in seeds]:
            q = self.ik(side, T, s_)
            if q is not None:
                return q
        return None

    # ---------------------------------------------------------------- batched kinematics
    # compute_fk evaluates one configuration per call (~70 ms each on a busy collection box, most of the planning
    # time). The arm bases are fixed, so their pose is cached and the solver is called on many rows at once.
    def _fkb(self, side, Q):
        """TCP poses (N, 4, 4) of the joint rows Q (N, 6), one solver call."""
        import torch

        rob = self.env.robot
        sol = rob._solvers[f"{side}_arm"]
        base = getattr(self, "_base_T", None)
        if base is None:
            base = self._base_T = {}
        if side not in base:
            base[side] = rob.get_link_pose(link_name=sol.root_link_name, env_ids=[0], to_matrix=True)[0].cpu().numpy().astype(np.float64)
        Qt = torch.as_tensor(np.asarray(Q, dtype=np.float32).reshape(-1, 6), device=rob.device)
        return base[side] @ sol.get_fk(qpos=Qt).cpu().numpy().astype(np.float64)

    def fk(self, side, q):
        return self._fkb(side, q)[0]

    def _reach_many(self, side, Q0, X, free=(0, 1, 2), tol=0.002):
        """reach() for many rows at once (Q0 (N, 6) starts, X (N, 3) TCP targets): the same damped Gauss-Newton steps
        with finite-difference Jacobians, one batched FK per iteration. Rows that miss their target are None."""
        lim = self.env.robot.body_data.qpos_limits[0, self.ids[side]].cpu().numpy()
        Q = np.array(Q0, dtype=np.float64).reshape(-1, 6)
        X = np.asarray(X, dtype=np.float64).reshape(-1, 3)
        fr = list(free); live = np.ones(len(Q), bool)
        for _ in range(30):
            idx = np.flatnonzero(live)
            if not len(idx):
                break
            rows = [Q[idx]]
            for j in fr:
                d_ = Q[idx].copy(); d_[:, j] += 1e-3; rows.append(d_)
            P = self._fkb(side, np.concatenate(rows, 0))[:, :3, 3].reshape(len(fr) + 1, len(idx), 3)
            e = X[idx] - P[0]
            for r, k in enumerate(idx):
                if np.linalg.norm(e[r]) < tol * 0.2:
                    live[k] = False
                    continue
                J = ((P[1:, r] - P[0, r]) / 1e-3).T
                Q[k, fr] += np.clip(J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(3), e[r]), -0.2, 0.2)
                Q[k] = np.clip(Q[k], lim[:, 0] + 0.02, lim[:, 1] - 0.02)
        err = np.linalg.norm(X - self._fkb(side, Q)[:, :3, 3], axis=1)
        return [Q[i].copy() if err[i] < tol else None for i in range(len(Q))]

    def reach(self, side, q_from, target, free=(0, 1, 2), tol=0.002):
        return self._reach_many(side, [q_from], [target], free, tol)[0]

    def _place_same_wrist(self, q_up, hold_xy, rim, p, s, tilt_deg, hc, r_bot):
        """Left release pose with the wrist (j4, j5) of q_up, as in the real demos. For j6 = q_up j6 + d (d every 10
        deg in +-90), j1-j3 are solved so that the pen (tool x) crosses the rim plane at hold_xy with its bottom
        pen_in_holder below the rim and the TCP where the left grip on the pen puts it (damped Gauss-Newton, all
        candidates in one batched FK per iteration); among those with the pen tilt within place_tilt_ok the one
        closest to tilt_deg and to the real j6 turn of the carry wins. Returns (q, R, P, bottom, pen axis, pen centre) or None."""
        lim = self.env.robot.body_data.qpos_limits[0, self.ids["left"]].cpu().numpy()
        at_rim = np.array([hold_xy[0], hold_xy[1], rim])
        d6 = np.radians(np.arange(-120.0, 120.1, 10.0))
        Q = np.repeat(np.asarray(q_up, dtype=np.float64)[None], len(d6), 0); Q[:, 5] += d6
        Q = np.clip(Q, lim[:, 0] + 0.02, lim[:, 1] - 0.02)

        def geo(T):
            ap, z = T[:, :3, 0], T[:, :3, 2]
            B = at_rim[None] - (p["pen_in_holder"] / np.clip(ap[:, 2], 0.05, None))[:, None] * ap
            cen = B + s * PEN["half"] * ap
            return T[:, :3, 3] - (cen + s * p["L_on_pen"] * ap + p["L_depth"] * z), B, ap, cen

        live = np.ones(len(Q), bool)
        for _ in range(40):
            idx = np.flatnonzero(live)
            if not len(idx):
                break
            rows = [Q[idx]]
            for j in (0, 1, 2):
                d_ = Q[idx].copy(); d_[:, j] += 1e-3; rows.append(d_)
            r = geo(self._fkb("left", np.concatenate(rows, 0)))[0].reshape(4, len(idx), 3)
            for m, k in enumerate(idx):
                if np.linalg.norm(r[0, m]) < 3e-4:
                    live[k] = False
                    continue
                J = ((r[1:, m] - r[0, m]) / 1e-3).T
                Q[k, :3] += np.clip(np.linalg.solve(J.T @ J + 1e-5 * np.eye(3), -J.T @ r[0, m]), -0.2, 0.2)
                Q[k] = np.clip(Q[k], lim[:, 0] + 0.02, lim[:, 1] - 0.02)
        T = self._fkb("left", Q)
        r, B, ap, cen = geo(T)
        tilt = np.degrees(np.arccos(np.clip(ap[:, 2], -1, 1)))
        lo, hi = self.cfg["place_tilt_ok"]
        conv = np.linalg.norm(r, axis=1) < 1e-3
        inside = np.hypot(B[:, 0] - hc[0], B[:, 1] - hc[1]) <= r_bot  # pen bottom inside the holder
        ok = np.flatnonzero(conv & (tilt >= lo) & (tilt <= hi) & inside)
        self._sw_why = None if len(ok) else ("no_position" if not conv.any() else "tilt_or_bottom")
        if not len(ok):
            return None
        # pen tilt near the demo's and j6 turned about as in the real carries (median +36 deg, spread ~12 deg)
        dj6 = np.degrees(np.abs(Q[ok, 5] - float(q_up[5])))
        k = ok[np.argmin(np.abs(tilt[ok] - tilt_deg) / 5.0 + np.abs(dj6 - 36.0) / 12.0)]
        return Q[k].copy(), T[k, :3, :3], T[k, :3, 3], B[k], ap[k], cen[k]

    def _vpath(self, side, qa, xa, xb, step):
        """Positions xa -> xb with j1-j3 only (wrist fixed)."""
        nwp = max(1, int(math.ceil(np.linalg.norm(xb - xa) / step)))
        qs, q = [], qa
        for f in np.linspace(0, 1, nwp + 1)[1:]:
            q = self.reach(side, q, (1 - f) * xa + f * xb)
            if q is None:
                return None
            qs.append(q)
        return qs

    def _line(self, side, Ta, Tb, qa, step=0.01, max_jump=0.35):
        """IK along the straight line Ta -> Tb (orientation slerped), seeded by the previous point; a point whose IK
        fails or jumps is retried from the start configuration."""
        from scipy.spatial.transform import Rotation, Slerp

        n = max(2, int(math.ceil(np.linalg.norm(Tb[:3, 3] - Ta[:3, 3]) / step)) + 1)
        sl = Slerp([0, 1], Rotation.from_matrix([Ta[:3, :3], Tb[:3, :3]]))
        qs, q = [], np.asarray(qa, dtype=np.float64)
        for s_ in np.linspace(0, 1, n)[1:]:
            T = _T(sl([s_]).as_matrix()[0], (1 - s_) * Ta[:3, 3] + s_ * Tb[:3, 3])
            qn = None
            for sd in (q, np.asarray(qa, dtype=np.float64)):
                c_ = self.ik(side, T, sd)
                if c_ is not None and np.abs(c_ - q).max() <= max_jump:
                    qn = c_
                    break
            if qn is None:
                c2 = self.ik(side, T, q)
                self._line_fail = {"f": round(float(s_), 2), "ik": c2 is not None,
                                   "jump": None if c2 is None else round(float(np.abs(c2 - q).max()), 3), "q": np.round(q, 3).tolist()}
                return None
            qs.append(qn); q = qn
        return qs

    # ---------------------------------------------------------------- main
    def _ho_away_from_holder(self, P, hxy):
        """Keep the hand-over point (right TCP) at least dx_min nearer the robot than the holder centre (only when
        the holder is less than dy_gate away sideways) and dist_min from it horizontally: lower x first (not below
        x_min), then move y away from the holder by at most dy_max, then lower x again if still too close. Far
        holders are left unchanged."""
        g = self.cfg.get("ho_holder_gap") or {}
        if not g.get("enabled"):
            return P, None
        P = P.copy(); x0, y0 = float(P[0]), float(P[1]); hx, hy = float(hxy[0]), float(hxy[1])
        if hx - P[0] < g["dx_min"] and abs(hy - P[1]) < g.get("dy_gate", float("inf")):
            P[0] = max(hx - g["dx_min"], g["x_min"])
        need = g["dist_min"] ** 2 - (hx - P[0]) ** 2
        if need > 0 and math.sqrt(need) > abs(hy - P[1]):
            P[1] += (-1.0 if hy >= P[1] else 1.0) * min(math.sqrt(need) - abs(hy - P[1]), g["dy_max"])
        if math.hypot(hx - P[0], hy - P[1]) < g["dist_min"]:
            P[0] = max(hx - math.sqrt(max(g["dist_min"] ** 2 - (hy - P[1]) ** 2, 0.0)), g["x_min"])
        shift = [round(float(P[0] - x0), 4), round(float(P[1] - y0), 4)]
        return P, (shift if any(shift) else None)

    def plan(self, p=None):
        env, c = self.env, self.cfg
        p = p or self.sample()
        ih = getattr(env, "_ih", None)
        if ih is None:
            return None, "no_layout"
        tz = c["table_z"]
        s = ih["pen_scale"]
        up = np.array([0.0, 0.0, 1.0])
        # hand-over pose from a random real demo (jittered): right orientation and the left-in-right relative pose.
        # The left grip sits sep = rel_x above the right grip along the pen, so the right grip follows from it.
        e = REAL["ho"][int(self.rng.integers(len(REAL["ho"])))]
        RR = _jitter_R(self.rng, np.array(e["R"]), c["rot_jitter"])
        rel = np.array(e["rel"]); rel[:3, :3] = _jitter_R(self.rng, rel[:3, :3], c["rot_jitter"])
        rel[:3, 3] += [_u(self.rng, -c["rel_jitter"], c["rel_jitter"]) for _ in range(3)]
        p["ho_ep"] = e["ep"]
        sep = float(rel[0, 3])
        p["R_on_pen"] = p["L_on_pen"] - sep / s
        if not (-0.050 <= p["R_on_pen"] <= -0.015):   # right grip out of the shaft end: move the left grip on the cap instead
            p["R_on_pen"] = float(np.clip(p["R_on_pen"], -0.050, -0.015))
            p["L_on_pen"] = p["R_on_pen"] + sep / s
            if not (PEN["thick_from"] + 0.002 <= p["L_on_pen"] <= PEN["half"] - 0.008):
                return None, "grip_points"
        q_all = env.robot.get_qpos()[0].cpu().numpy().astype(np.float64)
        q0 = {sd: q_all[self.ids[sd]].copy() for sd in ("left", "right")}
        Tpen = env.sim.get_rigid_object("pen").get_local_pose(to_matrix=True)[0].cpu().numpy()
        Th = env.sim.get_rigid_object("holder").get_local_pose(to_matrix=True)[0].cpu().numpy()
        ux = Tpen[:3, 0].copy(); ux[2] = 0.0; ux = _unit(ux)   # thick-cap direction on the table
        # ---- right grasp
        Pg = Tpen[:3, 3] + s * p["R_on_pen"] * ux
        Pg[2] = max(Tpen[2, 3] - p["R_depth"], tz + 0.002)
        zg = np.array([math.sin(math.radians(90 - p["R_pitch_grasp"])) * math.cos(math.radians(p["R_tilt_dir"])),
                       math.sin(math.radians(90 - p["R_pitch_grasp"])) * math.sin(math.radians(p["R_tilt_dir"])),
                       -math.sin(math.radians(p["R_pitch_grasp"]))])
        Rg = _frame(ux, zg)
        Tg = _T(Rg, Pg)
        sd = np.array(SEED["R_grasp"]); sd[0] = math.atan2(Pg[1] + 0.30, Pg[0] - 0.233)
        qg = self._ik_any("right", Tg, [sd, SEED["R_grasp"]])
        if qg is None:
            return None, "R_ik_grasp" + "@" + ",".join(f"{v:.3f}" for v in Pg)
        # vertical moves above the grasp with j1-j3 only (wrist fixed, as in the real demos and the table expert)
        def vpath(qa, xa, xb, step):
            nwp = max(1, int(math.ceil(np.linalg.norm(xb - xa) / step)))
            qs, q = [], qa
            for f in np.linspace(0, 1, nwp + 1)[1:]:
                q = self.reach("right", q, (1 - f) * xa + f * xb)
                if q is None:
                    return None
                qs.append(q)
            return qs

        upg = vpath(qg, Pg, Pg + p["R_pre_h"] * up, 0.01)
        if not upg:
            return None, "R_reach_pre"
        q_pre = upg[-1]
        Tpre = _T(Rg, Pg + p["R_pre_h"] * up)
        down = upg[::-1][1:] + [qg]
        lift = vpath(qg, Pg, Pg + p["R_lift_h"] * up, 0.01)
        if not lift:
            return None, "R_reach_lift"
        # ---- hand-over: orientations and the left-in-right relative pose from a random real demo (jittered),
        # right TCP position uniform in the widened real range
        a, zR = RR[:, 0], RR[:, 2]
        # right TCP: the real demo's position +- ho_jitter, kept inside the widened real range
        pr = np.array(e["p"]) + np.array([_u(self.rng, -c["ho_jitter"], c["ho_jitter"]) for _ in range(3)])
        P_ho = np.array([np.clip(pr[0], *c["ho_x"]), np.clip(pr[1], *c["ho_y"]), tz + np.clip(pr[2] - 0.82, *c["ho_z"])])
        P_ho, p["ho_shift"] = self._ho_away_from_holder(P_ho, Th[:2, 3])
        q_ho = self._ik_any("right", _T(RR, P_ho), [SEED["R_ho"], lift[-1]])
        if q_ho is None:
            return None, "R_ik_ho" + "@" + ",".join(f"{v:.3f}" for v in P_ho)
        RL = _frame(a, (RR @ rel[:3, :3])[:, 2])                    # real left orientation, x aligned with the pen
        # pen: axis through the right fingers (TCP - depth * z); the left grasp lands on the thick cap
        axis_R = P_ho - p["R_depth"] * zR
        pen_c = axis_R - s * p["R_on_pen"] * a
        zL = RL[:, 2]
        P_take = pen_c + s * p["L_on_pen"] * a + p["L_depth"] * zL   # pen axis L_depth behind the left TCP
        p["grip_sep_used"] = sep
        # left takeover + straight approach from the pre-takeover pose; the gripper may turn about the pen axis a little
        # (roll_tries) when the real orientation leaves no room for the approach (the real take pose has j5 ~1.2-1.3
        # rad, at the simulator's 1.309 limit)
        q_take = app = q_pt = None
        RL0 = RL
        for roll in c["roll_tries"]:
            RLr = _rot_about(a, roll) @ RL0
            Pr = pen_c + s * p["L_on_pen"] * a + p["L_depth"] * RLr[:, 2]
            qt = self._ik_any("left", _T(RLr, Pr), [SEED["L_take"]])
            if qt is None:
                continue
            for back, lift_k in ((p["L_back"], 0.0), (p["L_back"], 0.5), (0.04, 0.0)):
                P_pt = Pr + back * _unit(-RLr[:, 2] + lift_k * up)
                qp = self._ik_any("left", _T(RLr, P_pt), [qt])
                if qp is None:
                    continue
                ap_ = self._line("left", _T(RLr, P_pt), _T(RLr, Pr), qp)
                if ap_:
                    q_take, q_pt, app, RL, P_take = qt, qp, ap_, RLr, Pr
                    p["L_roll"], p["L_back_used"], p["L_back_up"] = roll, back, lift_k
                    break
            if app:
                break
        if not app:
            return None, "L_take" + "@" + ",".join(f"{v:.3f}" for v in Pr)
        zL = RL[:, 2]
        P_w = None
        for _ in range(30):
            cand = np.array([_u(self.rng, *c["L_wait_x"]), _u(self.rng, *c["L_wait_y"]), tz + _u(self.rng, *c["L_wait_z"])])
            if c["L_wait_dist"][0] <= np.linalg.norm(cand - P_take) <= c["L_wait_dist"][1]:
                P_w = cand
                break
        if P_w is None:
            return None, "L_wait_dist"
        sdw = np.array(SEED["L_wait"]); sdw[0] = math.atan2(P_w[1] - 0.30, P_w[0] - 0.233)
        q_w = self.reach("left", sdw, P_w, tol=0.01)
        if q_w is None:
            return None, "L_reach_wait" + "@" + ",".join(f"{v:.3f}" for v in P_w)
        # ---- left carry and place: left orientation at the release from a random real demo (jittered)
        P_up = P_take + p["L_lift_up"] * up
        # lift with j1-j3 only, the wrist stays as taken (real demos: j4 / j5 still from the take-over to the release)
        upq = self._vpath("left", q_take, P_take, P_up, 0.01) or self._line("left", _T(RL, P_take), _T(RL, P_up), q_take)
        if not upq:
            return None, "L_line_up"
        hs = ih.get("holder_scale", 1.0)
        rim = Th[2, 3] + HOLDER["h"] * hs
        # release orientation from a random real demo; the pen axis crosses the rim height near the holder axis
        # (+- place_jitter) and the bottom end, pen_in_holder below the rim, stays inside the holder (thin-cap radius
        # ~7.5 mm + 3 mm). A real pose too tilted for the drawn depth is replaced (up to 8 draws).
        # The real carry keeps j4 / j5 still (median 0.3 / 1.0 deg) and turns j2, j3, j6; the real take and release
        # poses of one demo share the wrist. So the release pose of the demo whose hand-over pose is used comes first,
        # the IK is seeded by the pose after the take-over, the roll about the pen axis is scanned and the solution
        # with the smallest j4 / j5 change wins. A fixed seed used to land on the other wrist branch (j4 / j6 ~180 deg
        # apart) and the joint-space carry flipped the wrist (j4 / j5 > 45 deg in 22% of the episodes).
        place_by_ep = {int(x["ep"]): x for x in REAL["place"]}
        q_up = np.asarray(upq[-1], dtype=np.float64)
        best, n_axis = None, 0
        # first choice: keep the wrist exactly (pen tilt at the release from the hand-over demo, +- tilt jitter)
        if c["place_same_wrist"]:
            ep0 = place_by_ep.get(int(e["ep"])) or REAL["place"][0]
            tilt_t = math.degrees(math.acos(float(np.clip(np.array(ep0["R"])[2, 0], -1, 1)))) + _u(self.rng, -c["place_tilt_jitter"], c["place_tilt_jitter"])
            hold_xy = (Th[0, 3] + p["place_dxy"][0], Th[1, 3] + p["place_dxy"][1])
            sw = self._place_same_wrist(q_up, hold_xy, rim, p, s, tilt_t, Th[:2, 3], HOLDER["r_in"] * hs - 0.0105)
            p["place_same_wrist_why"] = getattr(self, "_sw_why", None)
            if sw is not None and np.hypot(sw[3][0] - Th[0, 3], sw[3][1] - Th[1, 3]) > HOLDER["r_in"] * hs - 0.0105:
                p["place_same_wrist_why"] = "bottom_out"
            elif sw is not None:
                qsw, Rsw, Psw, Bsw, apsw, censw = sw
                best, n_axis = (0.0, qsw, Rsw, Psw, Psw + (p["pen_in_holder"] + p["above_rim"]) * up, None, Bsw, apsw, censw, int(e["ep"])), 1
        p["place_same_wrist"] = best is not None
        eps_try = [int(e["ep"])] + [int(REAL["place"][int(self.rng.integers(len(REAL["place"])))]["ep"]) for _ in range(c["place_draws"] - 1)]
        for ep_i in (eps_try if best is None else []):
            ep_ = place_by_ep.get(ep_i) or REAL["place"][int(self.rng.integers(len(REAL["place"])))]
            RLp0 = _jitter_R(self.rng, np.array(ep_["R"]), c["rot_jitter"])
            ap_ = RLp0[:, 0]
            at_rim = np.array([Th[0, 3] + p["place_dxy"][0], Th[1, 3] + p["place_dxy"][1], rim])
            Bc = at_rim - (p["pen_in_holder"] / ap_[2]) * ap_
            if np.hypot(Bc[0] - Th[0, 3], Bc[1] - Th[1, 3]) > HOLDER["r_in"] * hs - 0.0105:
                continue
            n_axis += 1
            cen_ = Bc + s * PEN["half"] * ap_
            RLp0 = _frame(ap_, RLp0[:, 2])
            for roll in c["place_rolls"]:
                RLr = _rot_about(ap_, roll) @ RLp0
                Ppl = cen_ + s * p["L_on_pen"] * ap_ + p["L_depth"] * RLr[:, 2]
                Pab = Ppl + (p["pen_in_holder"] + p["above_rim"]) * up
                qa = self.ik("left", _T(RLr, Ppl), q_up)  # a flipped seed only finds the other wrist branch
                if qa is None:
                    qa = self.ik("left", _T(RLr, Ppl), SEED["L_place"])
                if qa is None:
                    continue
                w = float(np.degrees(np.abs(qa[3:5] - q_up[3:5]).max()))
                if best is None or w < best[0]:
                    best = (w, qa, RLr, Ppl, Pab, roll, Bc, ap_, cen_, ep_i)
            if best is not None and best[0] <= c["carry_wrist_ok_deg"]:
                break
        if n_axis == 0:
            return None, "place_axis"
        if best is None:
            return None, "L_ik_above"
        if best[0] > c["carry_wrist_max_deg"]:
            return None, f"L_carry_wrist_{best[0]:.0f}"
        _, q_place, RLp, P_place, P_above, p["L_roll_place"], B, ap, cen_p, p["place_ep"] = best
        p["carry_wrist_deg"] = round(best[0], 1)
        p["pen_tilt_place_used"] = math.degrees(math.acos(float(np.clip(ap[2], -1, 1))))
        # Descent as in the real demos (last 10 cm: j4 / j5 still, j2 and j6 turn, the pen gains a median +6.8 deg of
        # tilt): j4 / j5 stay at the release pose, j6 turns linearly by d6 from the top to the release and j1-j3 track
        # the straight vertical line. d6 is picked so that the pen tilt gained on the way down is close to a draw from
        # desc_tilt_change; candidates are tried in that order until the pen clears the holder wall.
        h = float(P_above[2] - P_place[2])
        tilt_of = lambda T_: np.degrees(np.arccos(np.clip(T_[:, 2, 0], -1, 1)))  # noqa: E731  pen (tool x) from vertical
        tilt_rel = float(tilt_of(self._fkb("left", q_place))[0])
        dt = min(_u(self.rng, *c["desc_tilt_change"]), tilt_rel - 3.0)
        d6s = np.radians(np.asarray(c["desc_j6_grid"], dtype=np.float64))
        S0 = np.repeat(q_place[None], len(d6s), 0); S0[:, 5] += d6s
        tops = self._reach_many("left", S0, np.repeat(P_above[None], len(d6s), 0))
        ok_ = [i for i, qt in enumerate(tops) if qt is not None]
        cands = []
        if ok_:
            tt = tilt_of(self._fkb("left", np.stack([tops[i] for i in ok_])))
            cands = sorted((abs(tilt_rel - float(tt[k]) - dt), float(d6s[i])) for k, i in enumerate(ok_))
        npt = max(2, int(math.ceil(h / 0.01)))
        fs = np.linspace(0, 1, npt + 1)

        def desc_paths(d6_list):
            """release -> top for each d6 (j1-j3 on the vertical line, j6 linear), top first; None if a point misses or
            jumps (> 0.35 rad between neighbours)."""
            S_ = np.repeat(q_place[None], len(d6_list) * len(fs), 0)
            S_[:, 5] = q_place[5] + np.outer(d6_list, fs).reshape(-1)
            X_ = np.tile(P_place[None] + fs[:, None] * h * up[None], (len(d6_list), 1))
            sol_ = self._reach_many("left", S_, X_)
            out = []
            for i in range(len(d6_list)):
                pts = sol_[i * len(fs):(i + 1) * len(fs)]
                if any(x is None for x in pts) or max(np.abs(b_ - a_).max() for a_, b_ in zip(pts, pts[1:])) > 0.35:
                    out.append(None)
                else:
                    pts[0] = q_place.copy()
                    out.append(pts[::-1])
            return out

        # the pen moves rigidly with the left TCP; once below the rim its bottom (thin cap) and the shaft where it crosses
        # the rim plane must stay clear of the holder wall (a turning hand swung the bottom into the wall and tipped the
        # holder, 11-12 per-step logs)
        Tinv = np.linalg.inv(_T(RLp, P_place)); hc = Th[:2, 3]
        bot_l = Tinv @ np.r_[B, 1.0]; top_l = Tinv @ np.r_[B + 2 * s * PEN["half"] * ap, 1.0]

        def wall_gap(path):
            gap = 1.0  # smallest distance from the pen (bottom cap, shaft at the rim plane) to the inner wall below the rim
            for Td in self._fkb("left", np.stack(path)):
                bd = (Td @ bot_l)[:3]; td = (Td @ top_l)[:3]
                if bd[2] >= rim:
                    continue
                f = (rim - bd[2]) / max(td[2] - bd[2], 1e-6); xr = bd + f * (td - bd)
                gap = min(gap, HOLDER["r_in"] * hs - np.hypot(*(bd[:2] - hc)) - 0.0075 * s, HOLDER["r_in"] * hs - np.hypot(*(xr[:2] - hc)) - PEN["r_shaft"] * s)
            return gap

        dsc = None; gaps = []
        try_ = [d6 for _, d6 in cands[:c["desc_tries"]]]
        for d6, path in zip(try_, desc_paths(np.asarray(try_)) if try_ else []):
            if path is None:
                continue
            gap = wall_gap(path); gaps.append(round(float(gap), 4))
            if gap >= c["desc_wall_margin"]:
                q_above, dsc = path[0], path[1:]
                p["desc_j6_deg"] = round(math.degrees(d6), 1); p["desc_wall_gap"] = round(float(gap), 4)
                p["desc_tilt_target"] = round(float(dt), 2); p["desc_tilt_change_used"] = round(tilt_rel - float(tilt_of(self._fkb("left", q_above))[0]), 2)
                break
        if dsc is None:
            p["desc_wall_gaps"] = gaps
            return None, "L_desc_wall" if gaps else "L_line_desc"
        P_off = P_place + p["L_lift_off"] * up
        # lift off with j1-j3 only: the real hand hardly turns after the release (j4 / j6 median 0.1 / 2.6 deg)
        loff = self._vpath("left", dsc[-1], P_place, P_off, 0.01) or self._line("left", _T(RLp, P_place), _T(RLp, P_off), dsc[-1])
        if not loff:
            return None, "L_line_liftoff"
        maxz = max(P_up[2], P_above[2]) - tz
        if not (c["L_maxz"][0] <= maxz <= c["L_maxz"][1]):
            return None, "L_maxz"
        # ---- right back-off and rest
        back = None
        for bk, lk in ((p["R_back"], 0.0), (p["R_back"], 0.6), (0.05, 0.0), (0.05, 0.6)):
            P_back = P_ho + bk * _unit(-zR + lk * up)
            back = self._line("right", _T(RR, P_ho), _T(RR, P_back), q_ho) or self._vpath("right", q_ho, P_ho, P_back, 0.01)
            if back:
                p["R_back_used"], p["R_back_up"] = bk, lk
                break
        if not back:
            return None, "R_line_back"
        # rest on the right of the holder (the left arm is placing there): >= 15 cm to its right
        # rest pose from the real demo whose hand-over pose is used, +- rest_jitter rad, so the retreat turns j4 / j6 as
        # the real one does (it used to go to a drawn position with j1 / j3). The TCP
        # must stay >= 15 cm right of the holder (not below y -0.22): j1 alone turns the arm right until it does, so the
        # wrist keeps the real pose. Falls back to the drawn position.
        q_rest = None
        if c["R_rest_real"]:
            ep_r = int(e["ep"]) if int(e["ep"]) in REAL_REST else list(REAL_REST)[int(self.rng.integers(len(REAL_REST)))]
            # the real retreat's joint change (release -> end) applied to this hand-over pose: the same joints turn by the
            # same amounts as in the real demo; without the release joints, the real end pose itself
            rr = REAL_REST[ep_r]
            qr = (q_ho + np.asarray(rr["q"]) - np.asarray(rr["q_ko"]) if "q_ko" in rr else np.asarray(rr["q"], dtype=np.float64)) \
                + self.rng.uniform(-c["rest_jitter"], c["rest_jitter"], 6)
            limR = env.robot.body_data.qpos_limits[0, self.ids["right"]].cpu().numpy()
            qr = np.clip(qr, limR[:, 0] + 0.02, limR[:, 1] - 0.02)
            y_max = max(min(float(self.fk("right", qr)[1, 3]), Th[1, 3] - 0.15), -0.22) + 0.005
            lim1 = limR[0]
            Qj = np.repeat(qr[None], 40, 0); Qj[:, 0] -= 0.02 * np.arange(40)
            Qj = Qj[Qj[:, 0] >= lim1[0]]
            hit = np.flatnonzero(self._fkb("right", Qj)[:, 1, 3] <= y_max) if len(Qj) else []
            if len(hit):
                qr = Qj[hit[0]]
                q_rest, p["R_rest_ep"], p["R_rest_dj1"] = qr, ep_r, round(float(qr[0] - Qj[0, 0]), 3)
        if q_rest is None:
            p["R_rest_y_used"] = float(max(min(p["R_rest_y"], Th[1, 3] - 0.15), -0.22))
            q_rest = self.reach("right", back[-1], np.array([p["R_rest_x"], p["R_rest_y_used"], tz + p["R_rest_z"]]), tol=0.01)
        if q_rest is None:
            return None, "R_rest"
        # ---- correction episodes: hover off the line, then straighten
        corr = p["corr"]
        SR, SL = {}, {}
        SR["idle0"] = np.repeat(q0["right"][None], p["R_delay"], 0)
        n_desc = p["R_n_desc"]
        n_pre = p["R_start_to_close"] - p["R_delay"] - n_desc
        corrA = np.zeros((0, 6))
        if corr and corr["kind"] == "A":
            side_v = np.array([-ux[1], ux[0], 0.0]) * corr["dir"]
            q_off = self._ik_any("right", _T(Rg, Tpre[:3, 3] + corr["off"] * side_v), [q_pre])
            if q_off is None:
                return None, "corrA_ik"
            n_pre -= corr["hover"] + corr["n"]
            corrA = np.concatenate([np.repeat(q_off[None], corr["hover"], 0), self.segment("right", [q_off, q_pre], corr["n"])], 0)
            to_pre_target = q_off
        else:
            to_pre_target = q_pre
        n_pre = max(n_pre, 25)
        SR["to_pre"] = self.segment("right", [q0["right"], to_pre_target], n_pre)
        SR["corrA"] = corrA
        SR["descend"] = self.segment("right", [q_pre] + down, n_desc)
        SR["close"] = np.repeat(qg[None], p["R_n_close"], 0)
        n_hold0 = _ui(self.rng, 2, 8)
        SR["hold0"] = np.repeat(qg[None], n_hold0, 0)
        rest_c2a = p["R_close_to_arrive"] - p["R_n_close"] - n_hold0
        n_lift = max(10, int(0.3 * rest_c2a))
        SR["lift"] = self.segment("right", [qg] + lift, n_lift)
        SR["to_ho"] = self.segment("right", [lift[-1], q_ho], max(20, rest_c2a - len(SR["lift"])))
        T_Rarr = sum(len(SR[k]) for k in ("idle0", "to_pre", "corrA", "descend", "close", "hold0", "lift", "to_ho"))
        # left timeline anchored at the right's arrival
        corrB = np.zeros((0, 6))
        to_pt_target = q_pt
        if corr and corr["kind"] == "B":
            q_offB = self._ik_any("left", _T(RL, P_pt + corr["off"] * corr["dir"] * a), [q_pt])
            if q_offB is None:
                corr["dir"] = -corr["dir"]
                q_offB = self._ik_any("left", _T(RL, P_pt + corr["off"] * corr["dir"] * a), [q_pt])
        if corr and corr["kind"] == "B" and q_offB is None:
            corr = p["corr"] = None
        if corr and corr["kind"] == "B":
            corrB = np.concatenate([np.repeat(q_offB[None], corr["hover"], 0), self.segment("left", [q_offB, q_pt], corr["n"])], 0)
            to_pt_target = q_offB
        SL["idle0"] = np.repeat(q0["left"][None], p["L_delay"], 0)
        SL["to_wait"] = self.segment("left", [q0["left"], q_w], p["L_n_wait"])
        SL["to_pre_take"] = self.segment("left", [q_w, to_pt_target], p["L_n_wp"])
        SL["corrB"] = corrB
        SL["approach"] = self.segment("left", [q_pt] + app, p["L_n_pg"])
        t_contact = T_Rarr + p["L_contact_after_R"]
        t_depart = t_contact - len(SL["approach"]) - len(SL["corrB"]) - len(SL["to_pre_take"])
        arrive_wait = len(SL["idle0"]) + len(SL["to_wait"])
        if t_depart < arrive_wait:
            return None, "L_late"
        SL["wait"] = np.repeat(q_w[None], t_depart - arrive_wait, 0)
        L_kc = t_contact + p["L_n_close"]
        if not (c["L_close_after_R"][0] <= L_kc - T_Rarr <= c["L_close_after_R"][1]):
            return None, "L_close_timing"
        SL["close"] = np.repeat(q_take[None], p["L_n_close"], 0)
        R_ko = L_kc + p["R_open_delay"]
        SR["wait_ho"] = np.repeat(q_ho[None], R_ko - T_Rarr, 0)
        SR["open"] = np.repeat(q_ho[None], p["R_n_open"], 0)
        SR["back"] = self.segment("right", [q_ho] + back, p["R_n_back"])
        SR["to_rest"] = self.segment("right", [back[-1], q_rest], p["R_n_rest"])
        t_carry = R_ko + p["R_n_open"] + p["L_carry_after_open"]
        SL["hold"] = np.repeat(q_take[None], t_carry - L_kc, 0)
        SL["up"] = self.segment("left", [q_take] + upq, p["L_n_up"])
        n_carry = p["R_open_to_L_open"] - (t_carry - R_ko) - len(SL["up"]) - p["L_n_desc"]
        n_carry = max(n_carry, 15)
        SL["carry"] = self.segment("left", [upq[-1], q_above], n_carry)
        SL["descend_h"] = self.segment("left", [q_above] + dsc, p["L_n_desc"])
        SL["release"] = np.repeat(dsc[-1][None], p["L_n_open"], 0)
        SL["lift_off"] = self.segment("left", [dsc[-1]] + loff, p["L_n_lift_off"])
        SL["end"] = np.repeat(loff[-1][None], p["L_end_idle"], 0)
        orderR = ["idle0", "to_pre", "corrA", "descend", "close", "hold0", "lift", "to_ho", "wait_ho", "open", "back", "to_rest"]
        orderL = ["idle0", "to_wait", "wait", "to_pre_take", "corrB", "approach", "close", "hold", "up", "carry", "descend_h", "release", "lift_off", "end"]
        A, B_, G = {}, {}, {}
        for side, S, order in (("right", SR, orderR), ("left", SL, orderL)):
            parts = [(n, np.asarray(S[n], dtype=np.float64).reshape(-1, 6)) for n in order]
            A[side] = np.concatenate([x for _, x in parts], 0)
            b, t = {}, 0
            for n, x in parts:
                b[n] = (t, t + len(x)); t += len(x)
            B_[side] = b
        T = max(len(A["left"]), len(A["right"]))
        if not (c["total_len"][0] <= T <= c["total_len"][1]):
            return None, f"len_{T}"
        # grippers (1 = open 100 mm, 0 = closed command)
        for side in ("left", "right"):
            n = len(A[side]); gr = np.ones(n)
            b = B_[side]
            if side == "right":
                t1 = b["descend"][1]; tp = max(b["to_pre"][0], b["descend"][0] - 10)
                gr[tp:tp + 10] = np.linspace(1.0, p["R_g_pre"], 11)[1:]; gr[tp + 10:] = p["R_g_pre"]
                c0, c1 = b["close"]; gr[c0:c1] = np.linspace(p["R_g_pre"], 0.0, c1 - c0 + 1)[1:]; gr[c1:] = 0.0
                o0, o1 = b["open"]; gr[o0:o1] = np.linspace(0.0, p["R_g_rel"], o1 - o0 + 1)[1:]; gr[o1:] = p["R_g_rel"]
            else:
                tp = b["to_pre_take"][0]
                gr[tp:tp + 10] = np.linspace(1.0, p["L_g_pre"], 11)[1:]; gr[tp + 10:] = p["L_g_pre"]
                c0, c1 = b["close"]; gr[c0:c1] = np.linspace(p["L_g_pre"], 0.0, c1 - c0 + 1)[1:]; gr[c1:] = 0.0
                o0, o1 = b["release"]; gr[o0:o1] = np.linspace(0.0, p["L_g_rel"], o1 - o0 + 1)[1:]; gr[o1:] = p["L_g_rel"]
            G[side] = gr
        act = np.zeros((T, 14), dtype=np.float32)
        for side, off in (("left", 0), ("right", 7)):
            arm, gr = A[side], G[side]
            if len(arm) < T:
                arm = np.concatenate([arm, np.repeat(arm[-1:], T - len(arm), 0)], 0)
                gr = np.concatenate([gr, np.repeat(gr[-1:], T - len(gr), 0)], 0)
            act[:, off:off + 6] = arm; act[:, off + 6] = gr
        steps = np.abs(np.diff(np.concatenate([np.concatenate([q0["left"], [1.0], q0["right"], [1.0]])[None], act], 0), axis=0))
        mstep = float(steps[:, [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]].max())
        if mstep > c["max_step"] + 0.01:
            return None, "max_step"
        lim = env.robot.body_data.qpos_limits[0].cpu().numpy()
        for side, off in (("left", 0), ("right", 7)):
            L_ = lim[self.ids[side]]
            if (act[:, off:off + 6] < L_[:, 0] - 1e-4).any() or (act[:, off:off + 6] > L_[:, 1] + 1e-4).any():
                return None, f"{side}_limits"
        geo = {"Pg": Pg.tolist(), "P_ho": P_ho.tolist(), "P_take": P_take.tolist(), "P_wait": P_w.tolist(), "P_place": P_place.tolist(),
               "pen_axis_ho": a.tolist(), "pen_axis_place": ap.tolist(), "holder_xy": Th[:2, 3].tolist(), "rim_z": float(rim),
               "L_above_R": float(P_take[2] - P_ho[2]), "L_maxz": float(maxz)}
        clr = None
        if c["clearance"]:
            clr = self.check_clearance(act, B_, ih, Th, Tpen=Tpen, L_kc=L_kc)
            if clr["fail"]:
                return None, "clear_" + "+".join(clr["fail"]) + "@" + ";".join(str(clr["min"][f][2]) for f in clr["fail"])
        meta = {"params": p, "T": T, "bounds": B_, "T_Rarr": int(T_Rarr), "L_kc": int(L_kc), "R_ko": int(R_ko),
                "L_ko": int(B_["left"]["release"][0]), "geo": geo, "layout": ih, "max_step_cmd": mstep, "cells": ih.get("cells"),
                "corr": corr}
        if clr is not None:
            meta["clearance"] = clr
        return act, meta

    # ---------------------------------------------------------------- clearance standard (per episode, every step)
    def check_clearance(self, act, B, ih, Th, Tpen=None, L_kc=None):
        """Minimum distances along the planned trajectory against cfg["clearance"]:
        arm_arm outside the hand-over window (all links, >= arm_arm); inside the window (left leaves its waiting pose ..
        end of the right back-off) pairs involving a finger >= ho_finger and pairs of non-finger parts >= ho_nonfinger
        (exception agreed by the user 11-12); each arm vs the holder hull (B: holder_air; the left in the descend /
        release / lift-off phases: holder_place); non-finger links vs the table (B: table_link, near the pen grasp:
        table_link_near); fingers vs the table in B phases; arm vs both arm bases."""
        from scipy.spatial import cKDTree

        from robosynchallenge.tasks.click_bell.arm_clearance import ARM_LINKS, FINGERS, ArmClearance, ConvexBody

        th = self.cfg["clearance"]
        if getattr(self, "_clr", None) is None:
            import trimesh
            from embodichain.data.dataset import get_data_path

            v = np.asarray(trimesh.load(get_data_path(ih["holder_mesh"]), force="mesh").vertices) * np.asarray(ih["holder_body_scale"])
            self._holder_local = v
            self._clr = ArmClearance()
        C = self._clr
        poses = C.poses(act)
        T = len(act)
        # holder vertices (mesh frame, body scale applied) to the world by the holder pose (spawn rotation included)
        holder = ConvexBody(self._holder_local).place(Th, 1.0)
        tz = self.cfg["table_z"]

        def phase(side, k):
            for name, (s_, e_) in B[side].items():
                if s_ <= k < e_:
                    return name
            return "end"

        tier = {sd: [PHASE_TIER.get(phase(sd, k), "B") for k in range(T)] for sd in ("left", "right")}
        res, fail = {}, []

        def put(item, d, k, thr, side=None):
            ph = (phase(side, k) if side else f"L:{phase('left', k)} R:{phase('right', k)}") if k >= 0 else "-"
            res[item] = [round(1000 * d, 1), int(k), ph]
            if d < thr:
                fail.append(item)

        w0 = B["left"]["to_pre_take"][0]
        w1 = B["right"]["back"][1]
        outside = [k for k in range(T) if k < w0 or k >= w1]
        inside = [k for k in range(w0, min(w1, T))]
        d, k = C.arm_arm(poses, outside, th["arm_arm"])
        put("arm_arm", d, k, th["arm_arm"])
        L = [f"left_{n}" for n in ARM_LINKS]; R = [f"right_{n}" for n in ARM_LINKS]
        best = {"ho_finger": (9.0, -1), "ho_nonfinger": (9.0, -1)}
        rl = {n: C.sph[n][1] for n in L + R}
        for k in inside:
            cen = {n: C.centre(poses, n, k) for n in L + R}
            pts = {}
            for ln in L:
                for rn in R:
                    cls = "ho_finger" if (ln.split("_", 1)[1] in FINGERS or rn.split("_", 1)[1] in FINGERS) else "ho_nonfinger"
                    lb = np.linalg.norm(cen[ln] - cen[rn]) - rl[ln] - rl[rn]
                    if lb >= min(best[cls][0], th[cls] + C.refine):
                        continue
                    for n in (ln, rn):
                        if n not in pts:
                            pts[n] = C.world(poses, [n], k)
                    dd = float(cKDTree(pts[ln]).query(pts[rn])[0].min())
                    if dd < best[cls][0]:
                        best[cls] = (dd, k)
        for cls in best:
            put(cls, best[cls][0], best[cls][1], th[cls])
        all_links = list(ARM_LINKS)
        for side in ("left", "right"):
            links = [f"{side}_{n}" for n in all_links]
            st = [k for k in range(T) if tier[side][k] == "B"]
            d, k = C.min_over(poses, st, links, lambda P, k: holder.dist(P), th["holder_air"])
            put(f"{side}_holder_air", d, k, th["holder_air"], side)
            st = [k for k in range(T) if tier[side][k] == "Cg"]  # near the pen grasp: the holder is the neighbour (C tier)
            if st:
                d, k = C.min_over(poses, st, links, lambda P, k: holder.dist(P), th["holder_near"])
                put(f"{side}_holder_near", d, k, th["holder_near"], side)
            st = [k for k in range(T) if tier[side][k] == "Cp"]
            if st:
                d, k = C.min_over(poses, st, links, lambda P, k: holder.dist(P), th["holder_place"])
                put(f"{side}_holder_place", d, k, th["holder_place"], side)
            nf = [f"{side}_{n}" for n in ("link2", "link3", "link4", "link5", "link6", "gripper_base")]
            for t_, key in (("B", "table_link"), ("C", "table_link_near")):
                st = [k for k in range(T) if (tier[side][k] == "B") == (t_ == "B")]
                if st:
                    d, k = C.min_over(poses, st, nf, lambda P, k: P[:, 2] - tz, th[key])
                    put(f"{side}_{key}", d, k, th[key], side)
            st = [k for k in range(T) if tier[side][k] == "B"]
            d, k = C.min_over(poses, st, [f"{side}_link7", f"{side}_link8"], lambda P, k: P[:, 2] - tz, th["table_finger_air"])
            put(f"{side}_table_finger_air", d, k, th["table_finger_air"], side)
            d, k = C.arm_body(poses, side, range(T), ("link3", "link4", "link5", "link6", "gripper_base"), th["body_link"])
            put(f"{side}_body_link", d, k, th["body_link"], side)
            d, k = C.arm_body(poses, side, range(T), ("link7", "link8"), th["body_finger"])
            put(f"{side}_body_finger", d, k, th["body_finger"], side)
        # the pen in hand vs the holder (11-12, main session): rigid with the right hand from the right close to the left
        # close, then with the left hand; capsule (axis +- half length, thick-cap radius). Air phases >= pen_holder_air;
        # the left descend / release / lift-off into the holder are excluded.
        if Tpen is not None and "pen_holder_air" in th:
            s_ = ih["pen_scale"]
            def tcp(side, k):
                G = poses[f"{side}_gripper_base"][k]
                T = G.copy(); T[:3, 3] = G[:3, 3] + 0.143 * G[:3, 2]
                return T
            kc_r = B["right"]["close"][1]
            rel_R = np.linalg.inv(tcp("right", kc_r)) @ Tpen
            rel_L = np.linalg.inv(tcp("left", L_kc)) @ (tcp("right", L_kc) @ rel_R)
            u = np.linspace(-1, 1, 15)[:, None]
            best_p = (9.0, -1)
            for k in range(kc_r, T):
                if B["left"]["descend_h"][0] <= k:
                    break
                Pk = tcp("right", k) @ rel_R if k < L_kc else tcp("left", k) @ rel_L
                pts = Pk[:3, 3] + u * (s_ * PEN["half"]) * Pk[:3, 0]
                d = float(holder.dist(pts).min()) - s_ * PEN["r_thick"]
                if d < best_p[0]:
                    best_p = (d, k)
            put("pen_holder_air", best_p[0], best_p[1], th["pen_holder_air"])
        return {"min": res, "fail": fail}
