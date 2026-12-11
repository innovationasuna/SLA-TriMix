# ----------------------------------------------------------------------------
# click_bell expert that replays the real demos (2026-11-13; motion audit work/motion_audit/click_bell/).
# ----------------------------------------------------------------------------
"""click_bell expert replaying real demos through the simulated layout (robosynchallenge.tasks.common.demo_replay).

Per episode the right arm replays one of the 47 cleaned real demos, picked near the bell (weighted towards near
demos and away from demos this process already used often), time-scaled per phase by 0.9-1.1. The demo's hand
trajectory is mapped by one rigid map that is exact at the press bottom: the demo's press pose (turned about the
vertical by the difference of the aim from the right arm base, plus a small roll / tilt jitter) goes to the press
point of the scaled bell (z = bell root + z_full_coef * scale - d_over, as in the rule-based expert). From the zero
start to cart_from before the press the arm repeats the demo's joint motion (shifted by joint offsets blended from
the start difference to the offset of the tracked part), so the wrist turns and the arcs are the demo's; from there
on all six joints track the mapped poses (final approach, press, hold, lift-off). Where the cleaned demo ends, the
lift is continued straight up (no stop) to end_rise above the press, then the arm rests. The hold length, the
approach speed and the right gripper's closing come from the demo; the gripper starts fully open (zero start) and
closes with the demo's closing curve rescaled from 1. The left arm stays at its start, its gripper closes in the
first left_close_steps steps (the real left gripper is closed throughout).

Corrections (as the rule-based expert, p_miss / p_corr_b):
  A  the demo is replayed onto a false press point miss_r beside the button and miss_dz above the full-press height
     (it lands on the static dome), held, lifted straight up by miss_up, moved to the demo's pose 2 cm above the
     real press point and the demo's press is replayed from there;
  B  the demo is replayed onto a point cb_off beside the real one at the 2 cm height, held, moved back above the
     button and the demo's press is replayed from there.
Meta keeps the rule-based expert's keys used by the task, the ledger and the training conversion (bounds with
press / hold / retreat / idle_end, press_window, press_phase, corr with frame_deviate / frame_correct).
"""

from __future__ import annotations

import math
import os

import numpy as np
from scipy.spatial.transform import Rotation

from robosynchallenge.tasks.common.demo_replay import (DemoBank, SerialArm, cap_joint_steps, map_poses, replay_arm,
                                                       rigid, rot_z, solve_anchor, warp_demo)

from .real_aligned_expert import RealAlignedExpert, _u, _ui

__all__ = ["DEMO_DEFAULTS", "ClickBellDemoExpert"]

DEMO_DEFAULTS = {
    "demo_bank": "demos/click_bell_clean47.npz",   # relative to this package
    "demo_k": 5,                  # the first demo: drawn among the k nearest
    "demo_scale": 0.06,           # then the demos in a random order favouring near ones (weight exp(-d / scale))
    "demo_use_penalty": 1.0,      # down-weights demos already used often by this process
    "demo_force": None,           # real episode index: replay only this demo (comparison runs)
    "demo_tries": 12,             # demos tried per planning attempt
    "demo_time_scale": [0.9, 1.1],
    "track_tol_pos": 0.003, "track_tol_rot_deg": 3.0,
    "track_mu": [2e-5, 2e-5, 2e-5, 1e-4, 1e-4, 1e-4],
    "anchor_tol_rot_deg": 5.0,    # press pose: reachable next to the demo's joints within this of the target
    "press_roll_jitter_deg": 8.0,  # press orientation: turn about the tool axis, uniform +-
    "press_tilt_jitter_deg": 3.0,  # press orientation: tilt of the tool axis, uniform 0..this, any direction
    # deg: extra pitch of the press pose about the horizontal axis across the aim, tried in turn when the demo's press
    # pose is out of reach or near a joint limit there (far bells: the real demos press at x <= 0.63 m)
    "press_tilts": [0, 6, -6, 12, -12, 18, 24],
    "cart_from": 0.06,            # m: pose tracking from this far before the press bottom on
    "head_clip": 0.005,           # rad: the joint-space reach from the zero start kept inside the limits
    # steps over which the difference zero start - demo start is removed, from the demo's move start on (the real arm
    # already stands at its start pose; folding the difference into the demo's first motion keeps the demo's timing,
    # e.g. its wrist pitched down in the first quarter of the reach)
    "start_ramp": [12, 20],
    "end_rise": [0.08, 0.12],     # m: TCP above the press point at the end (the lift continued straight up)
    "idle_end": [2, 6],
    "max_step": 0.055,            # rad per step, right arm (rows inserted where a replayed step is larger)
    "press_limit_margin": 0.08,   # rad to the joint limits from the final approach to the end of the hold
    "p_miss": 0.10, "p_corr_b": 0.15,
    "miss_r": [0.015, 0.025], "miss_dz": [0.005, 0.010], "miss_up": [0.02, 0.04],
    "corr_b_off": [0.02, 0.05],
    "n_miss_hold": [3, 8], "n_miss_up": [5, 10], "n_miss_to_near": [8, 15], "n_corr_hold": [3, 10], "n_corr_move": [8, 20],
    "left_close_steps": 10,
    "r_off_max": 0.003, "d_over_range": [0.001, 0.003],
}


def _smooth(n):
    s = np.linspace(0, 1, n + 1)[1:]
    return 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5


def _joint_move(qa, qb, n):
    """n rows from qa (excluded) to qb (included), min-jerk, rest to rest."""
    return qa + _smooth(n)[:, None] * (np.asarray(qb) - np.asarray(qa))


class ClickBellDemoExpert(RealAlignedExpert):
    def __init__(self, env, rng, cfg=None):
        super().__init__(env, rng, {**DEMO_DEFAULTS, **(cfg or {})})
        from .arm_clearance import ROBOT_ORIGIN, default_urdf

        p = self.cfg["demo_bank"]
        self.bank = DemoBank(p if os.path.isabs(p) else os.path.join(os.path.dirname(os.path.abspath(__file__)), p))
        lim = env.robot.body_data.qpos_limits[0, self.rid].cpu().numpy().astype(np.float64)
        self.lim = lim
        self.arm = SerialArm(default_urdf(), "right_link6", base=rigid(np.eye(3), ROBOT_ORIGIN), limits=lim).calibrate(self.fk)
        self.base_xy = np.asarray(env.robot.get_link_pose("right_arm_base", to_matrix=True)[0].cpu().numpy()[:2, 3], dtype=np.float64)
        X = [self.arm.fk(self.bank.demo(i)["q"][self.bank.demo(i)["ev"]["ib"], 6:12]) for i in range(len(self.bank))]
        self.demo_press = np.array([x[:3, 3] for x in X])
        self._demo_uses = np.zeros(len(self.bank))

    # ---------------------------------------------------------------- sampling
    def sample(self) -> dict:
        g, c = self.rng, self.cfg
        p = {"miss": bool(g.random() < c["p_miss"]), "ret": False, "noise": False, "open": True}
        pb = c["p_corr_b"] / max(1e-9, 1.0 - c["p_miss"])  # B is exclusive with A: P(B) = p_corr_b overall
        p["corr_b"] = bool(g.random() < pb) and not p["miss"]
        p["r_off"] = _u(g, 0.0, c["r_off_max"])
        p["a_off"] = _u(g, 0.0, 2 * math.pi)
        p["d_over"] = _u(g, *c["d_over_range"])
        p["roll_jit_deg"] = _u(g, -c["press_roll_jitter_deg"], c["press_roll_jitter_deg"])
        p["tilt_jit_deg"] = _u(g, 0.0, c["press_tilt_jitter_deg"])
        p["tilt_jit_dir"] = _u(g, 0.0, 2 * math.pi)
        p["end_rise"] = _u(g, *c["end_rise"])
        p["miss_r"], p["miss_a"] = _u(g, *c["miss_r"]), _u(g, 0.0, 2 * math.pi)
        p["miss_dz"], p["miss_up"] = _u(g, *c["miss_dz"]), _u(g, *c["miss_up"])
        p["cb_off"], p["cb_dir"] = _u(g, *c["corr_b_off"]), _u(g, 0.0, 2 * math.pi)
        p["n"] = {k: _ui(g, *c[f"n_{k}"]) for k in ("miss_hold", "miss_up", "miss_to_near", "corr_hold", "corr_move")}
        p["n"]["idle_end"] = _ui(g, *c["idle_end"])
        return p

    def relax(self, p, spec):
        p["relaxed"] = True
        return p

    # ---------------------------------------------------------------- demo order
    def _order(self, P):
        c = self.cfg
        if c.get("demo_force") is not None:
            hit = [int(i) for i in np.where(self.bank.ep == int(c["demo_force"]))[0]]
            return hit * 4
        d = np.hypot(self.demo_press[:, 0] - P[0], self.demo_press[:, 1] - P[1])
        logit = -d / c["demo_scale"]
        if self._demo_uses.sum() > 0:
            logit = logit - c["demo_use_penalty"] * np.log1p(self._demo_uses / max(self._demo_uses.mean(), 1e-9))
        first = int(self.rng.choice(np.argsort(-logit)[: int(c["demo_k"])]))
        gum = -np.log(-np.log(self.rng.uniform(1e-12, 1.0, len(d))))
        order = [first] + [int(i) for i in np.argsort(-(logit + gum)) if int(i) != first]
        return order[: int(c["demo_tries"])]

    # ---------------------------------------------------------------- planning
    def plan(self, p: dict | None = None):
        """Return (actions (T, 14) in active-joint order, meta) or (None, reason)."""
        env, c = self.env, self.cfg
        p = p or self.sample()
        self.stretched = False
        q_all = env.robot.get_qpos()[0].cpu().numpy().astype(np.float64)
        q0, ql = q_all[self.rid], q_all[self.lid]
        zero = getattr(env, "_cb_start_mode", "official") == "zero"
        bell = env.sim.get_articulation("button").get_local_pose(to_matrix=True)[0].cpu().numpy()
        s = float(getattr(env, "button_body_scale", 1.0))
        bx, by, bz = (float(v) for v in bell[:3, 3])
        z_full = bz + self.cfg["z_full_coef"] * s
        P = np.array([bx + p["r_off"] * math.cos(p["a_off"]), by + p["r_off"] * math.sin(p["a_off"]), z_full - p["d_over"]])
        yaw = math.atan2(P[1] - self.base_xy[1], P[0] - self.base_xy[0])
        fails, why = [], "no_demo"
        for i in self._order(P):
            r = self._replay(i, p, P, yaw, q0)
            if isinstance(r, str):
                fails.append(f"{r}#d{self.bank.ep[i]}")
                why = r
                continue
            act, meta = self._assemble(r, p, q0, ql, zero)
            if act is None:
                fails.append(f"{meta}#d{self.bank.ep[i]}")
                why = meta
                continue
            self._demo_uses[i] += 1
            meta.update({"scale": s, "bell_xy": [bx, by], "z_full": float(z_full), "demo_fails": fails[-20:]})
            return act, meta
        self.last_fails = fails
        return None, why

    def _press_pose(self, Xp, yaw_d, yaw, p, P):
        """Demo press orientation turned about the vertical by the aim difference, rolled about the tool axis and
        tilted by the jitter; at the press point P."""
        R = rot_z(yaw - yaw_d) @ Xp[:3, :3]
        R = R @ Rotation.from_euler("z", math.radians(p["roll_jit_deg"])).as_matrix()
        if p["tilt_jit_deg"] > 0:
            ax = np.array([math.cos(p["tilt_jit_dir"]), math.sin(p["tilt_jit_dir"]), 0.0])
            R = Rotation.from_rotvec(math.radians(p["tilt_jit_deg"]) * ax).as_matrix() @ R
        return rigid(R, P)

    def _press_anchor(self, T, prior, yaw, q_demo):
        """solve_anchor for the press pose T, pitched about the horizontal axis across the aim by press_tilts (deg) in
        turn: the first whose joints keep press_limit_margin + 0.01 to the limits, else the one with the largest margin.
        Returns (q, achieved pose, pos_err, rot_err_deg, pitch) or None."""
        c = self.cfg
        h = np.array([-math.sin(yaw), math.cos(yaw), 0.0])
        best = None
        for t in c["press_tilts"]:
            Tt = T if not t else rigid(Rotation.from_rotvec(math.radians(t) * h).as_matrix() @ T[:3, :3], T[:3, 3])
            r = solve_anchor(self.arm, Tt, prior, mu=c["track_mu"], tol_pos=0.001, tol_rot_deg=c["anchor_tol_rot_deg"],
                             seeds=(q_demo, self.PRESS_SEED_AIM(yaw)))
            if r is None:
                continue
            m = float(np.min(np.minimum(r[0] - self.lim[:, 0], self.lim[:, 1] - r[0])))
            if m >= c["press_limit_margin"] + 0.01:
                return (*r, t)
            if best is None or m > best[0]:
                best = (m, (*r, t))
        return None if best is None else best[1]

    def _cart_start(self, X, ib):
        d = np.linalg.norm(X[: ib + 1, :3, 3] - X[ib, :3, 3], axis=1)
        w = np.where(d >= self.cfg["cart_from"])[0]
        return int(w[-1]) if len(w) else 0

    def _replay(self, i, p, P, yaw, q0):
        """Right arm of one replay of demo i (dict with joints, gripper command, events) or the failure reason."""
        c, arm = self.cfg, self.arm
        d, _, fac = warp_demo(self.bank.demo(i), self.rng, c["demo_time_scale"])
        ev = dict(d["ev"])
        Q, G = d["q"][:, 6:12], d["g"][:, 1]
        X = arm.fk_batch(Q)
        ib = ev["ib"]
        Xp = X[ib]
        yaw_d = math.atan2(Xp[1, 3] - self.base_xy[1], Xp[0, 3] - self.base_xy[0])
        prior = Q[ib].copy()
        prior[0] += yaw - yaw_d
        anc = self._press_anchor(self._press_pose(Xp, yaw_d, yaw, p, P), prior, yaw, Q[ib])
        if anc is None:
            return "ik_press"
        q_press, Tp = anc[0], anc[1]
        M = Tp @ np.linalg.inv(Xp)            # exact at the press bottom
        # fold the start difference into the demo's first motion: Q' = Q + (1 - ramp) (q0 - Q[0]), ramp 0 -> 1 from
        # the move start over start_ramp steps; Q' starts at q0 and equals Q from the end of the ramp on
        n_r = _ui(self.rng, *c["start_ramp"])
        t = np.arange(len(Q))
        ramp = np.clip((t - ev["ms"]) / max(n_r, 1), 0.0, 1.0)
        ramp = ramp * ramp * (3 - 2 * ramp)
        Q = Q + (1.0 - ramp)[:, None] * (np.asarray(q0) - Q[0])[None]
        X = arm.fk_batch(Q)
        Xs = M[None] @ X
        a = self._cart_start(X, ib)
        if a < ev["ms"] + n_r:
            return "start_ramp_late"
        tk = dict(mu=c["track_mu"], anchor_tol_rot_deg=c["anchor_tol_rot_deg"], tol_pos=c["track_tol_pos"],
                  tol_rot_deg=c["track_tol_rot_deg"], head_clip=c["head_clip"])
        corr = None
        if p["miss"] or p.get("corr_b"):
            out = self._replay_corr(p, Q, X, Xs, M, ev, a, q0, P, tk)
            if isinstance(out, str):
                return out
            Qr, ev, corr = out
        else:
            tr = replay_arm(arm, Q, Xs, q0, a, len(Q) - 1, anchors=(ib,), **tk)
            if not tr:
                return f"track_{tr.info['fail']}_{self._phase(ev, tr.info.get('step', 0))}"
            Qr = tr.Q
        # where the cleaned demo ends: continue the lift straight up (velocity kept, then slowing to rest)
        Qr, n_up = self._end_lift(Qr, P, p)
        if isinstance(Qr, str):
            return Qr
        g = self._gripper(G, ev, len(Qr))
        return {"i": i, "ep": int(self.bank.ep[i]), "Q": Qr, "g": g, "ev": ev, "corr": corr, "q_press": q_press,
                "params": {"demo": int(self.bank.ep[i]), "time_scale": np.round(fac, 3).tolist(), "cart_from_step": int(a),
                           "press_rot_err_deg": round(float(anc[3]), 2), "press_pitch_deg": anc[4],
                           "end_up_steps": int(n_up)}}

    def _replay_corr(self, p, Q, X, Xs, M, ev, a, q0, P, tk):
        """Correction A / B (see the module doc). Returns (joints, events of the assembled timeline, corr) or reason."""
        arm, ib, i2 = self.arm, ev["ib"], ev["i2"]
        if p["miss"]:
            off = np.array([p["miss_r"] * math.cos(p["miss_a"]), p["miss_r"] * math.sin(p["miss_a"]), p["miss_dz"]])
            k = ib                            # the false press: the demo up to its press bottom
        else:
            off = np.array([p["cb_off"] * math.cos(p["cb_dir"]), p["cb_off"] * math.sin(p["cb_dir"]), 0.0])
            k = i2                            # the off-target point at the 2 cm height
        Md = M.copy()
        Md[:3, 3] += off
        Xd = Md[None] @ X[: k + 1]
        if a >= k:
            return "corr_short"
        tr = replay_arm(arm, Q[: k + 1], Xd, q0, a, k, **tk)
        if not tr:
            return f"corr_track_{tr.info['fail']}"
        Qd = tr.Q
        # the demo's press from 2 cm above, mapped onto the real press point
        tr2 = replay_arm(arm, Q[i2:], Xs[i2:], Qd[-1], 0, len(Q) - 1 - i2, anchors=(ib - i2,), **tk)
        if not tr2:
            return f"corr_press_track_{tr2.info['fail']}"
        q_near = tr2.Q[0]
        n = p["n"]
        mid = []
        if p["miss"]:
            mid.append(np.repeat(Qd[-1:], n["miss_hold"], 0))
            Tu = arm.fk(Qd[-1])
            Tu[2, 3] += p["miss_up"]
            r = solve_anchor(arm, Tu, Qd[-1], mu=self.cfg["track_mu"], tol_pos=0.002, tol_rot_deg=2.0)
            if r is None:
                return "corr_ik_up"
            mid.append(_joint_move(Qd[-1], r[0], n["miss_up"]))
            mid.append(_joint_move(r[0], q_near, n["miss_to_near"]))
        else:
            mid.append(np.repeat(Qd[-1:], n["corr_hold"], 0))
            mid.append(_joint_move(Qd[-1], q_near, n["corr_move"]))
        mid = np.concatenate(mid, 0)
        if np.abs(np.diff(np.concatenate([Qd[-1:], mid, tr2.Q[:1]], 0), axis=0)).max() > 0.25:
            return "corr_jump"
        Qr = np.concatenate([Qd, mid, tr2.Q[1:]], 0)
        k0 = len(Qd) + len(mid) - 1           # row of the near pose (= demo step i2) in the assembled timeline
        sh = k0 - i2
        ev2 = {n_: (v if v <= k else v + sh) for n_, v in ev.items() if n_ in ("ms", "gcs", "gkc")}
        ev2.update({n_: ev[n_] + sh for n_ in ("i2", "a", "ib", "b", "l5", "end")})
        ev2["i5"] = ev["i5"] if ev["i5"] <= k else ev2["i2"]
        ev2.update(dev_i5=ev["i5"], dev_k=k, near=k0)
        corr = {"kind": "A" if p["miss"] else "B", "offset_m": float(np.linalg.norm(off[:2])),
                "dir_deg": math.degrees(p["miss_a"] if p["miss"] else p["cb_dir"]) % 360, "k_dev": int(k)}
        return Qr, ev2, corr

    def _end_lift(self, Qr, P, p):
        """Continue the demo's lift straight up to end_rise above the press point, starting with the demo's last
        joint velocity and slowing to rest (cubic Hermite in joint space to the IK of the raised end pose)."""
        Xe = self.arm.fk(Qr[-1])
        v0 = Qr[-1] - Qr[-2]
        vz = max(float(Xe[2, 3] - self.arm.fk(Qr[-2])[2, 3]), 0.002)   # m/step, upwards
        dz = max(P[2] + p["end_rise"] - Xe[2, 3], 0.015)
        # n steps with n * vz = 1.5 dz: the Hermite slope then stays positive (no overshoot); a fast end rises further
        n = int(round(1.5 * dz / vz))
        if n < 6:
            n, dz = 6, 6 * vz / 1.5
        n = min(n, 40)
        r = None
        for f in (1.0, 0.7, 0.45):           # far bells: a shorter rise where the full one is out of reach
            Tu = Xe.copy()
            Tu[2, 3] += f * dz
            r = solve_anchor(self.arm, Tu, Qr[-1], mu=self.cfg["track_mu"], tol_pos=0.002, tol_rot_deg=6.0)
            if r is not None:
                break
        if r is None:
            return "ik_end_up", 0
        s = np.linspace(0, 1, n + 1)[1:, None]
        h00, h10, h01 = 2 * s ** 3 - 3 * s ** 2 + 1, s ** 3 - 2 * s ** 2 + s, -2 * s ** 3 + 3 * s ** 2
        up = h00 * Qr[-1] + h10 * (n * v0) + h01 * r[0]
        return np.concatenate([Qr, up], 0), n

    @staticmethod
    def _gripper(G, ev, T):
        """Right gripper command: fully open from the zero start, closing with the demo's closing curve rescaled from
        1 (a demo that never opens: a linear close over 10 steps from its move start), closed from then on."""
        g = np.zeros(T)
        cs, kc = ev["gcs"], ev["gkc"]
        if kc <= cs:
            cs, kc = ev["ms"], ev["ms"] + 10
            g[:cs] = 1.0
            g[cs:kc] = np.linspace(1.0, 0.0, kc - cs + 1)[1:]
            return g
        g[:cs] = 1.0
        g[cs:kc] = np.clip(G[cs:kc] / max(G[cs], 1e-3), 0.0, 1.0)
        return g

    @staticmethod
    def _phase(ev, k):
        last = "start"
        for n_ in ("ms", "i5", "i2", "a", "ib", "b", "l5"):
            if ev[n_] <= k:
                last = n_
        return last

    # ---------------------------------------------------------------- episode
    def _assemble(self, r, p, q0, ql, zero):
        c = self.cfg
        Q, g, ev = r["Q"], r["g"], r["ev"]
        T = len(Q) + int(p["n"]["idle_end"])
        Q = np.concatenate([Q, np.repeat(Q[-1:], T - len(Q), 0)], 0)
        g = np.concatenate([g, np.repeat(g[-1:], T - len(g))])
        act = np.zeros((T, 14))
        act[:, 0:6] = ql
        if zero:  # left gripper: fully open at zero -> closed within the first left_close_steps steps, then held
            k = min(int(c["left_close_steps"]), T)
            act[:k, 6] = np.linspace(1.0, 0.0, k + 1)[1:]
        act[:, 7:13], act[:, 13] = Q, g
        end_motion = len(r["Q"])
        b1 = ev["b"] + 1
        if r["corr"] is None:
            B = {"idle0": (0, ev["ms"]), "lift_hover": (ev["ms"], ev["i5"]), "near": (ev["i5"], ev["i2"]),
                 "press": (ev["i2"], ev["a"]), "hold": (ev["a"], b1), "retreat": (b1, end_motion), "idle_end": (end_motion, T)}
        elif r["corr"]["kind"] == "A":
            k = ev["dev_k"]
            B = {"idle0": (0, ev["ms"]), "lift_hover": (ev["ms"], ev["dev_i5"]), "near": (ev["dev_i5"], k),
                 "miss_press": (k, k + 1), "miss_hold": (k + 1, k + 1 + p["n"]["miss_hold"]),
                 "miss_up": (k + 1 + p["n"]["miss_hold"], k + 1 + p["n"]["miss_hold"] + p["n"]["miss_up"]),
                 "miss_to_near": (k + 1 + p["n"]["miss_hold"] + p["n"]["miss_up"], ev["near"] + 1),
                 "press": (ev["near"] + 1, ev["a"]), "hold": (ev["a"], b1), "retreat": (b1, end_motion), "idle_end": (end_motion, T)}
        else:
            k = ev["dev_k"]
            B = {"idle0": (0, ev["ms"]), "lift_hover": (ev["ms"], ev["dev_i5"]), "near": (ev["dev_i5"], k + 1),
                 "corr_hold": (k + 1, k + 1 + p["n"]["corr_hold"]), "corr_move": (k + 1 + p["n"]["corr_hold"], ev["near"] + 1),
                 "press": (ev["near"] + 1, ev["a"]), "hold": (ev["a"], b1), "retreat": (b1, end_motion), "idle_end": (end_motion, T)}
        cols = [7, 8, 9, 10, 11, 12]
        prev = np.concatenate([ql, [act[0, 6]], q0, [act[0, 13]]])
        act2, idx = cap_joint_steps(np.concatenate([prev[None], act], 0), cols, c["max_step"])
        act2, idx = act2[1:], idx[1:] - 1      # the first row is the robot's state, not a command
        T2 = len(act2)
        self.stretched = T2 > T

        def rm(t):
            return 0 if t <= 0 else (T2 if t >= T else int(idx[t - 1]) + 1)

        B = {k_: (rm(a_), rm(b_)) for k_, (a_, b_) in B.items()}
        T = T2
        act = act2
        # joint-limit margin from the final approach to the end of the hold (acceptance checks the executed state)
        ph = act[B["near"][0]:B["hold"][1], 7:13]
        margin = np.minimum(ph - self.lim[:, 0], self.lim[:, 1] - ph).min(0)
        if margin.min() < c["press_limit_margin"]:
            return None, f"press_limit_j{int(np.argmin(margin)) + 1}"
        steps = np.abs(np.diff(np.concatenate([prev[None], act], 0)[:, cols], axis=0)).max(1)
        meta = {"params": {**{k_: v for k_, v in p.items()}, **r["params"]}, "T": int(T), "bounds": B,
                "stretched": bool(self.stretched), "max_step_cmd": float(steps.max()),
                "press_window": (B["press"][0], B["hold"][1]), "press_phase": (B["near"][0], B["hold"][1]),
                "miss_window": (B["miss_press"][0], B["miss_to_near"][1]) if "miss_press" in B else None,
                "q_press": np.asarray(r["q_press"]).tolist(), "start_mode": "zero" if zero else "official",
                "planner": "demo_replay", "style": "demo_replay", "demo": r["ep"], "demo_events": r["ev"]}
        if zero:
            meta["left_grip_close_steps"] = min(int(c["left_close_steps"]), T)
            gc = np.where(act[:, 13] < 1e-6)[0]
            meta["grip_close"] = [int(np.where(act[:, 13] < 1.0)[0][0]) if (act[:, 13] < 1.0).any() else 0,
                                  int(gc[0]) if len(gc) else T]
        if r["corr"] is None:
            meta["corr"] = None
        else:
            kind = r["corr"]["kind"]
            fc = B["miss_press"][0] if kind == "A" else B["near"][1] - 1
            meta["corr"] = {**r["corr"], "frame_deviate": B["near"][0], "frame_correct": int(fc)}
        return act.astype(np.float32), meta
