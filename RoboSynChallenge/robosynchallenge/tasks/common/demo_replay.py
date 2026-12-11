# ----------------------------------------------------------------------------
# Replay of real demonstrations for the real-aligned experts (task independent, 2026-11-13).
# ----------------------------------------------------------------------------
"""Replay a real demonstration through the simulated layout.

The hand of a real demo moves along a pose trajectory X_d(t) (forward kinematics of its joints). A task maps it into
the simulated layout with rigid maps that are exact at a few key steps: e.g. at the grasp the map takes the demo's
hand pose to the simulated grasp pose, at the release to the simulated release pose. Between two keys the map is
blended along the demo's own path (smoothstep of the path fraction; positions of the mapped points interpolated
linearly, rotations by slerp), so the corrections are spread over the motion and vanish at the keys. All six joints
then track the mapped poses step by step, starting from the robot's start joints and seeded with the demo's joint
velocity, so the arm stays on the demo's IK branch and moves its joints the way the real arm did (which joints turn,
the arcs, the wrist), with the demo's timing, gripper profile and the order of the two arms.

The task supplies its phase events, the key steps and the target poses (grasp / release rules), and the checks; this
module holds the bank, the kinematics, the map blending, the tracking, time scaling, the gripper command and the
joint step cap.

Bank file (npz, written by ``write_bank``):
  q (N, 12) float32   joints of all demos, left j1-j6 then right j1-j6 (rad, the simulator's joint convention)
  g (N, 2)  float32   gripper readings left / right (0-1, 1 = fully open)
  off (n + 1,) int64  start of demo i in q / g is off[i], its end off[i + 1]
  ev (n, E) int32     event steps of each demo (index within the demo), names in ev_names (E,)
  ep (n,)   int64     source episode index of each demo
  meta      str       JSON: source dataset, control rate, event definitions
"""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

__all__ = ["DemoBank", "write_bank", "SerialArm", "Track", "track", "solve_anchor", "replay_arm", "map_poses",
           "blend_offsets", "path_progress", "warp_demo", "gripper_command", "cap_joint_steps", "grasp_like_demo",
           "yaw_to_align", "rot_z", "rigid", "smoothstep", "angle_mod_pi"]


# ---------------------------------------------------------------------------------------------------- bank
class DemoBank:
    def __init__(self, path):
        b = np.load(path, allow_pickle=False)
        self.q = b["q"].astype(np.float64)
        self.g = b["g"].astype(np.float64)
        self.off = b["off"].astype(np.int64)
        self.ev = b["ev"].astype(np.int64)
        self.names = [str(x) for x in b["ev_names"]]
        self.ep = b["ep"].astype(np.int64)
        self.meta = json.loads(str(b["meta"])) if "meta" in b.files else {}

    def __len__(self):
        return len(self.ep)

    def demo(self, i):
        """dict(q=(T, 12), g=(T, 2), ev={name: step}, ep=source episode, idx=i)."""
        a, b = int(self.off[i]), int(self.off[i + 1])
        return {"q": self.q[a:b].copy(), "g": self.g[a:b].copy(), "ev": dict(zip(self.names, map(int, self.ev[i]))),
                "ep": int(self.ep[i]), "idx": int(i)}


def write_bank(path, demos, meta):
    """demos: list of dict(q=(T, 12), g=(T, 2), ev={name: step}, ep=int); all with the same event names."""
    names = list(demos[0]["ev"])
    off = np.concatenate([[0], np.cumsum([len(d["q"]) for d in demos])]).astype(np.int64)
    np.savez_compressed(path, q=np.concatenate([d["q"] for d in demos]).astype(np.float32),
                        g=np.concatenate([d["g"] for d in demos]).astype(np.float32), off=off,
                        ev=np.array([[int(d["ev"][k]) for k in names] for d in demos], dtype=np.int32),
                        ev_names=np.array(names), ep=np.array([int(d["ep"]) for d in demos], dtype=np.int64),
                        meta=np.array(json.dumps(meta)))


# ---------------------------------------------------------------------------------------------------- geometry
def rigid(R, p):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, p
    return T


def smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def angle_mod_pi(a, b):
    """|a - b| for axes (directions without sign), in [0, pi/2]."""
    d = (a - b + math.pi / 2) % math.pi - math.pi / 2
    return abs(d)


def rot_z(a):
    c, s_ = math.cos(a), math.sin(a)
    return np.array([[c, -s_, 0.0], [s_, c, 0.0], [0.0, 0.0, 1.0]])


def yaw_to_align(v, target_xy, axis=True):
    """Turn about the world z axis (rad) that brings the horizontal projection of v onto target_xy; with axis=True
    onto +-target_xy, whichever is the smaller turn."""
    a = math.atan2(v[1], v[0])
    t = math.atan2(target_xy[1], target_xy[0])
    d = (t - a + math.pi) % (2 * math.pi) - math.pi
    if axis and abs(d) > math.pi / 2:
        d -= math.copysign(math.pi, d)
    return d


def grasp_like_demo(R_demo, p, axis_xy, col=1, pitch_jitter=0.0):
    """Grasp pose at p with the demo's grasp orientation turned about the world z axis so that the horizontal
    projection of its tool axis `col` (1: the closing axis y, 2: the approach axis z) lies along +-axis_xy, then tilted
    by pitch_jitter (rad) about the closing axis: the demo's pitch, roll and approach side are kept, only its heading
    follows the object."""
    R = rot_z(yaw_to_align(R_demo[:, col], axis_xy)) @ R_demo
    if pitch_jitter:
        R = Rotation.from_rotvec(pitch_jitter * R[:, 1]).as_matrix() @ R
    return rigid(R, p)


def _rotvec(R):
    return Rotation.from_matrix(R).as_rotvec()


def _rot_err(Rt, R):
    """Rotation vector (world frame) turning R into Rt."""
    return _rotvec(Rt @ R.T)


def _axis_rot(axis, a):
    """Rotation matrices (N, 3, 3) about a fixed unit axis by angles a (N,)."""
    k = np.asarray(axis, dtype=np.float64)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    a = np.asarray(a, dtype=np.float64)[:, None, None]
    return np.eye(3)[None] + np.sin(a) * K[None] + (1 - np.cos(a)) * (K @ K)[None]


def _origin(el):
    T = np.eye(4)
    if el is None:
        return T
    T[:3, :3] = Rotation.from_euler("xyz", [float(v) for v in (el.get("rpy") or "0 0 0").split()]).as_matrix()
    T[:3, 3] = [float(v) for v in (el.get("xyz") or "0 0 0").split()]
    return T


# ---------------------------------------------------------------------------------------------------- kinematics
class SerialArm:
    """Forward kinematics, geometric Jacobian and damped-least-squares IK of one serial arm read from a URDF (the
    revolute joints on the path from the URDF root to tip_link), in float64 on the CPU. World pose of the TCP =
    base @ chain(q) @ tcp; ``calibrate`` sets tcp against the simulator's own forward kinematics."""

    def __init__(self, urdf_path, tip_link, base=None, tcp=None, limits=None):
        root = ET.parse(urdf_path).getroot()
        by_child = {j.find("child").get("link"): j for j in root.findall("joint")}
        chain, link = [], tip_link
        while link in by_child:
            j = by_child[link]
            chain.append(j)
            link = j.find("parent").get("link")
        chain.reverse()
        self.fixed, self.axes, self.names, lim = [], [], [], []
        acc = np.eye(4)
        for j in chain:
            acc = acc @ _origin(j.find("origin"))
            if j.get("type") in ("revolute", "continuous"):
                self.fixed.append(acc)
                ax = j.find("axis")
                a = np.array([float(v) for v in (ax.get("xyz") if ax is not None else "1 0 0").split()])
                self.axes.append(a / np.linalg.norm(a))
                self.names.append(j.get("name"))
                le = j.find("limit")
                lim.append((float(le.get("lower")), float(le.get("upper"))) if le is not None else (-math.pi, math.pi))
                acc = np.eye(4)
        self.tail = acc
        self.n = len(self.axes)
        # per-joint cross-product matrix K and K @ K, built exactly as _axis_rot does, so fk_jac need not rebuild them
        self._K, self._KK = [], []
        for a in self.axes:
            k = np.asarray(a, dtype=np.float64)
            K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
            self._K.append(K)
            self._KK.append(K @ K)
        self._eye3 = np.eye(3)
        self.base = np.eye(4) if base is None else np.asarray(base, dtype=np.float64)
        self.tcp = np.eye(4) if tcp is None else np.asarray(tcp, dtype=np.float64)
        self.lim = np.array(limits if limits is not None else lim, dtype=np.float64)

    def calibrate(self, fk_ref, q_cal=(0.1, 0.8, -0.8, 0.1, 0.3, 0.1), q_chk=(-0.2, 1.2, -1.0, -0.3, 0.6, 0.4)):
        """tcp from the reference forward kinematics fk_ref(q) -> 4x4 world TCP pose at q_cal, checked at q_chk."""
        self.tcp = np.eye(4)
        self.tcp = np.linalg.inv(self.fk(np.array(q_cal))) @ fk_ref(np.array(q_cal))
        d = self.fk(np.array(q_chk)) - fk_ref(np.array(q_chk))
        if np.abs(d[:3, 3]).max() > 1e-4 or np.abs(d[:3, :3]).max() > 1e-3:
            raise RuntimeError(f"SerialArm calibration check failed ({np.abs(d).max():.2e})")
        return self

    def fk_batch(self, Q):
        """World TCP poses (N, 4, 4) of joint vectors Q (N, n)."""
        Q = np.atleast_2d(np.asarray(Q, dtype=np.float64))
        M = np.repeat(self.base[None], len(Q), 0)
        for i in range(self.n):
            M = M @ self.fixed[i]
            R = _axis_rot(self.axes[i], Q[:, i])
            M[:, :3, :3] = M[:, :3, :3] @ R
        return M @ (self.tail @ self.tcp)

    def fk(self, q):
        return self.fk_batch(np.asarray(q)[None])[0]

    def fk_jac(self, q):
        """TCP pose and the geometric Jacobian (6, n): rows linear velocity, angular velocity (world)."""
        M = self.base
        n = self.n
        Z, P = np.empty((n, 3)), np.empty((n, 3))
        a = np.asarray(q, dtype=np.float64)[:, None, None]
        S, C = np.sin(a), 1 - np.cos(a)                                   # same ufuncs as _axis_rot, all joints at once
        for i in range(n):
            M = M @ self.fixed[i]                                          # a new array: safe to edit in place
            Z[i] = M[:3, :3] @ self.axes[i]
            P[i] = M[:3, 3]
            M[:3, :3] = M[:3, :3] @ (self._eye3 + S[i] * self._K[i] + C[i] * self._KK[i])
        X = M @ self.tail @ self.tcp
        J = np.empty((6, n))
        J[:3] = np.cross(Z, X[:3, 3] - P).T
        J[3:] = Z.T
        return X, J

    def solve(self, T, seed, prior=None, mu=0.0, w_rot=0.2, w_pos=1.0, iters=40, damping=1e-3):
        """IK of the full TCP pose from seed (Gauss-Newton / Levenberg-Marquardt, joints clipped to the limits). With a
        prior (joints) and mu > 0 it minimises |dp|^2 + (w_rot |dR|)^2 + mu |q - prior|^2: away from singularities
        the pose is met almost exactly; near the wrist singularity (j5 ~ 0, where an exact small turn needs a large
        j4 / j6 swing) a small orientation error is left instead and the joints stay near the prior.
        Returns (q, pos_err m, rot_err rad)."""
        q = np.clip(np.asarray(seed, dtype=np.float64).copy(), self.lim[:, 0], self.lim[:, 1])
        W = np.array([w_pos, w_pos, w_pos, w_rot, w_rot, w_rot])
        mu = np.broadcast_to(np.asarray(mu, dtype=np.float64), (self.n,))   # per joint (e.g. weak on j1-j3)
        pr = None if prior is None or not np.any(mu > 0) else np.asarray(prior, dtype=np.float64)
        best = None
        D = (damping ** 2) * np.eye(self.n)
        for _ in range(iters):
            X, J = self.fk_jac(q)
            ep = T[:3, 3] - X[:3, 3]
            er = _rot_err(T[:3, :3], X[:3, :3])
            npos, nrot = float(np.linalg.norm(ep)), float(np.linalg.norm(er))
            cost = (w_pos * npos) ** 2 + (w_rot * nrot) ** 2 + (float(np.sum(mu * (q - pr) ** 2)) if pr is not None else 0.0)
            if best is None or cost < best[3]:
                best = (q.copy(), npos, nrot, cost)
            e = np.concatenate([ep, er]) * W
            Jw = J * W[:, None]
            A = Jw.T @ Jw + D
            rhs = Jw.T @ e
            if pr is not None:
                A += np.diag(mu)
                rhs += mu * (pr - q)
            dq = np.clip(np.linalg.solve(A, rhs), -0.2, 0.2)
            q = np.clip(q + dq, self.lim[:, 0], self.lim[:, 1])
            if np.abs(dq).max() < 1e-6:
                break
        return best[:3]


class Track:
    """Result of ``SerialArm`` tracking: joints Q (T, n) or None, and the worst errors / the failing step."""

    def __init__(self, Q, info):
        self.Q, self.info = Q, info

    def __bool__(self):
        return self.Q is not None


def track(arm, X, q_start, Q_ref=None, Q_prior=None, mu=0.0, tol_pos=0.003, tol_rot_deg=1.0, max_dq=0.25, **kw):
    """Joints following the target TCP poses X (T, 4, 4) step by step from q_start. Each step's IK is seeded with
    the previous solution plus the reference joints' change (Q_ref: the demo's joints), so the arm keeps the demo's IK
    branch; with Q_prior and mu > 0 each step is regularised towards Q_prior[t] (SerialArm.solve). Fails at the first
    step whose pose misses by more than tol_pos / tol_rot_deg or whose joints jump by more than max_dq rad."""
    T = len(X)
    Q = np.zeros((T, arm.n))
    q = np.asarray(q_start, dtype=np.float64)
    wp, wr = 0.0, 0.0
    for t in range(T):
        seed = q if (Q_ref is None or t == 0) else q + (Q_ref[t] - Q_ref[t - 1])
        qn, ep, er = arm.solve(X[t], seed, prior=None if Q_prior is None else Q_prior[t], mu=mu, **kw)
        if ep > tol_pos or math.degrees(er) > tol_rot_deg:
            return Track(None, {"fail": "ik", "step": t, "pos_err": ep, "rot_err_deg": math.degrees(er)})
        if t > 0 and np.abs(qn - q).max() > max_dq:
            return Track(None, {"fail": "jump", "step": t, "dq": float(np.abs(qn - q).max())})
        Q[t], q = qn, qn
        wp, wr = max(wp, ep), max(wr, math.degrees(er))
    return Track(Q, {"pos_err_max": wp, "rot_err_deg_max": wr})


SerialArm.track = track


# ---------------------------------------------------------------------------------------------------- maps
def path_progress(X, w_rot=0.1):
    """Cumulative path of a pose sequence (T, 4, 4): TCP translation plus w_rot (m/rad) times the turn."""
    dp = np.linalg.norm(np.diff(X[:, :3, 3], axis=0), axis=1)
    dr = np.linalg.norm(Rotation.from_matrix(np.einsum("tij,tkj->tik", X[1:, :3, :3], X[:-1, :3, :3])).as_rotvec(), axis=1)
    return np.concatenate([[0.0], np.cumsum(dp + w_rot * dr)])


def map_poses(X, keys, progress=None):
    """Mapped poses of a demo pose sequence X (T, 4, 4). keys: [(step, M), ...] sorted by step, M a map (4, 4) or
    per-step maps (T, 4, 4); at a key step the pose is M @ X; between two keys the map is blended by smoothstep of the
    path progress (or of time where the demo does not move): the mapped TCP position is (1 - w) Ma(p) + w Mb(p), the
    orientation slerp(Ra, Rb, w) @ R. Before the first and after the last key the map of that key. Returns (poses
    (T, 4, 4), weights (T,), key index (T,))."""
    T = len(X)
    prog = path_progress(X) if progress is None else progress
    out = np.zeros_like(X)
    W, K = np.zeros(T), np.zeros(T, dtype=int)
    steps = [int(s) for s, _ in keys]
    for t in range(T):
        i = int(np.searchsorted(steps, t, side="right")) - 1
        if i < 0 or i >= len(keys) - 1:
            Ma = keys[max(i, 0)][1]
            out[t] = (Ma[t] if Ma.ndim == 3 else Ma) @ X[t]
            K[t] = max(i, 0)
            continue
        (sa, Ma), (sb, Mb) = keys[i], keys[i + 1]
        Ma = Ma[t] if Ma.ndim == 3 else Ma
        Mb = Mb[t] if Mb.ndim == 3 else Mb
        pa, pb = prog[sa], prog[sb]
        x = (prog[t] - pa) / (pb - pa) if pb - pa > 1e-6 else (t - sa) / max(1, sb - sa)
        w = float(smoothstep(x))
        p = X[t, :3, 3]
        pos = (1 - w) * (Ma[:3, :3] @ p + Ma[:3, 3]) + w * (Mb[:3, :3] @ p + Mb[:3, 3])
        rv = _rotvec(Mb[:3, :3] @ Ma[:3, :3].T)
        R = Rotation.from_rotvec(w * rv).as_matrix() @ Ma[:3, :3]
        out[t] = rigid(R @ X[t, :3, :3], pos)
        W[t], K[t] = w, i
    return out, W, K


def blend_offsets(Q, keys, progress=None):
    """Demo joints Q (T, n) plus joint offsets given at key steps [(step, dq), ...] (sorted), blended between keys by
    smoothstep of the progress (default: the demo's joint path); constant before the first / after the last key."""
    Q = np.asarray(Q, dtype=np.float64)
    T = len(Q)
    prog = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]) if progress is None else progress
    D = np.zeros_like(Q)
    steps = [int(s) for s, _ in keys]
    for t in range(T):
        i = int(np.searchsorted(steps, t, side="right")) - 1
        if i < 0 or i >= len(keys) - 1:
            D[t] = keys[max(i, 0)][1]
            continue
        (sa, da), (sb, db) = keys[i], keys[i + 1]
        pa, pb = prog[sa], prog[sb]
        x = (prog[t] - pa) / (pb - pa) if pb - pa > 1e-6 else (t - sa) / max(1, sb - sa)
        w = float(smoothstep(x))
        D[t] = (1 - w) * np.asarray(da) + w * np.asarray(db)
    return Q + D


def solve_anchor(arm, T, prior, mu=1e-4, tol_pos=0.003, tol_rot_deg=8.0, seeds=(), w_pos=10.0):
    """Joints for a key pose T (a grasp, a release) close to the demo's joints `prior`: SerialArm.solve with the joint
    prior, so that a small turn the wrist could only make with a large j4 / j6 swing near its singularity is left as a
    small orientation error instead. Returns (q, achieved TCP pose, pos_err, rot_err_deg) or None. The task checks
    the achieved pose against its own rules and then maps the demo onto the achieved pose (exactly trackable)."""
    best = None
    for s in [prior] + list(seeds):
        q, ep, er = arm.solve(T, s, prior=prior, mu=mu, iters=80, w_pos=w_pos)
        if best is None or ep + 0.1 * er < best[1] + 0.1 * best[2]:
            best = (q, ep, er)
    q, ep, er = best
    if ep > tol_pos or math.degrees(er) > tol_rot_deg:
        return None
    return q, arm.fk(q), ep, math.degrees(er)


def replay_arm(arm, Q, X_map, q_start, a, b, anchors=(), end_offset=None, mu=1e-4, anchor_tol_rot_deg=8.0,
               w_pos=5.0, head_clip=None, anchor_mu=None, **track_kw):
    """Joints (T, n) replaying the demo joints Q (T, n) through the mapped TCP poses X_map (T, 4, 4):
      [0, a]  joint space: the demo shifted by q_start - Q[0], the shift blended into the joint offset at step a (the
              robot's start differs from the demo's; the gross reach keeps the demo's joint motion);
      [a, b]  every step's joints track X_map, regularised towards the demo's joints plus the offsets solved at the
              anchor steps (a, anchors, b; e.g. the grasp and the release) and blended between them. An anchor pose
              the arm reaches only with a large wrist swing is replaced by the reachable pose next to it
              (solve_anchor, <= anchor_tol_rot_deg), and that correction is blended out towards the next anchors;
      (b, T)  joint space: the offset at b, blended into end_offset (None: kept).
    head_clip (rad, optional): the joint-space part [0, a] is clipped to the limits shrunk by head_clip instead of
    failing there (a start far from the demo's, e.g. the zero pose, can push a shifted joint past its limit).
    anchor_mu (optional): joint prior of the anchor solves (default mu), e.g. the regular prior at the key poses with a
    stiffer wrist prior for the tracking between them.
    Returns a Track (Q None and the reason on failure)."""
    Q = np.asarray(Q, dtype=np.float64)
    T = len(Q)
    a, b = int(a), int(min(b, T - 1))
    tol_p = track_kw.get("tol_pos", 0.003)
    keys, corr, off = [], [], np.zeros(arm.n)
    for k in sorted({a, b, *[int(x) for x in anchors if a < int(x) < b]}):
        pr = Q[k] + off
        am = mu if anchor_mu is None else anchor_mu
        r = solve_anchor(arm, X_map[k], pr, mu=am, tol_pos=tol_p, tol_rot_deg=anchor_tol_rot_deg, w_pos=10.0)
        if r is None:
            q, ep, er = arm.solve(X_map[k], pr, prior=pr, mu=am, iters=80, w_pos=10.0)
            return Track(None, {"fail": "ik", "step": k, "anchor": True, "pos_err": ep, "rot_err_deg": math.degrees(er)})
        q, A = r[0], r[1]
        off = q - Q[k]
        keys.append((k - a, off))
        corr.append((k - a, A @ np.linalg.inv(X_map[k])))
    Xt, _, _ = map_poses(X_map[a:b + 1], corr)
    P = blend_offsets(Q[a:b + 1], keys)
    tr = arm.track(Xt, P[0], Q_ref=Q[a:b + 1], Q_prior=P, mu=mu, w_pos=w_pos, **track_kw)
    if not tr:
        tr.info["step"] += a
        return tr
    q_start = np.asarray(q_start, dtype=np.float64)
    head = blend_offsets(Q[:a + 1], [(0, q_start - Q[0]), (a, tr.Q[0] - Q[a])])
    if head_clip is not None:
        head[1:-1] = np.clip(head[1:-1], arm.lim[:, 0] + head_clip, arm.lim[:, 1] - head_clip)
    jmp = np.abs(np.diff(np.concatenate([q_start[None], head], 0), axis=0)).max(1)
    if jmp.max() > track_kw.get("max_dq", 0.25):
        return Track(None, {"fail": "jump", "step": int(np.argmax(jmp)), "dq": float(jmp.max())})
    out = [head[:-1], tr.Q]
    if b < T - 1:
        db = tr.Q[-1] - Q[b]
        ks = [(0, db)] if end_offset is None else [(0, db), (T - 1 - b, np.asarray(end_offset, dtype=np.float64))]
        out.append(blend_offsets(Q[b:], ks)[1:])
    Qs = np.concatenate(out, 0)
    bad = (Qs < arm.lim[:, 0] - 1e-6) | (Qs > arm.lim[:, 1] + 1e-6)
    if bad.any():
        return Track(None, {"fail": "limits", "step": int(np.where(bad.any(1))[0][0])})
    dev = [float(np.degrees(np.linalg.norm(Rotation.from_matrix(C[:3, :3]).as_rotvec()))) for _, C in corr]
    return Track(Qs, dict(tr.info, anchors=[int(k + a) for k, _ in keys], anchor_dev_deg=[round(x, 2) for x in dev]))


# ---------------------------------------------------------------------------------------------------- timing
def warp_demo(demo, rng, scale=(0.9, 1.1), knots=None):
    """Demo resampled in time: each interval between consecutive knots (default: all its events, its first and its
    last step) is stretched by a random factor in `scale`. Returns (demo with q, g, ev resampled, warp(t_old) ->
    t_new function, factors)."""
    T = len(demo["q"])
    ks = sorted({0, T - 1, *[int(v) for v in (knots if knots is not None else demo["ev"].values())]})
    ks = [k for k in ks if 0 <= k <= T - 1]
    f = rng.uniform(scale[0], scale[1], len(ks) - 1)
    new = np.concatenate([[0.0], np.cumsum(np.diff(ks) * f)])
    new = np.round(new).astype(int)
    for i in range(1, len(new)):              # keep the knots strictly ordered where the demo had them distinct
        new[i] = max(new[i], new[i - 1] + (1 if ks[i] > ks[i - 1] else 0))
    t_new = np.arange(new[-1] + 1)
    t_old = np.interp(t_new, new, ks)
    out = dict(demo)
    for key in ("q", "g"):
        a = demo[key]
        out[key] = np.stack([np.interp(t_old, np.arange(T), a[:, j]) for j in range(a.shape[1])], 1)

    def warp(t):
        return int(round(float(np.interp(t, ks, new))))

    out["ev"] = {k: warp(v) for k, v in demo["ev"].items()}
    return out, warp, f


# ---------------------------------------------------------------------------------------------------- gripper
def gripper_command(g, close_start, hold_start, open_start, g_start=None, ramp=None, hold_value=0.0):
    """Gripper command (T,) from a demo's gripper reading g (T,): the reading while closing [close_start,
    hold_start), hold_value while holding [hold_start, open_start), the reading from the opening on. Before the close
    the reading at close_start (the demo's pre-close opening); with g_start and ramp = (a, b) the command starts at
    g_start and moves to it over [a, b) (a robot that starts fully open)."""
    g = np.asarray(g, dtype=np.float64)
    c = g.copy()
    pre = float(g[close_start])
    c[:close_start] = pre
    if g_start is not None:
        a, b = ramp if ramp is not None else (0, close_start)
        a, b = int(a), max(int(a) + 1, int(b))
        c[:a] = g_start
        c[a:b] = g_start + (pre - g_start) * smoothstep(np.linspace(0, 1, b - a))
    c[hold_start:open_start] = hold_value
    return np.clip(c, 0.0, 1.0)


# ---------------------------------------------------------------------------------------------------- step cap
def cap_joint_steps(act, cols, cap):
    """Insert interpolated rows wherever a joint in `cols` changes by more than `cap` (rad) from one row to the next
    (slows the motion only there). Returns (new act, index map old row -> new row)."""
    act = np.asarray(act, dtype=np.float64)
    rows, idx = [act[0]], [0]
    for t in range(1, len(act)):
        d = float(np.abs(act[t, cols] - act[t - 1, cols]).max())
        n = max(1, int(math.ceil(d / cap - 1e-9)))
        for i in range(1, n + 1):
            a = i / n
            rows.append((1 - a) * act[t - 1] + a * act[t])
        idx.append(len(rows) - 1)
    return np.array(rows), np.array(idx)
