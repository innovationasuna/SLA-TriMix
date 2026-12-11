"""Phase-by-phase comparison of expert motion with the real demos (shared by the motion audit, 采集_24).

Real: real_videos/clean/<dataset>/ (observation.state; left arm in columns 0-6, right arm in 16-22).
Sim: collected LeRobot parquet (observation.state 14-d: left 0-6, right 7-13); mapped to the real layout so both go
through the same PiPER forward kinematics (camgeo.fk_chain, TCP 0.143 m along the tool axis; tool frame columns:
x, y = closing direction, z = tool axis). Gripper readings are 0-1 (1 = 100 mm open) on both sides.

Per phase and arm: steps, TCP path length and start/end height, total tool rotation, tilt of the tool x axis and
z axis from vertical (start / end / change), |change| of each joint (deg), which joints move (> 5 deg), gripper
start / end, and whether the other arm moves. compare() puts the real p10/p50/p90 next to the sim p10/p50/p90 and
flags a metric whose sim median is outside the real p10-p90, or a joint that barely moves in real (p50 < 3 deg) but
moves a lot in sim (p50 > 10 deg), or the reverse.
"""
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.environ.get("AUDIT_EXTRA_PATH", "."))   # folder with the helper modules imported below
import common as C  # noqa: E402

TZ = C.TZ


def load_real(dataset):
    return list(C.episodes(dataset))


def load_sim(pattern):
    """All episodes in the parquet files matching pattern, mapped to the real 32-column layout."""
    out = []
    for f in sorted(glob.glob(pattern)):
        d = pd.read_parquet(f, columns=["episode_index", "observation.state"])
        for ep, g in d.groupby("episode_index"):
            s14 = np.stack(g["observation.state"].values).astype(float)
            S = np.zeros((len(s14), 32)); S[:, 0:7] = s14[:, 0:7]; S[:, 16:23] = s14[:, 7:14]
            out.append((f"{f.split('/batches/')[-1].split('/')[0]}#{ep}", S))
    return out


def joints(S, arm):
    o = 0 if arm == "left" else 16
    return S[:, o:o + 6]


class Arm:
    def __init__(self, S, arm):
        self.tip, self.R, self.g = C.kin(S, arm)
        self.q = joints(S, arm)


def tilt_x(R):  # tool x axis from vertical (deg)
    return float(np.degrees(np.arccos(np.clip(abs(R[2, 0]), -1, 1))))


def tilt_z(R):  # tool z axis (approach) from vertical (deg)
    return float(np.degrees(np.arccos(np.clip(abs(R[2, 2]), -1, 1))))


def rot_between(Ra, Rb):
    return float(np.degrees(np.arccos(np.clip((np.trace(Ra.T @ Rb) - 1) / 2, -1, 1))))


def phase_metrics(A, other, a, b):
    """Metrics of arm A over steps [a, b) (b exclusive, b > a); other: the other Arm."""
    b = max(b, a + 1); e = b - 1
    seg = A.tip[a:b]; dq = np.degrees(np.abs(A.q[e] - A.q[a]))
    m = {"steps": b - a, "path_cm": float(np.linalg.norm(np.diff(seg, axis=0), axis=1).sum() * 100) if b - a > 1 else 0.0,
         "z_start_cm": float((A.tip[a, 2] - TZ) * 100), "z_end_cm": float((A.tip[e, 2] - TZ) * 100),
         "rot_deg": rot_between(A.R[a], A.R[e]),
         "tiltx_start": tilt_x(A.R[a]), "tiltx_end": tilt_x(A.R[e]), "tiltx_change": tilt_x(A.R[e]) - tilt_x(A.R[a]),
         "tiltz_start": tilt_z(A.R[a]), "tiltz_end": tilt_z(A.R[e]), "tiltz_change": tilt_z(A.R[e]) - tilt_z(A.R[a]),
         "grip_start": float(A.g[a]), "grip_end": float(A.g[e]),
         "other_max_dq": float(np.degrees(np.abs(other.q[a:b] - other.q[a]).max())) if b - a > 1 else 0.0}
    for j in range(6):
        m[f"dj{j + 1}"] = float(dq[j])
    m["moving"] = "".join(str(j + 1) for j in range(6) if dq[j] > 5)
    return m


METRICS = ["steps", "path_cm", "z_start_cm", "z_end_cm", "rot_deg", "tiltx_start", "tiltx_end", "tiltx_change", "tiltz_start",
           "tiltz_end", "tiltz_change", "dj1", "dj2", "dj3", "dj4", "dj5", "dj6", "grip_start", "grip_end", "other_max_dq"]


def compare(real, sim, keys=("phase", "arm")):
    """real, sim: DataFrames of phase_metrics rows with the key columns. Returns one row per key x metric."""
    rows = []
    for k, r in real.groupby(list(keys)):
        s = sim
        for kk, v in zip(keys, k if isinstance(k, tuple) else (k,)):
            s = s[s[kk] == v]
        if not len(s):
            continue
        for mname in METRICS:
            rv, sv = r[mname].astype(float), s[mname].astype(float)
            rp = rv.quantile([.1, .5, .9]).values; sp = sv.quantile([.1, .5, .9]).values
            flag = ""
            if not (rp[0] - 1e-9 <= sp[1] <= rp[2] + 1e-9):
                flag = "outside"
            if mname.startswith("dj") and ((rp[1] < 3 and sp[1] > 10) or (rp[1] > 10 and sp[1] < 3)):
                flag = "pattern"
            rows.append(dict(zip(keys, k if isinstance(k, tuple) else (k,)), metric=mname, real_p10=rp[0], real_p50=rp[1], real_p90=rp[2],
                             sim_p10=sp[0], sim_p50=sp[1], sim_p90=sp[2], n_real=len(rv), n_sim=len(sv), flag=flag))
    return pd.DataFrame(rows)


def curve(A, a, b, what="tiltx", n=50):
    """Value of a per-step quantity over normalized time in [a, b): tiltx / tiltz / j1..j6 (deg, relative to start)."""
    ks = np.linspace(a, max(a, b - 1), n).round().astype(int)
    if what == "tiltx":
        return np.array([tilt_x(A.R[k]) for k in ks])
    if what == "tiltz":
        return np.array([tilt_z(A.R[k]) for k in ks])
    j = int(what[1]) - 1
    return np.degrees(A.q[ks, j] - A.q[ks[0], j])
