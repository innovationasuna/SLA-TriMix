# ----------------------------------------------------------------------------
# item_assembly: what the cameras show of the docking (2026-11-13), checked on the docked steps with the live
# (randomised) camera poses: the right wrist sees the cap nozzle mouth that takes the left tail, the left wrist sees its
# own cap nozzle whole, and the top camera's view of the junction (in the image, line of sight).
# ----------------------------------------------------------------------------
"""Camera views of the docking interface.

wrist_views: pixel rows / columns of the right tube's nozzle lip ring (x = 12 mm, r 6.35 mm) in the right wrist
image and of the left tube's whole cap nozzle in the left wrist image.
top_view: the right nozzle mouth in the top image (margin to the edges) and the share of the camera-facing samples on
the right cap nozzle whose line of sight to the camera is clear of the robot (collision-mesh surface samples of
both arms within a tolerance of the sampling spacing) and of the two tubes (solid cylinders of the cap and the body).
The real wrist camera's bracket above the gripper is not modelled (it hides the junction in nearly all real demos).
"""

from __future__ import annotations

import numpy as np

from .demo_expert import TUBE, UID

W, H = 640, 480
_TH = np.linspace(0, 2 * np.pi, 24, endpoint=False)
LIP_X, LIP_R = TUBE["female_mouth_x"], TUBE["cap_nozzle"]["lip_outer_d"] / 2
NOZ_R = TUBE["cap_nozzle"]["outer_d"] / 2
ROOT_X, ROOT_R = TUBE["cap_nozzle"]["root_step"]["x"][1], TUBE["cap_nozzle"]["root_step"]["outer_d"] / 2
CAP_X0, CAP_R = TUBE["cap"]["x"][0], TUBE["cap"]["outer_d"] / 2
BODY_X0, BODY_R = TUBE["body"]["x"][0], TUBE["body"]["outer_d"] / 2


def _ring(x, r):
    return np.stack([np.full_like(_TH, x), r * np.cos(_TH), r * np.sin(_TH)], 1)


def _camera(env, uid):
    """World -> camera (OpenCV) pose and intrinsics of a sensor as it is now."""
    cam = env.sim.get_sensor(uid)
    T = cam.get_arena_pose(to_matrix=True)[0].cpu().numpy().astype(np.float64).copy()
    T[:3, 1:3] *= -1
    K = cam.get_intrinsics()[0].cpu().numpy().astype(np.float64)
    return T, K


def _project(P, T, K):
    loc = (P - T[:3, 3]) @ T[:3, :3]
    uv = loc @ K.T
    return uv[:, :2] / uv[:, 2:3], loc[:, 2]


def _box(uv, z):
    return {"top": float(uv[:, 1].min()), "bottom": float(uv[:, 1].max()), "left": float(uv[:, 0].min()),
            "right": float(uv[:, 0].max()), "in_front": bool((z > 0).all())}


_NOZZLE = np.concatenate([_ring(0.0, ROOT_R), _ring(ROOT_X, ROOT_R), _ring(LIP_X - 0.003, NOZ_R), _ring(LIP_X, LIP_R)])
_MOUTH = _ring(LIP_X, LIP_R)


def wrist_views_at(TL, TR, camL, camR):
    """Wrist views for tube poses TL, TR and wrist cameras (world pose OpenCV, K) camL, camR."""
    return {"right_mouth": _box(*_project(_MOUTH @ TR[:3, :3].T + TR[:3, 3], *camR)),
            "left_nozzle": _box(*_project(_NOZZLE @ TL[:3, :3].T + TL[:3, 3], *camL))}


def wrist_views(env):
    return wrist_views_at(env.pose(UID["left"]), env.pose(UID["right"]), _camera(env, "cam_left_wrist"),
                          _camera(env, "cam_right_wrist"))


def wrist_cams_in_tcp(env, tcp):
    """Each wrist camera relative to its arm's TCP now (randomised at the reset): side -> (TCP->camera, K);
    tcp: side -> TCP world pose at the current joints."""
    out = {}
    for s in ("left", "right"):
        T, K = _camera(env, f"cam_{s}_wrist")
        out[s] = (np.linalg.inv(tcp[s]) @ T, K)
    return out


def wrist_ok(v, a, extra=0.0):
    """The acceptance on wrist views v (thresholds a, each tightened by `extra` px for planning)."""
    m, n = v["right_mouth"], v["left_nozzle"]
    mt, ms, nm = a["wrist_mouth_top"] + extra, a["wrist_mouth_side"] + extra, a["wrist_nozzle_margin"] + extra
    right = m["in_front"] and m["top"] >= mt and m["left"] >= ms and m["right"] <= W - 1 - ms
    left = n["in_front"] and n["top"] >= nm and n["left"] >= nm and n["right"] <= W - 1 - nm and n["bottom"] <= H - 1 - nm
    return bool(right and left)


def _seg_cyl(S0, E, Tt, x0, x1, r):
    """Segments S0 (rows) -> E against the solid cylinder of the tube at Tt between tube x0 and x1, radius r."""
    a = (S0 - Tt[:3, 3]) @ Tt[:3, :3]
    b = (E - Tt[:3, 3]) @ Tt[:3, :3]
    d = b - a
    A = d[:, 1] ** 2 + d[:, 2] ** 2
    B = 2 * (a[:, 1] * d[:, 1] + a[:, 2] * d[:, 2])
    C = a[:, 1] ** 2 + a[:, 2] ** 2 - r * r
    disc = B * B - 4 * A * C
    hit = np.zeros(len(a), bool)
    ok = (disc >= 0) & (A > 1e-12)
    sq = np.sqrt(np.where(ok, disc, 0))
    for sgn in (-1, 1):
        tau = np.where(ok, (-B + sgn * sq) / np.where(A > 1e-12, 2 * A, 1), -1)
        x = a[:, 0] + tau * d[:, 0]
        hit |= ok & (tau >= 0) & (tau <= 1) & (x >= x0) & (x <= x1)
    for xe in (x0, x1):                                        # end discs
        tau = np.where(np.abs(d[:, 0]) > 1e-12, (xe - a[:, 0]) / np.where(np.abs(d[:, 0]) > 1e-12, d[:, 0], 1), -1)
        yz = a[:, 1:] + tau[:, None] * d[:, 1:]
        hit |= (tau >= 0) & (tau <= 1) & ((yz ** 2).sum(1) <= r * r)
    return hit


def top_view(env, clr, q14, near=0.008):
    """clr: an ArmClearance; q14: arm joints and gripper openings (left 6, g, right 6, g)."""
    TL, TR = env.pose(UID["left"]), env.pose(UID["right"])
    T, K = _camera(env, "cam_high")
    eye = T[:3, 3]
    mouth = TR[:3, 3] + LIP_X * TR[:3, 0]
    uv, _ = _project(mouth[None], T, K)
    u, v = float(uv[0, 0]), float(uv[0, 1])
    margin = min(u, W - 1 - u, v, H - 1 - v)
    # camera-facing samples on the right cap nozzle
    P, N = [], []
    for x, r in ((0.004, NOZ_R), (0.008, NOZ_R), (LIP_X - 0.0005, LIP_R)):
        loc = _ring(x, r)
        nl = np.stack([np.zeros_like(_TH), np.cos(_TH), np.sin(_TH)], 1)
        P.append(loc @ TR[:3, :3].T + TR[:3, 3])
        N.append(nl @ TR[:3, :3].T)
    P, N = np.concatenate(P), np.concatenate(N)
    face = ((eye - P) * N).sum(1) > 0
    P = P[face]
    if not len(P):
        return {"uv": [u, v], "margin": margin, "visible": 0.0, "blockers": {}}
    D = eye - P
    L2 = (D * D).sum(1)
    blocked = np.zeros(len(P), bool)
    by = {}
    poses = clr.poses(np.asarray(q14, dtype=np.float64)[None])
    for name, pts in clr.pts["dense"].items():
        short = name.split("_", 1)[1] if name.startswith(("left_", "right_")) else name
        tol = 0.00225 if short in ("link7", "link8") else (0.00275 if short == "gripper_base" else 0.0035)
        Wp = clr.world(poses, [name], 0)
        c, rad = clr.centre(poses, name, 0), clr.sph[name][1]
        tc = np.clip(((c - P) * D).sum(1) / L2, 0, 1)
        if (np.linalg.norm(P + tc[:, None] * D - c, axis=1) > rad + tol).all():
            continue
        hit = np.zeros(len(P), bool)
        for i in range(len(P)):
            t = ((Wp - P[i]) @ D[i]) / L2[i]
            ok = (t * np.sqrt(L2[i]) > near) & (t < 1)
            if ok.any():
                dist = np.linalg.norm(Wp[ok] - (P[i] + t[ok, None] * D[i]), axis=1)
                hit[i] = bool((dist < tol).any())
        if hit.any():
            by[name] = int(hit.sum())
        blocked |= hit
    # the tubes: cap and body cylinders (the segment start is moved `near` off the nozzle)
    S0 = P + near * D / np.sqrt(L2)[:, None]
    for s, Tt in (("left", TL), ("right", TR)):
        for (x0, x1, r) in ((CAP_X0, 0.0, CAP_R), (BODY_X0, CAP_X0, BODY_R)):
            hit = _seg_cyl(S0, eye, Tt, x0, x1, r)
            if hit.any():
                by[f"tube_{s}"] = by.get(f"tube_{s}", 0) + int(hit.sum())
            blocked |= hit
    return {"uv": [round(u, 1), round(v, 1)], "margin": round(margin, 1), "visible": round(float(1 - blocked.mean()), 3), "blockers": by}
