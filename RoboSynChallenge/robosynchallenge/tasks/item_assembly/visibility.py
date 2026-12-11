"""Initial visibility of the two tubes in the top camera (live calibration, mesh vertices). The left tube must be
whole in the image; the right tube may lose its tail nozzle at the lower image edge (real ep17)."""
from pathlib import Path

import numpy as np

from .demo_expert import TUBE, UID


def initial_visibility(env):
    cache = getattr(env, "_ia_visible_vertices", None)
    if cache is None:
        import trimesh

        m = trimesh.load(Path(__file__).resolve().parents[3] / "assets/item_assembly_real/tube.ply", force="mesh")
        cache = np.asarray(m.vertices, dtype=np.float64)
        env._ia_visible_vertices = cache
    cam = env.sim.get_sensor("cam_high")
    T = cam.get_arena_pose(to_matrix=True)[0].cpu().numpy().astype(np.float64).copy()
    T[:3, 1:3] *= -1
    K = cam.get_intrinsics()[0].cpu().numpy().astype(np.float64)
    out = {}
    for s in ("left", "right"):
        O = env.pose(UID[s])
        pts = cache @ O[:3, :3].T + O[:3, 3]
        loc = (pts - T[:3, 3]) @ T[:3, :3]
        uv = loc @ K.T
        uv = uv[:, :2] / uv[:, 2:3]
        inside = (loc[:, 2] > 0) & (uv[:, 0] >= 0) & (uv[:, 0] <= 639) & (uv[:, 1] >= 0) & (uv[:, 1] <= 479)
        prot = np.ones(len(cache), bool) if s == "left" else cache[:, 0] >= TUBE["tail"]["x"][1] - 1e-6
        out[s] = {"acceptable": bool(inside[prot].all()), "all_visible": bool(inside.all()), "vertex_fraction": float(inside.mean()),
                  "bbox": [float(uv[:, 0].min()), float(uv[:, 1].min()), float(uv[:, 0].max()), float(uv[:, 1].max())]}
    return out
