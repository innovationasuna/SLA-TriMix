# ----------------------------------------------------------------------------
# Clearance of planned dual-arm trajectories (collection-time check of the clearance standard, 2026-11-11).
# ----------------------------------------------------------------------------
"""Minimum distances along a planned 14-dim joint trajectory (CPU, every step).

Arm links are the URDF collision meshes sampled as surface points (fingers and gripper base densely), placed by
forward kinematics (pytorch_kinematics) with the robot root at ``ROBOT_ORIGIN``. Each link's bounding sphere gives a
lower bound per step; only links whose bound is within ``refine`` of the threshold are evaluated on their surface
points, so minima near the threshold are exact up to the sampling spacing (fingers 2.5 mm, gripper base 3.5 mm,
other links 5 mm: at most ~1.5-3 mm too large).

Obstacles: the other arm, the robot's own arm bases, the table plane, convex hulls (``ConvexBody``: the simulator
uses one convex hull per rigid mesh unless ``max_convex_hull_num`` > 1) and capsules.
"""

from __future__ import annotations

import glob
import os

import numpy as np
from scipy.spatial import ConvexHull, cKDTree
from scipy.spatial.transform import Rotation

__all__ = ["ArmClearance", "ConvexBody", "capsule_dist", "default_urdf"]

ROBOT_ORIGIN = np.array([0.0, 0.0, 0.835])
ARM_LINKS = ["link1", "link2", "link3", "link4", "link5", "link6", "gripper_base", "link7", "link8"]
FINGERS = ("link7", "link8")
GRIPPER = ("gripper_base", "link7", "link8")
BODY_LINKS = ["left_arm_base", "right_arm_base"]


def default_urdf():
    from embodichain.data.constants import EMBODICHAIN_DEFAULT_DATA_ROOT

    c = sorted(glob.glob(os.path.join(EMBODICHAIN_DEFAULT_DATA_ROOT, "assembled", "CobotMagicWithGripperV100_*", "*.urdf")))
    if not c:
        raise FileNotFoundError(f"no assembled CobotMagic V100 URDF under {EMBODICHAIN_DEFAULT_DATA_ROOT}/assembled")
    return c[0]


def _sample_surface(mesh, spacing, seed=0):
    import trimesh

    n = int(np.clip(mesh.area / spacing**2, 50, 20000))
    pts, _ = trimesh.sample.sample_surface_even(mesh, n, seed=seed)
    return np.concatenate([pts, mesh.vertices[:: max(1, len(mesh.vertices) // 400)]], 0)


class ConvexBody:
    """Convex hull of a mesh (unit-scale local vertices); distances in world for a pose T (4x4) and scale s."""

    def __init__(self, local_vertices, spacing=0.0015):
        import trimesh

        h = ConvexHull(local_vertices)
        self.A, self.b = h.equations[:, :3], h.equations[:, 3]  # A x + b <= 0 inside (unit normals)
        mesh = trimesh.Trimesh(local_vertices[h.vertices], faces=None).convex_hull
        self.surf = _sample_surface(mesh, spacing)
        self.radius = float(np.linalg.norm(local_vertices, axis=1).max())
        self.lo, self.hi = local_vertices.min(0), local_vertices.max(0)

    def place(self, T, s):
        R, t = T[:3, :3], T[:3, 3]
        self.R, self.t, self.s = R, t, float(s)
        self.tree = cKDTree(self.surf * self.s @ R.T + t)
        return self

    def dist(self, P, cutoff=0.3):
        """Signed distance of points P (N,3) to the placed hull (negative inside), capped at cutoff."""
        out = np.full(len(P), cutoff)
        near = np.linalg.norm(P - self.t, axis=1) < self.radius * self.s + cutoff
        if not near.any():
            return out
        Q = P[near]
        d = np.minimum(self.tree.query(Q, distance_upper_bound=cutoff)[0], cutoff)  # unsigned, to the surface
        L = (Q - self.t) @ self.R / self.s
        box = np.all((L >= self.lo) & (L <= self.hi), axis=1)  # only these can be inside
        if box.any():
            v = (L[box] @ self.A.T + self.b).max(1) * self.s
            d[np.flatnonzero(box)[v <= 0]] = v[v <= 0]
        out[near] = d
        return out


def capsule_dist(P, c, yaw, half, rad, zc):
    u = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    a = np.array([c[0], c[1], zc])
    t = np.clip((P - a) @ u, -half, half)
    return np.linalg.norm(P - (a + t[:, None] * u), axis=1) - rad


class ArmClearance:
    def __init__(self, urdf=None, dense_gripper=0.0025, dense_arm=0.005, refine=0.012):
        import pytorch_kinematics as pk
        import trimesh
        import xml.etree.ElementTree as ET

        self.urdf = urdf or default_urdf()
        self.chain = pk.build_chain_from_urdf(open(self.urdf, "rb").read())
        self.jn = self.chain.get_joint_parameter_names()
        root = ET.parse(self.urdf).getroot()
        bdir = os.path.dirname(self.urdf)
        self.lim = {j.get("name"): (float(j.find("limit").get("lower")), float(j.find("limit").get("upper")))
                    for j in root.findall("joint") if j.find("limit") is not None}
        self.refine = refine
        meshes = {}
        for link in root.findall("link"):
            ms = []
            for col in link.findall("collision"):
                m = col.find("geometry/mesh")
                if m is None:
                    continue
                fn = m.get("filename").replace("package://", "")
                fn = fn if os.path.isabs(fn) else os.path.join(bdir, fn)
                mesh = trimesh.load(fn, force="mesh")
                mesh.apply_scale(np.array([float(v) for v in (m.get("scale") or "1 1 1").split()]))
                o = col.find("origin")
                if o is not None:
                    T = np.eye(4)
                    T[:3, :3] = Rotation.from_euler("xyz", [float(v) for v in (o.get("rpy") or "0 0 0").split()]).as_matrix()
                    T[:3, 3] = [float(v) for v in (o.get("xyz") or "0 0 0").split()]
                    mesh.apply_transform(T)
                ms.append(mesh)
            if ms:
                meshes[link.get("name")] = trimesh.util.concatenate(ms)
        self.pts = {"dense": {}}
        self.sph = {}  # link -> (centre in link frame, radius) bounding sphere of its points
        for name, mesh in meshes.items():
            short = name.split("_", 1)[1] if name.startswith(("left_", "right_")) else name
            p = _sample_surface(mesh, dense_gripper if short in FINGERS else (0.0035 if short == "gripper_base" else dense_arm))
            self.pts["dense"][name] = p
            c = p.mean(0)
            self.sph[name] = (c, float(np.linalg.norm(p - c, axis=1).max()))

    # ------------------------------------------------------------------ kinematics
    def qmat(self, act):
        import torch

        q = np.zeros((len(act), len(self.jn)), dtype=np.float32)
        idx = {n: i for i, n in enumerate(self.jn)}
        for side, off in (("left", 0), ("right", 7)):
            for i in range(6):
                q[:, idx[f"{side}_joint{i + 1}"]] = act[:, off + i]
            g = np.clip(act[:, off + 6], 0, 1)
            for j in (7, 8):
                nm = f"{side}_joint{j}"
                if nm in idx:
                    lo, hi = self.lim[nm]
                    q[:, idx[nm]] = lo + g * (hi - lo) if abs(hi) >= abs(lo) else hi + g * (lo - hi)
        return torch.as_tensor(q)

    def poses(self, act):
        """Link -> (T, 4, 4) world transforms for the planned trajectory act (T, 14)."""
        fk = self.chain.forward_kinematics(self.qmat(np.asarray(act)))
        out = {}
        for name in self.pts["dense"]:
            M = fk[name].get_matrix().numpy().astype(np.float64)
            M[:, :3, 3] += ROBOT_ORIGIN
            out[name] = M
        return out

    def world(self, poses, links, k):
        return np.concatenate([self.pts["dense"][n] @ poses[n][k, :3, :3].T + poses[n][k, :3, 3] for n in links], 0)

    def centre(self, poses, n, k):
        return self.sph[n][0] @ poses[n][k, :3, :3].T + poses[n][k, :3, 3]

    # ------------------------------------------------------------------ queries
    def min_over(self, poses, steps, links, fn, thr):
        """Minimum over steps of fn(points, k) (a distance function: 1-Lipschitz in the points) for the given links.
        Per step a lower bound from the links' bounding spheres (fn(centre) - radius); links whose bound is within
        refine of thr (or of the best so far) are evaluated on their dense surface points. Returns (min, step);
        a min above thr + refine may be that lower bound rather than the exact value."""
        best, at = 9.0, -1
        for k in steps:
            C = np.stack([self.centre(poses, n, k) for n in links])
            lb = fn(C, k) - np.array([self.sph[n][1] for n in links])
            cut = thr + self.refine if thr > -1 else 0.10  # thr <= -1: measurement mode, exact below 10 cm
            sel = [n for n, v in zip(links, lb) if v < min(cut, best)]
            if sel:
                d = float(fn(self.world(poses, sel, k), k).min())
            else:
                d = float(lb.min())
                if d < cut:  # cannot happen (sel would not be empty); keep the bound
                    pass
            if d < best:
                best, at = d, k
        return best, at

    def arm_arm(self, poses, steps, thr=0.05):
        best, at = 9.0, -1
        L = [f"left_{n}" for n in ARM_LINKS]
        R = [f"right_{n}" for n in ARM_LINKS]
        rl = np.array([self.sph[n][1] for n in L]); rr = np.array([self.sph[n][1] for n in R])
        for k in steps:
            cl = np.stack([self.centre(poses, n, k) for n in L]); cr = np.stack([self.centre(poses, n, k) for n in R])
            lb = np.linalg.norm(cl[:, None] - cr[None], axis=2) - rl[:, None] - rr[None]
            cut = min(thr + self.refine if thr > -1 else 0.10, best)
            ii, jj = np.nonzero(lb < cut)
            if len(ii):
                d = 9.0
                for i in np.unique(ii):
                    tree = cKDTree(self.world(poses, [L[i]], k))
                    d = min(d, float(tree.query(self.world(poses, [R[j] for j in jj[ii == i]], k))[0].min()))
            else:
                d = float(lb.min())
            if d < best:
                best, at = d, k
        return best, at

    def arm_body(self, poses, side, steps, short_links, thr):
        """Given links of one arm (e.g. link3-6 + gripper_base, or the fingers) vs both arm bases."""
        if not hasattr(self, "_body"):
            self._body = cKDTree(np.concatenate([self.pts["dense"][b] @ poses[b][0, :3, :3].T + poses[b][0, :3, 3] for b in BODY_LINKS], 0))
        return self.min_over(poses, steps, [f"{side}_{n}" for n in short_links], lambda P, k: self._body.query(P)[0], thr)
