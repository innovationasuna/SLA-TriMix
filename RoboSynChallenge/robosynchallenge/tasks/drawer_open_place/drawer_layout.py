"""drawer_open_place grid9 layout: equal-area 3x3 grids for the cabinet (its closed handle) and the tomato, balanced
over the saved episodes of the run (DRAWER_LEDGER), with the top-camera visibility check of the collection.

Geometry (URDF units; the drawers are scaled (s, s, 0.35 s) and turned 180 deg + yaw, so their local +x points at the
robot): official SlidingBoxDrawer cabinet, outer box |x|, |y| <= 0.1; inner box front panel x 0.08-0.09, walls up to
z 0.19; the upper drawer's handle is the real one's thin-plate U handle (assets/drawer_grid9/drawer_upper_h*.urdf):
flat posts (23 mm wide) 3 cm out of the panel (x 0.09-0.12; the cabinet's top and side walls stand 1 cm in front of the
recessed panel, so the beam is 2 cm in front of the cabinet, as the real handle in front of the real drawer) at y +-0.0455,
beam x 0.12-0.123, |y| <= 0.057, 8 mm high after the z scale (shape fitted to the real wrist views by Codex); its height varies per episode (one URDF per height, chosen before the reset events, grid9_env). The lower
drawer stands on the table, the upper one 0.075 s above it. A layout's handle_xy is the closed beam centre (the right
hand's grasp point, the quantity of the real-demo statistics), handle_h_cm its height above the table at scale 1."""
from __future__ import annotations

import glob
import itertools
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation
from embodichain.lab.gym.envs.managers import Functor
from embodichain.lab.gym.envs.managers.cfg import FunctorCfg

TABLE_Z = 0.825
Z_SCALE = 0.35
POST_LEN = 0.03          # posts out of the panel front face (x 0.09) to the beam
BEAM = {"x": (0.09 + POST_LEN, 0.093 + POST_LEN), "y": 0.057, "half_z": 0.004 / 0.35}
BEAM_X = 0.0915 + POST_LEN   # beam centre (local x), the grasp point
POST_Y = 0.057           # outer side of the posts (local |y|)
HANDLE_H_DEFAULT = 8.25  # cm above the table at scale 1: the beam's lower edge on the panel's lower edge
UPPER_Z = 0.075          # upper drawer root above the table (x s)
WALL_TOP = 0.19          # inner box wall top (local z, before the z scale)
FLOOR_TOP = 0.0273       # inner box floor top (local z, before the z scale)
TOMATO_R = 0.036         # visual footprint radius at unit tomato scale (kept from the previous layout)
TOMATO_H = 0.052
TOMATO_Z0 = 0.02592978   # tomato frame origin height above its lowest collision point, unit scale
RELEASE_OFFSET = (-0.0145, 0.016)   # receiving region centre from the closed handle (middle of the opened part)

_CAM = {}


def camera_visibility(points, n=200, seed=1202):
    """Fraction of n random top cameras (the collection's randomisation: eye +-2 cm / +-5 cm height, target +-2 cm,
    focal +-20 px) that see all points inside the 640x480 image."""
    if n not in _CAM:
        rng = np.random.default_rng(seed)
        E = np.array([.257046, .049382, 1.459689]) + rng.uniform([-.02, -.02, -.05], [.02, .02, .05], (n, 3))
        T = np.array([.599275, .044517, .520085]) + rng.uniform([-.02, -.02, 0], [.02, .02, 0], (n, 3))
        U = np.array([.939547, -.010356, .342262])
        F = T - E; F /= np.linalg.norm(F, axis=1)[:, None]
        R = np.cross(F, U); R /= np.linalg.norm(R, axis=1)[:, None]
        D = np.cross(F, R)
        _CAM[n] = (E, F, R, D, 606.315186 + rng.uniform(-20, 20, n), 606.100952 + rng.uniform(-20, 20, n))
    E, F, R, D, fx, fy = _CAM[n]
    V = np.asarray(points)[None] - E[:, None]
    z = np.einsum('nkj,nj->nk', V, F)
    u = 320.549316 + fx[:, None] * np.einsum('nkj,nj->nk', V, R) / z
    v = 245.877106 + fy[:, None] * np.einsum('nkj,nj->nk', V, D) / z
    return float(((z > 0) & (u >= 0) & (u <= 639) & (v >= 0) & (v <= 479)).all(1).mean())


def beam_zc(handle_h_cm):
    """Beam centre local z (before the z scale) of a handle whose centre is handle_h_cm above the table at scale 1."""
    return (handle_h_cm / 100.0 - UPPER_Z) / Z_SCALE


def handle_urdf(handle_h_cm):
    return f"assets/drawer_grid9/drawer_upper_h{int(round(handle_h_cm * 100)):04d}.urdf"


def drawer_root(handle_xy, yaw_deg, s):
    """Upper-drawer root (x, y) and its world rotation (local +x towards the robot)."""
    Ry = Rotation.from_euler('z', yaw_deg, degrees=True).as_matrix()
    root = np.asarray(handle_xy, dtype=float) + (Ry @ np.array([BEAM_X * s, 0.0, 0.0]))[:2]
    return root, Rotation.from_euler('z', 180 + yaw_deg, degrees=True).as_matrix()


def local_to_world(handle_xy, yaw_deg, s, P, upper=True, pull=0.0):
    """Points P (N, 3) in the drawer's URDF frame (inner box shifted by pull along local +x) to world."""
    root, R = drawer_root(handle_xy, yaw_deg, s)
    P = np.asarray(P, dtype=float) * np.array([s, s, Z_SCALE * s]) + np.array([pull, 0.0, 0.0])
    z0 = TABLE_Z + (UPPER_Z * s if upper else 0.0)
    return P @ R.T + np.array([root[0], root[1], z0])


def visibility(handle_xy, tomato_xy, yaw_deg=0., cabinet_scale=1., tomato_scale=.9, n=200, handle_h_cm=HANDLE_H_DEFAULT):
    """Top-camera visibility of the three things that matter (采集_12, line 62): the closed handle beam, the
    receiving region of the opened drawer (64 mm square at the inner wall top around the real median release point)
    and the tomato at its start."""
    s = cabinet_scale
    zc = beam_zc(handle_h_cm)
    beam = np.array(list(itertools.product(BEAM["x"], [-BEAM["y"], BEAM["y"]], (zc - BEAM["half_z"], zc + BEAM["half_z"]))))
    beam = local_to_world(handle_xy, yaw_deg, s, beam)
    Ry = Rotation.from_euler('z', yaw_deg, degrees=True).as_matrix()
    c = np.asarray(handle_xy) + (Ry[:2, :2] @ np.array(RELEASE_OFFSET))
    sq = np.array(list(itertools.product([-.032, .032], [-.032, .032], [0.])))
    receive = sq @ Ry.T + [c[0], c[1], TABLE_Z + (UPPER_Z + WALL_TOP * Z_SCALE) * s]
    rad = TOMATO_R * tomato_scale
    tomato = np.array(list(itertools.product([-rad, rad], [-rad, rad], [TABLE_Z, TABLE_Z + TOMATO_H * tomato_scale])))
    tomato = tomato + [tomato_xy[0], tomato_xy[1], 0]
    return {'handle': camera_visibility(beam, n), 'receiving_opening': camera_visibility(receive, n),
            'tomato': camera_visibility(tomato, n)}


def cabinet_gap(handle_xy, tomato_xy, yaw_deg=0., cabinet_scale=1., tomato_scale=.9):
    """Edge distance of the tomato's footprint to the closed cabinet (body and handle) on the table plane."""
    s = cabinet_scale
    root, R = drawer_root(handle_xy, yaw_deg, s)
    local = R[:2, :2].T @ (np.asarray(tomato_xy, dtype=float) - root)
    body = np.linalg.norm(np.maximum(np.abs(local) - .1 * s, 0))
    hc = np.array([(0.09 + BEAM["x"][1]) / 2 * s, 0.0])
    hh = np.array([(BEAM["x"][1] - 0.09) / 2 * s, POST_Y * s])
    handle = np.linalg.norm(np.maximum(np.abs(local - hc) - hh, 0))
    return float(min(body, handle) - TOMATO_R * tomato_scale)


def apply_layout(env, layout, settle_steps=30):
    s = layout['cabinet_scale']; yaw = layout['cabinet_yaw_deg']
    root, R = drawer_root(layout['handle_xy'], yaw, s)
    for uid, z in [('drawer', TABLE_Z + UPPER_Z * s), ('drawer_background', TABLE_Z)]:
        a = env.sim.get_articulation(uid)
        a._entities[0].set_body_scale(s, s, Z_SCALE * s)
        T = np.eye(4); T[:3, :3] = R; T[:3, 3] = [root[0], root[1], z]
        a.set_local_pose(torch.as_tensor(T, dtype=torch.float32, device=env.device)[None])
        a.set_qpos(torch.zeros((1, a.dof), device=env.device), target=False)
        a.set_qpos(torch.zeros((1, a.dof), device=env.device))
        a.clear_dynamics()
    a = env.sim.get_articulation('drawer')
    a.set_joint_drive(stiffness=torch.tensor([[0.]], device=env.device), damping=torch.tensor([[5.]], device=env.device),
                      friction=torch.tensor([[.1]], device=env.device), drive_type='force')
    obj = env.sim.get_articulation('duck'); sc = layout['tomato_scale']
    obj._entities[0].set_body_scale(sc, sc, sc)
    Rt = Rotation.from_euler('z', layout['tomato_yaw_deg'], degrees=True).as_matrix() @ Rotation.from_euler('x', 90, degrees=True).as_matrix()
    T = np.eye(4); T[:3, :3] = Rt
    T[:3, 3] = np.array([*layout['tomato_xy'], TABLE_Z + .026 * sc + .001]) - Rt @ np.array([0, 0, .035 * sc])
    obj.set_local_pose(torch.as_tensor(T, dtype=torch.float32, device=env.device)[None])
    env._drawer_layout = layout
    env.sim.update(step=settle_steps)
    # Synchronize after the settled close; essential for a reused environment.
    a.set_qpos(torch.zeros((1, a.dof), device=env.device), target=False)
    a.set_qpos(torch.zeros((1, a.dof), device=env.device)); a.clear_dynamics(); env.sim.update(step=2)


def sample_layout(reg, cells, rng=random, max_tries=500, vis_min=0.60, gap_min=0.06, n_cam=200, handle_h_cm=HANDLE_H_DEFAULT):
    """One layout in the given cells (dict cabinet / tomato -> cell index) or None: uniform in the cells, cabinet
    scale 0.97-1.03 and yaw +-5 deg, tomato scale 0.855-0.945 and any yaw; rejected unless the tomato keeps gap_min
    from the cabinet and the three visibility fractions are >= vis_min."""
    def point(u, k):
        x0, x1, y0, y1 = reg['boxes'][u]; row, col = divmod(k, 3); dx = (x1 - x0) / 3; dy = (y1 - y0) / 3
        return [rng.uniform(x0 + row * dx, x0 + (row + 1) * dx), rng.uniform(y0 + col * dy, y0 + (col + 1) * dy)]
    for _ in range(max_tries):
        h = point('cabinet', cells['cabinet']); tom = point('tomato', cells['tomato'])
        yaw = rng.uniform(-5, 5); sc = rng.uniform(.97, 1.03); ts = rng.uniform(.855, .945)
        gap = cabinet_gap(h, tom, yaw, sc, ts)
        if gap < gap_min:
            continue
        vis = visibility(h, tom, yaw, sc, ts, n_cam, handle_h_cm)
        if min(vis.values()) < vis_min:
            continue
        return {'handle_xy': h, 'tomato_xy': tom, 'cabinet_scale': sc, 'tomato_scale': ts, 'cabinet_yaw_deg': yaw, 'handle_h_cm': handle_h_cm,
                'tomato_yaw_deg': rng.uniform(-180, 180), 'cells': dict(cells), 'visibility': vis, 'tomato_cabinet_edge_gap': gap}
    return None


class place_drawer_grid9(Functor):
    def __init__(self, cfg: FunctorCfg, env):
        super().__init__(cfg, env)
        path = Path(cfg.params['region_file'])
        if not path.is_absolute():
            path = Path(__file__).resolve().parents[3] / path
        self.reg = json.loads(path.read_text()); self.cache = {}; self.counts = {u: [0] * 9 for u in ['cabinet', 'tomato']}

    def _counts(self):
        led = os.environ.get('DRAWER_LEDGER')
        if led:
            for fn in glob.glob(str(Path(led).parent / '*.jsonl')):
                off = self.cache.get(fn, 0)
                with open(fn) as f:
                    f.seek(off)
                    for line in f:
                        if not line.endswith('\n'):
                            break
                        off += len(line.encode())
                        try:
                            r = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        cells = r.get('meta', {}).get('cells', {})
                        if r.get('saved'):
                            for u, k in cells.items():
                                if u in self.counts:
                                    self.counts[u][int(k)] += 1
                self.cache[fn] = off
        return self.counts

    def __call__(self, env, env_ids, region_file='', **kwargs):
        forced = getattr(env, '_drawer_forced_layout', None)
        if forced is not None:
            apply_layout(env, dict(forced)); return
        cnt = self._counts(); cells = {}
        for u in ['cabinet', 'tomato']:
            force = os.environ.get('DRAWER_' + u.upper() + '_CELL', os.environ.get('DRAWER_CELL'))
            cells[u] = int(force) if force is not None else random.choice([k for k in range(9) if cnt[u][k] == min(cnt[u])])
        vis = self.reg.get('visibility_rule', {})
        layout = sample_layout(self.reg, cells, vis_min=float(vis.get('min', 0.60)), gap_min=float(self.reg.get('tomato_cabinet_gap', 0.06)),
                               n_cam=int(vis.get('cameras', 200)), handle_h_cm=float(getattr(env, '_drawer_handle_h', HANDLE_H_DEFAULT)))
        if layout is None:
            raise RuntimeError(f'drawer grid9: no valid layout in selected cells {cells}')
        layout['handle_post_m'] = float(getattr(env, '_drawer_post', POST_LEN))
        apply_layout(env, layout)
