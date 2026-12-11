"""mixer_operating grid9 layout: beaker and mixer on their own equal-area 3x3 grids, balanced over the saved episodes,
with the visibility rule of the other grid9 layouts (managers/events.py _tr9_visible_frac)."""

from __future__ import annotations

import glob
import json
import math
import os
import random
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation
from embodichain.lab.gym.envs.managers import Functor

CROSS_OFFSET = np.array([0.03, -0.005])     # cross centre in the mixer root frame (unit scale)
PLATFORM_Z = 0.079                          # top of the platform above the table (unit scale)
BEAKER_XY = 1.4                             # beaker mesh xy scale before beaker_xy_factor and the sampled scale
BEAKER_Z = 1.5
BEAKER_RIM_R, BEAKER_TOP = 0.0432, 0.110    # rim radius at xy scale 1.33, rim height above the table at z scale 1.5
SWITCH_OFF = -0.4188790                     # switch joint angle at the start (off; expert cfg switch_off)


def mixer_key_points(switch_pivot):
    """Points of the mixer that must stay in the top camera (root frame, unit scale, z above the table): the cross
    ring on the platform, the near corners of the front panel and the switch; the far end may leave the image."""
    a = np.linspace(0, 2 * math.pi, 8, endpoint=False)
    ring = np.stack([CROSS_OFFSET[0] + 0.045 * np.cos(a), CROSS_OFFSET[1] + 0.045 * np.sin(a), np.full(8, PLATFORM_Z)], 1)
    panel = np.array([[-0.148, -0.12, 0.06], [-0.148, 0.095, 0.06], [-0.148, -0.12, 0.01], [-0.148, 0.095, 0.01]])
    sw = np.asarray(switch_pivot, dtype=float)[None]
    return np.concatenate([ring, panel, sw], 0)


def _counts(ledger):
    """Saved episodes per beaker / mixer cell from all ledgers next to the given one."""
    counts = {u: [0] * 9 for u in ("beaker", "mixer")}
    if not ledger:
        return counts
    for f in glob.glob(os.path.join(os.path.dirname(os.path.abspath(ledger)), "*.jsonl")):
        try:
            with open(f) as h:
                for line in h:
                    try:
                        r = json.loads(line)
                    except ValueError:
                        continue
                    if not r.get("saved"):
                        continue
                    for u, k in ((r.get("meta") or {}).get("cells") or {}).items():
                        if u in counts:
                            counts[u][int(k)] += 1
        except OSError:
            continue
    return counts


class place_mixer_grid9(Functor):
    """Each reset: the least-filled beaker cell (saved episodes counted from the MIXER_LEDGER directory), then the
    mixer cells from least to most filled; positions uniform in the cell and inside the region polygon, the beaker
    right of the mixer and >= clear from the mixer's footprint, the beaker rings (beaker_rings: [[radius at xy scale
    1.33, height above the table], ...], default the rim) and the mixer key points (cross ring, panel, switch) whole in
    >= visible_min (mixer: mixer_visible_min, default the same) of the random top cameras. Mixer scale / yaw and beaker scale / yaw are
    uniform. MIXER_FORCE_CELL=k puts both objects in cell k. MIXER_SCAN_FILE (JSON {"points": [[object, x, y], ...],
    "half": m}) places, at the k-th reset, that object at the k-th point (+- half), the other one anywhere in its
    polygon, under the same rules; env._mix_layout["scan"] records the point and whether a layout was found."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        import trimesh
        from matplotlib.path import Path as Polygon

        root = Path(__file__).resolve().parents[3]
        p = Path(cfg.params["region_file"])
        p = p if p.is_absolute() else root / p
        self.region = json.loads(p.read_text())
        self.poly = {u: Polygon(np.array(self.region[u]["polygon"])) for u in ("beaker", "mixer")}
        parts = sorted((root / "assets/mixer_operating").glob("body_collision_*.obj"))
        self.mixer_xy = np.concatenate([np.asarray(trimesh.load(f, force="mesh").vertices) for f in parts])[:, :2]
        self._scan_k = 0
        sf = os.environ.get("MIXER_SCAN_FILE")
        self.scan = json.loads(Path(sf).read_text()) if sf else None

    def _draw(self, u, k=None, tries=200):
        if k is None:
            v = np.array(self.region[u]["polygon"])
            lo, hi = v.min(0), v.max(0)
        else:
            r, c = divmod(int(k), 3)
            reg = self.region[u]
            lo = np.array([reg["x_cuts"][r], reg["y_cuts"][r][c]])
            hi = np.array([reg["x_cuts"][r + 1], reg["y_cuts"][r][c + 1]])
        for _ in range(tries):
            p = np.random.uniform(lo, hi)
            if self.poly[u].contains_point(p):
                return p
        return None

    def _check(self, env, pb, pm, sm, sb, R, clear, visible_min, rings):
        """None when the layout is valid, else the reason."""
        import cv2
        from robosynchallenge.managers.events import _tr9_cam_jitter, _tr9_visible_frac

        if pb[1] >= pm[1]:
            return "order"
        root = pm - (R[:2, :2] @ CROSS_OFFSET) * sm
        hull = cv2.convexHull((self.mixer_xy * sm @ R[:2, :2].T + root).astype(np.float32))
        if -cv2.pointPolygonTest(hull, (float(pb[0]), float(pb[1])), True) < clear:
            return "separation"
        a = np.linspace(0, 2 * math.pi, 16, endpoint=False)
        rim = np.concatenate([np.stack([pb[0] + r * sb * np.cos(a), pb[1] + r * sb * np.sin(a), np.full(16, self.table_z + h)], 1)
                              for r, h in rings])
        K = self.key_local * np.array([sm, sm, sm])
        mk = np.stack([root[0] + K[:, 0] * R[0, 0] + K[:, 1] * R[0, 1], root[1] + K[:, 0] * R[1, 0] + K[:, 1] * R[1, 1],
                       self.table_z + K[:, 2]], 1)
        jit = _tr9_cam_jitter(env)
        if _tr9_visible_frac(rim, jit) < visible_min["beaker"]:
            return "beaker_visibility"
        if _tr9_visible_frac(mk, jit) < visible_min["mixer"]:
            return "mixer_visibility"
        return None

    def __call__(self, env, env_ids, region_file, beaker_xy_factor=0.95, beaker_scale_range=(0.95, 1.05),
                 mixer_scale_range=(0.97, 1.03), mixer_yaw_deg=5.0, table_z=0.825, clear=0.06,
                 visible_min=0.9, mixer_visible_min=None, beaker_rings=((BEAKER_RIM_R, BEAKER_TOP),), max_tries=400):
        self.table_z = table_z
        self.key_local = mixer_key_points(env._mix_expert.cfg["switch_pivot"])
        vmin = {"beaker": float(visible_min), "mixer": float(visible_min if mixer_visible_min is None else mixer_visible_min)}
        sm = random.uniform(*mixer_scale_range)
        sb = random.uniform(*beaker_scale_range)
        yaw = math.radians(random.uniform(-mixer_yaw_deg, mixer_yaw_deg))
        R = Rotation.from_euler("z", yaw).as_matrix()
        got, cells, scan_rec, why = None, None, None, {}
        if self.scan is not None:
            pts = self.scan["points"]
            k = self._scan_k
            self._scan_k += 1
            if k >= len(pts):
                raise RuntimeError("place_mixer_grid9: scan points exhausted")
            u, x, y = pts[k][0], float(pts[k][1]), float(pts[k][2])
            other = "mixer" if u == "beaker" else "beaker"
            h = float(self.scan.get("half", 0.005))
            for _ in range(max_tries):
                pu = np.array([x, y]) + np.random.uniform(-h, h, 2)
                po = self._draw(other)
                if po is None:
                    continue
                pb, pm = (pu, po) if u == "beaker" else (po, pu)
                r = self._check(env, pb, pm, sm, sb, R, clear, vmin, beaker_rings)
                if r is None:
                    got = (pb, pm)
                    break
                why[r] = why.get(r, 0) + 1
            scan_rec = {"object": u, "k": k, "point": pts[k], "skip": None if got else "no_layout", "rejects": why}
            if got is None:   # keep the episode alive with a valid layout; the scan record says the point failed
                for _ in range(max_tries):
                    pb, pm = self._draw("beaker"), self._draw("mixer")
                    if pb is not None and pm is not None and self._check(env, pb, pm, sm, sb, R, clear, vmin, beaker_rings) is None:
                        got = (pb, pm)
                        break
        else:
            cnt = _counts(os.environ.get("MIXER_LEDGER"))
            forced = os.environ.get("MIXER_FORCE_CELL")
            for _ in range(max_tries):
                if forced is not None:
                    kb, order = int(forced), [int(forced)]
                else:
                    kb = random.choice([k for k in range(9) if cnt["beaker"][k] == min(cnt["beaker"])])
                    order = sorted(range(9), key=lambda k: (cnt["mixer"][k], random.random()))
                pb = self._draw("beaker", kb)
                if pb is None:
                    continue
                for km in order:
                    pm = self._draw("mixer", km, tries=60)
                    if pm is None:
                        continue
                    r = self._check(env, pb, pm, sm, sb, R, clear, vmin, beaker_rings)
                    if r is None:
                        got, cells = (pb, pm), {"beaker": int(kb), "mixer": int(km)}
                        break
                    why[r] = why.get(r, 0) + 1
                if got is not None:
                    break
        if got is None:
            raise RuntimeError(f"place_mixer_grid9: no valid layout ({why})")
        pb, pm = got
        mp = np.eye(4)
        mp[:3, :3] = R
        mp[:2, 3] = pm - (R[:2, :2] @ CROSS_OFFSET) * sm
        mp[2, 3] = table_z + 0.0002
        bp = np.eye(4)
        bp[:3, :3] = Rotation.from_euler("z", random.uniform(-math.pi, math.pi)).as_matrix()
        bp[:2, 3] = pb
        bp[2, 3] = table_z + 0.0002
        scale = np.array([BEAKER_XY * beaker_xy_factor * sb, BEAKER_XY * beaker_xy_factor * sb, BEAKER_Z])
        m = env.sim.get_articulation("beaker_mixer")
        b = env.sim.get_rigid_object("beaker")
        if not m._entities[0].set_body_scale([sm] * 3):   # as EmbodiChain set_dexsim_articulation_cfg does
            raise RuntimeError("Native mixer articulation scaling failed")
        m.set_local_pose(torch.tensor(mp, dtype=torch.float32)[None], env_ids=[0])
        off = float(env._mix_expert.cfg.get("switch_off", SWITCH_OFF))
        m.set_qpos(torch.tensor([[off]]), target=False)
        m.set_qpos(torch.tensor([[off]]))
        b.set_body_scale(torch.tensor(scale[None]), env_ids=[0])
        b.set_local_pose(torch.tensor(bp, dtype=torch.float32)[None], env_ids=[0])
        b.clear_dynamics(env_ids=[0])
        m.clear_dynamics(env_ids=[0])
        env.sim.update(step=30)
        root = m.get_local_pose(to_matrix=True)[0].cpu().numpy()
        sw = m.get_link_pose(link_name="switch", to_matrix=True)[0].cpu().numpy()
        pivot = root[:3, :3].T @ (sw[:3, 3] - root[:3, 3])
        err = float(np.linalg.norm(pivot - np.array(env._mix_expert.cfg["switch_pivot"]) * sm))
        if err > 1e-4:
            raise RuntimeError(f"Mixer scale readback mismatch: {err} m")
        env._mix_layout = {"cells": cells, "beaker_xy": pb.tolist(), "mixer_cross_xy": pm.tolist(),
                           "beaker_body_scale": scale.tolist(), "mixer_scale": sm, "mixer_scale_pivot_error_m": err,
                           "mixer_yaw_rad": yaw, "beaker_xy_factor": beaker_xy_factor, "rejects": why}
        if scan_rec is not None:
            env._mix_layout["scan"] = scan_rec
