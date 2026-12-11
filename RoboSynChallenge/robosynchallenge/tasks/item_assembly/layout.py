# ----------------------------------------------------------------------------
# item_assembly grid9 reset layout (2026-11-13): one equal-area 3x3 grid per tube (configs/item_assembly/grid9/
# region.json, the grip reference point 66 mm from the cap face), cells balanced over the saved episodes of the
# run (ledger directory of IA_LEDGER), yaw and mass per tube.
# ----------------------------------------------------------------------------
import fcntl
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from .demo_expert import BODY_R, CAP_R, TUBE, UID

GRIP_REF = 0.066                         # m from the cap face: grip reference point of the region (real median)
YAW = {"left": (-12.0, 12.0), "right": (-6.0, 6.0)}
MASS = (0.02, 0.06)
# the tube rests on its cap rim and on the body end: the axis rises towards the cap
PITCH = math.atan2(CAP_R - BODY_R, TUBE["cap"]["x"][0] - TUBE["body"]["x"][0])


def _in_poly(xy, poly):
    x, y = xy
    inside = False
    for (x1, y1), (x2, y2) in zip(poly, poly[1:] + poly[:1]):
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
            inside = not inside
    return inside


def tube_pose(ref_xy, yaw_deg, table_z):
    """World pose of a tube (origin at the cap face centre) lying on the table with its grip reference point at ref_xy."""
    R = Rotation.from_euler("z", yaw_deg, degrees=True).as_matrix() @ Rotation.from_euler("y", -PITCH).as_matrix()
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = [ref_xy[0] + GRIP_REF * R[0, 0], ref_xy[1] + GRIP_REF * R[1, 0], table_z + CAP_R + 0.0015]
    return T


def _balanced_cells(env, rng):
    """Least-used cell per tube over the saved episodes in the ledger directory and the live reservations of the
    other workers (IA_CELLS='l,r' forces the cells)."""
    led = os.environ.get("IA_LEDGER")
    forced = os.environ.get("IA_CELLS")
    if forced:
        return dict(zip(("left", "right"), map(int, forced.split(","))))
    if not led:
        return {s: int(rng.integers(9)) for s in ("left", "right")}
    folder = Path(led).parent
    folder.mkdir(parents=True, exist_ok=True)
    pid = str(os.getpid())
    with open(folder / ".balance.lock", "a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        counts = {s: np.zeros(9, int) for s in ("left", "right")}
        for fn in folder.glob("*.jsonl"):
            for line in fn.open():
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if not r.get("saved"):
                    continue
                lay = (r.get("meta") or {}).get("layout") or {}
                for s in counts:
                    c = (lay.get(s) or {}).get("cell")
                    if c is not None:
                        counts[s][int(c)] += 1
        rp = folder / ".reservations.json"
        try:
            res = json.loads(rp.read_text())
        except (FileNotFoundError, ValueError):
            res = {}
        live = {}
        for key, val in res.items():
            if key == pid:
                continue
            try:
                os.kill(int(val["pid"]), 0)
            except (ProcessLookupError, ValueError):
                continue
            if time.time() - float(val.get("t", 0)) < 1800:
                live[key] = val
        for val in live.values():
            for s, c in val["cells"].items():
                counts[s][int(c)] += 1
        cells = {s: int(rng.choice(np.flatnonzero(c == c.min()))) for s, c in counts.items()}
        live[pid] = {"pid": pid, "cells": cells, "t": time.time()}
        rp.write_text(json.dumps(live))
        return cells


def place_layout(env, env_ids, region_file="configs/item_assembly/grid9/region.json", table_z=0.825):
    ids = env_ids if env_ids is not None else torch.arange(env.num_envs, device=env.device, dtype=torch.int32)
    if not hasattr(env, "_ia_layout_rng"):
        env._ia_layout_rng = np.random.default_rng(int(env.cfg.seed) + 991)
    rng = env._ia_layout_rng
    if getattr(env, "_ia_region", None) is None:
        p = Path(region_file)
        if not p.is_absolute():
            p = Path(__file__).resolve().parents[3] / region_file
        env._ia_region = json.loads(p.read_text())
    reg = env._ia_region
    cells = _balanced_cells(env, rng)
    override = getattr(env, "_ia_scan_override", {}) or {}
    layout = {}
    for s in ("left", "right"):
        poly = reg[s]["cells"][cells[s]]
        ar = np.array(poly)
        for _ in range(10000):
            xy = rng.uniform(ar.min(0), ar.max(0))
            if _in_poly(xy, poly):
                break
        yaw = float(rng.uniform(*YAW[s]))
        xy = np.asarray(override.get(s, {}).get("xy", xy), dtype=np.float64)
        yaw = float(override.get(s, {}).get("yaw", yaw))
        T = tube_pose(xy, yaw, table_z)
        obj = env.sim.get_rigid_object(UID[s])
        p = obj.get_local_pose().clone()
        p[:, :3] = torch.tensor(T[:3, 3], device=env.device, dtype=p.dtype)
        qx, qy, qz, qw = Rotation.from_matrix(T[:3, :3]).as_quat()
        p[:, 3:] = torch.tensor([qw, qx, qy, qz], device=env.device, dtype=p.dtype)
        obj.set_local_pose(p, env_ids=ids)
        obj.clear_dynamics(env_ids=ids)
        mass = float(rng.uniform(*MASS))
        obj.set_mass(torch.full((len(ids),), mass, device=env.device), env_ids=ids)
        layout[s] = {"cell": cells[s], "xy": [round(float(v), 4) for v in xy], "yaw": round(yaw, 2), "mass": round(mass, 4)}
    env.sim.update(step=30)
    env._ia_layout = layout
