# ----------------------------------------------------------------------------
# handle_basket real-aligned collection events (2026-11-12): zero-pose start and the milk / basket layout.
# ----------------------------------------------------------------------------
from __future__ import annotations

import glob
import json
import math
import os
import random
import time

import numpy as np
import torch

from embodichain.lab.gym.envs.managers import Functor, FunctorCfg
from embodichain.lab.gym.envs.managers.cfg import SceneEntityCfg
from embodichain.utils.math import quat_from_euler_xyz

__all__ = ["hb_start_zero", "place_handle_basket"]

TABLE_Z = 0.825
MILK_HALF = np.array([0.0255, 0.024, 0.052])        # milk_box.ply (51 x 48 x 104 mm), origin at the centre
BASKET_RIM = {"r": 0.167, "h": 0.112, "bottom": -0.0011}   # kago3_deform.obj at body scale [1, 0.5, 1.0]
BASKET_BODY_SCALE = np.array([1.0, 0.5, 1.0])


def hb_start_zero(env, env_ids, entity_cfg: SceneEntityCfg, zero_noise: float = 0.02) -> None:
    """Zero-pose start (the real robot starts every trial at zero with both grippers open): both arms at zero
    (+-zero_noise per joint), both grippers fully open (env._hb_g0 = 1.0)."""
    robot = env.sim.get_robot(entity_cfg.uid)
    for side in ("left", "right"):
        aids = robot.get_joint_ids(f"{side}_arm", remove_mimic=True)
        qt = torch.as_tensor(np.random.uniform(-zero_noise, zero_noise, len(aids)), dtype=torch.float32, device=env.device)[None]
        robot.set_qpos(qpos=qt, joint_ids=aids, target=False)
        robot.set_qpos(qpos=qt, joint_ids=aids)
        gids = robot.get_joint_ids(f"{side}_eef")
        gq = robot.body_data.qpos_limits[0, gids].cpu()[:, 1].to(env.device)[None]
        robot.set_qpos(qpos=gq, joint_ids=gids, target=False)
        robot.set_qpos(qpos=gq, joint_ids=gids)
    env.sim.update(step=2)
    env._hb_g0 = {"left": 1.0, "right": 1.0}
    env._hb_start_mode = "zero"


# top camera of the handle_basket configs (eye z +-5 cm, fx/fy +-20 px at every reset)
_CAM = {"eye": np.array([0.257046, 0.049382, 1.459689]), "tgt": np.array([0.599275, 0.044517, 0.520085]),
        "up": np.array([0.939547, -0.010356, 0.342262]), "fx": 606.315186, "fy": 606.100952, "cx": 320.549316,
        "cy": 245.877106, "w": 640, "h": 480}
_CAMS = {}


def _cam_jitter(env):
    """Eye and target x/y ranges of the top-camera extrinsics randomization in the env config
    (random_camera_high_extrinsics), ((eye_lo, eye_hi), (target_lo, target_hi)); zeros when it is not configured."""
    ev = getattr(getattr(getattr(env, "cfg", None), "events", None), "random_camera_high_extrinsics", None)
    p = getattr(ev, "params", None) or {}

    def xy(key):
        r = p.get(key)
        return ((float(r[0][0]), float(r[0][1])), (float(r[1][0]), float(r[1][1]))) if r else ((0.0, 0.0), (0.0, 0.0))
    return xy("eye_range"), xy("target_range")


def _cams(n=200, seed=0, jit=None):
    """Random top cameras for the visibility rule: eye z +-5 cm, fx/fy +-20 px, plus the eye / target x-y jitter of
    the config (jit from _cam_jitter; none: the cameras of the first version, same draws)."""
    rng = np.random.default_rng(seed)
    c, out = _CAM, []
    (elo, ehi), (tlo, thi) = jit or (((0.0, 0.0), (0.0, 0.0)), ((0.0, 0.0), (0.0, 0.0)))
    moved = any(v != 0.0 for v in elo + ehi + tlo + thi)
    for _ in range(n):
        e = c["eye"] + np.array([0.0, 0.0, rng.uniform(-0.05, 0.05)])
        t = c["tgt"]
        if moved:
            e = e + np.array([rng.uniform(elo[0], ehi[0]), rng.uniform(elo[1], ehi[1]), 0.0])
            t = t + np.array([rng.uniform(tlo[0], thi[0]), rng.uniform(tlo[1], thi[1]), 0.0])
        f = (t - e) / np.linalg.norm(t - e)
        r = np.cross(f, c["up"]); r /= np.linalg.norm(r)
        d = np.cross(f, r)
        out.append((e, f, r, d, c["fx"] + rng.uniform(-20, 20), c["fy"] + rng.uniform(-20, 20)))
    return out


def visible_frac(points, margin=0, jit=None):
    """Share of the random top cameras that see all points (inside the image by `margin` px)."""
    key = jit or None
    if key not in _CAMS:
        _CAMS[key] = _cams(jit=jit)
    cams = _CAMS[key]
    c, n = _CAM, 0
    for e, f, r, d, fx, fy in cams:
        v = points - e
        z = v @ f
        u = c["cx"] + fx * (v @ r) / z
        w = c["cy"] + fy * (v @ d) / z
        n += int(min(u.min() - margin, (c["w"] - 1 - margin - u).min(), w.min() - margin, (c["h"] - 1 - margin - w).min()) >= 0 and (z > 0).all())
    return n / len(cams)


def milk_points(xy, yaw, s):
    hx, hy, hz = MILK_HALF * s
    cs, sn = math.cos(yaw), math.sin(yaw)
    pts = []
    for ax in (-hx, hx):
        for ay in (-hy, hy):
            for z in (TABLE_Z, TABLE_Z + 2 * hz):
                pts.append([xy[0] + ax * cs - ay * sn, xy[1] + ax * sn + ay * cs, z])
    return np.array(pts)


def basket_rim_points(xy, s, n=16):
    a = np.linspace(0, 2 * math.pi, n, endpoint=False)
    r = BASKET_RIM["r"] * s
    return np.stack([xy[0] + r * np.cos(a), xy[1] + r * np.sin(a), np.full(n, TABLE_Z + BASKET_RIM["h"] * s)], 1)


def _counts(ledger_dir, cache):
    """Saved episodes per object cell from all ledgers in ledger_dir (read incrementally)."""
    for f in glob.glob(os.path.join(ledger_dir, "*.jsonl")):
        off = cache.setdefault(("off", f), 0)
        try:
            with open(f) as fh:
                fh.seek(off)
                for line in fh:
                    if not line.endswith("\n"):
                        break
                    off += len(line.encode())
                    r = json.loads(line)
                    cells = ((r.get("meta") or {}).get("cells")) if r.get("saved") else None
                    if cells:
                        for obj, k in cells.items():
                            cache.setdefault(obj, [0] * 9)[int(k)] += 1
        except OSError:
            continue
        cache[("off", f)] = off
    return {o: list(cache.get(o, [0] * 9)) for o in ("milk", "basket")}


class place_handle_basket(Functor):
    """Milk carton and basket layout for the real-aligned handle_basket collection.

    Two modes:
    * ``region_file`` given (grid9): one equal-area 3x3 grid per object (``{"milk": {"polygon", "x_cuts", "y_cuts"},
      "basket": {...}}``); each episode takes the least-filled basket cell (saved episodes counted from the HB_LEDGER
      directory), then the least-filled milk cell that admits a valid spot; ``exclude_pairs`` lists
      [milk cell, basket cell] combinations that are never placed together;
    * otherwise uniform in ``milk_box`` / ``basket_box`` ([[x0, y0], [x1, y1]]), for the range scans.
    Rules: milk left of the basket; milk surface >= ``clear`` from the basket rim; both objects seen whole (milk box,
    basket rim) by >= ``visible_min`` of the random top cameras. Milk yaw: its 51 mm axis (local x, the closing
    direction of the real grasps) at ``milk_yaw`` deg from world x; basket yaw (handle direction) ``basket_yaw``.
    Stores env._hb = {"milk_scale", "basket_scale", "cells", "layout"}."""

    def __init__(self, cfg: FunctorCfg, env):
        super().__init__(cfg, env)
        path = cfg.params.get("region_file") or ""
        self.reg = None
        if path:
            if not os.path.isabs(path):
                path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), path)
            self.reg = json.load(open(path))
            from matplotlib.path import Path as _P
            self.poly = {u: _P(np.array(self.reg[u]["polygon"])) for u in ("milk", "basket")}
        self.cache = {}

    def _cell_box(self, u, k):
        r, c = divmod(k, 3)
        cc = self.reg[u]
        return (cc["x_cuts"][r], cc["x_cuts"][r + 1]), (cc["y_cuts"][r][c], cc["y_cuts"][r][c + 1])

    def _draw(self, u, box, cell):
        if self.reg is not None:
            (a0, a1), (b0, b1) = self._cell_box(u, cell)
            for _ in range(200):
                p = np.array([random.uniform(a0, a1), random.uniform(b0, b1)])
                if self.poly[u].contains_point(p):
                    return p
            return None
        return np.array([random.uniform(box[0][0], box[1][0]), random.uniform(box[0][1], box[1][1])])

    def __call__(self, env, env_ids, **kw) -> None:
        """Places a layout; with the expert's ``precheck_tries`` > 0 (action_config) a layout whose key poses have no
        IK solution (expert.precheck) is drawn again, up to that many times (the last one is kept). The rejected
        layouts (cells and failing checks) collect in env._hb_precheck_rej until the next ledger record."""
        ex = getattr(env, "_hb_expert", None)
        tries = int(ex.cfg.get("precheck_tries", 0)) if ex is not None else 0
        rej = getattr(env, "_hb_precheck_rej", None)
        if rej is None:
            rej = env._hb_precheck_rej = []
        for k in range(max(1, tries)):
            self._place(env, env_ids, **kw)
            if tries <= 0:
                return
            t0 = time.time()
            ok, info = ex.precheck()
            env._hb["precheck"] = {"s": round(time.time() - t0, 3), "margin": info["margin"], "redrawn": k}
            if ok:
                return
            rej.append({"cells": env._hb.get("cells"), "fails": info["fails"], "s": env._hb["precheck"]["s"]})

    def _place(self, env, env_ids, milk_box: list = ((0.37, 0.18), (0.75, 0.36)),
                 basket_box: list = ((0.37, -0.22), (0.75, 0.0)), milk_yaw: list = (80.0, 100.0),
                 basket_yaw: list = (-3.0, 75.0), milk_scale: list = (0.95, 1.05), basket_scale: list = (0.95, 1.05),
                 clear: float = 0.05, visible_min: float = 0.9, max_tries: int = 400, region_file: str = "",
                 milk_visible_min: float | None = None, basket_visible: str = "rim", mass_ab: dict | None = None,
                 exclude_pairs: list = ()) -> None:
        # visibility (11-12, main session approved): milk = whole box in >= milk_visible_min of the random top cameras
        # (0.6: real 59/59); basket_visible "centre" = only its bottom centre in >= visible_min (the real basket is
        # often partly out of the image), "rim" = the whole rim (first version)
        m_vis = visible_min if milk_visible_min is None else milk_visible_min
        jit = _cam_jitter(env)   # the configured top-camera x-y jitter is part of the visibility rule
        led = os.environ.get("HB_LEDGER")
        if self.reg is not None and led:
            cnt = _counts(os.path.dirname(os.path.abspath(led)), self.cache)
        else:
            cnt = {o: [0] * 9 for o in ("milk", "basket")}
        sm, sb = random.uniform(*milk_scale), random.uniform(*basket_scale)
        got = None
        b_cells = sorted(range(9), key=lambda k: (cnt["basket"][k], random.random())) if self.reg is not None else [None]
        m_cells = sorted(range(9), key=lambda k: (cnt["milk"][k], random.random())) if self.reg is not None else [None]
        skip = {(int(m), int(b)) for m, b in exclude_pairs}
        tries = 0
        for kb in b_cells:
            for _ in range(max(1, max_tries // len(b_cells))):
                pb = self._draw("basket", basket_box, kb)
                tries += 1
                if pb is None:
                    continue
                bpts = np.array([[pb[0], pb[1], TABLE_Z]]) if basket_visible == "centre" else basket_rim_points(pb, sb)
                if visible_frac(bpts, jit=jit) < visible_min:
                    continue
                for km in m_cells:
                    if (km, kb) in skip:
                        continue
                    for _t in range(40):
                        pm = self._draw("milk", milk_box, km)
                        if pm is None or pm[1] <= pb[1]:
                            continue
                        ym = math.radians(random.uniform(*milk_yaw))
                        if np.linalg.norm(pm - pb) - BASKET_RIM["r"] * sb - math.hypot(*MILK_HALF[:2]) * sm < clear:
                            continue
                        if visible_frac(milk_points(pm, ym, sm), jit=jit) < m_vis:
                            continue
                        got = (pb, kb, pm, ym, km)
                        break
                    if got:
                        break
                if got:
                    break
            if got:
                break
        if got is None:
            raise RuntimeError("place_handle_basket: no valid layout")
        pb, kb, pm, ym, km = got
        yb = math.radians(random.uniform(*basket_yaw))
        ids = torch.tensor([0], device=env.device)
        milk = env.sim.get_rigid_object("milk")
        basket = env.sim.get_rigid_object("basket")
        milk.set_body_scale(torch.tensor([[sm, sm, sm]]), env_ids=[0])
        basket.set_body_scale(torch.tensor([list(BASKET_BODY_SCALE * sb)]), env_ids=[0])
        pose = milk.get_local_pose()[0:1].clone()
        q = quat_from_euler_xyz(torch.tensor([0.0]), torch.tensor([0.0]), torch.tensor([ym])).reshape(-1)
        pose[0, 0], pose[0, 1], pose[0, 2] = float(pm[0]), float(pm[1]), TABLE_Z + MILK_HALF[2] * sm + 0.001
        pose[0, 3:7] = q.to(pose.device, pose.dtype)
        milk.set_local_pose(pose, env_ids=ids)
        milk.clear_dynamics(env_ids=ids)
        pose = basket.get_local_pose()[0:1].clone()
        q = quat_from_euler_xyz(torch.tensor([math.pi / 2]), torch.tensor([0.0]), torch.tensor([yb]))   # Rz(yaw) Rx(90)
        pose[0, 0], pose[0, 1], pose[0, 2] = float(pb[0]), float(pb[1]), TABLE_Z - BASKET_RIM["bottom"] * sb + 0.001
        pose[0, 3:7] = q.reshape(-1).to(pose.device, pose.dtype)
        basket.set_local_pose(pose, env_ids=ids)
        basket.clear_dynamics(env_ids=ids)
        # mass A/B (11-12 v4): group "A" (share mass_ab["p_a"]) gets a real-like basket / milk mass, group "B" keeps the
        # config masses (25 g / 25 g, set again because an earlier episode may have changed them)
        mass = None
        if mass_ab:
            grp = "A" if random.random() < float(mass_ab.get("p_a", 0.5)) else "B"
            if grp == "A":
                mb, mm = random.uniform(*mass_ab["basket"]), random.uniform(*mass_ab["milk"])
            else:
                mb, mm = float(mass_ab.get("basket_b", 0.025)), float(mass_ab.get("milk_b", 0.025))
            basket.set_mass(torch.tensor([mb]), env_ids=[0])
            milk.set_mass(torch.tensor([mm]), env_ids=[0])
            mass = {"group": grp, "basket": round(float(basket.get_mass(env_ids=[0])[0]), 4),
                    "milk": round(float(milk.get_mass(env_ids=[0])[0]), 4)}
        env.sim.update(step=5)
        env._hb = {"milk_scale": sm, "basket_scale": sb, "tries": tries, "mass": mass,
                   "cells": {"milk": int(km), "basket": int(kb)} if km is not None else None,
                   "layout": {"milk_xy": pm.tolist(), "milk_yaw_deg": math.degrees(ym), "basket_xy": pb.tolist(),
                              "basket_yaw_deg": math.degrees(yb), "mass": mass}}
