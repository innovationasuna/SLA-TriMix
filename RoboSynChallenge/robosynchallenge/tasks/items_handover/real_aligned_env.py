# ----------------------------------------------------------------------------
# Real-aligned items_handover collection: per-step tracking, acceptance checks and the JSONL ledger (env var
# IH_LEDGER) for the expert in real_aligned_expert.py. Mixed into ItemsHandoverEnv.
# ----------------------------------------------------------------------------
from __future__ import annotations

import collections
import json
import math
import os
import re
import time

import numpy as np
import torch

from embodichain.utils import logger

from .real_aligned_expert import HOLDER, PEN, IHRealAlignedExpert

__all__ = ["IHRealAlignedMixin"]


class IHRealAlignedMixin:
    """Uses action_config {"python_expert": {...}} when present: per-episode random parameters, the end-state check
    of the real demos, acceptance checks and a ledger line per episode. Without it the official behaviour is kept."""

    def _ih_init(self):
        self._ih_cfg = (getattr(self, "action_config", None) or {}).get("python_expert")
        self._ih_meta, self._ih_track, self._ih_episode = None, None, 0
        if self._ih_cfg is not None:
            self._ih_rng = np.random.default_rng(self.cfg.seed)
            self._ih_expert = IHRealAlignedExpert(self, self._ih_rng, self._ih_cfg.get("expert", {}))

    def _ih_plan(self):
        fails = []
        act = None
        for attempt in range(int(self._ih_cfg.get("plan_attempts", 30))):
            act, meta = self._ih_expert.plan()
            if act is not None:
                break
            fails.append(meta)
        if act is None:
            logger.log_warning(f"Real-aligned items_handover expert: planning failed {fails[-8:]}")
            self._ih_write_abandoned(fails)
            return None
        self._ih_plan_failures = getattr(self, "_ih_plan_failures", []) + fails
        meta["plan_attempts"] = attempt + 1
        self._ih_meta = meta
        self._ih_start_track()
        logger.log_info(f"Real-aligned items_handover demo: {len(act)} steps.", color="green")
        return torch.as_tensor(act, dtype=torch.float32)[:, None, :]

    # ------------------------------------------------------------------ helpers
    def _ih_obj(self, uid):
        return self.sim.get_rigid_object(uid).get_local_pose(to_matrix=True)[0].cpu().numpy()

    def _ih_gn(self, q, lim, side):
        g = self.robot.get_joint_ids(f"{side}_eef", remove_mimic=True)[0]
        return float((q[g] - lim[g, 0]) / (lim[g, 1] - lim[g, 0]))

    def _ih_tcp(self, q, side):
        ids = self.robot.get_joint_ids(f"{side}_arm", remove_mimic=True)
        return self.robot.compute_fk(qpos=torch.as_tensor(q[ids], dtype=torch.float32, device=self.device)[None],
                                     name=f"{side}_arm", to_matrix=True)[0].cpu().numpy()

    def _ih_pen_ends(self, P):
        s = self._ih_meta["layout"]["pen_scale"]
        ax = P[:3, 0] * (1.0 if P[2, 0] >= 0 else -1.0)  # pointing up
        return P[:3, 3] - s * PEN["half"] * ax, P[:3, 3] + s * PEN["half"] * ax, ax

    # ------------------------------------------------------------------ tracking
    def _ih_start_track(self):
        q = self.robot.get_qpos()[0].cpu().numpy()
        self._ih_track = {"k": 0, "pen0": self._ih_obj("pen").tolist(), "holder0": self._ih_obj("holder").tolist(), "q_prev": q,
                          "max_step": 0.0, "pen_max_dz": 0.0, "hold": {"left": [9.0, -9.0], "right": [9.0, -9.0]},
                          "both_hold": 0, "rel": {}, "rot_in_hand": {"right": 0.0, "left": 0.0}, "holder_dxy": 0.0,
                          "holder_tilt": 0.0, "tcp_min_z": 9.0, "end": {}, "end_ok": False, "still": 0, "pen_prev": None,
                          "official": False}

    def _ih_step(self):
        t, m = self._ih_track, self._ih_meta
        t["k"] += 1
        k = t["k"] - 1
        r = self.robot
        q = r.get_qpos()[0].cpu().numpy()
        lim = r.body_data.qpos_limits[0].cpu().numpy()
        tz = self._ih_cfg.get("expert", {}).get("table_z", 0.825)
        for side in ("left", "right"):
            ids = r.get_joint_ids(f"{side}_arm", remove_mimic=True)
            t["max_step"] = max(t["max_step"], float(np.abs(q[ids] - t["q_prev"][ids]).max()))
        P, H = self._ih_obj("pen"), self._ih_obj("holder")
        P0, H0 = np.array(t["pen0"]), np.array(t["holder0"])
        TR, TL = self._ih_tcp(q, "right"), self._ih_tcp(q, "left")
        t["tcp_min_z"] = min(t["tcp_min_z"], float(TR[2, 3] - tz), float(TL[2, 3] - tz))
        gR, gL = self._ih_gn(q, lim, "right"), self._ih_gn(q, lim, "left")
        bR, bL = m["bounds"]["right"], m["bounds"]["left"]
        if k < m["L_kc"]:
            t["pen_max_dz"] = max(t["pen_max_dz"], float(P[2, 3] - P0[2, 3]))
        if bR["close"][1] + 3 <= k < m["R_ko"]:
            h = t["hold"]["right"]; h[0], h[1] = min(h[0], gR), max(h[1], gR)
        if m["L_kc"] + 3 <= k < m["L_ko"]:
            h = t["hold"]["left"]; h[0], h[1] = min(h[0], gL), max(h[1], gL)
        hl = self._ih_cfg.get("accept", {})
        if m["L_kc"] <= k < m["R_ko"] and hl.get("hold_lo", 0.14) <= gR <= hl.get("hold_hi", 0.32) and hl.get("hold_lo", 0.14) <= gL <= hl.get("hold_hi", 0.32):
            t["both_hold"] += 1
        # pen rotation in each hand (relative pose to the TCP, from just after the close to the release)
        for side, TT, k0, k1 in (("right", TR, bR["close"][1] + 3, m["R_ko"]), ("left", TL, m["L_kc"] + 3, m["L_ko"])):
            if k0 <= k < k1:
                rel = np.linalg.inv(TT) @ P
                if side not in t["rel"]:
                    t["rel"][side] = rel.tolist()
                else:
                    R0 = np.array(t["rel"][side])[:3, :3]
                    ang = math.degrees(math.acos(float(np.clip((np.trace(R0.T @ rel[:3, :3]) - 1) / 2, -1, 1))))
                    t["rot_in_hand"][side] = max(t["rot_in_hand"][side], ang)
        hd = float(np.linalg.norm(H[:2, 3] - H0[:2, 3])); ht = math.degrees(math.acos(float(np.clip(abs(H[2, 1]), -1, 1))))
        t["holder_dxy"] = max(t["holder_dxy"], hd)
        t["holder_tilt"] = max(t["holder_tilt"], ht)
        if "holder_bump" not in t and (hd > 0.003 or ht > 2.0):  # first step the holder is pushed, with both arms' phases
            ph = {sd: next((n for n, (a_, b_) in m["bounds"][sd].items() if a_ <= k < b_), "end") for sd in ("left", "right")}
            t["holder_bump"] = {"step": k, "left": ph["left"], "right": ph["right"], "dxy": hd, "tilt": ht}
        # end state of the real demos (evaluated every step; the last value counts)
        lo, hi, ax = self._ih_pen_ends(P)
        hs = m["layout"].get("holder_scale", 1.0)
        rim = H[2, 3] + HOLDER["h"] * hs
        in_xy = float(np.hypot(lo[0] - H[0, 3], lo[1] - H[1, 3]))
        tilt = math.degrees(math.acos(float(np.clip(ax[2], -1, 1))))
        s = m["layout"]["pen_scale"]

        def seg_dist(pnt):
            u = float(np.clip(np.dot(pnt - lo, ax), 0, 2 * s * PEN["half"]))
            return float(np.linalg.norm(pnt - (lo + u * ax)))

        dL, dR = seg_dist(TL[:3, 3]), seg_dist(TR[:3, 3])
        mv = 0.0 if t["pen_prev"] is None else float(np.linalg.norm(P[:3, 3] - np.array(t["pen_prev"])))
        t["still"] = t["still"] + 1 if mv < 0.002 else 0
        t["pen_prev"] = P[:3, 3].tolist()
        a = self._ih_cfg.get("accept", {})
        end = {"bottom_below_rim": float(rim - lo[2]), "bottom_xy": in_xy, "tilt": tilt, "gL": gL, "gR": gR, "dL": dL, "dR": dR}
        ok = (lo[2] < rim - a.get("below_rim", 0.01) and in_xy <= HOLDER["r_in"] * hs - 0.004 and tilt <= a.get("pen_tilt", 35.0)
              and gL > 0.3 and gR > 0.3 and dL >= s * PEN["r_thick"] + a.get("left_clear", 0.01) and dR >= a.get("right_clear", 0.03))
        t["end"], t["end_ok"] = end, bool(ok)
        try:
            off, _, _ = self._evaluate_task_state()
            ov = self._get_pen_holder_overlap_ok()
            t["official"] = bool(off[0]) and (ov is None or bool(ov[0]))
        except Exception:  # noqa: BLE001
            pass
        t["q_prev"] = q
        return ok

    def _ih_accept(self):
        t, m = self._ih_track, self._ih_meta
        a = self._ih_cfg.get("accept") or {}
        hold_ok = all(a.get("hold_lo", 0.14) <= t["hold"][s][0] and t["hold"][s][1] <= a.get("hold_hi", 0.32) for s in ("left", "right"))
        checks = {
            "end_state": t["end_ok"], "still": t["still"] >= a.get("still", 5), "pen_lifted": t["pen_max_dz"] >= a.get("lift", 0.05),
            "both_hold": t["both_hold"] >= a.get("both_hold", 5), "hold": hold_ok,
            "rot_in_hand": max(t["rot_in_hand"].values()) <= a.get("rot_in_hand", 15.0),
            "holder": t["holder_dxy"] <= a.get("holder_dxy", 0.01) and t["holder_tilt"] <= a.get("holder_tilt", 5.0),
            "max_step": t["max_step"] <= a.get("max_step", 0.06), "table": t["tcp_min_z"] >= a.get("tcp_min_z", -0.002),
            "length": m["T"] <= a.get("len", 450),
        }
        return {"ok": all(checks.values()), "checks": checks}

    def _ih_write_ledger(self):
        path = os.environ.get("IH_LEDGER")
        if not path or self._ih_meta is None or self._ih_track is None:
            return None
        acc = self._ih_accept()
        # is_task_success may be wrapped by the distractor event (a pushed distractor vetoes the save), as in table
        saved = bool(self.is_task_success()[0])
        t = {k: v for k, v in self._ih_track.items() if k not in ("q_prev", "rel", "pen_prev")}
        rec = {"time": time.strftime("%F %T"), "pid": os.getpid(), "seed": self.cfg.seed, "episode": self._ih_episode,
               "saved": saved, "accept": acc, "official_success": t.get("official"), "track": t, "meta": self._ih_meta,
               "plan_failures": getattr(self, "_ih_plan_failures", [])[-50:], "cam_check": getattr(self, "_ih_cam_rec", None)}
        with open(path, "a") as f:
            f.write(json.dumps(rec, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)) + "\n")
        self._ih_plan_failures = []
        return saved

    def _ih_write_abandoned(self, fails):
        """One ledger line for a layout given up after plan_attempts failed plans (saved=false, so grid counts ignore
        it): both cells and positions and the failure reasons (coordinates dropped) for per-cell statistics."""
        path = os.environ.get("IH_LEDGER")
        if not path:
            return
        ih = getattr(self, "_ih", None) or {}
        why = collections.Counter(re.sub(r"@[-0-9.,]+$", "", str(f)) for f in fails)
        rec = {"time": time.strftime("%F %T"), "pid": os.getpid(), "seed": self.cfg.seed, "episode": self._ih_episode,
               "saved": False, "reason": "abandoned", "cells": ih.get("cells"), "pen_xy": ih.get("pen_xy"),
               "holder_xy": ih.get("holder_xy"), "layout": ih, "plan_attempts": len(fails), "fail_counts": dict(why)}
        with open(path, "a") as f:
            f.write(json.dumps(rec, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)) + "\n")

    def _ih_check_cameras(self, obs, chk, options):
        """Same wrist-camera redraw as table grid9 (near-black share right after the reset)."""
        from robosynchallenge.tasks.table_rearrangement.table_rearrangement import TableRearrangementEnv

        out = TableRearrangementEnv._tr_check_cameras(self, obs, chk, options)
        self._ih_cam_rec = getattr(self, "_tr_cam_rec", None)
        return out
