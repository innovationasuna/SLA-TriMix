# ----------------------------------------------------------------------------
# item_assembly grid9 collection (2026-11-13): the demo-replay expert (demo_expert.py), docking by the interface
# geometry (tail depth in the bore, coaxial), a closed-loop in-hand correction before the tail reaches the mouth,
# acceptance (with the camera views of the docking, views.py) and the JSONL ledger (env var IA_LEDGER). The official
# ItemAssembly env is unchanged.
# ----------------------------------------------------------------------------
from __future__ import annotations

import json
import math
import os
import time

import numpy as np
import torch

from embodichain.lab.gym.utils.registration import register_env
from embodichain.lab.sim.cfg import RigidConstraintCfg
from embodichain.utils import logger

from .demo_expert import CAP_R, SIDES, TUBE, UID, ItemAssemblyDemoExpert, _rot_align, dock_geometry
from .item_assembly import ItemAssemblyEnv
from .views import top_view, wrist_cams_in_tcp, wrist_ok, wrist_views, wrist_views_at

ACCEPT = {
    "lift": 0.10,              # m: each tube lifted this much above its start at some point
    "depth": [-0.002, 0.003],  # m: tail depth in the bore relative to the planned insertion
    "radial": 0.002,           # m: tail tip off the bore axis
    "angle": 10.0,             # deg: between the tube axes
    "stable": 5,               # steps with the docked geometry and both hands holding at the end
    "hold": [0.037, 0.046],    # m: finger gap of each hand while holding (tube 40.5 mm)
    "max_step": 0.055,         # rad: largest joint change per step
    "drop_z": 0.85,            # m: a lifted tube lower than this counts as dropped
    # camera views on every docked step (live camera poses; views.py)
    "wrist_mouth_top": 25.0,   # px: right wrist image, the right nozzle mouth (lip ring) this far below the top edge
    "wrist_mouth_side": 25.0,  # px: ... and from the side edges
    "wrist_nozzle_margin": 2.0,  # px: left wrist image, the left tube's whole cap nozzle inside the image
    "wrist_plan_margin": 10.0,  # px: planning asks this much more of the wrist views (grasp and tracking spread)
    "top_margin": 30.0,        # px: top image, the right nozzle mouth this far inside the edges
    "top_visible": None,       # share of the mouth samples with a clear line of sight required (None: recorded only)
}
WELD = {"depth": [-0.002, 0.004], "radial": 0.002, "angle": 10.0}
CORRECT = {"lead": 12, "blend": 2, "max_pos": 0.015, "max_rot": 6.0, "in_pause": [2, 5]}
CAP_X0 = TUBE["cap"]["x"][0]      # tube x of the cap skirt


@register_env("ItemAssemblyGrid9", max_episode_steps=1000)
class ItemAssemblyGrid9Env(ItemAssemblyEnv):
    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self.ia_cfg = self.action_config["python_expert"]
        self.ia_meta, self.ia_track, self.ia_episode = None, None, 0
        self.ia_accept = {**ACCEPT, **(self.ia_cfg.get("accept") or {})}
        self.ia_expert = ItemAssemblyDemoExpert(self, np.random.default_rng(self.cfg.seed), self.ia_cfg.get("expert", {}))
        self.ia_expert.finger_low = self._finger_low
        self.ia_expert.finger_cap = self._finger_cap
        self.ia_expert.view_check = self._plan_views

    # ------------------------------------------------------------------ helpers
    def pose(self, uid):
        return self.sim.get_rigid_object(uid).get_local_pose(to_matrix=True)[0].cpu().numpy().astype(np.float64)

    def _clr(self):
        ex = self.ia_expert
        if not hasattr(ex, "_clr"):
            from robosynchallenge.tasks.click_bell.arm_clearance import ArmClearance

            ex._clr = ArmClearance()
        return ex._clr

    def _finger_low(self, side, q, g):
        """Lowest point of the fingers (collision mesh samples) at arm joints q and gripper opening g (0-1)."""
        ex = self.ia_expert
        self._clr()
        a = np.zeros((1, 14))
        a[:, [6, 13]] = 1.0
        o = 0 if side == "left" else 7
        a[0, o:o + 6], a[0, o + 6] = q, g
        P = ex._clr.poses(a)
        return float(ex._clr.world(P, [f"{side}_link7", f"{side}_link8"], 0)[:, 2].min())

    def _finger_cap(self, side, q, T_tube):
        """Axial gap (m) from the finger edges (collision mesh samples, opening holding the 40.5 mm body) to the cap
        skirt of the tube at T_tube, over the finger points within the cap radius (negative: they overlap the cap)."""
        ex = self.ia_expert
        self._clr()
        a = np.zeros((1, 14))
        a[:, [6, 13]] = 1.0
        o = 0 if side == "left" else 7
        a[0, o:o + 6], a[0, o + 6] = q, 0.40
        W = ex._clr.world(ex._clr.poses(a), [f"{side}_link7", f"{side}_link8"], 0)
        L = (W - T_tube[:3, 3]) @ T_tube[:3, :3]
        near = np.linalg.norm(L[:, 1:], axis=1) < CAP_R
        return float((CAP_X0 - L[near, 0]).min()) if near.any() else 1.0

    def _plan_views(self, XL, XR, rel):
        """Wrist views of the planned docked end (TCP poses XL, XR, tubes rel in the hands), with the wrist cameras as
        randomised at this reset."""
        cam = getattr(self, "_ia_cam_tcp", None)
        if cam is None:
            return True
        v = wrist_views_at(XL @ rel["left"], XR @ rel["right"], (XL @ cam["left"][0], cam["left"][1]),
                           (XR @ cam["right"][0], cam["right"][1]))
        return wrist_ok(v, self.ia_accept, extra=self.ia_accept["wrist_plan_margin"])

    def geometry(self):
        dep, rad, ang = dock_geometry(self.pose(UID["left"]), self.pose(UID["right"]))
        return {"depth": dep, "radial": rad, "angle": ang}

    # ------------------------------------------------------------------ plan
    def create_demo_action_list(self, *args, **kw):
        from .visibility import initial_visibility

        vis = initial_visibility(self)
        if not all(v["acceptable"] for v in vis.values()):
            self.write_record({"saved": False, "reason": "visibility", "layout": getattr(self, "_ia_layout", None), "visibility": vis})
            return None
        q_now = self.robot.get_qpos()[0].cpu().numpy().astype(np.float64)
        ex = self.ia_expert
        self._ia_cam_tcp = wrist_cams_in_tcp(self, {s: ex.arm[s].fk(q_now[ex.ids[s]]) for s in SIDES})
        fails, act = [], None
        for attempt in range(int(self.ia_cfg.get("plan_attempts", 3))):
            act, meta = self.ia_expert.plan()
            if act is not None:
                break
            fails.append(meta)
        if act is None:
            logger.log_warning(f"item_assembly demo replay: planning failed {[f.get('fail') for f in fails]}")
            self.write_record({"saved": False, "reason": "abandoned", "layout": getattr(self, "_ia_layout", None),
                               "plan_failures": fails})
            return None
        meta.update(visibility=vis, plan_attempts=attempt + 1, plan_failures=fails)
        self.ia_meta = meta
        q = self.robot.get_qpos()[0].cpu().numpy()
        self.ia_track = {"k": 0, "z0": {u: float(self.pose(u)[2, 3]) for u in UID.values()}, "lifted": {u: False for u in UID.values()},
                         "stable": 0, "geometry": {}, "hold": {}, "max_step": 0.0, "dropped": False, "corrections": [],
                         "weld_step": None, "q_prev": q}
        self._ia_corr_steps = self._correction_steps(act, meta)
        # the planned pose of the right tube relative to the left one at every step (kept: the corrections change the
        # right joints, not this)
        ex, rel = self.ia_expert, {s: np.array(meta["rel"][s]) for s in SIDES}
        XL = ex.arm["left"].fk_batch(np.asarray(act[:, 0:6], dtype=np.float64)) @ rel["left"]
        XR = ex.arm["right"].fk_batch(np.asarray(act[:, 7:13], dtype=np.float64)) @ rel["right"]
        self._ia_relplan = np.linalg.inv(XL) @ XR
        logger.log_info(f"item_assembly demo replay: {len(act)} steps, demo {meta['demo']}", color="green")
        self.ia_actions = torch.as_tensor(act, dtype=torch.float32)[:, None, :]
        return self.ia_actions

    def _correction_steps(self, act, meta):
        """Steps of the in-hand correction: CORRECT['lead'] steps before the axial approach (coarse, while moving), then
        twice in the pause before the insertion (both arms at rest: steady tracking offsets)."""
        mk = meta["marks"]
        return [max(0, mk["straight"] - CORRECT["lead"])] + [mk["pause"] + d for d in CORRECT["in_pause"]]

    # ------------------------------------------------------------------ step
    def step(self, action, **kwargs):
        t = self.ia_track
        if t is not None:
            k = t["k"]
            if k in getattr(self, "_ia_corr_steps", []) and t["weld_step"] is None:
                self.correct_docking(k)
            if bool(self._guijiao_attached[0]) and t["weld_step"] is None:
                self.ia_actions[k:] = self.ia_actions[max(0, k - 1)].clone()
                t["weld_step"] = k
        return super().step(action, **kwargs)

    def correct_docking(self, k):
        """The right hand's remaining targets from the tubes as they are held now: the planned relative pose of the
        right tube to the left one kept, both in-hand poses measured, and each arm's steady tracking offset (last
        command - measured joints, e.g. the sag under the tube) carried forward; blended in over CORRECT['blend'] steps."""
        from scipy.spatial.transform import Rotation, Slerp

        ex, m, t = self.ia_expert, self.ia_meta, self.ia_track
        act = self.ia_actions[:, 0].cpu().numpy().astype(np.float64)
        q = self.robot.get_qpos()[0].cpu().numpy().astype(np.float64)
        ql, qr = q[ex.ids["left"]], q[ex.ids["right"]]
        prev = act[max(0, k - 1)]
        dL, dR = prev[0:6] - ql, prev[7:13] - qr                 # commanded - reached
        rel_p = {s: np.array(m["rel"][s]) for s in SIDES}
        # measured in-hand poses; the tubes are round, so only the axis is taken from the measurement (the roll about
        # the axis stays the planned one)
        rel_a = {}
        for s, qs in (("left", ql), ("right", qr)):
            F = ex.arm[s].fk(qs)
            Tp, Tm = F @ rel_p[s], self.pose(UID[s])
            Tm2 = np.eye(4)
            Tm2[:3, :3], Tm2[:3, 3] = _rot_align(Tp[:3, 0], Tm[:3, 0]) @ Tp[:3, :3], Tm[:3, 3]
            rel_a[s] = np.linalg.inv(F) @ Tm2
        XLa = ex.arm["left"].fk_batch(act[k:, 0:6] - dL)          # as the arms will reach them
        XRa = ex.arm["right"].fk_batch(act[k:, 7:13] - dR)
        new = XLa @ rel_a["left"] @ self._ia_relplan[k:] @ np.linalg.inv(rel_a["right"])
        js = min(len(new) - 1, max(0, m["marks"]["straight"] - k))
        dpos = float(np.linalg.norm(new[js, :3, 3] - XRa[js, :3, 3]))
        drot = math.degrees(np.linalg.norm(Rotation.from_matrix(new[js, :3, :3] @ XRa[js, :3, :3].T).as_rotvec()))
        rec = {"step": k, "dpos": round(dpos, 5), "drot": round(drot, 3), "geometry": self.geometry(),
               "track_err": [round(float(np.abs(dL).max()), 5), round(float(np.abs(dR).max()), 5)]}
        if dpos > CORRECT["max_pos"] or drot > CORRECT["max_rot"]:
            rec["fail"] = "too_large"         # left as planned (the docked geometry decides the acceptance)
            t["corrections"].append(rec)
            return
        arm = ex.arm["right"]
        qs, qp = [], qr.copy()
        nb = CORRECT["blend"]
        for j in range(len(new)):
            w = min(1.0, (j + 1) / nb)
            w = w * w * (3 - 2 * w)
            P = (1 - w) * XRa[j, :3, 3] + w * new[j, :3, 3]
            Rm = Slerp([0, 1], Rotation.from_matrix([XRa[j, :3, :3], new[j, :3, :3]]))([w]).as_matrix()[0]
            T = np.eye(4)
            T[:3, :3], T[:3, 3] = Rm, P
            qn, ep, er = arm.solve(T, qp, prior=act[k + j, 7:13] - dR, mu=1e-7, iters=60, w_pos=10.0)
            if ep > 3e-4 or math.degrees(er) > 0.2 or np.abs(qn - qp).max() > 0.06:
                rec["fail"] = f"ik@{j}"
                t["corrections"].append(rec)
                return
            qs.append(qn)
            qp = qn
        act[k:, 7:13] = np.array(qs) + dR
        self.ia_actions.copy_(torch.as_tensor(act, dtype=torch.float32)[:, None, :])
        t["corrections"].append(rec)
        logger.log_info(f"item_assembly correction at {k}: {rec}")

    # ------------------------------------------------------------------ weld and tracking
    def _run_guijiao_attach_if_ready(self):
        t = self.ia_track
        if t is None or bool(self._guijiao_attached[0]):
            return
        g = self.geometry()
        ins = self.ia_expert.cfg["insertion"]
        if (WELD["depth"][0] <= g["depth"] - ins <= WELD["depth"][1] and g["radial"] <= WELD["radial"] and g["angle"] <= WELD["angle"]
                and all(t["lifted"].values())):
            c = RigidConstraintCfg(name="guijiao_weld", rigid_object_a_uid=UID["right"], rigid_object_b_uid=UID["left"],
                                   local_frame_a=None, local_frame_b=None)
            if self.sim.create_rigid_constraint(cfg=c, env_ids=torch.tensor([0], device=self.device, dtype=torch.int32)) is not None:
                self._guijiao_attached[0] = True
                t["weld_geometry"] = g
                logger.log_info(f"item_assembly welded: {g}")

    def compute_task_state(self, **kw):
        official = super().compute_task_state(**kw)
        t = getattr(self, "ia_track", None)
        if t is None:
            return official
        t["k"] += 1
        a = self.ia_accept
        g = self.geometry()
        t["geometry"] = g
        q = self.robot.get_qpos()[0].cpu().numpy()
        for s in SIDES:
            u = UID[s]
            z = float(self.pose(u)[2, 3])
            t["lifted"][u] |= z - t["z0"][u] >= a["lift"]
            if t["lifted"][u] and z < a["drop_z"]:
                t["dropped"] = True
            t["hold"][s] = float(np.abs(q[self.robot.get_joint_ids(f"{s}_eef")]).sum())
        ids = np.concatenate([self.ia_expert.ids[s] for s in SIDES])
        t["max_step"] = max(t["max_step"], float(np.abs(q[ids] - t["q_prev"][ids]).max()))
        t["q_prev"] = q
        ins = self.ia_expert.cfg["insertion"]
        ok = (a["depth"][0] <= g["depth"] - ins <= a["depth"][1] and g["radial"] <= a["radial"] and g["angle"] <= a["angle"]
              and all(t["lifted"].values()) and not t["dropped"]
              and all(a["hold"][0] <= v <= a["hold"][1] for v in t["hold"].values()))
        t["stable"] = t["stable"] + 1 if ok else 0
        if t["stable"] >= 1:
            self._track_views(q)
        # docking log: interface geometry and the drift of each tube in its hand (axis angle, mm) from the plan
        m = self.ia_meta
        if t["k"] >= m["marks"]["straight"] - 15:
            ex = self.ia_expert
            drift = []
            for s in SIDES:
                F = ex.arm[s].fk(q[ex.ids[s]].astype(np.float64))
                Tp, Tm = F @ np.array(m["rel"][s]), self.pose(UID[s])
                ang = math.degrees(math.acos(float(np.clip(Tp[:3, 0] @ Tm[:3, 0], -1, 1))))
                drift += [round(ang, 2), round(float(np.linalg.norm(Tp[:3, 3] - Tm[:3, 3])) * 1000, 1)]
            t.setdefault("dock_log", []).append([t["k"], round(g["depth"] * 1000, 2), round(g["radial"] * 1000, 2), round(g["angle"], 2)] + drift)
        t["official_success"] = bool(self._success_flag[0])
        return (torch.zeros_like(official[0]), official[1], {**official[2], "interface_geometry": g})

    def _track_views(self, q):
        """Camera views of the docking on a docked step, summarised in t['views']: steps checked, lowest right mouth
        top row (px), lowest left nozzle top row (px), smallest top-image margin (px), the top line-of-sight share and
        class on the last step, failed steps (wrist, top)."""
        t, a, ex = self.ia_track, self.ia_accept, self.ia_expert
        v = wrist_views(self)
        q14 = np.zeros(14)
        q14[0:6], q14[7:13], q14[[6, 13]] = q[ex.ids["left"]], q[ex.ids["right"]], 0.40
        tv = top_view(self, self._clr(), q14)
        cls = "visible" if tv["visible"] >= 0.7 else ("partly" if tv["visible"] >= 0.2 else "hidden")
        w_ok = wrist_ok(v, a)
        top_ok = tv["margin"] >= a["top_margin"] and (a["top_visible"] is None or tv["visible"] >= a["top_visible"])
        s = t.setdefault("views", {"n": 0, "right_mouth_top": 1e9, "left_nozzle_top": 1e9, "top_margin": 1e9,
                                   "fail": {"wrist": 0, "top": 0}})
        s["n"] += 1
        s["right_mouth_top"] = round(min(s["right_mouth_top"], v["right_mouth"]["top"]), 1)
        s["left_nozzle_top"] = round(min(s["left_nozzle_top"], v["left_nozzle"]["top"]), 1)
        s["top_margin"] = round(min(s["top_margin"], tv["margin"]), 1)
        s.update(top_visible=tv["visible"], top_class=cls, top_blockers=tv["blockers"])
        s["fail"]["wrist"] += int(not w_ok)
        s["fail"]["top"] += int(not top_ok)

    def _accept(self):
        t, m, a = self.ia_track, self.ia_meta, self.ia_accept
        checks = {"done": t["k"] >= m["T"], "stable": t["stable"] >= a["stable"], "welded": bool(self._guijiao_attached[0]),
                  "max_step": t["max_step"] <= a["max_step"], "not_dropped": not t["dropped"],
                  "lifted": all(t["lifted"].values()),
                  "wrist_view": "views" in t and t["views"]["fail"]["wrist"] == 0,
                  "top_view": "views" in t and t["views"]["fail"]["top"] == 0}
        return {"ok": all(checks.values()), "checks": checks}

    def is_task_success(self, **kw):
        if hasattr(self, "_ia_reset_accept"):
            return torch.tensor([self._ia_reset_accept], device=self.device)
        if getattr(self, "ia_track", None) is None:
            return torch.tensor([False], device=self.device)
        return torch.tensor([self._accept()["ok"]], device=self.device)

    # ------------------------------------------------------------------ ledger
    def write_record(self, rec):
        p = os.environ.get("IA_LEDGER")
        if not p:
            return
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "a") as f:
            f.write(json.dumps({"time": time.strftime("%F %T"), "pid": os.getpid(), "seed": self.cfg.seed, "episode": self.ia_episode, **rec},
                               default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x)) + "\n")

    def recorder_count(self):
        mgr = getattr(self, "dataset_manager", None)
        return max([int(fc.func.curr_episode) for cs in getattr(mgr, "_mode_functor_cfgs", {}).values() for fc in cs
                    if hasattr(fc.func, "curr_episode")], default=0)

    def reset(self, *args, **kw):
        # The parent detaches the weld before the base reset asks for success: take the final acceptance first.
        track, meta = getattr(self, "ia_track", None), getattr(self, "ia_meta", None)
        acc = self._accept() if track is not None else None
        accepted = bool(acc["ok"]) if acc is not None else False
        if accepted:
            # a distractor event may wrap is_task_success (a pushed distractor vetoes the save)
            pass
        before = self.recorder_count()
        self._ia_reset_accept = accepted
        if hasattr(self, "episode_success_status"):
            self.episode_success_status.zero_()
        self.ia_track, self.ia_meta = None, None
        try:
            obs, info = super().reset(*args, **kw)
        finally:
            del self._ia_reset_accept
        if track is not None:
            tr = {k: v for k, v in track.items() if k != "q_prev"}
            self.write_record({"accepted": accepted, "accept": acc, "saved": self.recorder_count() > before, "meta": meta, "track": tr})
            self.ia_episode += 1
        chk = self.ia_cfg.get("cam_check")
        if chk:
            from robosynchallenge.tasks.table_rearrangement.table_rearrangement import TableRearrangementEnv

            obs = TableRearrangementEnv._tr_check_cameras(self, obs, chk, (kw.get("options") or {}))
        return obs, info
