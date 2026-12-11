"""water_pouring grid9 collection environment: the official WaterPouring scene with the bottle library, the grid9
placement (grid9_scene), the demo-replay expert (demo_expert) and a per-step acceptance that is separate from the
official success (kept as official_success for comparison)."""
import json
import os
import time

import numpy as np
import torch
from embodichain.lab.gym.utils.registration import register_env

from .demo_expert import pour_frame
from .grid9_scene import geometry
from .water_pouring import WaterPouringEnv


@register_env("WaterPouringGrid9", max_episode_steps=1000)
class WaterPouringGrid9Env(WaterPouringEnv):
    def __init__(self, *args, **kwargs):
        self._water_meta = None
        self._water_track = None
        self._water_episode = 0
        super().__init__(*args, **kwargs)
        self._water_cfg = self.action_config["python_expert"]
        from .demo_expert import WaterDemoExpert
        self._water_expert = WaterDemoExpert(self, np.random.default_rng(self.cfg.seed), self._water_cfg["expert"])

    def create_demo_action_list(self, *args, **kwargs):
        failures = []
        t0 = time.monotonic()
        from .grid9_visibility import measure
        visible = measure(self)
        self._water_layout["visibility"] = visible
        if self._water_cfg.get("visibility"):
            bad = [u for u, thr in self._water_cfg["visibility"].items() if visible["objects"][u]["visible_fraction"] < thr]
            if bad:
                self.write_record({"kind": "plan_failure", "failures": [{"fail": "visibility", "objects": bad}],
                                   "layout": self._water_layout, "seconds": time.monotonic() - t0})
                return None
        ex = self._water_expert
        # the bottle can change every reset: never reuse another bottle's collision hulls
        if hasattr(ex, "_water_clr") and ex._water_clr.geometry_key != self._water_geometry_key:
            del ex._water_clr
        for i in range(int(self._water_cfg.get("plan_attempts", 3))):
            act, meta = ex.plan()
            if act is not None:
                meta.update(plan_attempts=i + 1, plan_seconds=time.monotonic() - t0, plan_failures=failures)
                self._water_meta = meta
                self._water_actions = act.copy()
                self.start_track()
                print("WATER_PLAN_OK", len(act), json.dumps({"attempts": i + 1, "seconds": round(meta["plan_seconds"], 1),
                                                            "demo": meta["demo"], "bottle": self._water_geometry_key}), flush=True)
                return torch.as_tensor(act, dtype=torch.float32)[:, None, :]
            failures.append(meta)
            print("WATER_PLAN_FAIL", i, json.dumps(meta, default=str)[:2000], flush=True)
        self.write_record({"kind": "plan_failure", "failures": failures, "layout": self._water_layout,
                           "seconds": time.monotonic() - t0})
        return None

    def obj(self, uid):
        return self.sim.get_rigid_object(uid).get_local_pose(to_matrix=True)[0].cpu().numpy().astype(float)

    def start_track(self):
        self._water_track = {
            "k": 0, "initial": {u: self.obj(u) for u in ("cup", "bottle")}, "max_lift": {"cup": 0.0, "bottle": 0.0},
            "first_lift": {"cup": None, "bottle": None}, "first_tilt45": None, "pour_run": 0, "pour_longest": 0,
            "stable": 0, "max_angle": 0.0, "fallen": False, "hold": {"left": [], "right": []},
            "slip": {u: {"max_m": 0.0, "max_deg": 0.0} for u in ("cup", "bottle")}, "_slip_ref": {}, "previous": None,
            "end_ok": False, "official_success": False, "official_poured": False, "official_grasp_started": False,
            "official_grasp_lost": False, "release_move": {"cup": 0.0, "bottle": 0.0},
            "release_angle": {"cup": 0.0, "bottle": 0.0}, "mouth_delta_at_pour": None, "pour_mouth": [], "cap_view": []}
        self._water_states = []
        self._water_objects = {u: [] for u in ("cup", "bottle")}
        self._water_checked = False

    def gap(self, side):
        ids = self.robot.get_joint_ids(side + "_eef")
        return float(self.robot.get_qpos()[0, ids].abs().sum().cpu())

    def track_step(self):
        t = self._water_track
        g = geometry(self)
        poses = {u: self.obj(u) for u in ("cup", "bottle")}
        ends, tilts, bottoms = {}, {}, {}
        for uid in poses:
            self._water_objects[uid].append(poses[uid].copy())
        for u, T in poses.items():
            axis = T[:3, :3] @ g[u]["axis_vector"]
            tilts[u] = float(np.degrees(np.arccos(np.clip(axis[2], -1, 1))))
            v = g[u]["vertices"] @ T[:3, :3].T + T[:3, 3]
            bottoms[u] = float(v[:, 2].min())
            ends[u] = T[:3, :3] @ g[u]["mouth"] + T[:3, 3]
            t["max_lift"][u] = max(t["max_lift"][u], float(T[2, 3] - t["initial"][u][2, 3]))
            # lifted = 1.5 cm up (closing the gripper on a tapered grip can push the bottle up ~5 mm)
            if t["first_lift"][u] is None and T[2, 3] - t["initial"][u][2, 3] >= self._water_cfg.get("accept", {}).get("lift_m", 0.015):
                t["first_lift"][u] = t["k"]
        if t["first_tilt45"] is None and tilts["bottle"] > 45:
            t["first_tilt45"] = t["k"]
        mouth, rim = ends["bottle"], ends["cup"]
        acc = self._water_cfg.get("accept", {})
        dmo = mouth - rim
        pour = tilts["bottle"] >= acc.get("angle_deg", 85) and np.linalg.norm(dmo[:2]) <= acc.get("mouth_xy_m", 0.05) and dmo[2] > 0
        if tilts["bottle"] >= acc.get("angle_deg", 85):
            along, lat = pour_frame(dmo, poses["bottle"][:3, :3] @ g["bottle"]["axis_vector"])
            t["pour_mouth"].append([round(float(along[0]), 4), round(float(lat[0]), 4), round(float(dmo[2]), 4)])
            t["cap_view"].append(self.cap_in_left_view(poses["bottle"], g))
            # "demo": the mouth on the bottle's side of the cup centre (along the pour direction) and not far to the side,
            # as in the real pours
            if acc.get("mouth_mode", "centre") == "demo":
                pour = pour and along[0] <= acc.get("along_max_m", 0.01) and abs(lat[0]) <= acc.get("lateral_m", 0.03)
        t["pour_run"] = t["pour_run"] + 1 if pour else 0
        t["pour_longest"] = max(t["pour_longest"], t["pour_run"])
        if tilts["bottle"] > t["max_angle"]:
            t["max_angle"] = tilts["bottle"]
            t["mouth_delta_at_pour"] = (mouth - rim).tolist()
        t["fallen"] |= tilts["cup"] > 45 or any(bottoms[u] < 0.815 for u in poses)
        # official compatibility predicate with this bottle's mouth / axis
        right_wrist = self.robot.get_link_pose("right_link6", to_matrix=True)[0, :3, 3].cpu().numpy()
        held_official = np.linalg.norm(poses["bottle"][:3, 3] - right_wrist) < 0.30 and (
            poses["bottle"][2, 3] > t["initial"]["bottle"][2, 3] + 0.03 or t["official_grasp_started"])
        to_cup = poses["cup"][:3, 3] - mouth
        relative = (np.linalg.norm(to_cup[:2]) < 0.08 and poses["cup"][2, 3] + 0.04 < mouth[2] < poses["cup"][2, 3] + 0.30
                    and (poses["bottle"][:3, :3] @ g["bottle"]["axis_vector"])[:2] @ to_cup[:2] > -0.02)
        t["official_grasp_started"] |= bool(held_official)
        t["official_grasp_lost"] |= t["official_grasp_started"] and not held_official
        t["official_poured"] |= bool(held_official and 45 < tilts["bottle"] < 120 and relative and tilts["cup"] < 45)
        t["official_success"] |= bool(t["official_poured"] and held_official and tilts["bottle"] < 45 and not t["official_grasp_lost"] and tilts["cup"] < 45)
        held = {s: self.gap(s) for s in ("left", "right")}
        b = self._water_meta["bounds"]
        k = t["k"]
        for s in held:
            if b[s]["close"][1] + 3 <= k < b[s]["open"][0]:
                t["hold"][s].append(held[s])
        q = self.robot.get_qpos()[0].cpu().numpy()
        ids = self._water_expert.ids
        state = np.r_[q[ids["left"]], held["left"] / 0.1, q[ids["right"]], held["right"] / 0.1]
        self._water_states.append(state)
        dist = {}
        for s, u in [("left", "cup"), ("right", "bottle")]:
            F = self._water_expert.fk(s, state[:6] if s == "left" else state[7:13])
            tcp = F[:3, 3]
            if b[s]["close"][1] + 3 <= k < b[s]["place"][0]:
                rel = np.linalg.inv(F) @ poses[u]
                if u not in t["_slip_ref"]:
                    t["_slip_ref"][u] = rel.copy()
                ref = t["_slip_ref"][u]
                d = float(np.linalg.norm(rel[:3, 3] - ref[:3, 3]))
                ang = float(np.degrees(np.arccos(np.clip((np.trace(rel[:3, :3] @ ref[:3, :3].T) - 1) / 2, -1, 1))))
                t["slip"][u]["max_m"] = max(t["slip"][u]["max_m"], d)
                t["slip"][u]["max_deg"] = max(t["slip"][u]["max_deg"], ang)
            v = g[u]["vertices"] @ poses[u][:3, :3].T + poses[u][:3, 3]
            dist[s] = float(np.linalg.norm(v - tcp, axis=1).min())
        speed = 0 if t["previous"] is None else max(np.linalg.norm(poses[u][:3, 3] - t["previous"][u][:3, 3]) for u in poses)
        end = (all(tilts[u] <= acc.get("final_tilt_deg", 5) and abs(bottoms[u] - 0.825) < 0.01 for u in poses)
               and all(held[s] > 0.065 and dist[s] > 0.03 for s in held) and speed < 0.001)
        t["stable"] = t["stable"] + 1 if end else 0
        t["end_ok"] = t["stable"] >= acc.get("stable_steps", 10)
        if k >= b["right"]["upright"][1] + 5 and tilts["bottle"] > 45:
            t["fallen"] = True
        for side, uid in [("left", "cup"), ("right", "bottle")]:
            rel_k = b[side]["open"][0]
            if k >= rel_k and len(self._water_objects[uid]) > rel_k:
                ref_pose = self._water_objects[uid][max(0, rel_k - 1)]
                t["release_move"][uid] = max(t["release_move"][uid], float(np.linalg.norm(poses[uid][:3, 3] - ref_pose[:3, 3])))
                # tilt added by the release (an object held a few degrees off upright that settles upright is fine)
                refaxis = ref_pose[:3, :3] @ g[uid]["axis_vector"]
                axis = poses[uid][:3, :3] @ g[uid]["axis_vector"]
                tilt0 = float(np.degrees(np.arccos(np.clip(refaxis[2], -1, 1))))
                t["release_angle"][uid] = max(t["release_angle"][uid], tilts[uid] - tilt0)
        t["previous"] = poses
        t["last"] = {"position": {u: poses[u][:3, 3].tolist() for u in poses}, "tilt": tilts, "bottom": bottoms, "gap": held,
                     "tcp_distance": dist, "mouth_delta": (mouth - rim).tolist()}
        t["k"] += 1
        return self.accept()["ok"]

    def accept(self):
        t = self._water_track
        if t is None:
            return {"ok": False, "checks": {}}
        acc = self._water_cfg.get("accept", {})
        checks = {"cup_lift": t["max_lift"]["cup"] >= 0.05, "bottle_lift": t["max_lift"]["bottle"] >= 0.10,
                  "pour": t["pour_longest"] >= acc.get("pour_steps", 10), "stable_release": t["end_ok"],
                  "not_fallen": not t["fallen"]}
        first = t["first_lift"]
        both = all(first[u] is not None for u in first)
        # the replayed demo decides the order: where its cup leaves the table clearly first, so must the simulated one
        if self._water_meta.get("cup_first_required", True):
            checks["cup_first"] = both and first["cup"] < first["bottle"]
        checks["lift_before_tilt"] = both and t["first_tilt45"] is not None and max(first.values()) < t["first_tilt45"]
        if self._water_cfg["expert"].get("clearance", True):
            checks["clearance"] = not (t.get("executed_clearance") or {"fail": ["not_checked"]})["fail"]
        checks["release_motion"] = max(t["release_move"].values()) <= acc.get("release_move_m", 0.01)
        checks["release_angle"] = max(t["release_angle"].values()) <= acc.get("release_angle_deg", 5)
        return {"ok": all(checks.values()), "checks": checks}

    def compute_task_state(self, **kwargs):
        if self._water_track is not None:
            self.track_step()
        z = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        return z, z, {}

    def finalize_checks(self):
        if self._water_track is None or self._water_checked:
            return
        if self._water_track["k"] < self._water_meta["T"]:
            return
        self._water_checked = True
        if self._water_cfg["expert"].get("clearance", True):
            from .grid9_clearance import WaterClearance
            checker = getattr(self._water_expert, "_water_clr", None) or WaterClearance(self)
            self._water_track["executed_clearance"] = checker.check(self._water_states, self._water_meta,
                                                                    self._water_track["initial"], self._water_objects)

    def is_task_success(self, **kwargs):
        self.finalize_checks()
        return torch.tensor([self.accept()["ok"]], dtype=torch.bool, device=self.device)

    def write_record(self, rec):
        rec = {"time": time.strftime("%F %T"), "pid": os.getpid(), "seed": self.cfg.seed, "episode": self._water_episode, **rec}
        path = os.environ.get("WATER_LEDGER")
        if path:
            with open(path, "a") as f:
                f.write(json.dumps(rec, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x)) + "\n")

    def cap_in_left_view(self, Tb, g):
        """The bottle's cap end centre in the left wrist image now: (u, v, in view with the expert's margin)."""
        from .demo_expert import CAM_H, CAM_W
        ax = Tb[:3, :3] @ g["bottle"]["axis_vector"]
        cap = Tb[:3, :3] @ g["bottle"]["mouth"] + Tb[:3, 3] + self._water_expert.cfg["cap_end"] * ax
        cam = self.sim.get_sensor("cam_left_wrist")
        T = cam.get_arena_pose(to_matrix=True)[0].cpu().numpy().astype(np.float64).copy()
        T[:3, 1:3] *= -1
        K = cam.get_intrinsics()[0].cpu().numpy().astype(np.float64)
        p = (cap - T[:3, 3]) @ T[:3, :3]
        if p[2] <= 1e-6:
            return [None, None, False]
        u, v = (K @ p)[:2] / p[2]
        m = self._water_expert.cfg["cap_view_margin_px"]
        return [round(float(u), 1), round(float(v), 1), bool(m <= u <= CAM_W - 1 - m and m <= v <= CAM_H - 1 - m)]

    def finish_record(self):
        if self._water_meta is not None and self._water_track is not None:
            self.finalize_checks()
            t = {k: v for k, v in self._water_track.items() if k not in ("initial", "previous", "hold", "_slip_ref", "cap_view")}
            # the cap end in the left wrist view over the pour steps (recorded, not an acceptance check)
            cv = self._water_track["cap_view"]
            run = best = 0
            for x in cv:
                run = run + 1 if x[2] else 0
                best = max(best, run)
            inv = [x for x in cv if x[0] is not None]
            near = min(inv, key=lambda x: (x[0] - 320) ** 2 + (x[1] - 240) ** 2, default=None)
            t["left_cap_exec"] = {"pour_steps": len(cv), "steps_in_view": int(sum(x[2] for x in cv)), "longest_in_view": int(best),
                                  "px_nearest_centre": None if near is None else near[:2],
                                  "target": (self._water_meta.get("left_cap") or {}).get("target")}
            t["hold_mm"] = {s: [1000 * x for x in np.percentile(a, [0, 10, 50, 90, 100]).tolist()] if a else []
                            for s, a in self._water_track["hold"].items()}
            saved = bool(self.is_task_success()[0])
            trace = os.environ.get("WATER_TRACE_DIR")
            if trace:
                os.makedirs(trace, exist_ok=True)
                np.savez_compressed(os.path.join(trace, f"episode_{self._water_episode:04d}.npz"), actions=self._water_actions,
                                    states=np.asarray(self._water_states), cup=np.asarray(self._water_objects["cup"]),
                                    bottle=np.asarray(self._water_objects["bottle"]))
            self.write_record({"saved": saved, "accept": self.accept(), "meta": self._water_meta, "track": t,
                               "look": getattr(self, "_water_bottle_look", None)})
            self._water_episode += 1

    def reset(self, seed=None, options=None):
        if self._water_meta is None:
            self._water_track = None
        self.finish_record()
        obs, info = super().reset(seed=seed, options=options)
        self._water_meta = None
        self._water_track = None
        return obs, info
