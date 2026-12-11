#!/usr/bin/env python3
"""RoboSyn 真机实验网页（5060Ti）。在系统 ROS2 环境运行：
  source /opt/ros/humble/setup.bash && source ~/piper_ros/install/setup.bash
  python3 app.py [--port 8780]
功能：实时相机、机械臂状态；在中间相机画面上标物体位置（经标定换算到桌面坐标）；虚拟桌面（官方抓取点、可达范围）；
启停推理服务（serve_pi05.py）和部署节点（deploy_node_pi05.py）、回零/起始姿态；每次实验录三路视频（10 fps）、关节和
夹爪尖轨迹、部署日志；记录成功/失败和实验条件；网页回放。
"""
import argparse
import glob
import json
import os
import re
import shutil
import signal
import subprocess
import threading
import time
from datetime import datetime

import cv2
import numpy as np
import requests
from flask import Flask, Response, abort, jsonify, request, send_file, send_from_directory

LAB = os.path.dirname(os.path.abspath(__file__))
import sys; sys.path.insert(0, LAB); sys.path.insert(1, os.path.join(LAB, "pylib"))   # pylib：onnxruntime 等（pip --target --no-deps）
DEPLOY = "/data/robosyn/deploy"
REPO = "/data/robosyn/RoboSynChallenge"
CKPT_ROOT = "/data/robosyn/checkpoints/pi05"
EXP = os.path.join(LAB, "experiments")
DATA = os.path.join(LAB, "data")
LOGS = os.path.join(LAB, "logs")
SERVE_URL = "http://127.0.0.1:2100"
CAMS = ("left", "middle", "right")
FPS_REC = 10.0
for d in (EXP, LOGS):
    os.makedirs(d, exist_ok=True)


def load_json(name, default=None):
    p = os.path.join(DATA, name)
    return json.load(open(p)) if os.path.exists(p) else default


def save_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


ROBOT = load_json("robot.json", {"base_left": [0.233, 0.30], "base_right": [0.233, -0.30], "tcp_offset": 0.143})


def quat_to_tool_z(x, y, z, w):
    return np.array([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)])


def _bj():
    """北京时间 HH:MM:SS（5060Ti 系统时钟是 UTC）。"""
    return time.strftime("%H:%M:%S", time.gmtime(time.time() + 8 * 3600))


# PiPER 关节限位（rad），与部署节点 LIMITS 相同
JLIM = np.deg2rad(np.array([[-154, 154], [0, 195], [-175, 0], [-106, 106], [-75, 75], [-100, 100]], float))


# ---------------------------------------------------------------- ROS hub
class Hub:
    def __init__(self):
        import rclpy
        from cv_bridge import CvBridge
        from geometry_msgs.msg import PoseStamped
        from rclpy.node import Node
        from sensor_msgs.msg import Image, JointState
        rclpy.init()
        self.node = Node("robosyn_lab")
        self.bridge = CvBridge()
        self.lock = threading.Lock()
        self.msg = {}
        self.cam_t = {}
        self.cam_n = {c: 0 for c in CAMS}
        self.t0 = time.time()
        self.joint = {}
        self.pose = {}
        self.drive_gen = {}
        self.path_prog = None       # drive_path 的进度（相机视角对齐用）
        self.link = {a: {"lost_since": None, "back_at": None, "note": "", "note_t": 0, "bad": False} for a in ("left", "right")}
        # 11-06 23:5x 用户要求关掉（怀疑影响初始化/使能）；需要时把下一行取消注释
        # threading.Thread(target=self._link_watch, daemon=True).start()
        for c in CAMS:
            self.node.create_subscription(Image, f"/dualpiper/{c}_camera/color/image_raw", lambda m, c=c: self._img(m, c), 1)
        for a in ("left", "right"):
            self.node.create_subscription(JointState, f"/joint_states_{a}", lambda m, a=a: self._js(m, a), 1)
            self.node.create_subscription(PoseStamped, f"/end_pose_stamped_{a}", lambda m, a=a: self._pose(m, a), 1)
        self.JointState = JointState
        self.pub = {a: self.node.create_publisher(JointState, f"/joint_ctrl_cmd_{a}", 1) for a in ("left", "right")}
        threading.Thread(target=rclpy.spin, args=(self.node,), daemon=True).start()

    def command(self, arm, q6, gripper_m=0.0, speed=10):
        """发一个关节目标（与 home.sh 相同的消息格式，速度百分比 speed）。"""
        m = self.JointState()
        m.name = [f"joint{i}" for i in range(1, 8)]
        m.position = [float(x) for x in q6] + [float(gripper_m)]
        m.velocity = [0.0] * 6 + [float(speed)]
        m.effort = [0.0] * 6 + [1.0]          # 夹爪力 1.0（11-10 由 0.5 改，与 AgileX SDK/piper_ros 默认 1000 一致）
        for _ in range(3):
            self.pub[arm].publish(m)
            time.sleep(0.05)

    def drive(self, arm, q6, gripper_m=0.0, speed=10, tol=0.01, timeout=30.0):
        """反复发同一个目标（每 0.5 s），直到 6 个关节都到位（<tol rad）或超时。
        单发一条指令时机械臂节点偶尔收不到（11-06 实测回零要点 2–3 次），所以一直重发到位。
        同一手臂的新指令、开始实验、停止都会让旧的这次作废。"""
        gen = self.drive_gen[arm] = self.drive_gen.get(arm, 0) + 1

        def run():
            t0 = time.time()
            while self.drive_gen.get(arm) == gen and time.time() - t0 < timeout:
                if STATE.get("trial") or PROCS.deploy_running():
                    return
                self.command(arm, q6, gripper_m, speed)
                time.sleep(0.5)
                js = self.joint.get(arm)
                if js and time.time() - js[1] < 1.0 and max(abs(a - b) for a, b in zip(js[0][:6], q6)) < tol:
                    return
        threading.Thread(target=run, daemon=True).start()

    def _link_watch(self):
        """手臂断联后恢复（重插 CAN、重启节点）时：读数在关节限位内就自动回零；超出限位不自动动，只提示。
        11-06 23:43 右臂重连后读数 j2 -137°、j3 +90°（都在机械限位之外），按这种读数回零会走到错误的位置。
        网页启动 5 s 后仍没有读数的手臂也按断开处理，之后上线同样检查并自动回零。"""
        while True:
            time.sleep(0.2)
            now = time.time()
            for a in ("left", "right"):
                L, js = self.link[a], self.joint.get(a)
                if not js:
                    if now - self.t0 > 5 and L["lost_since"] is None:   # 网页启动 5 s 后还没读数：按断开处理，上线后同样自动回零
                        name = "左臂" if a == "left" else "右臂"
                        L.update(lost_since=now, note=f"{name}离线（{_bj()}）", note_t=now, bad=True)
                    continue
                q, t = js
                name = "左臂" if a == "left" else "右臂"
                if now - t > 1.5:
                    if L["lost_since"] is None:
                        L.update(lost_since=t, back_at=None, note=f"{name}断开（{_bj()}）", note_t=now, bad=True)
                    continue
                if L["lost_since"] is None:
                    continue
                if L["back_at"] is None:
                    L["back_at"] = now
                    continue
                if now - L["back_at"] < 1.0:          # 恢复后等 1 s 再看读数
                    continue
                bad = [(i + 1, round(float(np.rad2deg(q[i])))) for i in range(6)
                       if not (JLIM[i, 0] - 0.05 <= q[i] <= JLIM[i, 1] + 0.05)]
                if bad:
                    note = (f"{name}重连后读数超出关节限位（" + "、".join(f"关节{j} {d}°" for j, d in bad) +
                            "），读数可能不对，没有自动回零。手动回零前先确认手臂实际姿态。")
                elif STATE.get("trial") or PROCS.deploy_running():
                    note = f"{name}重连了，但实验还在运行，没有自动回零"
                else:
                    self.drive(a, [0.0] * 6, 0.1, 10)
                    note = f"{name}重连后已自动回零（{_bj()}，速度 10%）"
                L.update(lost_since=None, back_at=None, note=note, note_t=now, bad=bool(bad))
                print(f"[link] {note}", flush=True)

    def cancel_drive(self):
        for a in ("left", "right"):
            self.drive_gen[a] = self.drive_gen.get(a, 0) + 1

    def drive_path(self, wps, name, speed=10, tol_mid=0.03, tol_end=0.01, timeout=30.0):
        """两臂一起依次走过路点 [{"left": 6 个关节 rad + 夹爪 m, "right": …}, …]。每个路点像 drive 一样每 0.5 s 重发，
        两臂 6 个关节都到位（中间路点 <tol_mid rad，最后一个 <tol_end）再走下一个；某个路点 timeout 秒没到位就中止，不再发指令。
        开始时两臂 drive_gen 各加一；之后任一臂的 drive_gen 变了（新指令、停止按钮、回零、开始实验）或实验在运行，立即退出。"""
        gen = {a: self.drive_gen.get(a, 0) + 1 for a in ("left", "right")}
        self.drive_gen.update(gen)
        prog = self.path_prog = {"name": name, "n": len(wps), "i": 0, "state": "moving", "msg": "", "t": time.time()}

        def stop_reason():
            if any(self.drive_gen.get(a) != gen[a] for a in gen):
                return "被新的指令或停止按钮打断"
            if STATE.get("trial") or PROCS.deploy_running():
                return "实验开始了"
            return None

        def at(a, q6, tol):
            js = self.joint.get(a)
            return bool(js) and time.time() - js[1] < 1.0 and max(abs(x - y) for x, y in zip(js[0][:6], q6)) < tol

        def run():
            for i, w in enumerate(wps):
                prog["i"] = i + 1
                tol = tol_end if i == len(wps) - 1 else tol_mid
                t0 = time.time()
                while True:
                    r = stop_reason()
                    if r:
                        prog.update(state="cancelled", msg=f"停在第 {i + 1}/{len(wps)} 个路点：{r}")
                        return
                    if all(at(a, w[a][:6], tol) for a in ("left", "right")):
                        break
                    if time.time() - t0 > timeout:
                        prog.update(state="timeout", msg=f"第 {i + 1}/{len(wps)} 个路点 {timeout:.0f} s 没到位，已中止（不再发指令）")
                        return
                    for a in ("left", "right"):
                        if a == "right" and stop_reason():   # 两臂之间再查一次：打断后一条也不再发
                            break
                        self.command(a, w[a][:6], w[a][6], speed)
                    time.sleep(0.5)
            prog.update(state="done", msg="已到位")
        threading.Thread(target=run, daemon=True).start()

    def _img(self, m, c):
        with self.lock:
            self.msg[c] = m
        self.cam_t[c] = time.time()
        self.cam_n[c] += 1

    def _js(self, m, a):
        self.joint[a] = ([float(x) for x in m.position[:7]], time.time())

    def _pose(self, m, a):
        p, o = m.pose.position, m.pose.orientation
        self.pose[a] = ((p.x, p.y, p.z), (o.x, o.y, o.z, o.w), time.time())

    def frame(self, c):
        with self.lock:
            m = self.msg.get(c)
        return None if m is None else self.bridge.imgmsg_to_cv2(m, "bgr8")

    def tcp_world(self, a):
        if a not in self.pose:
            return None
        (px, py, pz), q, t = self.pose[a]
        tz = quat_to_tool_z(*q)
        tcp = np.array([px, py, pz]) + ROBOT["tcp_offset"] * tz
        bx, by = ROBOT["base_" + a]
        tilt = float(np.degrees(np.arccos(np.clip(-tz[2], -1, 1))))
        return {"x": float(tcp[0] + bx), "y": float(tcp[1] + by), "z": float(tcp[2]), "tilt_deg": tilt, "age": time.time() - t}

    def status(self):
        now = time.time()
        cams = {c: {"fps": self.cam_n[c] / max(now - self.t0, 1e-3), "age": now - self.cam_t[c],
                    "w": self.msg[c].width, "h": self.msg[c].height} for c in CAMS if c in self.cam_t}
        arms = {a: {"q": q, "age": now - t, "tcp": self.tcp_world(a)} for a, (q, t) in self.joint.items()}
        notes = [{"arm": a, "text": L["note"], "bad": L["bad"]} for a, L in self.link.items() if L["note"] and now - L["note_t"] < 600]
        return {"cams": cams, "arms": arms, "arm_notes": notes}


# ---------------------------------------------------------------- recorder
class Recorder:
    def __init__(self, hub, outdir):
        self.hub, self.outdir = hub, outdir
        self.stop_ev = threading.Event()
        self.writers = {}
        self.n = 0
        self.th = threading.Thread(target=self.run, daemon=True)
        self.th.start()

    def run(self):
        jl = open(os.path.join(self.outdir, "joints.jsonl"), "w")
        nxt = time.time()
        while not self.stop_ev.is_set():
            t = time.time()
            for c in CAMS:
                img = self.hub.frame(c)
                if img is None:
                    continue
                if c not in self.writers:
                    h, w = img.shape[:2]
                    self.writers[c] = cv2.VideoWriter(os.path.join(self.outdir, f"raw_{c}.avi"),
                                                      cv2.VideoWriter_fourcc(*"MJPG"), FPS_REC, (w, h))
                self.writers[c].write(img)
            rec = {"t": t, "i": self.n}
            for a in ("left", "right"):
                if a in self.hub.joint:
                    rec["q_" + a] = self.hub.joint[a][0]
                tcp = self.hub.tcp_world(a)
                if tcp:
                    rec["tcp_" + a] = [round(tcp["x"], 4), round(tcp["y"], 4), round(tcp["z"], 4)]
            jl.write(json.dumps(rec) + "\n")
            self.n += 1
            nxt += 1.0 / FPS_REC
            time.sleep(max(0.0, nxt - time.time()))
        for w in self.writers.values():
            w.release()
        jl.close()

    def stop(self):
        self.stop_ev.set()
        self.th.join(timeout=5)
        return self.n


# ---------------------------------------------------------------- processes
def pids(pattern):
    out = subprocess.run(["pgrep", "-f", pattern], capture_output=True, text=True).stdout.split()
    return [int(p) for p in out if int(p) != os.getpid()]


def stop_pids(ps, timeout=4.0):
    for p in ps:
        try:
            os.kill(p, signal.SIGINT)
        except ProcessLookupError:
            pass
    t = time.time()
    while time.time() - t < timeout and any(os.path.exists(f"/proc/{p}") for p in ps):
        time.sleep(0.1)
    for p in ps:
        if os.path.exists(f"/proc/{p}"):
            try:
                os.kill(p, signal.SIGKILL)
            except ProcessLookupError:
                pass


def serve_health():
    try:
        return requests.get(SERVE_URL + "/health", timeout=1.5).json()
    except Exception:
        return None


class Procs:
    def __init__(self):
        self.serve_log = None
        self.serve_req = None
        self.deploy = None
        self.lock = threading.Lock()

    def start_serve(self, task, ckpt):
        stop_pids(pids("[s]erve_pi05.py"))
        self.serve_log = os.path.join(LOGS, time.strftime(f"serve_%Y%m%d_%H%M%S_{task}.log"))
        cmd = (f"source {REPO}/scripts/activate.sh pi05 && cd {DEPLOY} && XLA_PYTHON_CLIENT_PREALLOCATE=false "
               f"exec python serve_pi05.py --task {task} --ckpt {ckpt}")
        subprocess.Popen(["bash", "-c", cmd], stdout=open(self.serve_log, "w"), stderr=subprocess.STDOUT,
                         stdin=subprocess.DEVNULL, start_new_session=True)
        self.serve_req = {"task": task, "ckpt": ckpt, "t": time.time()}

    def stop_serve(self):
        stop_pids(pids("[s]erve_pi05.py"))
        self.serve_req = None

    def serve_state(self):
        h = serve_health()
        running = bool(pids("[s]erve_pi05.py"))
        st = {"running": running, "ready": h is not None, "health": h, "requested": self.serve_req}
        if self.serve_log and os.path.exists(self.serve_log):
            tail = open(self.serve_log, errors="replace").read()[-3000:].splitlines()
            st["log_tail"] = [l for l in tail if "WARNING" not in l or "clamped" in l][-8:]
            st["error"] = any("Traceback" in l or "Error" in l for l in tail) and not h
        return st

    def deploy_running(self):
        return bool(pids("[d]eploy_node_pi05.py"))


HUB = None
PROCS = Procs()
STATE = {"trial": None, "recorder": None}
STATE_LOCK = threading.Lock()


# ---------------------------------------------------------------- trials
def trial_dir(tid):
    if not re.fullmatch(r"[0-9]{8}_[0-9]{6}_[a-z_]+", tid or ""):
        abort(404)
    d = os.path.join(EXP, tid)
    if not os.path.isdir(d):
        abort(404)
    return d


def read_meta(tid):
    return json.load(open(os.path.join(trial_dir(tid), "meta.json")))


def write_meta(tid, meta):
    save_json(os.path.join(trial_dir(tid), "meta.json"), meta)


def finalize(tid):
    """部署节点结束后：停录像、复制部署日志、后台转码。"""
    with STATE_LOCK:
        if STATE["trial"] != tid:
            return  # 已经收尾过（停止按钮和进程退出可能同时触发）
        rec = STATE["recorder"]
        STATE["recorder"] = None
        STATE["trial"] = None
    d = trial_dir(tid)
    meta = read_meta(tid)
    if rec:
        meta["frames"] = rec.stop()
    meta["ended"] = time.time()
    meta["status"] = "stopped"
    logs = sorted(glob.glob(os.path.join(d, "deploy_*.jsonl")))
    meta["deploy_logs"] = [os.path.basename(x) for x in logs]
    for x in logs:                      # 部署节点自己停下时（超时、数据中断）写的原因
        for line in open(x, errors="replace"):
            if '"stop_reason"' in line:
                try:
                    meta["stop_reason"] = json.loads(line)["stop_reason"]
                except ValueError:
                    pass
    meta["video"] = "transcoding"
    write_meta(tid, meta)

    def tx():
        cmd = f"source {REPO}/scripts/activate.sh pi05 >/dev/null && exec python {LAB}/tools/transcode.py {d}"
        r = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True)
        m = read_meta(tid)
        m["video"] = "ready" if r.returncode == 0 else "failed"
        if r.returncode != 0:
            m["video_error"] = (r.stdout + r.stderr)[-500:]
        write_meta(tid, m)
    threading.Thread(target=tx, daemon=True).start()


def watch_deploy(tid, proc):
    proc.wait()
    finalize(tid)


# ---------------------------------------------------------------- app
app = Flask(__name__, static_folder=os.path.join(LAB, "static"))


@app.route("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.route("/stream/<cam>")
def stream(cam):
    if cam not in CAMS:
        abort(404)
    fps = min(float(request.args.get("fps", 5)), 15)
    width = int(request.args.get("w", 480))
    quality = min(max(int(request.args.get("q", 70)), 30), 90)

    def gen():
        while True:
            t0 = time.time()
            img = HUB.frame(cam)
            if img is not None:
                if width and img.shape[1] > width:
                    img = cv2.resize(img, (width, int(img.shape[0] * width / img.shape[1])))
                ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
                if ok:
                    yield b"--f\r\nContent-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n"
            nxt = t0 + 1.0 / fps
            time.sleep(max(0.0, nxt - time.time()))
    return Response(gen(), mimetype="multipart/x-mixed-replace; boundary=f")


@app.route("/snapshot/<cam>.jpg")
def snapshot(cam):
    img = HUB.frame(cam) if cam in CAMS else None
    if img is None:
        abort(404)
    width = int(request.args.get("w", 0))
    quality = min(max(int(request.args.get("q", 90)), 30), 95)
    if width and img.shape[1] > width:
        img = cv2.resize(img, (width, int(img.shape[0] * width / img.shape[1])))
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return Response(buf.tobytes(), mimetype="image/jpeg", headers={"Cache-Control": "no-store"})


def checkpoints():
    out = {}
    for ok in sorted(glob.glob(f"{CKPT_ROOT}/*/*/*/.download_ok")):
        d = os.path.dirname(ok)
        task, exp, step = d.split("/")[-3:]
        out.setdefault(task, []).append({"exp": exp, "step": step, "path": d})
    for v in out.values():
        v.sort(key=lambda x: (x["exp"], -int(x["step"])))
    return out


@app.route("/api/config")
def api_config():
    return jsonify({"checkpoints": checkpoints(), "objects": load_json("objects.json", {}),
                    "conditions": load_json("conditions.json", {}), "workspace": load_json("workspace.json", {}),
                    "official": load_json("official_points.json", {}), "calibration": load_json("calibration.json"),
                    "calib_poses": load_json("calib_poses.json", {}), "placement": load_json("placement.json", {}),
                    "robot": ROBOT})


@app.route("/api/status")
def api_status():
    st = HUB.status()
    st["serve"] = PROCS.serve_state()
    st["deploy_running"] = PROCS.deploy_running()
    st["trial"] = STATE["trial"]
    if STATE["trial"]:
        m = read_meta(STATE["trial"])
        st["trial_elapsed"] = time.time() - m.get("started", time.time())
        st["trial_max"] = m.get("max_runtime_s")
    st["disk_free_gb"] = shutil.disk_usage(EXP).free / 1e9
    return jsonify(st)


@app.route("/api/serve/start", methods=["POST"])
def api_serve_start():
    j = request.get_json(force=True)
    ck = os.path.normpath(j.get("ckpt", ""))
    task = j.get("task", "")
    # 两个值都会拼进 shell 命令，只接受白名单里的任务名和已下载完成的 checkpoint 目录
    if task not in checkpoints() or ck not in {c["path"] for c in checkpoints()[task]}:
        return jsonify({"error": "任务或 checkpoint 不在可用列表里"}), 400
    if not os.path.exists(os.path.join(ck, ".download_ok")):
        return jsonify({"error": "checkpoint 不存在或没下载完"}), 400
    if PROCS.deploy_running():
        return jsonify({"error": "部署节点在运行，先停止"}), 400
    PROCS.start_serve(task, ck)
    return jsonify({"ok": True})


@app.route("/api/serve/stop", methods=["POST"])
def api_serve_stop():
    if PROCS.deploy_running():
        return jsonify({"error": "部署节点在运行，先停止"}), 400
    PROCS.stop_serve()
    return jsonify({"ok": True})


@app.route("/api/stop", methods=["POST"])
def api_stop():
    """停止推理（部署节点）。机械臂停在当前位置并保持锁定。"""
    HUB.cancel_drive()
    ps = pids("[d]eploy_node_pi05.py")
    stop_pids(ps, timeout=3)
    tid = STATE["trial"]
    if tid:
        finalize(tid)
    return jsonify({"ok": True, "stopped": len(ps), "trial": tid})


# 各任务官方示范的平均起始姿态（6 个关节 rad + 夹爪开度 m）。前 7 个与 /data/robosyn/deploy/home.sh 相同；
# sample_loading、item_assembly、mixer_operating 11-09 按同样方法补（官方 60 条第一帧状态取平均，夹爪 ×0.1 m）。
START_POSES = {
    "click_bell": {"left": [-0.055, -0.032, 0.025, 0.191, 0.382, -0.109, 0.0000], "right": [0.029, 0.008, -0.234, 0.103, 0.327, -0.095, 0.0150]},
    "drawer_open_place": {"left": [0.037, 0.004, -0.267, -0.195, 0.316, 0.263, 0.0501], "right": [0.004, 0.016, -0.292, -0.010, 0.398, 0.006, 0.0422]},
    "handle_basket": {"left": [0.070, 0.004, -0.338, -0.128, 0.324, 0.166, 0.0879], "right": [-0.018, 0.010, -0.297, -0.053, 0.318, 0.100, 0.0883]},
    "items_handover": {"left": [0.030, 0.013, -0.215, -0.306, 0.251, 0.358, 0.0272], "right": [-0.016, 0.020, -0.248, -0.006, 0.297, 0.037, 0.0309]},
    "manipulate_pipette": {"left": [0.023, 0.004, -0.273, -0.152, 0.305, 0.179, 0.0231], "right": [0.011, 0.014, -0.312, 0.003, 0.395, 0.001, 0.0631]},
    "table_rearrangement": {"left": [0.035, 0.004, -0.378, -0.090, 0.445, 0.138, 0.0391], "right": [0.005, 0.011, -0.333, -0.081, 0.402, 0.105, 0.0400]},
    "water_pouring": {"left": [0.048, 0.007, -0.380, -0.061, 0.390, 0.106, 0.0881], "right": [0.005, 0.008, -0.359, -0.046, 0.404, 0.098, 0.0925]},
    "sample_loading": {"left": [0.003, 0.003, -0.340, -0.111, 0.320, 0.122, 0.0974], "right": [-0.026, 0.009, -0.323, -0.112, 0.336, 0.136, 0.0968]},
    "item_assembly": {"left": [0.056, 0.006, -0.311, -0.035, 0.357, 0.049, 0.0607], "right": [-0.001, 0.024, -0.302, -0.067, 0.372, 0.098, 0.0584]},
    "mixer_operating": {"left": [0.053, 0.003, -0.387, -0.099, 0.431, 0.153, 0.0912], "right": [0.004, 0.009, -0.343, -0.061, 0.427, 0.088, 0.0876]},
}


@app.route("/api/home", methods=["POST"])
def api_home():
    j = request.get_json(force=True)
    if PROCS.deploy_running():
        return jsonify({"error": "部署节点在运行，先停止"}), 400
    if j.get("mode") != "zero" and not re.fullmatch(r"[a-z_]+", j.get("task", "")):
        return jsonify({"error": "bad task"}), 400
    if j.get("mode") == "zero":
        # 不再用 home.sh（每次新起 ros2 topic pub --once，机械臂节点常常收不到第一条）
        for a in ("left", "right"):
            HUB.drive(a, [0.0] * 6, 0.1, 10)          # 与 home.sh zero 相同：零位、夹爪张开 0.1 m、速度 10%
        return jsonify({"ok": True, "out": "两臂回零中（速度 10%，到位前每 0.5 s 重发）"})
    # 起始姿态（11-09 改为与回零相同的重发到位方式，不再调 home.sh start）
    pose = START_POSES.get(j["task"])
    if not pose:
        return jsonify({"error": f"{j['task']} 还没有起始姿态"}), 400
    for a in ("left", "right"):
        HUB.drive(a, pose[a][:6], pose[a][6], 10)
    return jsonify({"ok": True, "out": "两臂移到起始姿态中（速度 10%）", "target": pose})


@app.route("/api/trials", methods=["GET", "POST"])
def api_trials():
    if request.method == "GET":
        rows = []
        for m in sorted(glob.glob(os.path.join(EXP, "*", "meta.json")), reverse=True)[:500]:
            try:
                rows.append(json.load(open(m)))
            except Exception:
                pass
        return jsonify(rows)
    j = request.get_json(force=True)
    task = j.get("task", "")
    if not re.fullmatch(r"[a-z_]+", task):
        return jsonify({"error": "bad task"}), 400
    tid = datetime.now().strftime("%Y%m%d_%H%M%S_") + task
    os.makedirs(os.path.join(EXP, tid))
    objs = j.get("objects") or []
    img0 = HUB.frame("middle")
    moved = _camera_moved(img0) if img0 is not None else None
    shift = _camera_shift_px(img0) if img0 is not None else None
    if not objs:
        try:
            objs = _objs_now(task)
        except Exception as e:
            print("[trial] auto objects failed:", type(e).__name__, e, flush=True)
    meta = {"id": tid, "task": task, "ckpt": j.get("ckpt"), "created": time.time(), "status": "prepared",
            "objects": objs, "camera_moved": moved, "camera_shift_px": shift, "conditions": j.get("conditions", {}), "notes": j.get("notes", ""),
            "calibration": load_json("calibration.json"), "result": None,
            "start_pose": {a: HUB.joint.get(a, (None,))[0] for a in ("left", "right")}}
    write_meta(tid, meta)
    return jsonify(meta)


@app.route("/api/trials/<tid>")
def api_trial(tid):
    return jsonify(read_meta(tid))


@app.route("/api/trials/<tid>/update", methods=["POST"])
def api_trial_update(tid):
    j = request.get_json(force=True)
    meta = read_meta(tid)
    for k in ("objects", "conditions", "notes", "result", "result_notes"):
        if k in j:
            meta[k] = j[k]
    if "result" in j:
        meta["result_time"] = time.time()
    write_meta(tid, meta)
    return jsonify(meta)


@app.route("/api/trials/<tid>/objs_from_video", methods=["POST"])
def api_trial_objs_from_video(tid):
    """用这条记录中间相机录像的第一帧识别物体位置（补记旧记录）。只在记录里还没有物体时写入，force=1 覆盖。"""
    meta = read_meta(tid)
    if meta.get("objects") and not request.args.get("force"):
        return jsonify({"skipped": "已有物体", "objects": meta["objects"]})
    cap = cv2.VideoCapture(os.path.join(trial_dir(tid), "middle.mp4"))
    ok, img = cap.read()
    cap.release()
    if not ok:
        return jsonify({"error": "没有中间相机录像"}), 400
    with OBJ["lock"]:
        r = _recognize(img, live=False, cal=meta.get("calibration"))
    if r is None:
        return jsonify({"error": "还没拍空桌背景"}), 400
    moved = _camera_moved(img)
    meta["objects"] = _trial_objs(r, "video", moved, meta.get("task"))
    meta["camera_moved"] = moved
    write_meta(tid, meta)
    return jsonify({"objects": meta["objects"], "camera_moved": moved})


@app.route("/api/trials/<tid>/delete", methods=["POST"])
def api_trial_delete(tid):
    """删除实验记录：移到 experiments/.trash/（列表里不再显示，文件保留，可手动找回）。"""
    d = trial_dir(tid)
    if STATE["trial"] == tid:
        return jsonify({"error": "这条实验正在运行，先停止"}), 400
    trash = os.path.join(EXP, ".trash")
    os.makedirs(trash, exist_ok=True)
    shutil.move(d, os.path.join(trash, tid))
    return jsonify({"ok": True, "moved_to": os.path.join(trash, tid)})


@app.route("/api/trials/<tid>/start", methods=["POST"])
def api_trial_start(tid):
    j = request.get_json(force=True)
    meta = read_meta(tid)
    if STATE["trial"] or PROCS.deploy_running():
        return jsonify({"error": "已有实验在运行"}), 400
    h = serve_health()
    if not h:
        return jsonify({"error": "推理服务没有就绪"}), 400
    if os.path.normpath(h.get("ckpt", "")) != os.path.normpath(meta.get("ckpt") or ""):
        return jsonify({"error": f"推理服务加载的是 {h.get('ckpt')}，与本次实验选的 checkpoint 不一致"}), 400
    d = trial_dir(tid)
    dry = bool(j.get("dry_run", True))
    max_s = float(j.get("max_runtime_s", 120))
    sets = {"dry_run": "true" if dry else "false", "max_runtime_s": str(max_s), "log_dir": d}
    for k, v in (j.get("overrides") or {}).items():
        ok_val = isinstance(v, (int, float, bool)) or (isinstance(v, str) and re.fullmatch(r"[a-z]+", v))
        if not re.fullmatch(r"[a-z_]+", k) or not ok_val:
            return jsonify({"error": f"覆盖参数 {k} 只能是数字、true/false 或小写字母的名字"}), 400
        sets[k] = json.dumps(v)
    setargs = " ".join(f"--set {k}={v}" for k, v in sets.items())
    cmd = (f"source /opt/ros/humble/setup.bash && cd {DEPLOY} && "
           f"exec /usr/bin/python3 deploy_node_pi05.py --config deploy_pi05.json {setargs}")
    HUB.cancel_drive()
    with STATE_LOCK:
        STATE["trial"] = tid
        STATE["recorder"] = Recorder(HUB, d)
    proc = subprocess.Popen(["bash", "-c", cmd], stdout=open(os.path.join(d, "deploy_stdout.log"), "w"),
                            stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
    meta.update({"status": "running", "started": time.time(), "dry_run": dry, "max_runtime_s": max_s,
                 "serve_health": h, "overrides": j.get("overrides") or {},
                 "deploy_config": json.load(open(os.path.join(DEPLOY, "deploy_pi05.json")))})
    write_meta(tid, meta)
    threading.Thread(target=watch_deploy, args=(tid, proc), daemon=True).start()
    return jsonify(meta)


@app.route("/exp/<tid>/<path:fn>")
def exp_file(tid, fn):
    d = trial_dir(tid)
    if "/" in fn or fn.startswith("."):
        abort(404)
    p = os.path.join(d, fn)
    if not os.path.isfile(p):
        abort(404)
    return send_file(p, conditional=True)


@app.route("/api/clientlog", methods=["POST"])
def api_clientlog():
    j = request.get_json(force=True, silent=True) or {}
    with open(os.path.join(LOGS, "client.log"), "a") as f:
        f.write(json.dumps({"t": time.strftime("%F %T"), "ip": request.remote_addr,
                            **{k: str(j.get(k, ""))[:2000] for k in ("m", "stack", "ua", "url")}}, ensure_ascii=False) + "\n")
    return jsonify({"ok": True})


@app.route("/api/calib/goto", methods=["POST"])
def api_calib_goto():
    """移到标定点（夹爪竖直朝下悬停）或单臂回零。按用户选择直接执行（用户要求不做额外判断）。"""
    j = request.get_json(force=True)
    if PROCS.deploy_running() or STATE["trial"]:
        return jsonify({"error": "推理在运行，先停止"}), 400
    pid = j.get("id", "")
    if pid in ("ZL", "ZR"):
        arm = "left" if pid == "ZL" else "right"
        HUB.drive(arm, [0.0] * 6, 0.0, 10)
        return jsonify({"ok": True, "arm": arm, "pose": "zero"})
    poses = {p["id"]: p for p in (load_json("calib_poses.json", {}) or {}).get("poses", [])}
    if pid not in poses:
        return jsonify({"error": "没有这个标定点"}), 400
    p = poses[pid]
    HUB.drive(p["arm"], p["q"][:6], 0.0, 10, tol=0.005)
    return jsonify({"ok": True, **p})


@app.route("/api/calib/goto_xy", methods=["POST"])
def api_calib_goto_xy():
    """把选中手臂的夹爪尖移到桌面上方 (世界 x, y)，高度同标定点（calib_poses.json 的 hover_z_base），夹爪尽量竖直朝下。"""
    import ik
    j = request.get_json(force=True)
    arm = j.get("arm")
    if arm not in ("left", "right"):
        return jsonify({"error": "bad arm"}), 400
    if PROCS.deploy_running() or STATE["trial"]:
        return jsonify({"error": "推理在运行，先停止"}), 400
    hz = (load_json("calib_poses.json", {}) or {}).get("hover_z_base", 0.02)
    bx, by = ROBOT["base_" + arm]
    x, y = float(j["x"]), float(j["y"])
    r = ik.ik_down((x - bx, y - by, hz), ROBOT["tcp_offset"])
    if r is None:
        return jsonify({"error": f"{'左臂' if arm == 'left' else '右臂'}够不着 ({x:.2f}, {y:.2f})（倾角 40° 以内）"}), 400
    q, perr, tilt = r
    HUB.drive(arm, q.tolist(), 0.0, 10, tol=0.005)
    return jsonify({"ok": True, "arm": arm, "x": x, "y": y, "q": [round(float(v), 4) for v in q], "tilt_deg": tilt})


# ---------------------------------------------------------------- 中间相机视角对齐（参考姿态、路径由 work/cam_align/make_refs.py 生成）
ALIGN = {"mt": None, "refs": None, "cam": None}
ZERO_WP = {"frame": "zero", "left": [0.0] * 6 + [0.1], "right": [0.0] * 6 + [0.1]}   # 与回零相同：零位、夹爪张开 0.1 m
ON_PATH = 0.12                # 当前姿态离某段路径（相邻两个路点张成的关节区间盒）最大单关节距离小于它（rad）就算"在这条路径上"


def align_refs():
    """data/align_refs.json（按修改时间缓存）。没有这个文件返回 None。"""
    import align_geo
    p = os.path.join(DATA, "align_refs.json")
    mt = os.path.getmtime(p) if os.path.exists(p) else None
    if mt != ALIGN["mt"]:
        j = load_json("align_refs.json")
        ALIGN.update(mt=mt, refs=j, cam=align_geo.Cam(j["camera"]) if j else None)
    return ALIGN["refs"]


@app.route("/api/align")
def api_align():
    j = align_refs()
    if not j:
        return jsonify({"error": "没有 data/align_refs.json"}), 400
    keep = ("id", "name", "task", "episode", "frame", "image", "edge")
    return jsonify({"camera": j["camera"], "refs": [{**{k: r[k] for k in keep}, "n_path": len(r["path"]),
                    "check": {k: r["check"][k] for k in ("jlim_ok", "min_height_m", "min_gap_m", "pass")}} for r in j["refs"]]})


@app.route("/api/align/markers")
def api_align_markers():
    """两臂当前关节角（1 s 内的读数）按官方相机模型投影出的中心线、法兰、夹爪尖像素（640×480）；读数过期的手臂为 null。"""
    import align_geo
    align_refs()
    now, arms = time.time(), {}
    for a in ("left", "right"):
        js = HUB.joint.get(a)
        arms[a] = align_geo.arm_markers(ALIGN["cam"], a, js[0][:6]) if ALIGN["cam"] and js and now - js[1] < 1.0 else None
    return jsonify({"arms": arms, "path": HUB.path_prog})


@app.route("/api/align/goto", methods=["POST"])
def api_align_goto():
    """{"id": "A"}：走到参考姿态，自己选路（速度 10%）：
      - 当前姿态在目标路径第 k、k+1 个路点之间的段上（离该段区间盒 <ON_PATH rad）：从第 k+1 个继续往前；
      - 在另一条路径的第 k 段上：先沿那条路径从第 k 个倒着走回它的第 0 个，再走目标路径第 0 个到最后一个
        （两条路径第 0 个路点之间的这一段在 make_refs.py 里校验过）；
      - 不在任何路径上，或两臂读数不都新鲜：直接去目标路径第 0 个再往前（同"起始姿态"按钮那类移动）。
    {"back": true}：从离当前关节角最近的路径段（所有参考姿态的路径里找）的起点反向走回该路径第 0 个，再两臂回零。
    两臂里任何一只 1 s 内没有关节读数就不执行（无法确定从哪个路点返回）。
    按用户选择直接执行，只拦推理/实验在运行。"""
    j = request.get_json(force=True)
    if PROCS.deploy_running() or STATE["trial"]:
        return jsonify({"error": "推理在运行，先停止"}), 400
    refs = (align_refs() or {}).get("refs", [])
    now = time.time()
    cur = {a: HUB.joint[a][0][:6] for a in ("left", "right") if a in HUB.joint and now - HUB.joint[a][1] < 1.0}
    # 当前姿态在哪条路径的哪一段：到相邻路点 k、k+1 张成的关节区间盒（每个关节在两端值之间，正是 make_refs.py 校验覆盖的范围）
    # 的最大单关节距离，取最小的 (距离 rad, 参考姿态, k)。在盒内时去 k 或 k+1 的移动仍在盒内。两臂读数都新鲜时才算。
    # 用"段"而不是"路点"：停止时两臂可能各停在相邻的两个路点（两臂之间也会打断），离任何一个路点都可能超过 0.12 rad。
    best = None
    if len(cur) == 2:
        for r in refs:
            P = r["path"]
            for k in range(len(P) - 1):
                d = max(max(min(P[k][a][n], P[k + 1][a][n]) - x, x - max(P[k][a][n], P[k + 1][a][n]), 0.0)
                        for a in cur for n, x in enumerate(cur[a]))
                if best is None or d < best[0]:
                    best = (d, r, k)
    fr = lambda wps: [w["frame"] for w in wps]
    if not j.get("back"):
        r = next((r for r in refs if r["id"] == j.get("id")), None)
        if not r:
            return jsonify({"error": "没有这个参考姿态"}), 400
        if best and best[0] < ON_PATH and best[1] is r:
            wps, how = r["path"][best[2] + 1:], f"从第 {best[2] + 2} 个路点继续"
        elif best and best[0] < ON_PATH:
            o = best[1]
            wps, how = o["path"][best[2]::-1] + r["path"], f"先沿{o['name']} 的路径从第 {best[2] + 1} 个路点退回第 1 个，再走{r['name']} 的路径"
        else:
            wps, how = r["path"], "从路径第 1 个路点走起"
        HUB.drive_path(wps, f"移到{r['name']}（{how}）")
        return jsonify({"ok": True, "id": r["id"], "n": len(wps), "how": how, "frames": fr(wps),
                        "dist_rad": None if best is None else round(float(best[0]), 3)})
    miss = [n for a, n in (("left", "左臂"), ("right", "右臂")) if a not in cur]
    if miss:
        return jsonify({"error": f"{'、'.join(miss)}读不到关节角（1 s 内没有读数），无法确定从哪个路点返回，没有执行"}), 400
    if not best:
        return jsonify({"error": "没有参考姿态"}), 400
    d, r, i = best                    # 从第 i 个路点（所在段的起点）往回走
    wps = r["path"][i::-1] + [ZERO_WP]
    HUB.drive_path(wps, f"沿{r['name']} 的路径返回并回零")
    return jsonify({"ok": True, "id": r["id"], "start_index": i, "dist_rad": round(float(d), 3), "frames": fr(wps)})


CALIB = {"bg": None, "bg_t": 0, "pairs_file": os.path.join(DATA, "calib_pairs.json")}


def _gray(img):
    return cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (5, 5), 0).astype(np.float32)


@app.route("/api/calib/bg", methods=["POST"])
def api_calib_bg():
    """拍背景：手臂停稳、还没放标记时的中间相机画面。"""
    img = HUB.frame("middle")
    if img is None:
        return jsonify({"error": "没有中间相机画面"}), 400
    CALIB["bg"], CALIB["bg_t"] = _gray(img), time.time()
    return jsonify({"ok": True, "w": img.shape[1], "h": img.shape[0]})


@app.route("/api/calib/detect")
def api_calib_detect():
    """把当前画面和背景对比，找新出现的小物体（瓶盖等标记），返回中心像素。"""
    if CALIB["bg"] is None:
        return jsonify({"found": False, "reason": "还没拍背景"})
    img = HUB.frame("middle")
    if img is None:
        return jsonify({"found": False, "reason": "没有画面"})
    g = _gray(img)
    bg = CALIB["bg"]
    g = g - (np.median(g) - np.median(bg))            # 抵消自动曝光造成的整体亮度变化
    diff = np.abs(g - bg)
    mask = (diff > 22).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    n, lab, stats, cent = cv2.connectedComponentsWithStats(mask)
    H, W = mask.shape
    frac = float((mask > 0).mean())
    cands = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < 40 or area > 0.04 * H * W:
            continue
        fill = area / float(w * h)
        aspect = max(w, h) / max(1, min(w, h))
        if fill < 0.35 or aspect > 3.5:
            continue
        cands.append({"u": float(cent[i][0]), "v": float(cent[i][1]), "area": int(area), "bbox": [int(x), int(y), int(w), int(h)],
                      "score": float(area * fill)})
    cands.sort(key=lambda c: -c["score"])
    if not cands:
        return jsonify({"found": False, "reason": "画面变化太大（手还在画面里？）" if frac > 0.05 else "没找到新放的物体",
                        "changed_frac": frac})
    return jsonify({"found": True, **cands[0], "n_cands": len(cands), "changed_frac": frac, "w": W, "h": H})


def calib_pairs():
    return json.load(open(CALIB["pairs_file"])) if os.path.exists(CALIB["pairs_file"]) else []


@app.route("/api/calib/pairs", methods=["GET", "POST"])
def api_calib_pairs():
    """GET：已记录的标定点；POST {arm,u,v}：读这只手臂此刻的夹爪尖位置，和像素 (u,v) 一起记一个点；
    POST {delete: i} 删第 i 个；POST {clear: true} 清空。"""
    pairs = calib_pairs()
    if request.method == "POST":
        j = request.get_json(force=True)
        if "delete" in j:
            pairs.pop(int(j["delete"]))
        elif j.get("clear"):
            pairs = []
        else:
            t = HUB.tcp_world(j.get("arm"))
            if not t:
                return jsonify({"error": "读不到这只手臂的夹爪尖位置"}), 400
            pairs.append({"u": round(float(j["u"]), 1), "v": round(float(j["v"]), 1), "x": t["x"], "y": t["y"], "z": t["z"],
                          "tilt_deg": t["tilt_deg"], "arm": j.get("arm"), "auto": bool(j.get("auto")), "time": time.time()})
        save_json(CALIB["pairs_file"], pairs)
    return jsonify(pairs)


# ---------------------------------------------------------------- 物体识别（教学式）：空桌背景对比找物体，颜色/大小/形状特征最近邻分类
OBJ = {"bg": None, "bg_color": None, "bg_file": os.path.join(DATA, "empty_bg.npz"), "lib_file": os.path.join(DATA, "object_lib.json"),
       "lock": threading.Lock()}
LABEL_TASKS = {"铃": ["click_bell"], "番茄": ["drawer_open_place"], "抽屉柜": ["drawer_open_place"],
               "勺子": ["table_rearrangement"], "叉子": ["table_rearrangement"], "盘子": ["table_rearrangement"],
               "杯子": ["water_pouring"], "瓶子": ["water_pouring"], "牛奶": ["handle_basket"], "篮子": ["handle_basket"],
               "笔": ["items_handover"], "笔筒": ["items_handover"], "移液管": ["manipulate_pipette"], "烧杯": ["manipulate_pipette", "mixer_operating"],
               "搅拌器": ["mixer_operating"],
               "试管": ["sample_loading"], "试管架": ["sample_loading"],
               "离心管 1": ["item_assembly"], "离心管 2": ["item_assembly"], "离心管": ["item_assembly"]}
# 每个任务的物体（任务自动判断用：先比凑齐了几成，再比个数，最后比原来的分数）
TASK_OBJS = {"click_bell": ["铃"], "table_rearrangement": ["勺子", "叉子", "盘子"], "items_handover": ["笔", "笔筒"],
             "drawer_open_place": ["番茄", "抽屉柜"], "handle_basket": ["牛奶", "篮子"], "water_pouring": ["杯子", "瓶子"],
             "manipulate_pipette": ["移液管", "烧杯"], "mixer_operating": ["烧杯", "搅拌器"], "item_assembly": ["离心管 1", "离心管 2"],
             "sample_loading": ["试管", "试管架"]}


def _load_bg():
    if OBJ["bg"] is None and os.path.exists(OBJ["bg_file"]):
        z = np.load(OBJ["bg_file"])
        OBJ["bg"], OBJ["bg_color"] = z["gray"], z["color"]


def obj_lib():
    return json.load(open(OBJ["lib_file"])) if os.path.exists(OBJ["lib_file"]) else []


# ---------------------------------------------------------------- CLIP 物体库识别（ONNX/CPU，见 vision.py）
VISION = {"v": None, "err": None}


def _load_vision():
    try:
        from vision import Vision
        VISION["v"] = Vision(os.path.join(LAB, "models"), threads=6)
        print("[vision] CLIP loaded", flush=True)
        _lib_embs()          # 旧样本补算 CLIP 特征
    except Exception as e:   # noqa: BLE001
        VISION["err"] = f"{type(e).__name__}: {e}"
        print("[vision] not available, fallback to color/size features:", VISION["err"], flush=True)


# ---------------------------------------------------------------- 检测模型（官方真机数据训练的 YOLO11n，ONNX/CPU，见 objdet.py）
# models/objdet.onnx 和 models/objdet.json 都在才加载；不在或加载失败时识别和原来一样（背景对比 + 物体库）。
DETECTOR = {"d": None, "err": None, "meta": {}}


def _load_detector():
    mp, jp = os.path.join(LAB, "models", "objdet.onnx"), os.path.join(LAB, "models", "objdet.json")
    if not (os.path.exists(mp) and os.path.exists(jp)):
        DETECTOR["err"] = "没有模型文件"
        print("[objdet] not loaded: models/objdet.onnx or objdet.json missing", flush=True)
        return
    try:
        from objdet import Detector
        DETECTOR["d"] = Detector(mp, jp, threads=6)
        DETECTOR["meta"] = json.load(open(jp, encoding="utf-8"))
        print(f"[objdet] loaded {mp} ({len(DETECTOR['d'].names)} classes, conf {DETECTOR['meta'].get('conf_default')})", flush=True)
    except Exception as e:   # noqa: BLE001
        DETECTOR["d"], DETECTOR["err"] = None, f"{type(e).__name__}: {e}"
        print("[objdet] load failed:", DETECTOR["err"], flush=True)


def _detect(img):
    """检测器结果 -> 物体列表。每个名字按分数从高到低最多留 max_per_label 个（默认 1、离心管 2），多的框保留但不带名字。
    item_assembly 的两根离心管改名成网页里的"离心管 1"（画面右侧那根，右手抓）和"离心管 2"（左侧那根）；只检出一根时按它在画面左半还是右半定。"""
    D = DETECTOR["d"]
    if D is None:
        return []
    mx = DETECTOR["meta"].get("max_per_label", {})
    cnt, out = {}, []
    for d in sorted(D.detect(img), key=lambda d: -d["conf"]):
        lab = d["label"]
        if cnt.get(lab, 0) >= mx.get(lab, mx.get("default", 1)):
            lab = None
        else:
            cnt[lab] = cnt.get(lab, 0) + 1
        out.append({"bbox": [round(float(v), 1) for v in d["bbox"]], "u": float(d["pt"][0]), "v": float(d["pt"][1]),
                    "label": lab, "det_label": d["label"], "conf": round(float(d["conf"]), 3), "src": "det"})
    # table 的勺子竖放时常被认成叉子（11-11 实测 5 条开场画面里 3 条：叉子分约 0.9、勺子分 <0.2，分数纠正不了）。
    # 认出两个"叉子"而没有"勺子"时，按摆放规则（勺左叉右；画面左 = 机器人左）把靠左的那个改成勺子，反过来同理；
    # 改名后位置点按新类别的 place_point 重算，另一个保留原名字。
    pp = DETECTOR["meta"].get("place_point", {})
    cx = lambda o: o["bbox"][0] + o["bbox"][2] / 2
    for a, b, pick in (("叉子", "勺子", min), ("勺子", "叉子", max)):
        cands = [o for o in out if o["det_label"] == a]
        if len(cands) >= 2 and not any(o["label"] == b for o in out):
            o = pick(cands, key=cx)
            x, y, w, h = o["bbox"]
            rx, ry = pp.get(b, [0.5, 0.5])
            o.update(label=b, u=x + rx * w, v=y + ry * h, renamed_from=a)
            rest = [c for c in cands if c is not o]          # out 按分数从高到低，rest[0] 是剩下里分最高的
            if not any(c["label"] == a for c in rest):
                rest[0]["label"] = a
    tubes = sorted([o for o in out if o["label"] == "离心管"], key=lambda o: o["bbox"][0] + o["bbox"][2] / 2)
    W = img.shape[1]
    if len(tubes) == 2:
        tubes[0]["label"], tubes[1]["label"] = "离心管 2", "离心管 1"
    elif len(tubes) == 1:
        tubes[0]["label"] = "离心管 1" if tubes[0]["bbox"][0] + tubes[0]["bbox"][2] / 2 >= W / 2 else "离心管 2"
    return out


def _overlaps(b, boxes):
    """b 与 boxes 里任一框明显重叠：交集占两者中较小面积的一半以上，或 IoU >= 0.3。框格式 [x, y, w, h]。"""
    for d in boxes:
        iw = max(0, min(b[0] + b[2], d[0] + d[2]) - max(b[0], d[0]))
        ih = max(0, min(b[1] + b[3], d[1] + d[3]) - max(b[1], d[1]))
        inter = iw * ih
        if inter > 0.5 * max(1, min(b[2] * b[3], d[2] * d[3])) or inter / max(1, b[2] * b[3] + d[2] * d[3] - inter) >= 0.3:
            return True
    return False


def _lib_embs():
    """物体库样本的 CLIP 特征矩阵（按文件修改时间缓存）。没有特征的旧样本用保存的裁图补算并写回。"""
    V = VISION["v"]
    if V is None or not os.path.exists(OBJ["lib_file"]):
        return None
    mt = os.path.getmtime(OBJ["lib_file"])
    c = OBJ.get("lib_emb")
    if c and c[0] == mt:
        return c[1]
    lib = obj_lib()
    changed = False
    for s in lib:
        if "emb" not in s:
            im = cv2.imread(os.path.join(DATA, "object_crops", s.get("crop", "")))
            if im is not None:
                s["emb"] = [round(float(v), 5) for v in V.embed_crop(im)]
                changed = True
    if changed:
        save_json(OBJ["lib_file"], lib)
        mt = os.path.getmtime(OBJ["lib_file"])
    have = [s for s in lib if "emb" in s]
    val = (np.array([s["label"] for s in have]), np.array([s["emb"] for s in have], np.float32)) if have else None
    OBJ["lib_emb"] = (mt, val)
    return val


def _emb_cached(img, bbox):
    """同一位置（框四边都差 <4 px）5 s 内复用 CLIP 特征。"""
    now = time.time()
    cache = [c for c in OBJ.setdefault("emb_cache", []) if now - c[0] < 5.0]
    for t, bb, e in cache:
        if max(abs(a - b) for a, b in zip(bb, bbox)) < 4:
            OBJ["emb_cache"] = cache
            return e
    e = VISION["v"].embed(img, bbox)
    OBJ["emb_cache"] = cache[-30:] + [(now, list(bbox), e)]
    return e


def _iou(a, b):
    ax1, ay1, bx1, by1 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw, ih = max(0, min(ax1, bx1) - max(a[0], b[0])), max(0, min(ay1, by1) - max(a[1], b[1]))
    inter = iw * ih
    return inter / max(1, a[2] * a[3] + b[2] * b[3] - inter)


def _recog_worker():
    """有人看识别栏（最近 5 s 内请求过）时，约每 0.8 s 识别一次并缓存；多个页面共用一份结果。
    实验运行（推理）期间不识别（11-11 用户定），开始实验时记的物体位置在启动前就取好了。"""
    while True:
        time.sleep(0.2)
        if time.time() - OBJ.get("want", 0) > 5 or HUB is None or STATE["trial"]:
            continue
        t0 = time.time()
        img = HUB.frame("middle")
        if img is None or time.time() - HUB.cam_t.get("middle", 0) > 2.0:   # 相机停了就不拿旧画面识别
            OBJ["last"] = None
            continue
        try:
            with OBJ["lock"]:
                r = _recognize(img)
            OBJ["last"] = (time.time(), r, img.shape)
        except Exception as e:   # noqa: BLE001
            print("[recog]", type(e).__name__, e, flush=True)
        time.sleep(max(0.0, 0.8 - (time.time() - t0)))


def _blobs(img):
    """当前画面与空桌背景对比，返回物体区域列表（掩码、外框）。"""
    _load_bg()
    if OBJ["bg"] is None:
        return None
    # 11-06 改：原来按全图亮度差（阈值 10）判断，人站在旁边挡光、铃的阴影都会被算成物体，框乱跳。
    # 现在：颜色（Lab 的 a/b）变化为主；亮度先除以局部光照比例（大窗口中值，物体本身带不偏），
    # 只有明显变亮（>1.12）或变暗（<0.8）才算，柔和阴影和整体光照变化被吸收；绿幕区域不参与。
    A = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    bgc = OBJ["bg_color"]
    B = cv2.cvtColor(bgc, cv2.COLOR_BGR2LAB).astype(np.float32)
    if OBJ.get("roi_src") is not bgc:
        hsv = cv2.cvtColor(bgc, cv2.COLOR_BGR2HSV)
        green = ((hsv[..., 0] > 35) & (hsv[..., 0] < 95) & (hsv[..., 1] > 70)).astype(np.uint8)
        OBJ["roi"], OBJ["roi_src"] = cv2.dilate(green, np.ones((7, 7), np.uint8)) == 0, bgc
    roi = OBJ["roi"]
    H, W = roi.shape
    r = np.clip((A[..., 0] + 1) / (B[..., 0] + 1), 0.6, 1.6)
    r[~roi] = 1.0
    s = cv2.resize(r, (W // 8, H // 8), interpolation=cv2.INTER_AREA)
    s = cv2.medianBlur(cv2.medianBlur(s, 5), 5)
    gain = cv2.resize(cv2.GaussianBlur(s, (0, 0), 2), (W, H), interpolation=cv2.INTER_LINEAR)
    ratio = (A[..., 0] + 1) / (B[..., 0] * gain + 1)
    dab = np.hypot(A[..., 1] - B[..., 1], A[..., 2] - B[..., 2])
    mask = (((dab > 9) | (ratio > 1.12) | (ratio < 0.8)) & roi).astype(np.uint8) * 255
    # 11-08 加：和桌面一样白的物体（盘子）中间与背景几乎没差别，只能看到轮廓。再找"背景里没有的新边缘"，
    # 把封闭的轮廓连同内部填满并入。离线测试：空桌、光照渐变 0.8–1.15、柔和阴影、噪声都不产生框。
    if OBJ.get("edge_src") is not bgc:
        eb = cv2.Canny(cv2.GaussianBlur(cv2.cvtColor(bgc, cv2.COLOR_BGR2GRAY), (5, 5), 0), 15, 40)
        OBJ["edge_bg"], OBJ["edge_src"] = cv2.dilate(eb, np.ones((5, 5), np.uint8)), bgc
        OBJ["edge_roi"] = cv2.erode(roi.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
    e = cv2.Canny(cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (5, 5), 0), 15, 40)
    new_e = ((e > 0) & (OBJ["edge_bg"] == 0) & OBJ["edge_roi"]).astype(np.uint8) * 255
    new_e = cv2.morphologyEx(new_e, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    cnts, _ = cv2.findContours(new_e, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    # 只对"绕成一圈、接近圆形"的轮廓（盘子这类中间与桌面分不出来的物体）按凸包填满：
    # 凸包外沿 >=80% 有真实边缘（允许小缺口）、长宽比 <=2、面积 >=3000 px。
    # 勺子、叉子等实心细长物体只用像素检测——11-08 曾对所有轮廓取凸包，斜放的勺子被撑成楔形、
    # 叉子连上旁边一条时有时无的阴影线，面积在 2900–5900 px 之间跳，勺/叉互相认错。
    near = cv2.dilate(new_e, np.ones((7, 7), np.uint8)) > 0
    for k in cnts:
        if cv2.contourArea(k) <= 200 and cv2.arcLength(k, False) <= 80:
            continue
        hull = cv2.convexHull(k)
        (_, _), (rw, rh), _ = cv2.minAreaRect(hull)
        if max(rw, rh) / max(1.0, min(rw, rh)) > 2.0 or cv2.contourArea(hull) < 3000:
            continue
        hp = cv2.approxPolyDP(hull, 1, True).reshape(-1, 2)
        pts = np.concatenate([np.linspace(hp[i], hp[(i + 1) % len(hp)], 20, endpoint=False) for i in range(len(hp))]).astype(int)
        pts[:, 0] = np.clip(pts[:, 0], 0, mask.shape[1] - 1)
        pts[:, 1] = np.clip(pts[:, 1], 0, mask.shape[0] - 1)
        if near[pts[:, 1], pts[:, 0]].mean() >= 0.8:
            cv2.drawContours(mask, [hull], -1, 255, -1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    n, lab, st, cent = cv2.connectedComponentsWithStats(mask)
    H, W = mask.shape
    out = []
    for i in range(1, n):
        x, y, w, h, area = st[i]
        # 上限 11-09 由 15% 放宽到 35%：篮子在中间相机里约占 20%，原来整个被当成干扰扔掉，没法框也没法教
        if area < 60 or area > 0.35 * H * W:
            continue
        out.append({"mask": lab == i, "bbox": [int(x), int(y), int(w), int(h)], "area_px": int(area)})
    return out


def _table_xy(u, v, cal=None):
    cal = cal or load_json("calibration.json")
    if not cal:
        return None
    p = cv2.perspectiveTransform(np.array([[[u, v]]], np.float64), np.array(cal["H"]))[0, 0]
    return float(p[0]), float(p[1])


def _features(img, b):
    """颜色（HSV 直方图，色相按饱和度加权）、桌面上的实际面积（cm²，需标定）、长宽比。"""
    m = b["mask"]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    px = hsv[m]
    hh = np.histogram(px[:, 0], bins=18, range=(0, 180), weights=px[:, 1] / 255.0 + 1e-3)[0]
    sh = np.histogram(px[:, 1], bins=4, range=(0, 256))[0].astype(float)
    vh = np.histogram(px[:, 2], bins=4, range=(0, 256))[0].astype(float)
    hist = np.concatenate([hh / max(hh.sum(), 1e-9), sh / max(sh.sum(), 1e-9), vh / max(vh.sum(), 1e-9)])
    cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    c = max(cnts, key=cv2.contourArea)
    (cx, cy), (rw, rh), ang = cv2.minAreaRect(c)
    elong = max(rw, rh) / max(1.0, min(rw, rh))
    area_cm2 = None
    cal = load_json("calibration.json")
    if cal:
        pts = cv2.perspectiveTransform(c.reshape(1, -1, 2).astype(np.float64), np.array(cal["H"]))[0]
        area_cm2 = float(cv2.contourArea(pts.astype(np.float32)) * 1e4)
    return {"hist": hist.round(5).tolist(), "elong": round(float(elong), 3), "area_cm2": None if area_cm2 is None else round(area_cm2, 1),
            "area_px": b["area_px"]}


def _dist(f, s):
    h1, h2 = np.array(f["hist"]), np.array(s["hist"])
    d = 0.5 * np.sum((h1 - h2) ** 2 / (h1 + h2 + 1e-9))          # chi²
    a1, a2 = (f["area_cm2"], s["area_cm2"]) if f["area_cm2"] and s["area_cm2"] else (f["area_px"], s["area_px"])
    d += 0.35 * abs(np.log(max(a1, 1e-3) / max(a2, 1e-3)))
    d += 0.5 * abs(np.log(f["elong"] / s["elong"]))
    return float(d)


def _recognize(img, live=True, cal=None):
    """live=False：单张图识别一次（开始实验时、从录像补记），不用、也不改实时识别的投票历史和特征缓存。
    cal：用这份标定换算桌面坐标（补记旧记录时用记录里存的标定）。
    11-10 加检测模型：先跑检测器（结果带 src "det"，位置点按 objdet.json 的 place_point）；背景对比 + 物体库只在拍过空桌背景时
    运行，只处理和检测框不重叠、也不贴画面左/右/下边缘（<=3 px，手臂和底座从这三边进来）的区域。贴边规则不用于检测器结果。"""
    dets = _detect(img)
    _load_bg()
    same = OBJ["bg_color"] is None or OBJ["bg_color"].shape[:2] == img.shape[:2]   # 画面尺寸和背景不同时不做背景对比（原来会报错）
    blobs = _blobs(img) if same else None
    if blobs is None and DETECTOR["d"] is None:
        return None
    H, W = img.shape[:2]
    dboxes = [d["bbox"] for d in dets]
    blobs = [b for b in (blobs or []) if not _overlaps(b["bbox"], dboxes)
             and b["bbox"][0] > 3 and b["bbox"][0] + b["bbox"][2] < W - 3 and b["bbox"][1] + b["bbox"][3] < H - 3]
    first = lambda r: (r["src"] != "det", r["dist"] if r["dist"] is not None else 9)   # 同名时检测器优先
    lib = obj_lib()
    V = VISION["v"]
    E = _lib_embs() if V is not None else None
    res = []
    items = [(b["bbox"], b) for b in blobs]
    for bbox, b in items:
        f = _features(img, b) if b is not None else None
        x, y, w, h = bbox
        u, v = x + w / 2, y + h * 0.85          # 斜视角：取外框靠下的中点，近似物体和桌面接触的位置
        label, conf, dist, src, sim = None, None, None, None, None
        if V is not None:
            # 1) 物体库（CLIP 图像特征）：最像的类别 >=0.85 且比第二像的类别高 >=0.02
            if E is not None:
                e = _emb_cached(img, bbox) if live else V.embed(img, bbox)
                sims = E[1] @ e
                per = {}
                for l, sv in zip(E[0], sims):
                    per[l] = max(per.get(l, -1.0), float(sv))
                rank = sorted(per.items(), key=lambda t: -t[1])
                sim = round(rank[0][1], 3)
                if rank[0][1] >= 0.85 and (len(rank) == 1 or rank[0][1] - rank[1][1] >= 0.02):
                    label, conf, dist, src = rank[0][0], sim, round(1.0 - rank[0][1], 3), "lib"
        elif f is not None:
            best = sorted(((_dist(f, s), s["label"]) for s in lib if "hist" in s), key=lambda t: t[0])
            if best and best[0][0] < 0.9:
                label, dist, src = best[0][1], round(best[0][0], 3), "feat"
                other = next((dd for dd, l in best if l != label), None)
                conf = round(float(1.0 - best[0][0] / (other if other else 1.5)), 3)
        xy = _table_xy(u, v, cal)
        res.append({"bbox": list(bbox), "u": u, "v": v, "label": label, "conf": conf, "dist": dist, "src": src, "sim": sim,
                    "x": xy and round(xy[0], 4), "y": xy and round(xy[1], 4), "features": f})
    for d in dets:                                 # 检测器结果：位置点按 place_point，名字逐帧稳定，不参加下面的投票
        xy = _table_xy(d["u"], d["v"], cal)
        res.append({**{k: d[k] for k in ("bbox", "u", "v", "label", "conf", "src", "det_label")}, "dist": None, "sim": None,
                    "x": xy and round(xy[0], 4), "y": xy and round(xy[1], 4), "features": None})
    # 同一标签出现多次只保留最像的那个（检测器认出的名字优先）
    seen = {}
    for r in sorted(res, key=first):
        if r["label"] and r["label"] in seen:
            r["label"], r["conf"] = None, None
        elif r["label"]:
            seen[r["label"]] = True
    if not live:
        return _finish_recog(res, img)
    # 按时间投票（11-08）：同一位置（中心相距 <25 px）最近 5 次识别里出现最多的名字，单帧认错不会让标签来回跳。
    # 11-09 改：历史里存每帧投票前的原始结果（原来存投票后的名字，旧名字会一直自我延续）；
    # 这一帧是物体库认出来的（教过的样本），只和物体库的结果投票。
    now = time.time()
    hist = [h for h in OBJ.setdefault("vote", []) if now - h[0] < 4.0][-4:]
    raw = [(r["bbox"][0] + r["bbox"][2] / 2, r["bbox"][1] + r["bbox"][3] / 2, r["label"], r["src"]) for r in res]
    for r in res:
        if r["src"] == "det":
            continue
        x, y, w, h = r["bbox"]
        cx, cy = x + w / 2, y + h / 2
        near = [(l, s) for _, objs in hist for (px, py, l, s) in objs if abs(px - cx) < 25 and abs(py - cy) < 25 and s != "det"]
        if r["src"] == "lib":
            near = [(l, s) for l, s in near if s == "lib"]
        votes = [r["label"]] + [l for l, _ in near]
        named = [l for l in votes if l]
        if named:
            top = max(set(named), key=named.count)
            if named.count(top) * 2 >= len(votes):
                r["label"] = top
    seen = set()   # 投票后同名的框只留与样本最像的一个
    for r in sorted(res, key=first):
        if r["label"] in seen:
            r["label"], r["conf"] = None, None
        elif r["label"]:
            seen.add(r["label"])
    OBJ["vote"] = hist + [(now, raw)]
    return _finish_recog(res, img)


def _finish_recog(res, img=None):
    """任务自动判断（11-10 改）：检测器会把别的任务的同类物体（干扰物里的番茄、杯子、盘子）也认出来，原来的计分经常打平、
    跳到别的任务。现在先比这个任务的物体凑齐了几成，再比凑到的个数，最后才比原来的分数（task_scores 仍是原来的分数）。"""
    score = {}
    for r in res:
        for t in LABEL_TASKS.get(r["label"], []):
            score[t] = score.get(t, 0) + 1.0 / len(LABEL_TASKS[r["label"]])
    names = {r["label"] for r in res if r["label"]}
    rank = {}
    for t, objs in TASK_OBJS.items():
        n = sum(o in names for o in objs)
        if n:
            rank[t] = (n / len(objs), n, score.get(t, 0))
    task = max(rank, key=rank.get) if rank else (max(score, key=score.get) if score else None)
    out = {"objects": res, "task": task, "task_scores": score}
    if img is not None:
        out["img_w"], out["img_h"] = int(img.shape[1]), int(img.shape[0])
    return out


def _green_line(img):
    """绿幕下沿在 5 列上的行号（看不到绿幕的列为 -1），用来判断中间相机有没有被挪过。"""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    g = (hsv[..., 0] > 35) & (hsv[..., 0] < 95) & (hsv[..., 1] > 70)
    W = img.shape[1]
    return [int(np.argmin(g[:, x])) if g[0, x] else -1 for x in (W // 16, W // 4, W // 2, 3 * W // 4, 15 * W // 16)]


def _camera_moved(img):
    """11-11 起恒为 False（用户定）：一律认为当前标定是准的，照常估物体的桌面位置。中间相机每次装在支架上会有一点偏差，
    属正常，不再因此丢掉位置。原来的判断（和空桌背景比绿幕下沿，平均差 >8 px 算动过）留在 _camera_shift_px 里备查。"""
    return False


def _camera_shift_px(img):
    """和拍空桌背景时比，绿幕下沿平均差多少像素（None = 没背景或一边看不到绿幕）。只作参考，不影响记录。"""
    _load_bg()
    if OBJ["bg_color"] is None:
        return None
    a, b = _green_line(img), _green_line(OBJ["bg_color"])
    pairs = [(x, y) for x, y in zip(a, b) if x >= 0 and y >= 0]
    if not pairs or len(pairs) != sum(1 for x in a if x >= 0) or len(pairs) != sum(1 for y in b if y >= 0):
        return None
    return round(float(np.mean([abs(x - y) for x, y in pairs])), 1)


def _camera_moved_old(img):
    """11-11 前的判断：绿幕下沿平均差 >8 px（或一边看得到绿幕、一边看不到）就认为相机动过。"""
    _load_bg()
    if OBJ["bg_color"] is None:
        return True
    a, b = _green_line(img), _green_line(OBJ["bg_color"])
    pairs = [(x, y) for x, y in zip(a, b) if x >= 0 and y >= 0]
    if len(pairs) != sum(1 for x in a if x >= 0) or len(pairs) != sum(1 for y in b if y >= 0):
        return True
    return bool(pairs) and float(np.mean([abs(x - y) for x, y in pairs])) > 8


def _trial_objs(r, src, moved=False, task=None):
    """识别结果 -> 实验记录里的物体列表（只要认出名字的，格式同网页端）。moved：相机动过，只留像素位置。
    task：只留 LABEL_TASKS 里属于这个任务的名字（11-10 加：原来不过滤，handle_basket 有记录把手臂底座记成了"勺子"）。"""
    out = []
    for o in (r or {}).get("objects", []):
        if o.get("label") and (not task or task in LABEL_TASKS.get(o["label"], [])):
            d = {"name": o["label"], "u": round(float(o["u"]), 1), "v": round(float(o["v"]), 1), "src": src}
            if o.get("x") is not None and not moved:
                d.update(x=o["x"], y=o["y"])
            out.append(d)
    return out


def _objs_now(task=None):
    """开始实验时网页没交物体（识别栏折叠着）：后台用中间相机当前画面识别一次。task：只记这个任务的物体。"""
    if time.time() - HUB.cam_t.get("middle", 0) > 2.0:
        return []
    img = HUB.frame("middle")
    if img is None:
        return []
    moved = _camera_moved(img)
    last = OBJ.get("last")
    if last and time.time() - last[0] < 2.5:
        return _trial_objs(last[1], "auto", moved, task)
    with OBJ["lock"]:
        return _trial_objs(_recognize(img, live=False), "auto", moved, task)


@app.route("/api/objs/bg", methods=["POST"])
def api_objs_bg():
    img = HUB.frame("middle")
    if img is None:
        return jsonify({"error": "没有中间相机画面"}), 400
    OBJ["bg"], OBJ["bg_color"] = _gray(img), cv2.GaussianBlur(img, (5, 5), 0)
    np.savez_compressed(OBJ["bg_file"], gray=OBJ["bg"], color=OBJ["bg_color"])
    return jsonify({"ok": True})


@app.route("/api/objs/detect")
def api_objs_detect():
    if STATE["trial"]:
        return jsonify({"error": "实验运行中，暂停识别"}), 409
    OBJ["want"] = time.time()
    if time.time() - HUB.cam_t.get("middle", 0) > 2.0:
        return jsonify({"error": "中间相机没有新画面"}), 400
    last = OBJ.get("last")
    if last and time.time() - last[0] < 2.5:          # 后台线程的最新结果（多个页面共用）
        r, shape = last[1], last[2]
    else:                                              # 刚打开、后台还没结果：当场算一次
        img = HUB.frame("middle")
        if img is None:
            return jsonify({"error": "没有中间相机画面"}), 400
        with OBJ["lock"]:
            r = _recognize(img)
        shape = img.shape
        OBJ["last"] = (time.time(), r, shape)
    if r is None:
        return jsonify({"error": "还没拍空桌背景"}), 400
    r = {**r, "objects": [{k: v for k, v in o.items() if k != "features"} for o in r["objects"]]}
    img_now = HUB.frame("middle")
    _load_bg()
    r.update({"w": shape[1], "h": shape[0], "lib_n": len(obj_lib()), "calibrated": load_json("calibration.json") is not None,
              "camera_moved": _camera_moved(img_now) if img_now is not None else None,
              "vision": VISION["v"] is not None, "vision_err": VISION["err"],
              "detector": DETECTOR["d"] is not None, "detector_err": DETECTOR["err"], "has_bg": OBJ["bg"] is not None})
    return jsonify(r)


@app.route("/api/objs/register", methods=["POST"])
def api_objs_register():
    """把画面里某个物体（按外框选）记成 label 的一个样本。"""
    j = request.get_json(force=True)
    label = (j.get("label") or "").strip()
    if not label or len(label) > 20:
        return jsonify({"error": "名字不对"}), 400
    img = HUB.frame("middle")
    with OBJ["lock"]:
        blobs = _blobs(img) or []
    bx = [int(v) for v in j.get("bbox")]
    gap = lambda bb: sum(abs(a - c) for a, c in zip(bb, bx))
    b = min(blobs, key=lambda b: gap(b["bbox"])) if blobs else None
    if b is not None and gap(b["bbox"]) <= 40:
        f = _features(img, b)
        x, y, w, h = b["bbox"]
    else:
        return jsonify({"error": "画面里没找到这个物体（先拍空桌背景）"}), 400
    if VISION["v"] is not None:
        f["emb"] = [round(float(v), 5) for v in VISION["v"].embed(img, [x, y, w, h])]
        f["src"] = "user"
    crop = img[max(0, y - 4):y + h + 4, max(0, x - 4):x + w + 4]
    os.makedirs(os.path.join(DATA, "object_crops"), exist_ok=True)
    fn = time.strftime("%Y%m%d_%H%M%S") + f"_{len(obj_lib())}.jpg"
    cv2.imwrite(os.path.join(DATA, "object_crops", fn), crop)
    lib = obj_lib()
    lib.append({"label": label, **f, "crop": fn, "time": time.time()})
    save_json(OBJ["lib_file"], lib)
    try:   # 11-10 加：整帧和框也存下来（data/teach_frames/），以后拿用户自己的物体微调检测模型用
        td = os.path.join(DATA, "teach_frames")
        os.makedirs(td, exist_ok=True)
        stem = time.strftime("%Y%m%d_%H%M%S_") + re.sub(r"[^0-9A-Za-z\u4e00-\u9fff]+", "_", label)
        cv2.imwrite(os.path.join(td, stem + ".jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        save_json(os.path.join(td, stem + ".json"), {"label": label, "bbox": [x, y, w, h], "bbox_clicked": bx,
                                                     "image_w": img.shape[1], "image_h": img.shape[0], "time": time.time()})
    except Exception as e:   # noqa: BLE001
        print("[teach] save frame failed:", type(e).__name__, e, flush=True)
    return jsonify({"ok": True, "n": len(lib)})


@app.route("/api/objs/lib", methods=["GET", "POST"])
def api_objs_lib():
    lib = obj_lib()
    if request.method == "POST":
        j = request.get_json(force=True)
        if "delete_label" in j:
            lib = [s for s in lib if s["label"] != j["delete_label"]]
            save_json(OBJ["lib_file"], lib)
        elif "delete_sample" in j:   # 删单张样本：按裁图文件名 + 教的时间定位（只从物体库去掉，裁图文件留着）
            d = j["delete_sample"]
            lib = [s for s in lib if not (s.get("crop") == d.get("crop") and s.get("time") == d.get("time"))]
            save_json(OBJ["lib_file"], lib)
    by = {}
    for s in lib:
        o = by.setdefault(s["label"], {"label": s["label"], "n": 0, "n_official": 0, "crop": s["crop"], "samples": []})
        o["n"] += 1
        o["n_official"] += s.get("src") == "official"
        o["samples"].append({"crop": s.get("crop"), "time": s.get("time"), "src": s.get("src")})
    return jsonify(list(by.values()))


@app.route("/objcrop/<fn>")
def obj_crop(fn):
    if not re.fullmatch(r"[0-9_]+\.jpg", fn):
        abort(404)
    return send_from_directory(os.path.join(DATA, "object_crops"), fn)


@app.route("/api/calib/tcp/<arm>")
def api_calib_tcp(arm):
    t = HUB.tcp_world(arm) if arm in ("left", "right") else None
    return (jsonify(t), 200) if t else (jsonify({"error": "没有该臂的末端位姿"}), 400)


@app.route("/api/calib", methods=["GET", "POST"])
def api_calib():
    if request.method == "GET":
        return jsonify(load_json("calibration.json"))
    j = request.get_json(force=True)
    pairs = j.get("pairs", [])
    if len(pairs) < 4:
        return jsonify({"error": "至少需要 4 个点"}), 400
    src = np.array([[p["u"], p["v"]] for p in pairs], np.float64)
    dst = np.array([[p["x"], p["y"]] for p in pairs], np.float64)
    H, _ = cv2.findHomography(src, dst, 0)
    if H is None:
        return jsonify({"error": "求解失败，点可能共线"}), 400
    pr = cv2.perspectiveTransform(src[None], H)[0]
    err = np.linalg.norm(pr - dst, axis=1)
    cal = {"H": H.tolist(), "camera": "middle", "image_w": j.get("image_w"), "image_h": j.get("image_h"),
           "pairs": pairs, "err_mean_m": float(err.mean()), "err_max_m": float(err.max()),
           "table_z": float(np.mean([p["z"] for p in pairs if "z" in p])) if any("z" in p for p in pairs) else None,
           "time": time.time()}
    if j.get("save", True):
        save_json(os.path.join(DATA, "calibration.json"), cal)
    return jsonify(cal)


def main():
    global HUB
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8780)
    a = ap.parse_args()
    HUB = Hub()
    threading.Thread(target=_load_vision, daemon=True).start()     # 模型加载要几秒，不挡网页启动
    threading.Thread(target=_load_detector, daemon=True).start()
    threading.Thread(target=_recog_worker, daemon=True).start()
    print(f"RoboSyn lab on http://{a.host}:{a.port}", flush=True)
    app.run(host=a.host, port=a.port, threaded=True, use_reloader=False)


if __name__ == "__main__":
    main()
