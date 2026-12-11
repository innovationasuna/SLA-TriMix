#!/usr/bin/env python3
"""双臂 piper 的 pi0.5 部署节点（基于 lab-pc 的 ~/ros2_ws/.../piper_deploy_node_pi05.py 改写）。

运行（系统 ROS2 humble，不进 conda / 不进我们的 venv）：
  source /opt/ros/humble/setup.bash
  python3 deploy_node_pi05.py --config deploy_pi05.json

与 lab-pc 原版的区别：
  - 图像按 RGB 取（原版 bgr8 直接发出去）；配置用普通 JSON，不依赖 pydantic。
  - 每次推理只执行前 exec_steps 步（默认 10，与官方评测 pi0_step 一致），按 control_frequency（默认 10 Hz，
    与训练数据一致）下发；执行完立刻用最新观测再推理，不额外 sleep。
  - 安全检查：关节按仿真里的关节限位截断；
    dry_run=true 时只打印不下发；max_runtime_s 到时自动停止。
  - 夹爪：官方数据的动作是下一帧的实测开度，夹住物体时只有约 5 mm（物体宽度），模型学到"合到 5 mm 就停"，
    物体更细就夹不到、更粗也几乎不使劲。可选：目标小于 gripper_close_below_m（如 0.01）时改发 0（全合），
    夹紧力由 gripper_effort 决定。默认 0 = 关闭（11-06 真机日志里没看到它起作用，未验证前不启用）。
  - 每次推理把当前状态和实际下发的动作写到 log_dir/deploy_<时间>.jsonl。
"""
import argparse
import json
import threading
import time
from io import BytesIO

import cv_bridge
import numpy as np
import rclpy
import requests
from message_filters import ApproximateTimeSynchronizer, Subscriber
from rclpy.node import Node
from sensor_msgs.msg import Image, JointState

# 关节限位（rad）：仿真 URDF 限位（已按全部官方真机数据放宽），但 j4 对齐我们真机固件 ±105°、j6 对齐机械止挡 ±120°（旧版法兰，11-11 用户定），避免顶住堵转
LIMITS = np.array([[-2.618, 2.618], [-0.0349, 3.14], [-2.967, 0.0349], [-1.8326, 1.8326], [-1.309, 1.309], [-2.0944, 2.0944]], float)

DEFAULTS = {
    "server_url": "http://127.0.0.1:2100/openpi",
    "left_arm_state_topic": "/joint_states_left",
    "right_arm_state_topic": "/joint_states_right",
    "left_arm_control_topic": "/joint_ctrl_cmd_left",
    "right_arm_control_topic": "/joint_ctrl_cmd_right",
    "left_rgb_topic": "/dualpiper/left_camera/color/image_raw",
    "middle_rgb_topic": "/dualpiper/middle_camera/color/image_raw",
    "right_rgb_topic": "/dualpiper/right_camera/color/image_raw",
    "instruction": "",
    "control_frequency": 10.0,
    "exec_steps": 10,
    "sync_slop": 0.05,
    "arm_speed_percent": 50.0,
    "gripper_effort": 1.0,
    "gripper_max_m": 0.1,
    "gripper_close_below_m": 0.0,
    "log_dir": "logs",
    "dry_run": True,
    "max_runtime_s": 100.0,
    "rtc": False,              # RTC（时间对齐的异步推理）：执行当前段最后 d 步时用此刻真实观测推理下一段，丢掉新一段与旧段重叠的前 d 步再接上
    "rtc_margin_steps": 1,     # d = ceil(最近一次推理耗时 / 控制周期) + 这个余量
    "smooth": False,           # 一欧元滤波：平滑 12 个臂关节的指令（不含夹爪），默认关；会带来约 0.4 步的滞后
    "smooth_min_cutoff": 2.0,  # 静止时截止频率 Hz，越小越稳
    "smooth_beta": 10.0,       # 速度对截止频率的加成，越大越跟手
    "rtc_align": True,         # 在按时间对齐的位置附近，按轨迹匹配微调新一段的起点（修正回退，见 align_chunk）
    "simple_rtc": False,       # SimpleRTC（HoloBrain-0 第 3.4 节）：推理服务每步去噪时把干净动作的估计和上一段余量混合——前 d 步完全沿用上一段（d = RTC 实测延迟步数，串行时为 0），之后 L 步线性降到 0；与 rtc_blend_steps 是替代关系
    "simple_rtc_window": 10,   # SimpleRTC 的过渡窗口 L（步）
    "simple_rtc_decay": "linear",  # SimpleRTC 的衰减：linear | quadratic | exp
    "rtc_blend_steps": 0,      # RTC 段交界平滑：新一段前 K 步与上一段在同一时刻的计划加权混合（新段权重 1/(K+1)…K/(K+1) 线性升高），只混 12 个臂关节，夹爪用新一段；0 = 关
    "stale_s": 2.0,            # 任一路关节/相机超过这么久没有新数据就停止
    "startup_grace_s": 5.0,    # 启动后这么久内不检查数据中断
    "request_timeout_s": 20.0,
}


def blend_chunk(acts, prev_chunk, prev_end, k_blend):
    """RTC 段交界平滑：acts 是新一段这次要执行的动作（n×14），prev_chunk 是上一段的整段动作，prev_end 是上一段这次执行到的
    下一个下标（与 acts[0] 同一时刻）。前 k_blend 步的 12 个臂关节换成 w·新 + (1-w)·旧，w = (k+1)/(k_blend+1)；
    上一段不够长时用它的最后一个动作。返回 (混合后的副本, 实际混合的步数)。夹爪不混（用新一段）。"""
    idx = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]
    out = np.array(acts, float)
    if k_blend <= 0 or prev_chunk is None:
        return out, 0
    prev_chunk = np.asarray(prev_chunk, float)
    m = min(int(k_blend), len(out))
    for k in range(m):
        old = prev_chunk[min(prev_end + k, len(prev_chunk) - 1)]
        w = (k + 1) / (k_blend + 1)
        out[k, idx] = w * out[k, idx] + (1.0 - w) * old[idx]
    return out, m


def align_chunk(chunk, acts, off, n, back=2, ahead=6, min_speed=0.01, min_gain=0.01):
    """RTC 对齐修正：返回 (新一段的起点, 相对按时间对齐的偏移)。
    按时间只跳 d 步时，机械臂跟踪有滞后、观测落后于已下发的指令，新一段会从指令之前的位置接上（11-09 真机日志：
    交界处中位数落后约 2 步，50%-70% 的运动中交界在往回走）。这里在 [off-back, off+ahead] 里找新一段中最接近
    "上一段末尾沿原速度外推一步"的位置作为起点；臂几乎静止（每步 L2 < min_speed rad）或改进不到 min_gain rad 时不动。
    只用 12 个臂关节（不含夹爪）。"""
    idx = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]
    acts = np.asarray(acts, float)
    off = min(off, max(0, len(chunk) - n))
    if len(acts) < 4:
        return off, 0
    v = (acts[-1, idx] - acts[-4, idx]) / 3.0
    if np.linalg.norm(v) < min_speed:
        return off, 0
    lo, hi = max(0, off - back), min(off + ahead, len(chunk) - n)
    dist = np.linalg.norm(np.asarray(chunk, float)[lo:hi + 1, idx] - (acts[-1, idx] + v), axis=1)
    k = lo + int(dist.argmin())
    if dist[off - lo] - dist[k - lo] < min_gain:
        return off, 0
    return k, k - off


class OneEuroFilter:
    """一欧元滤波（Casiez 等 2012）：慢时平滑得多、快时几乎不滞后。x 为向量，逐维独立；freq 为采样频率（Hz）。
    min_cutoff：静止时的截止频率（Hz，越小越稳）；beta：速度对截止频率的加成（越大越跟手）；d_cutoff：估计速度用。"""

    def __init__(self, freq, min_cutoff=2.0, beta=10.0, d_cutoff=1.0):
        self.freq, self.min_cutoff, self.beta, self.d_cutoff = float(freq), float(min_cutoff), float(beta), float(d_cutoff)
        self.x = None
        self.dx = None

    def _alpha(self, cutoff):
        return 1.0 / (1.0 + self.freq / (2.0 * np.pi * cutoff))

    def __call__(self, x):
        x = np.asarray(x, float)
        if self.x is None:
            self.x, self.dx = x.copy(), np.zeros_like(x)
            return x
        a_d = self._alpha(self.d_cutoff)
        self.dx = a_d * (x - self.x) * self.freq + (1.0 - a_d) * self.dx
        a = self._alpha(self.min_cutoff + self.beta * np.abs(self.dx))
        self.x = a * x + (1.0 - a) * self.x
        return self.x.copy()


class DeployNode(Node):
    def __init__(self, cfg):
        super().__init__("robosyn_pi05_deploy_node")
        self.cfg = cfg
        self.bridge = cv_bridge.CvBridge()
        self.busy = threading.Lock()
        self.t0 = time.time()
        self.n_infer = 0
        self.stop = False
        self.log = None
        self.server_info = None
        self.prev_serial = None    # 串行模式上一段整段动作（SimpleRTC 用）
        self.latest = None         # 最新一组同步观测 (left_js, right_js, 三路图像)，RTC 模式由控制线程取用
        self.smoother = (OneEuroFilter(cfg["control_frequency"], cfg["smooth_min_cutoff"], cfg["smooth_beta"])
                         if cfg["smooth"] else None)
        self.lat_s = None          # 最近一次推理请求耗时（秒），决定提前多少步开始
        self.t_idle = 0.0          # 上一次推理+执行（on_obs）结束的时间，数据中断检查从这里重新计时
        if cfg["log_dir"]:
            import os
            os.makedirs(cfg["log_dir"], exist_ok=True)
            self.log = open(os.path.join(cfg["log_dir"], time.strftime("deploy_%Y%m%d_%H%M%S.jsonl")), "a")
        self.pub_l = self.create_publisher(JointState, cfg["left_arm_control_topic"], 1)
        self.pub_r = self.create_publisher(JointState, cfg["right_arm_control_topic"], 1)
        subs = [
            Subscriber(self, JointState, cfg["left_arm_state_topic"]),
            Subscriber(self, JointState, cfg["right_arm_state_topic"]),
            Subscriber(self, Image, cfg["left_rgb_topic"]),
            Subscriber(self, Image, cfg["middle_rgb_topic"]),
            Subscriber(self, Image, cfg["right_rgb_topic"]),
        ]
        names = ["左臂关节", "右臂关节", "左腕相机", "中间相机", "右腕相机"]
        self.last_rx = {n: None for n in names}
        for n, sub in zip(names, subs):
            sub.registerCallback(lambda m, n=n: self.last_rx.__setitem__(n, time.time()))
        self.sync = ApproximateTimeSynchronizer(subs, queue_size=1, slop=cfg["sync_slop"])
        self.sync.registerCallback(self.on_obs)
        self.get_logger().info(
            f"server {cfg['server_url']}, {cfg['control_frequency']} Hz, exec_steps {cfg['exec_steps']}, "
            f"dry_run {cfg['dry_run']}, max_runtime {cfg['max_runtime_s']} s, rtc {cfg['rtc']}, simple_rtc {cfg['simple_rtc']}"
            + (f" (L {cfg['simple_rtc_window']}, {cfg['simple_rtc_decay']})" if cfg["simple_rtc"] else "")
            + (f", blend {cfg['rtc_blend_steps']}" if cfg["rtc_blend_steps"] else ""))

    def watchdog(self):
        """在主循环里调用（不依赖观测回调）：超时、或某路数据断了超过 stale_s 秒就停止。
        11-06 第 1 次真机实验右臂 CAN 断开后观测回调不再触发，原来写在回调里的超时检查失效，空挂了 327 s。
        推理+执行（on_obs）期间不检查：订阅回调和 on_obs 在同一个互斥回调组，这段时间本来就收不到新数据。
        第一次请求（含 /health）+ 执行 10 步可能超过 stale_s，也会被误判，所以这段时间同样不检查。"""
        now = time.time()
        reason = None
        if now - self.t0 > self.cfg["max_runtime_s"]:
            reason = f"到达最长运行时间 {self.cfg['max_runtime_s']:.0f} s"
        elif now - self.t0 > self.cfg["startup_grace_s"] and not self.busy.locked():
            gone = [n for n, t in self.last_rx.items() if t is None or now - max(t, self.t_idle) > self.cfg["stale_s"]]
            if gone:
                reason = "数据中断：" + "、".join(
                    f"{n}（{'从未收到' if self.last_rx[n] is None else f'{now - self.last_rx[n]:.1f} s 没有新数据'}）" for n in gone)
        if reason:
            self.get_logger().error(f"STOP_REASON: {reason}")
            if self.log:
                self.log.write(json.dumps({"t": now, "stop_reason": reason}, ensure_ascii=False) + "\n")
                self.log.flush()
            self.stop = True

    @staticmethod
    def npy(x):
        b = BytesIO()
        np.save(b, x)
        b.seek(0)
        return b

    def encode_image(self, msg):
        return ("image.npy", self.npy(self.bridge.imgmsg_to_cv2(msg, "rgb8")), "application/octet-stream")

    def on_obs(self, left_js, right_js, left_img, middle_img, right_img):
        self.latest = (left_js, right_js, left_img, middle_img, right_img)
        if self.stop or self.cfg["rtc"]:
            return
        if not self.busy.acquire(blocking=False):
            return
        try:
            q = np.concatenate([np.asarray(left_js.position[:7], float), np.asarray(right_js.position[:7], float)])
            files = {k: self.encode_image(m) for k, m in (("left_rgb", left_img), ("middle_rgb", middle_img), ("right_rgb", right_img))}
            files.update({
                "joint_states": ("joint_states.npy", self.npy(q), "application/octet-stream"),
                "instruction": ("instruction.txt", BytesIO(self.cfg["instruction"].encode()), "text/plain"),
            })
            # 串行：机器人等推理，新一段第 0 个动作接在上一段执行完的那一步之后，所以 d = 0
            prev_rest = None if self.prev_serial is None else self.prev_serial[int(self.cfg["exec_steps"]):]
            sf, sd = self.simple_fields(prev_rest, 0)
            files.update(sf)
            simple_used = ({"d": 0, "L": int(self.cfg["simple_rtc_window"]), "decay": self.cfg["simple_rtc_decay"],
                            "prev_len": len(prev_rest)} if sf else None)
            t = time.time()
            r = requests.post(self.cfg["server_url"], files=files, data=sd, timeout=self.cfg["request_timeout_s"])
            if r.status_code != 200:
                self.get_logger().error(f"server error {r.status_code}: {r.text[:300]}")
                return
            acts = np.asarray(r.json(), float)
            self.prev_serial = acts.copy()
            if self.server_info is None:
                try:
                    self.server_info = requests.get(self.cfg["server_url"].rsplit("/", 1)[0] + "/health", timeout=5).json()
                    self.get_logger().info(f"server: {self.server_info}")
                except requests.RequestException:
                    self.server_info = {}
            self.n_infer += 1
            self.get_logger().info(f"infer #{self.n_infer}: {(time.time() - t) * 1e3:.0f} ms, {acts.shape}")
            acts = acts[: int(self.cfg["exec_steps"])]
            sent = []
            for i, a in enumerate(acts):
                if self.stop:
                    break
                a = self.smooth_action(a.copy())
                for s in (0, 7):
                    a[s:s + 6] = np.clip(a[s:s + 6], LIMITS[:, 0], LIMITS[:, 1])
                    a[s + 6] = float(np.clip(a[s + 6], 0.0, self.cfg["gripper_max_m"]))
                    if a[s + 6] < self.cfg["gripper_close_below_m"]:
                        a[s + 6] = 0.0
                sent.append(a.tolist())
                if self.cfg["dry_run"]:
                    self.get_logger().info(f"[dry_run] step {i}: L {np.round(a[:7], 3).tolist()} R {np.round(a[7:], 3).tolist()}")
                else:
                    self.send(self.pub_l, a[:7])
                    self.send(self.pub_r, a[7:])
                time.sleep(1.0 / self.cfg["control_frequency"])
            if self.log:
                self.log.write(json.dumps({"t": time.time(), "n": self.n_infer, "dry_run": self.cfg["dry_run"], "rtc": False,
                                           "ckpt": (self.server_info or {}).get("ckpt"), "prompt": (self.server_info or {}).get("prompt"),
                                           "state": q.tolist(), "raw_first": acts[0].tolist(), "simple_rtc": simple_used,
                                           "sent": sent}) + "\n")
                self.log.flush()
        except requests.RequestException as e:
            self.get_logger().error(f"request failed: {e}")
        finally:
            self.t_idle = time.time()
            self.busy.release()

    # ---- RTC 模式：控制线程独立于订阅回调，执行期间仍能收到新观测 ----
    def simple_fields(self, prev_rest, delay):
        """SimpleRTC 要附带的文件和表单字段；prev_rest 是上一段余量（第 0 行与新一段第 0 个动作同一时刻）。不开或没有余量时为空。"""
        if not self.cfg["simple_rtc"] or prev_rest is None or len(prev_rest) == 0:
            return {}, {}
        files = {"prev_actions": ("prev_actions.npy", self.npy(np.asarray(prev_rest, float)), "application/octet-stream")}
        data = {"simple_rtc_delay": str(int(delay)), "simple_rtc_window": str(int(self.cfg["simple_rtc_window"])),
                "simple_rtc_decay": str(self.cfg["simple_rtc_decay"])}
        return files, data

    def request(self, obs, prev_rest=None, delay=0):
        """用观测 obs 请求推理，返回 (整段动作, 耗时秒)。服务端的旧版 RTC 引导不用（rtc=0）；开了 SimpleRTC 时附带上一段余量。"""
        left_js, right_js, left_img, middle_img, right_img = obs
        q = np.concatenate([np.asarray(left_js.position[:7], float), np.asarray(right_js.position[:7], float)])
        files = {k: self.encode_image(m) for k, m in (("left_rgb", left_img), ("middle_rgb", middle_img), ("right_rgb", right_img))}
        files.update({
            "joint_states": ("joint_states.npy", self.npy(q), "application/octet-stream"),
            "instruction": ("instruction.txt", BytesIO(self.cfg["instruction"].encode()), "text/plain"),
        })
        sf, sd = self.simple_fields(prev_rest, delay)
        files.update(sf)
        t = time.time()
        r = requests.post(self.cfg["server_url"], files=files, data=sd, timeout=self.cfg["request_timeout_s"])
        if r.status_code != 200:
            raise requests.RequestException(f"server error {r.status_code}: {r.text[:300]}")
        dt = time.time() - t
        self.lat_s = dt
        return np.asarray(r.json(), float), dt

    @staticmethod
    def joints(obs):
        return np.concatenate([np.asarray(obs[0].position[:7], float), np.asarray(obs[1].position[:7], float)])

    def pipeline(self):
        """每段动作 chunk[0] 对应观测时刻之后的第一个指令。执行当前段（共 n 步）到还剩 d 步时取此刻观测推理下一段，
        新一段的第 k 个动作与当前段第 (n-d+k) 步同一时刻；当前段执行完后，丢掉新一段前 d 步（与旧段重叠），从第 d 个开始用。"""
        cfg = self.cfg
        dt_step = 1.0 / cfg["control_frequency"]
        while self.latest is None and not self.stop:
            time.sleep(0.05)
        pending = None             # (结果容器, 线程, 观测时刻)
        prev = (None, 0)           # (上一段整段动作, 上一段执行到的下一个下标)：交界平滑用
        chunk, off, lat = None, 0, None
        align_shift = 0
        simple_log, simple_used = None, None
        try:
            obs = self.latest
            chunk, lat = self.request(obs)
            while not self.stop:
                self.n_infer += 1
                if self.server_info is None:
                    try:
                        self.server_info = requests.get(cfg["server_url"].rsplit("/", 1)[0] + "/health", timeout=5).json()
                        self.get_logger().info(f"server: {self.server_info}")
                    except requests.RequestException:
                        self.server_info = {}
                n = int(cfg["exec_steps"])
                off = min(off, len(chunk) - n)
                self.get_logger().info(f"chunk #{self.n_infer}: infer {lat * 1e3:.0f} ms, skip first {off} steps")
                raw = np.asarray(chunk[off: off + n], float)
                acts, n_blend = blend_chunk(raw, prev[0], prev[1], int(cfg["rtc_blend_steps"]))
                if n_blend:
                    self.get_logger().info(f"blend: first {n_blend} steps mixed with previous chunk "
                                           f"(max joint change {np.abs(acts - raw)[:, [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]].max():.3f} rad)")
                prev = (np.asarray(chunk, float), off + n)
                q = self.joints(self.latest)
                d = int(np.ceil((self.lat_s or 0.3) / dt_step)) + int(cfg["rtc_margin_steps"])
                start_at = max(0, n - d)
                sent = []
                for i, a in enumerate(acts):
                    if self.stop:
                        break
                    if i == start_at and pending is None:
                        box = {}
                        # 新一段第 0 个动作与当前段 chunk[off + start_at] 同一时刻；推理期间当前段还会执行 n - start_at 步（= d）
                        simple = (np.asarray(chunk, float)[off + start_at:], n - start_at) if cfg["simple_rtc"] else (None, 0)
                        simple_log = {"d": simple[1], "L": int(cfg["simple_rtc_window"]), "decay": cfg["simple_rtc_decay"],
                                      "prev_len": len(simple[0])} if cfg["simple_rtc"] else None

                        def work(obs=self.latest, box=box, simple=simple):
                            try:
                                box["chunk"], box["lat"] = self.request(obs, *simple)
                            except Exception as e:  # noqa: BLE001
                                box["err"] = e
                        th = threading.Thread(target=work, daemon=True)
                        pending = (box, th, time.time())
                        th.start()
                    a = self.smooth_action(a.copy())
                    for s_ in (0, 7):
                        a[s_:s_ + 6] = np.clip(a[s_:s_ + 6], LIMITS[:, 0], LIMITS[:, 1])
                        a[s_ + 6] = float(np.clip(a[s_ + 6], 0.0, cfg["gripper_max_m"]))
                        if a[s_ + 6] < cfg["gripper_close_below_m"]:
                            a[s_ + 6] = 0.0
                    sent.append(a.tolist())
                    if cfg["dry_run"]:
                        self.get_logger().info(f"[dry_run] step {i}: L {np.round(a[:7], 3).tolist()} R {np.round(a[7:], 3).tolist()}")
                    else:
                        self.send(self.pub_l, a[:7])
                        self.send(self.pub_r, a[7:])
                    time.sleep(dt_step)
                if self.log:
                    self.log.write(json.dumps({"t": time.time(), "n": self.n_infer, "dry_run": cfg["dry_run"], "rtc": True,
                                               "skip": off, "align_shift": align_shift, "lat_s": lat, "start_at": start_at,
                                               "ckpt": (self.server_info or {}).get("ckpt"), "prompt": (self.server_info or {}).get("prompt"),
                                               "state": q.tolist(), "raw_first": raw[0].tolist(), "blend": n_blend,
                                               "simple_rtc": simple_used, "sent": sent}) + "\n")
                    self.log.flush()
                if self.stop or pending is None:
                    break
                box, th, t_snap = pending
                th.join()
                pending = None
                if "err" in box:
                    raise box["err"]
                chunk, lat = box["chunk"], box["lat"]
                simple_used = simple_log
                off = max(0, int(round((time.time() - t_snap) / dt_step)))   # 观测之后过了几个控制周期，新一段就跳过几步
                align_shift = 0
                if cfg["rtc_align"]:
                    off0 = off
                    off, align_shift = align_chunk(chunk, acts, off, n)
                    if align_shift:
                        self.get_logger().info(f"align: start {off0} -> {off} ({align_shift:+d} steps)")
        except Exception as e:  # noqa: BLE001
            import traceback
            self.get_logger().error(f"pipeline failed: {e}\n{traceback.format_exc()}")
        finally:
            self.stop = True

    def smooth_action(self, a):
        """对 12 个臂关节做一欧元滤波（连续的指令流，跨段不重置）；夹爪不动。"""
        if self.smoother is not None:
            idx = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]
            a[idx] = self.smoother(a[idx])
        return a

    def send(self, pub, joints7):
        m = JointState()
        m.header.stamp = self.get_clock().now().to_msg()
        m.name = [f"joint{i}" for i in range(1, 8)]
        m.position = [float(x) for x in joints7]
        m.velocity = [0.0] * 6 + [float(self.cfg["arm_speed_percent"])]
        m.effort = [0.0] * 6 + [float(self.cfg["gripper_effort"])]
        pub.publish(m)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="临时覆盖配置，例如 --set dry_run=false --set arm_speed_percent=30（值按 JSON 解析）")
    args, ros_args = ap.parse_known_args()
    cfg = dict(DEFAULTS)
    user = json.load(open(args.config))
    for item in args.set:
        k, _, v = item.partition("=")
        try:
            user[k] = json.loads(v)
        except json.JSONDecodeError:
            user[k] = v
    unknown = set(user) - set(DEFAULTS) - {"_comment"}
    if unknown:
        raise SystemExit(f"unknown config keys: {sorted(unknown)}")
    cfg.update({k: v for k, v in user.items() if k != "_comment"})
    for k in ("dry_run",):
        if not isinstance(cfg[k], bool):
            raise SystemExit(f"{k} must be true or false, got {cfg[k]!r}")
    rclpy.init(args=ros_args)
    node = DeployNode(cfg)
    ex = rclpy.executors.MultiThreadedExecutor()
    ex.add_node(node)
    if cfg["rtc"]:
        threading.Thread(target=node.pipeline, daemon=True).start()
    try:
        while rclpy.ok() and not node.stop:
            ex.spin_once(timeout_sec=0.1)
            node.watchdog()
    except KeyboardInterrupt:
        pass
    finally:
        ex.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
