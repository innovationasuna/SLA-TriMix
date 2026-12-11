#!/usr/bin/env python3
"""pi0.5 推理服务：加载我们的 checkpoint（openpi JAX 格式），对外提供与 lab-pc 的 /openpi 相同的 HTTP 接口。

运行（在我们的 pi0.5 环境里）：
  source /data/robosyn/RoboSynChallenge/scripts/activate.sh pi05
  python serve_pi05.py --task click_bell [--ckpt <步数目录>] [--port 2100]

请求：POST /openpi，multipart 文件
  left_rgb / middle_rgb / right_rgb  np.save 的 HxWx3 uint8 图像（默认 RGB；--bgr 表示客户端发的是 BGR）
  joint_states                       np.save 的 14 维关节，机器人单位：左 6 关节(rad)+左夹爪(m)，右 6 关节+右夹爪(m)
  instruction                        可选，文本；为空时用该任务训练时的 prompt
  rtc / rtc_executed / rtc_reset       可选，表单字段：RTC 开关（1/0）、上一段实际执行的步数、新回合开始（1）
  prev_actions                       可选，np.save 的 (k, 14) 动作，机器人单位：SimpleRTC 用的上一段余量，第 0 行与这次返回的
                                     第 0 个动作是同一时刻（由部署节点对齐）；带了它才启用 SimpleRTC
  simple_rtc_delay / simple_rtc_window / simple_rtc_decay  可选，表单字段：d（前 d 步完全沿用上一段）、L（过渡窗口）、
                                     衰减 linear | quadratic | exp
返回：JSON，[N][14] 的动作，机器人单位（关节 rad、夹爪 m），N = 模型的 action_horizon（50）。

RTC（real-time chunking，Black et al. 2025）：开启时服务端记住上一次返回的整段动作（模型单位），下一次推理把
没执行的部分作为前缀引导新的一段，让相邻两段接得上。串行执行，inference_delay = 0。实现在仓库的
openpi/policies/rtc.py 和 models/pi0.py；关闭时与原来完全一样。

SimpleRTC（HoloBrain-0，arXiv 2602.12062 第 3.4 节推理部分）：每步去噪先估出干净动作，和上一段余量按权重混合
（前 d 步权重 1，之后 L 步降到 0）再继续去噪；不算梯度、不多跑前向。上一段由部署节点发来（服务端不记），
和上面的 RTC 引导二选一。不带 prev_actions 时与原来完全一样。

单位：官方真机数据（训练数据）的夹爪是 0–1 开合比例（1 = 全开）；piper_ros 的夹爪是米。
  进：state_gripper_frac = m / scale；出：action_m = frac * scale。scale 是夹爪全开时的米数，默认左右都是 0.1：
  11-06 实测这台机器两个夹爪全开读数都是 0.0995 m（指令 0.1，用户确认已张到头），合拢 0.0011–0.0013 m。
相机对应：middle -> cam_high（模型的 base 图像），left -> cam_left_wrist，right -> cam_right_wrist。
"""
import argparse
import dataclasses
import glob
import json
import logging
import os
import time
from io import BytesIO

import numpy as np

PROMPTS = {
    "click_bell": "Click the bell",
    "drawer_open_place": "Open the drawer, pick the tomato with the other arm then place it in the drawer.",
    "handle_basket": "Pick the bottle then place it to the basket, carry the basket with the other arm.",
    "items_handover": "Pick up the pen, hand it over to the other arm and then place it in to the pen holder",
    "manipulate_pipette": "Use the pipette on the table to transfer liquid from one beaker to another",
    "mixer_operating": "Pick the beaker, place it on the mixer, then flip the toggle switch with the other arm.",
    "table_rearrangement": "Pick the fork and the spoon, place them next to the plate.",
    "water_pouring": "Pick the cup and the bottle with the other arm, pour the water from bottle to cup",
    # 11-10 补：原来少这两个任务，选它们时服务直接报参数错误退出。原文取自训练数据 meta/tasks.jsonl（sample_loading 那句的语法错误也照抄）
    "item_assembly": "Pick up two centrifuge tubes from the table and dock them horizontally.",
    "sample_loading": "Pick up the test tube, and it to the other arm, and insert it to the rack.",
}
CKPT_ROOT = "/data/robosyn/checkpoints/pi05"
TRAIN_CONFIG = "pi05_base_robosynchallenge_full"
GRIPPER_IDX = (6, 13)
JOINT_IDX = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]


def joint_envelope(ckpt_dir, margin):
    """训练数据里关节状态的 [q01 - margin, q99 + margin]（rad），用来限制模型输出，防止把机械臂带到没见过的极端姿态。"""
    path = glob.glob(f"{ckpt_dir}/assets/**/norm_stats.json", recursive=True)[0]
    st = json.load(open(path))["norm_stats"]["state"]
    lo = np.array(st["q01"][:14], float) - margin
    hi = np.array(st["q99"][:14], float) + margin
    return lo[JOINT_IDX], hi[JOINT_IDX]


def clamp_joints(acts, lo, hi):
    """acts: (N,14) 机器人单位。返回截断后的动作和被截断的最大幅度（rad）。"""
    out = acts.copy()
    out[:, JOINT_IDX] = np.clip(acts[:, JOINT_IDX], lo, hi)
    return out, float(np.abs(out - acts).max())

log = logging.getLogger("serve_pi05")


def find_ckpt(task, ckpt):
    if ckpt:
        return ckpt.rstrip("/")
    # 默认：该任务最新实验的 29999
    cands = sorted(glob.glob(f"{CKPT_ROOT}/{task}/*/29999/.download_ok"))
    if not cands:
        raise SystemExit(f"no finished 29999 checkpoint for {task} under {CKPT_ROOT}")
    return os.path.dirname(cands[-1])


def asset_id_of(ckpt_dir):
    hits = glob.glob(f"{ckpt_dir}/assets/**/norm_stats.json", recursive=True)
    if len(hits) != 1:
        raise SystemExit(f"expected one norm_stats.json under {ckpt_dir}/assets, found {hits}")
    return os.path.relpath(os.path.dirname(hits[0]), f"{ckpt_dir}/assets")


def load_policy(ckpt_dir):
    from openpi.policies import policy_config as _policy_config
    from openpi.training import config as _config

    cfg = _config.get_config(TRAIN_CONFIG)
    # 训练时 repo_id 指定了 norm stats 的位置（assets/<repo_id>/norm_stats.json），推理时要设成同一个值
    cfg = dataclasses.replace(cfg, data=dataclasses.replace(cfg.data, repo_id=asset_id_of(ckpt_dir)))
    return _policy_config.create_trained_policy(cfg, ckpt_dir)


class Server:
    def __init__(self, args):
        self.args = args
        self.ckpt = find_ckpt(args.task, args.ckpt)
        self.prompt = args.prompt or PROMPTS[args.task]
        self.scale = np.array([args.gripper_scale_left, args.gripper_scale_right], dtype=np.float64)
        self.env = None if args.joint_margin < 0 else joint_envelope(self.ckpt, args.joint_margin)
        if self.env is not None:
            log.info("joint envelope (training q01/q99 +- %.2f rad): lo %s hi %s", args.joint_margin,
                     np.round(self.env[0], 2).tolist(), np.round(self.env[1], 2).tolist())
        self.n_clamped = 0
        log.info("checkpoint %s (asset %s)", self.ckpt, asset_id_of(self.ckpt))
        log.info("prompt %r; gripper scale (m at fully open) left %.4f right %.4f", self.prompt, *self.scale)
        t = time.time()
        self.policy = load_policy(self.ckpt)
        log.info("model loaded in %.1f s", time.time() - t)
        self.n = 0
        from openpi.policies.rtc import RTCChunker, RTCConfig
        self.rtc = RTCChunker(RTCConfig(enabled=False, prefix_attention_schedule=args.rtc_schedule,
                                        max_guidance_weight=args.rtc_max_guidance_weight, inference_delay=0))
        self.n_rtc = 0
        self.n_simple = 0
        self.last_ms = None
        self.horizon = 50             # 模型的 action_horizon；每次推理后按输出更新（预热的第一次是普通路径）

    def to_model_state(self, q):
        q = np.asarray(q, dtype=np.float64).reshape(-1)
        if q.shape[0] != 14:
            raise ValueError(f"joint_states must have 14 values, got {q.shape[0]}")
        q = q.copy()
        q[list(GRIPPER_IDX)] = q[list(GRIPPER_IDX)] / self.scale
        return q

    def to_robot_actions(self, a):
        a = np.asarray(a, dtype=np.float64).copy()
        a[:, list(GRIPPER_IDX)] = np.clip(a[:, list(GRIPPER_IDX)], 0.0, 1.0) * self.scale
        return a

    def image(self, arr):
        img = np.asarray(arr)
        if img.ndim != 3 or img.shape[-1] != 3:
            raise ValueError(f"image must be HxWx3, got {img.shape}")
        if self.args.bgr:
            img = img[..., ::-1]
        h, w = img.shape[:2]
        if abs(w / h - 4 / 3) > 0.02 and self.n == 0:
            log.warning("camera image is %dx%d; training images are 640x480 (4:3). Start the cameras at 640x480.", w, h)
        return np.ascontiguousarray(img.astype(np.uint8))

    def simple_request(self, simple):
        """SimpleRTC 请求：simple = {"prev": (k,14) 机器人单位, "delay": d, "window": L, "decay": ...}，或 None。"""
        if simple is None:
            return None
        from openpi.policies.rtc import simple_rtc_request
        prev = np.asarray(simple["prev"], dtype=np.float64).reshape(-1, 14).copy()
        prev[:, list(GRIPPER_IDX)] = prev[:, list(GRIPPER_IDX)] / self.scale     # 夹爪 m -> 0–1，与模型输出同单位
        return simple_rtc_request(prev, self.horizon, int(simple["delay"]), int(simple["window"]), simple.get("decay", "linear"))

    def infer(self, imgs, q, prompt=None, rtc=False, rtc_executed=0, rtc_reset=False, simple=None):
        obs = {
            "observation/image": self.image(imgs["middle_rgb"]),
            "observation/left_wrist_image": self.image(imgs["left_rgb"]),
            "observation/right_wrist_image": self.image(imgs["right_rgb"]),
            "observation/state": self.to_model_state(q).astype(np.float32),
            "prompt": prompt or self.prompt,
        }
        if rtc_reset:
            self.rtc.reset()
        self.rtc.config.enabled = bool(rtc) and simple is None
        sreq = self.simple_request(simple)
        req = sreq if sreq is not None else self.rtc.request(rtc_executed)
        t = time.time()
        out = self.policy.infer(obs, rtc=req)["actions"]
        dt = time.time() - t
        self.last_ms = dt * 1e3
        self.horizon = int(np.asarray(out).shape[0])
        self.rtc.update(out)          # 模型单位（夹爪 0–1），下一次的前缀与这里一致
        if sreq is not None:
            self.n_simple += 1
        elif req is not None:
            self.n_rtc += 1
        acts = self.to_robot_actions(out)
        self.n += 1
        if self.env is not None:
            acts, dev = clamp_joints(acts, *self.env)
            if dev > 1e-6:
                self.n_clamped += 1
                log.warning("infer #%d: joint actions clamped to the training range (max %.3f rad)", self.n, dev)
        log.info("infer #%d %.0f ms%s, first action %s", self.n, dt * 1e3,
                 (f" (simple_rtc d={simple['delay']} L={simple['window']} {simple.get('decay', 'linear')}, prev {len(simple['prev'])})"
                  if sreq is not None else f" (rtc, prev executed {rtc_executed})" if req is not None else ""),
                 np.round(acts[0], 3).tolist())
        return acts


def make_app(server):
    from flask import Flask, Response, jsonify, request

    app = Flask(__name__)

    @app.route("/health")
    def health():
        return jsonify({"ckpt": server.ckpt, "prompt": server.prompt, "n": server.n,
                        "gripper_scale": server.scale.tolist(), "n_clamped": server.n_clamped,
                        "joint_margin": server.args.joint_margin, "n_rtc": server.n_rtc,
                        "rtc_schedule": server.args.rtc_schedule,
                        "rtc_max_guidance_weight": server.args.rtc_max_guidance_weight,
                        "n_simple_rtc": server.n_simple, "simple_rtc": True, "last_infer_ms": server.last_ms})

    @app.route("/openpi", methods=["POST"])
    def openpi():
        try:
            f = request.files
            for k in ("left_rgb", "middle_rgb", "right_rgb", "joint_states"):
                if k not in f:
                    return jsonify({"error": f"Missing key: {k}"}), 400
            imgs = {k: np.load(BytesIO(f[k].read())) for k in ("left_rgb", "middle_rgb", "right_rgb")}
            q = np.load(BytesIO(f["joint_states"].read()))
            prompt = f["instruction"].read().decode("utf-8").strip() if "instruction" in f else ""
            if prompt and server.args.ignore_client_prompt:
                prompt = ""
            form = request.form
            simple = None
            if "prev_actions" in f:
                simple = {"prev": np.load(BytesIO(f["prev_actions"].read())),
                          "delay": int(form.get("simple_rtc_delay", "0") or 0),
                          "window": int(form.get("simple_rtc_window", "10") or 10),
                          "decay": form.get("simple_rtc_decay", "linear") or "linear"}
            acts = server.infer(imgs, q, prompt or None, rtc=form.get("rtc", "0") == "1",
                                rtc_executed=int(form.get("rtc_executed", "0") or 0), rtc_reset=form.get("rtc_reset", "0") == "1",
                                simple=simple)
            return Response(json.dumps(acts.tolist()), mimetype="application/json")
        except Exception as e:  # noqa: BLE001
            log.exception("inference failed")
            return jsonify({"error": str(e)}), 500

    return app


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=sorted(PROMPTS))
    ap.add_argument("--ckpt", default="", help="checkpoint step dir; default: <task>/<latest exp>/29999")
    ap.add_argument("--port", type=int, default=2100)
    ap.add_argument("--prompt", default="", help="override the training prompt")
    ap.add_argument("--ignore-client-prompt", action="store_true", default=True,
                    help="always use the training prompt (default on)")
    ap.add_argument("--use-client-prompt", dest="ignore_client_prompt", action="store_false")
    ap.add_argument("--gripper-scale-left", type=float, default=0.1)
    ap.add_argument("--gripper-scale-right", type=float, default=0.1)
    # 11-09 用户定：默认不按训练范围截断，只用部署节点里的仿真关节限位（URDF，已放宽到覆盖全部官方真机数据）。
    # 原默认 0.1 会把右手腕（table）反方向截在 -0.31 rad，模型想转也转不过去。
    ap.add_argument("--joint-margin", type=float, default=-1.0,
                    help="把关节输出限制在训练数据 q01/q99 外这么多 rad 以内；负数（默认）表示不限制")
    ap.add_argument("--bgr", action="store_true", help="client sends BGR images (lab-pc's original node does)")
    ap.add_argument("--rtc-schedule", default="exp", choices=("exp", "linear", "ones", "zeros"))
    ap.add_argument("--rtc-max-guidance-weight", type=float, default=5.0)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")

    server = Server(args)
    # 预热：第一次推理要编译，先用假数据跑一次
    t = time.time()
    dummy = {k: np.zeros((480, 640, 3), np.uint8) for k in ("left_rgb", "middle_rgb", "right_rgb")}
    server.infer(dummy, np.zeros(14), rtc=True, rtc_reset=True)     # 普通路径（没有上一段），并记下这一段
    server.infer(dummy, np.zeros(14), rtc=True, rtc_executed=10)   # RTC 路径单独编译一次
    q0 = np.zeros(14)
    q0[list(GRIPPER_IDX)] = server.scale
    server.infer(dummy, q0, simple={"prev": np.tile(q0, (40, 1)), "delay": 5, "window": 10})  # SimpleRTC 路径单独编译一次
    server.rtc.reset()
    server.n = server.n_rtc = server.n_simple = 0
    log.info("warm-up done in %.1f s; serving on :%d", time.time() - t, args.port)

    from gevent.pywsgi import WSGIServer
    WSGIServer(("127.0.0.1", args.port), make_app(server), log=None).serve_forever()


if __name__ == "__main__":
    main()
