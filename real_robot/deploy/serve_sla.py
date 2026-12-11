#!/usr/bin/env python3
"""SLA 推理服务：加载 SLA（Spatial-Language-Action）的 checkpoint，对外接口与 serve_pi05.py 完全相同，部署节点和实验台网页不用改协议。

运行（在 SLA 环境里，代码在 main 的 RoboSynChallenge/policy/sla/）：
  source /data/robosyn/RoboSynChallenge-sla/scripts/activate.sh sla
  python serve_sla.py --task click_bell --ckpt <步数目录> [--port 2100]

请求：POST /openpi，multipart 文件（同 serve_pi05.py）
  left_rgb / middle_rgb / right_rgb  np.save 的 HxWx3 uint8 图像（默认 RGB；--bgr 表示客户端发的是 BGR）
  joint_states                       np.save 的 14 维关节，机器人单位：左 6 关节(rad)+左夹爪(m)，右 6 关节+右夹爪(m)
  instruction                        可选，文本；默认忽略，用 --prompt 或该任务训练时的提示词
  rtc / rtc_executed / rtc_reset     可选表单字段；SLA 没有服务端的前缀引导，收下但不起作用（部署节点的时间对齐 RTC 不受影响）
返回：JSON，[N][14] 的动作，机器人单位（关节 rad、夹爪 m），N = action_horizon（50）。

模型：训练配置按 checkpoint 选（--config > <ckpt>/effective_config.json 的 name > sla_base_robosynchallenge_full）。
新方法的配置 sla_base_robosynchallenge_tricks 带相关噪声：矩阵 action_noise_chol 在 params 里随 checkpoint 加载，缺失会报错。
旧配置 sla_base_robosynchallenge_full（14 维关节，关节差分动作、夹爪绝对值；policy 输出时已加回当前状态，
返回的是绝对关节目标）。归一化统计用 checkpoint 自带的那一份：<ckpt>/assets/<统计名>/norm_stats.json（例如
simreal/click_bell/grid9_v1_clean47_qpos14），统计名自动从目录里找。推理不用 VGGT/OmniVGGT（只在训练时算对齐损失）。
输入键（与训练时 repack 之后一致）：images/{cam_high, cam_left_wrist, cam_right_wrist}（uint8 HWC）、joint_state（14 维）、prompt。
单位：夹爪进模型 = 米 / scale（0–1，1 = 全开），出模型 = 0–1 截断后 × scale；scale 默认左右 0.1（同 serve_pi05.py）。
相机对应：middle -> cam_high，left -> cam_left_wrist，right -> cam_right_wrist。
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
    "item_assembly": "Pick up two centrifuge tubes from the table and dock them horizontally.",
    "sample_loading": "Pick up the test tube, and it to the other arm, and insert it to the rack.",
}
DEFAULT_CONFIG = "sla_base_robosynchallenge_full"   # 旧 checkpoint；新方法（相关噪声等）训的用 sla_base_robosynchallenge_tricks
GRIPPER_IDX = (6, 13)
JOINT_IDX = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]
log = logging.getLogger("serve_sla")


def asset_id_of(ckpt_dir):
    hits = glob.glob(f"{ckpt_dir}/assets/**/norm_stats.json", recursive=True)
    if len(hits) != 1:
        raise SystemExit(f"expected one norm_stats.json under {ckpt_dir}/assets, found {hits}")
    return os.path.relpath(os.path.dirname(hits[0]), f"{ckpt_dir}/assets")


def joint_envelope(ckpt_dir, margin):
    """训练统计里关节状态的 [q01 - margin, q99 + margin]（rad），可选地限制模型输出。"""
    st = json.load(open(glob.glob(f"{ckpt_dir}/assets/**/norm_stats.json", recursive=True)[0]))["norm_stats"]["state"]
    lo = np.array(st["q01"][:14], float) - margin
    hi = np.array(st["q99"][:14], float) + margin
    return lo[JOINT_IDX], hi[JOINT_IDX]


def config_name_of(ckpt_dir, override=""):
    """配置名：--config 优先；否则读 <ckpt>/effective_config.json 的 name（训练会话上传时存）；都没有用旧的默认配置。"""
    if override:
        return override, "--config"
    f = os.path.join(ckpt_dir, "effective_config.json")
    if os.path.isfile(f):
        return json.load(open(f))["name"], "effective_config.json"
    return DEFAULT_CONFIG, "default (no effective_config.json)"


def load_policy(ckpt_dir, config_name):
    from openpi.policies import policy_config as _policy_config
    from openpi.training import config as _config

    # 相关噪声的矩阵 action_noise_chol 在 params 里，create_trained_policy 自动加载；推理时不能显式传 noise=，否则绕过它
    cfg = _config.get_config(config_name)
    aid = asset_id_of(ckpt_dir)
    # 统计在 <ckpt>/assets/<aid>/norm_stats.json：把 asset_id（和 repo_id）都设成它
    data = dataclasses.replace(cfg.data, repo_id=aid, assets=dataclasses.replace(cfg.data.assets, asset_id=aid))
    cfg = dataclasses.replace(cfg, data=data)
    return _policy_config.create_trained_policy(cfg, ckpt_dir), aid


class Server:
    def __init__(self, args):
        self.args = args
        self.ckpt = args.ckpt.rstrip("/")
        if not os.path.isdir(os.path.join(self.ckpt, "params")):
            raise SystemExit(f"{self.ckpt}/params not found")
        self.prompt = args.prompt or PROMPTS[args.task]
        self.scale = np.array([args.gripper_scale_left, args.gripper_scale_right], dtype=np.float64)
        self.env = None if args.joint_margin < 0 else joint_envelope(self.ckpt, args.joint_margin)
        self.n = self.n_clamped = 0
        log.info("prompt %r; gripper scale (m at fully open) left %.4f right %.4f", self.prompt, *self.scale)
        t = time.time()
        self.config_name, src = config_name_of(self.ckpt, args.config)
        log.info("train config %s (from %s)", self.config_name, src)
        self.policy, self.asset_id = load_policy(self.ckpt, self.config_name)
        log.info("SLA checkpoint %s (asset %s) loaded in %.1f s", self.ckpt, self.asset_id, time.time() - t)

    def to_model_state(self, q):
        q = np.asarray(q, dtype=np.float64).reshape(-1)
        if q.shape[0] != 14:
            raise ValueError(f"joint_states must have 14 values, got {q.shape[0]}")
        q = q.copy()
        q[list(GRIPPER_IDX)] = q[list(GRIPPER_IDX)] / self.scale
        return q

    def to_robot_actions(self, a):
        a = np.asarray(a, dtype=np.float64)[:, :14].copy()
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

    def infer(self, imgs, q, prompt=None):
        obs = {
            "images": {"cam_high": self.image(imgs["middle_rgb"]),
                       "cam_left_wrist": self.image(imgs["left_rgb"]),
                       "cam_right_wrist": self.image(imgs["right_rgb"])},
            "joint_state": self.to_model_state(q).astype(np.float32),
            "prompt": prompt or self.prompt,
        }
        t = time.time()
        out = self.policy.infer(obs)["actions"]
        dt = time.time() - t
        acts = self.to_robot_actions(out)
        self.n += 1
        if self.env is not None:
            lo, hi = self.env
            clipped = acts.copy()
            clipped[:, JOINT_IDX] = np.clip(acts[:, JOINT_IDX], lo, hi)
            dev = float(np.abs(clipped - acts).max())
            if dev > 1e-6:
                self.n_clamped += 1
                log.warning("infer #%d: joint actions clamped to the training range (max %.3f rad)", self.n, dev)
            acts = clipped
        log.info("infer #%d %.0f ms, first action %s", self.n, dt * 1e3, np.round(acts[0], 3).tolist())
        return acts


def make_app(server):
    from flask import Flask, Response, jsonify, request

    app = Flask(__name__)

    @app.route("/health")
    def health():
        # 与 serve_pi05.py 相同的键（网页和部署节点按 ckpt 核对），另加 policy / asset
        return jsonify({"policy": "sla", "ckpt": server.ckpt, "asset": server.asset_id, "config": server.config_name, "prompt": server.prompt, "n": server.n,
                        "gripper_scale": server.scale.tolist(), "n_clamped": server.n_clamped,
                        "joint_margin": server.args.joint_margin, "n_rtc": 0, "rtc_schedule": None, "rtc_max_guidance_weight": None})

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
            acts = server.infer(imgs, q, prompt or None)
            return Response(json.dumps(acts.tolist()), mimetype="application/json")
        except Exception as e:  # noqa: BLE001
            log.exception("inference failed")
            return jsonify({"error": str(e)}), 500

    return app


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=sorted(PROMPTS))
    ap.add_argument("--ckpt", required=True, help="checkpoint step dir (contains params/ and assets/)")
    ap.add_argument("--port", type=int, default=2100)
    ap.add_argument("--config", default="", help="training config name; default: from <ckpt>/effective_config.json, else " + DEFAULT_CONFIG)
    ap.add_argument("--prompt", default="", help="override the default prompt of the task")
    ap.add_argument("--ignore-client-prompt", action="store_true", default=True)
    ap.add_argument("--use-client-prompt", dest="ignore_client_prompt", action="store_false")
    ap.add_argument("--gripper-scale-left", type=float, default=0.1)
    ap.add_argument("--gripper-scale-right", type=float, default=0.1)
    ap.add_argument("--joint-margin", type=float, default=-1.0,
                    help="把关节输出限制在训练统计 q01/q99 外这么多 rad 以内；负数（默认）表示不限制")
    ap.add_argument("--bgr", action="store_true", help="client sends BGR images")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")

    server = Server(args)
    # 预热：第一次推理要编译（H200 上约 12 s），先用假数据跑一次
    t = time.time()
    dummy = {k: np.zeros((480, 640, 3), np.uint8) for k in ("left_rgb", "middle_rgb", "right_rgb")}
    q0 = np.zeros(14)
    q0[list(GRIPPER_IDX)] = server.scale
    server.infer(dummy, q0)
    server.infer(dummy, q0)
    server.n = 0
    log.info("warm-up done in %.1f s; serving on :%d", time.time() - t, args.port)

    from gevent.pywsgi import WSGIServer
    WSGIServer(("127.0.0.1", args.port), make_app(server), log=None).serve_forever()


if __name__ == "__main__":
    main()
