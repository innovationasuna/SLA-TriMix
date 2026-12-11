"""中间相机视角对齐：按官方顶部相机（仿真 cam_high）模型把手臂投影到画面（纯 numpy，不依赖 ROS、Flask）。
相机参数在 data/align_refs.json 的 camera（由 work/cam_align/make_refs.py 按 camgeo.py 写入）。
世界系 x 向前、y 向左、z 向上；基座系 = 世界系平移到基座 (x, y, base_z)。"""
import numpy as np

import ik


class Cam:
    def __init__(self, c):
        self.eye, tgt, up = (np.array(c[k], float) for k in ("eye", "target", "up"))
        self.fx, self.fy, self.cx, self.cy, self.w, self.h = c["fx"], c["fy"], c["cx"], c["cy"], c["w"], c["h"]
        d = (tgt - self.eye) / np.linalg.norm(tgt - self.eye)
        r = np.cross(d, up); r /= np.linalg.norm(r)
        self.R = np.stack([r, np.cross(d, r), d])          # 世界 -> 相机（x 右、y 下、z 前），同 camgeo.RCW
        self.base = {a: np.array([*c["base_" + a], c["base_z"]], float) for a in ("left", "right")}
        self.tcp = c.get("tcp", 0.143)

    def project(self, P):
        """世界坐标 (..., 3) -> 像素 (..., 2) 和相机前方距离 (...)。"""
        pc = (np.asarray(P, float) - self.eye) @ self.R.T
        return np.stack([self.cx + self.fx * pc[..., 0] / pc[..., 2], self.cy + self.fy * pc[..., 1] / pc[..., 2]], -1), pc[..., 2]


def arm_world(cam, arm, q6):
    """手臂中心线各点（基座、J1、J3、J4、J6 原点，世界坐标 (5, 3)）、法兰、夹爪尖。
    J1/J2 原点重合、J4/J5 原点重合，各只留一个；J6 原点就是法兰。"""
    P, _ = ik.fk_chain(np.asarray(q6, float)[:6], cam.tcp)
    P = cam.base[arm] + P
    line = np.vstack([cam.base[arm], P[[0, 2, 3, 5]]])
    return line, P[5], P[6]


def arm_markers(cam, arm, q6):
    """前端画标记用：{"line": [[u,v],…], "flange": [u,v], "tip": [u,v]}（像素，640×480 画面）。点在相机背后时返回 None。"""
    line, fl, tip = arm_world(cam, arm, q6)
    uv, z = cam.project(np.vstack([line, fl, tip]))
    if (z < 0.05).any():
        return None
    r = lambda a: [round(float(a[0]), 1), round(float(a[1]), 1)]
    return {"line": [r(p) for p in uv[:len(line)]], "flange": r(uv[-2]), "tip": r(uv[-1])}
