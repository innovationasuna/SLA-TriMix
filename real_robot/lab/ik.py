"""PiPER 正/逆运动学（numpy）。DH 参数同 piper_sdk C_PiperForwardKinematics(dh_is_offset=1)，已与真机 end_pose 核对。
TCP = 法兰 + tcp × 工具 z。逆解：位置精确，姿态尽量竖直朝下（工具 z 接近 (0,0,-1)）。"""
import numpy as np

A = [0, 0, 285.03, -21.98, 0, 0]; AL = [0, -np.pi/2, 0, np.pi/2, -np.pi/2, np.pi/2]
TH = [0, -np.pi*172.22/180, -102.78/180*np.pi, 0, 0, 0]; D = [123, 0, 0, 250.75, 0, 91]
LIM = np.deg2rad([[-154, 154], [0, 195], [-175, 0], [-106, 106], [-75, 75], [-100, 100]])


def fk(q, tcp=0.143):
    T = np.eye(4)
    for i in range(6):
        ca, sa = np.cos(AL[i]), np.sin(AL[i]); t = q[i] + TH[i]; ct, st = np.cos(t), np.sin(t)
        T = T @ np.array([[ct, -st, 0, A[i]], [st*ca, ct*ca, -sa, -sa*D[i]], [st*sa, ct*sa, ca, ca*D[i]], [0, 0, 0, 1]])
    p = T[:3, 3] / 1000.0; z = T[:3, 2]
    return p + tcp * z, z


def fk_chain(q, tcp=0.143):
    """基座系下 J1…J6 各关节原点（J6 原点 = 法兰）和夹爪尖，(7, 3) 米；以及法兰的姿态矩阵（列：工具 x、y、z）。
    q 可以是 (6,) 或 (N, 6)，后者返回 (N, 7, 3) 和 (N, 3, 3)。"""
    q = np.asarray(q, float)
    one = q.ndim == 1
    q = q.reshape(-1, 6)
    T = np.tile(np.eye(4), (len(q), 1, 1))
    pts = []
    for i in range(6):
        ca, sa = np.cos(AL[i]), np.sin(AL[i]); t = q[:, i] + TH[i]; ct, st = np.cos(t), np.sin(t)
        M = np.zeros((len(q), 4, 4)); M[:, 3, 3] = 1
        M[:, 0, 0], M[:, 0, 1], M[:, 0, 3] = ct, -st, A[i]
        M[:, 1, 0], M[:, 1, 1], M[:, 1, 2], M[:, 1, 3] = st * ca, ct * ca, -sa, -sa * D[i]
        M[:, 2, 0], M[:, 2, 1], M[:, 2, 2], M[:, 2, 3] = st * sa, ct * sa, ca, ca * D[i]
        T = T @ M
        pts.append(T[:, :3, 3] / 1000.0)
    pts.append(pts[-1] + tcp * T[:, :3, 2])
    P, R = np.stack(pts, 1), T[:, :3, :3]
    return (P[0], R[0]) if one else (P, R)


def _solve(tgt, w, seeds, tcp):
    best = None
    for s in seeds:
        q = np.array(s, float)
        for _ in range(150):
            p, z = fk(q, tcp)
            r = np.concatenate([p - tgt, w * (z - np.array([0, 0, -1.0]))])
            if np.linalg.norm(r[:3]) < 1e-5 and w == 0:
                break
            J = np.zeros((6, 5))
            for k in range(5):
                dq = np.zeros(6); dq[k] = 1e-5
                p2, z2 = fk(q + dq, tcp)
                J[:, k] = (np.concatenate([p2 - tgt, w * (z2 - np.array([0, 0, -1.0]))]) - r) / 1e-5
            q[:5] = np.clip(q[:5] + 0.7 * np.linalg.lstsq(J, -r, rcond=None)[0], LIM[:5, 0], LIM[:5, 1])
        p, z = fk(q, tcp)
        perr = float(np.linalg.norm(p - tgt)); tilt = float(np.degrees(np.arccos(np.clip(-z[2], -1, 1))))
        key = (perr > 2e-3, tilt)
        if best is None or key < best[0]:
            best = (key, q.copy(), perr, tilt)
    return best[1], best[2], best[3]


def ik_down(tgt_base, tcp=0.143, max_tilt=40.0):
    """tgt_base: 基座坐标 (x,y,z) 米。返回 (q6, 位置误差 m, 倾角 deg) 或 None（够不着）。"""
    tgt = np.asarray(tgt_base, float)
    yaw = np.arctan2(tgt[1], tgt[0])
    seeds = [[yaw, 1.3, -0.8, 0, 0.9, 0], [yaw, 1.8, -1.3, 0, 1.0, 0], [yaw, 1.0, -0.4, 0, 0.6, 0],
             [yaw, 2.2, -2.0, 0, 1.2, 0], [yaw, 0.8, -1.5, 0, 0.3, 0]]
    for w in (0.3, 0.08, 0.02):
        q, perr, tilt = _solve(tgt, w, seeds, tcp)
        if perr < 2e-3 and tilt <= max_tilt:
            return q, perr, tilt
    return None
