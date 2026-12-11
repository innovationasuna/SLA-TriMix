"""把范围整理成更规整的形状 -> region_v3_regular.json。
用户 11-12："再平滑一些，图形更加正常规整一点，不用真的完全贴合你直接规划的那个边界"。
做法（2 mm 栅格）：并上真机点的凸包（外扩 1.5 cm）-> 闭运算填缺口 -> 开运算去掉细的突出 -> 高斯平滑 -> 取 0.5 等值线。"""
import csv, json, pathlib, sys
import numpy as np
from scipy.ndimage import gaussian_filter, binary_closing, binary_opening, binary_dilation
from scipy.spatial import ConvexHull
from matplotlib.path import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

H = pathlib.Path(__file__).resolve().parent
R = json.load(open(H / "region_v2.json"))
rows = list(csv.DictReader(open(H.parent / "real_events.csv")))
col = lambda k: np.array([float(r[k]) for r in rows])
STEP = 0.002
RC, RO, SIG = (float(a) for a in (sys.argv[1:4] + ["0.05", "0.05", "0.03"][len(sys.argv) - 1:]))
disk = lambda r: (lambda n: (np.add.outer(np.arange(-n, n + 1) ** 2, np.arange(-n, n + 1) ** 2) <= n * n))(int(round(r / STEP)))

def regular(poly, must):
    P = np.array(poly); lo = P.min(0) - 0.12; hi = P.max(0) + 0.12
    xs = np.arange(lo[0], hi[0], STEP); ys = np.arange(lo[1], hi[1], STEP)
    X, Y = np.meshgrid(xs, ys, indexing="ij"); pts = np.c_[X.ravel(), Y.ravel()]
    m0 = Path(P).contains_points(pts).reshape(X.shape)
    hull = Path(must[ConvexHull(must).vertices]).contains_points(pts).reshape(X.shape)
    m = m0 | binary_dilation(hull, disk(0.015))
    m = binary_closing(m, disk(RC)); m = binary_opening(m, disk(RO))
    g = gaussian_filter(m.astype(float), SIG / STEP)
    for lev in (0.5, 0.45, 0.4, 0.35):
        cs = plt.contour(X, Y, g, levels=[lev]); best = max(cs.allsegs[0], key=len); plt.close()
        if Path(best).contains_points(must).all(): break
    ins = Path(best).contains_points(pts).reshape(X.shape)
    return best, ins, m0, (xs, ys), lev

def cells(ins, xs, ys):
    cx = np.cumsum(ins.sum(1)); tot = cx[-1]
    a0 = int(np.argmax(ins.any(1))); a1 = len(xs) - 1 - int(np.argmax(ins.any(1)[::-1]))
    xi = [a0] + [int(np.searchsorted(cx, tot * k / 3)) for k in (1, 2)] + [a1]; yc = []
    for a, b in zip(xi[:-1], xi[1:]):
        c = ins[a:b + 1].sum(0); cy = np.cumsum(c); t = cy[-1]
        l = int(np.argmax(c > 0)); h = len(ys) - 1 - int(np.argmax(c[::-1] > 0))
        yc.append([float(ys[l])] + [float(ys[int(np.searchsorted(cy, t * k / 3))]) for k in (1, 2)] + [float(ys[h])])
    return {"x_cuts": [float(xs[i]) for i in xi], "y_cuts": yc}

out = {"source": "region_v2.json", "closing_m": RC, "opening_m": RO, "sigma_m": SIG, "cells": {}}
musts = {"pen": np.c_[col("R_cx"), col("R_cy")], "holder": np.c_[col("L_ox") - 0.03, col("L_oy")]}  # 笔筒中心 = 松笔点退 3 cm
for name, must in musts.items():
    best, ins, m0, (xs, ys), lev = regular(R[f"{name}_polygon"], must)
    out[f"{name}_polygon"] = [[round(float(a), 4), round(float(b), 4)] for a, b in best[::3]]
    out["cells"][name] = cells(ins, xs, ys)
    A = STEP ** 2
    print(f"{name}: 面积 {m0.sum()*A:.4f} -> {ins.sum()*A:.4f} m2, 新增 {(ins & ~m0).sum()*A*1e4:.0f} cm2, 去掉 {(m0 & ~ins).sum()*A*1e4:.0f} cm2, "
          f"真机点 {int(Path(best).contains_points(must).sum())}/{len(must)}, 等值线 {lev}")
json.dump(out, open(H / "region_v3_regular.json", "w"), indent=1)
