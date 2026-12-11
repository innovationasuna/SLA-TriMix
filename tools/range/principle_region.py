"""v6：按用户的原则定范围——官方仿真范围尽量都包含、真机示范全部包含、再往外扩一些。
形状 = 凸包(官方仿真矩形 ∪ 真机点) 向外扩 MARGIN，再 ∩ 扫描出来能规划且看得见的区域（v4），角磨圆。"""
import csv, json, pathlib, sys
import numpy as np
from scipy.ndimage import gaussian_filter, binary_opening, binary_dilation
from scipy.spatial import ConvexHull
from matplotlib.path import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
H = pathlib.Path(__file__).resolve().parent
V4 = json.load(open(H / "region_v4_expanded.json"))
rows = list(csv.DictReader(open(H.parent / "real_events.csv"))); col = lambda k: np.array([float(r[k]) for r in rows])
OFF = {"pen": (0.52, 0.675, -0.30, 0.0), "holder": (0.50, 0.70, 0.0, 0.25)}          # 官方仿真随机范围（x0, x1, y0, y1）
MUST = {"pen": np.c_[col("R_cx"), col("R_cy")], "holder": np.c_[col("L_ox") - 0.03, col("L_oy")]}
MARGIN = float(sys.argv[1]) if len(sys.argv) > 1 else 0.03
STEP = 0.002
disk = lambda r: (lambda n: (np.add.outer(np.arange(-n, n + 1) ** 2, np.arange(-n, n + 1) ** 2) <= n * n))(int(round(r / STEP)))
def grid(ins, xs, ys):
    cx = np.cumsum(ins.sum(1)); tot = cx[-1]
    a0 = int(np.argmax(ins.any(1))); a1 = len(xs) - 1 - int(np.argmax(ins.any(1)[::-1]))
    xi = [a0] + [int(np.searchsorted(cx, tot * k / 3)) for k in (1, 2)] + [a1]; yc = []
    for a, b in zip(xi[:-1], xi[1:]):
        c = ins[a:b + 1].sum(0); cy = np.cumsum(c); t = cy[-1]
        l = int(np.argmax(c > 0)); h = len(ys) - 1 - int(np.argmax(c[::-1] > 0))
        yc.append([float(ys[l])] + [float(ys[int(np.searchsorted(cy, t * k / 3))]) for k in (1, 2)] + [float(ys[h])])
    return {"x_cuts": [float(xs[i]) for i in xi], "y_cuts": yc}
out = {"source": "hull(official rect ∪ real) + margin, ∩ region_v4_expanded", "margin_m": MARGIN, "official": OFF, "cells": {}}
for name in ("pen", "holder"):
    x0, x1, y0, y1 = OFF[name]; must = MUST[name]
    corners = np.array([[x0, y0], [x0, y1], [x1, y0], [x1, y1]])
    allp = np.vstack([corners, must]); hull = allp[ConvexHull(allp).vertices]
    lo = allp.min(0) - 0.15; hi = allp.max(0) + 0.15
    xs = np.arange(lo[0], hi[0], STEP); ys = np.arange(lo[1], hi[1], STEP)
    X, Y = np.meshgrid(xs, ys, indexing="ij"); pts = np.c_[X.ravel(), Y.ravel()]
    want = binary_dilation(Path(hull).contains_points(pts).reshape(X.shape), disk(MARGIN))
    feas = Path(np.array(V4[f"{name}_polygon"])).contains_points(pts).reshape(X.shape)
    off = (X >= x0) & (X <= x1) & (Y >= y0) & (Y <= y1)
    m = binary_opening(want & feas, disk(0.025))
    g = gaussian_filter(m.astype(float), 0.012 / STEP)
    for lev in (0.5, 0.45, 0.4, 0.35):
        cs = plt.contour(X, Y, g, levels=[lev]); best = max(cs.allsegs[0], key=len); plt.close()
        if Path(best).contains_points(must).all(): break
    ins = Path(best).contains_points(pts).reshape(X.shape)
    out[f"{name}_polygon"] = [[round(float(a), 4), round(float(b), 4)] for a, b in best[::3]]
    out["cells"][name] = grid(ins, xs, ys)
    A = STEP ** 2
    print(f"{name}: 面积 {ins.sum()*A:.4f} m2; 官方仿真范围 {off.sum()*A:.4f} m2, 其中包含 {(off&ins).sum()/off.sum()*100:.0f}%"
          f"（做不到或拍不全而没包含 {(off&~feas).sum()/off.sum()*100:.0f}%）; 真机点 {int(Path(best).contains_points(must).sum())}/{len(must)}; "
          f"比“官方∪真机”多出 {(ins & ~Path(hull).contains_points(pts).reshape(X.shape)).sum()*A*1e4:.0f} cm2")
json.dump(out, open(H / "region_v6_principle.json", "w"), indent=1)
