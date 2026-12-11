"""items_handover 采集范围图（和 table 范围图同一种画法：机器人视角、两件物体画在一张图上）。"""
import csv, json, pathlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle
from matplotlib.path import Path

H = pathlib.Path(__file__).resolve().parent
import os
R = json.load(open(H / os.environ.get("REGION", "region_v1.json")))
rows = list(csv.DictReader(open(H.parent / "real_events.csv")))
f = lambda k: np.array([float(r[k]) for r in rows])
PEN, HO, HOLD, INK, MUTE = "#2a78d6", "#d9730d", "#7a52c7", "#222222", "#6b6b6b"
plt.rcParams["font.family"] = ["Hiragino Sans GB", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False
fig, ax = plt.subplots(figsize=(11.5, 7.4), dpi=130)
fig.patch.set_facecolor("#fcfcfb"); ax.set_facecolor("#fcfcfb")

def region(poly, cuts, col, name, label_xy):
    P = np.array(poly)                      # (x, y) -> plot (y, x)
    ax.add_patch(Polygon(P[:, ::-1], closed=True, fc=col, alpha=0.13, ec="none"))
    ax.add_patch(Polygon(P[:, ::-1], closed=True, fc="none", ec=col, lw=2.6, joinstyle="round"))
    clip = Path(P[:, ::-1])
    xc, yc = cuts["x_cuts"], cuts["y_cuts"]
    def seg(a, b):                           # draw only the part inside the region
        t = np.linspace(0, 1, 400); pts = np.outer(1 - t, a) + np.outer(t, b)
        m = clip.contains_points(pts); pts = pts[m]
        if len(pts): ax.plot(pts[:, 0], pts[:, 1], color=col, lw=0.9, alpha=0.85)
    lo_y, hi_y = P[:, 1].min(), P[:, 1].max()
    for x in xc[1:-1]: seg((lo_y, x), (hi_y, x))
    for i, ys in enumerate(yc):
        for y in ys[1:-1]: seg((y, xc[i]), (y, xc[i + 1]))
    ax.text(*label_xy, name, color=INK, fontsize=13, ha="center", va="bottom", weight="bold")
    ax.plot([label_xy[0] - 0.035, label_xy[0] + 0.035], [label_xy[1] - 0.004] * 2, color=col, lw=3, solid_capstyle="round")

region(R["pen_polygon"], R["cells"]["pen"], PEN, "笔（右手抓）", (-0.15, 0.693))
region(R["holder_polygon"], R["cells"]["holder"], HOLD, "笔筒（左手放）", (0.11, 0.728))
# 交接位（右指尖）抽样框：规格 x 0.40–0.52、y 0.03–0.11
ax.add_patch(Rectangle((0.03, 0.40), 0.08, 0.12, fc=HO, alpha=0.10, ec="none"))
ax.add_patch(Rectangle((0.03, 0.40), 0.08, 0.12, fc="none", ec=HO, lw=1.8, ls=(0, (5, 3))))
ax.annotate("交接位（右指尖）", xy=(0.11, 0.43), xytext=(0.27, 0.40), color=INK, fontsize=11, ha="center", va="center", arrowprops=dict(arrowstyle="-", color=MUTE, lw=0.8))
if os.environ.get("OFFICIAL"):
    for (x0, x1, y0, y1), c in (((0.52, 0.675, -0.30, 0.0), PEN), ((0.50, 0.70, 0.0, 0.25), HOLD)):
        ax.add_patch(Rectangle((y0, x0), y1 - y0, x1 - x0, fc="none", ec=c, lw=1.4, ls=(0, (4, 3))))
kw = dict(s=20, lw=1.0, zorder=5)
ax.scatter(f("R_cy"), f("R_cx"), fc="#fcfcfb", ec=PEN, marker="o", **kw)
ax.scatter(f("L_oy"), f("L_ox"), fc="#fcfcfb", ec=HOLD, marker="s", **kw)
ax.scatter(f("ho_Ry"), f("ho_Rx"), fc="#fcfcfb", ec=HO, marker="^", **kw)
for y, name in ((0.30, "左臂底座"), (-0.30, "右臂底座")):
    ax.scatter([y], [0.233], marker="^", s=90, color=INK, zorder=6)
    ax.text(y, 0.213, name, ha="center", va="top", fontsize=9.5, color=MUTE)
def area(p):
    p = np.array(p); return 0.5 * abs(np.dot(p[:, 0], np.roll(p[:, 1], 1)) - np.dot(p[:, 1], np.roll(p[:, 0], 1)))
inside = lambda poly, xs, ys: int(Path(np.array(poly)).contains_points(np.c_[xs, ys], radius=1e-9).sum())
txt = ("摆放规则（每回合）\n"
       "· 笔、笔筒各一张等面积九宫格，按已存条数补最少的格\n"
       f"· 面积：笔 {area(R['pen_polygon']):.3f} m²、笔筒 {area(R['holder_polygon']):.3f} m²\n"
       "· 范围 = 官方仿真范围 ∪ 真机示范，再按“规划可行（单次成功率 ≥ 0.1）”截，边界整理成规整的圆角形状\n"
       "· 笔的偏航 −30°–+35°；笔筒绕竖直轴随机；笔抓取轴线两侧 6 cm 内不放笔筒和干扰物\n"
       "· 交接位不随物体位置，单独在橙色虚线框内抽（离桌 16–30 cm，笔前倾 37–58°）\n"
       f"空心点 = 官方真机示范（60 条）：圆 = 右手抓笔点（{inside(R['pen_polygon'], f('R_cx'), f('R_cy'))}/60 在范围内），"
       f"方 = 左手松笔点，三角 = 交接时右指尖\n"
       + os.environ.get("NOTE", "注：左手松笔点比笔筒中心约远 3 cm，所以有的方点落在紫线外；范围按笔筒中心画。"))
fig.text(0.13, -0.02, txt, fontsize=9.8, color=INK, va="top", ha="left", linespacing=1.6,
         bbox=dict(boxstyle="round,pad=0.6", fc="#ffffff", ec="#c9c9c9", lw=1))
ax.set_xlim(0.42, -0.42); ax.set_ylim(0.18, 0.78); ax.set_aspect("equal")
ax.set_xlabel("y（米）   ← 机器人左侧 · 右侧 →", fontsize=11, color=INK)
ax.set_ylabel("x（米）   离机器人基座往前", fontsize=11, color=INK)
ax.grid(color="#e6e6e3", lw=0.6); ax.set_axisbelow(True)
for s in ax.spines.values(): s.set_color("#9a9a9a")
ax.tick_params(colors=MUTE)
ax.set_title(os.environ.get("TITLE", "items_handover 采集范围（v1：只规划不执行的扫描 324 个摆放 / 972 次）"), fontsize=13.5, color=INK, pad=10)
out = pathlib.Path(os.environ.get("OUT", "range_table_style.png"))
fig.savefig(out, bbox_inches="tight", facecolor=fig.get_facecolor()); print(out)
