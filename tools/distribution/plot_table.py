"""合并后数据的摆放分布图（table_rearrangement）。给用户看九宫格是否均匀。
用法：uv run -q --no-project --with matplotlib --with numpy python plot_table.py <episodes_meta.jsonl> <region.json> <out.png> <标题>
episodes_meta.jsonl 取自 H200 outputs/sim_finalize/<任务>_grid9_<批次>/merged/。"""
import collections
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager, patheffects
from matplotlib.patches import Polygon, Rectangle

meta_p, region_p, out_p, title = sys.argv[1:5]
font_manager.fontManager.addfont("/System/Library/Fonts/STHeiti Medium.ttc")
plt.rcParams.update({"font.family": "Heiti TC", "axes.unicode_minus": False, "font.size": 10})
SURF, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"   # dataviz 参考色板 1–3 号，validate_palette 通过
HALO = [patheffects.withStroke(linewidth=2.6, foreground=SURF)]

rows = [json.loads(l) for l in open(meta_p)]
R = json.load(open(region_p))
N = len(rows)


def style(ax):
    ax.set_facecolor(SURF)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelsize=8.5, length=3)


fig = plt.figure(figsize=(15, 9.4), dpi=160, facecolor=SURF)
gs = fig.add_gridspec(3, 3, width_ratios=[1, 1, 0.95], height_ratios=[1, 1, 1], left=0.045, right=0.985, top=0.9, bottom=0.085,
                      wspace=0.16, hspace=0.42)
fig.text(0.045, 0.962, title, fontsize=15, color=INK, ha="left", va="center")
fig.text(0.045, 0.928, f"共 {N} 条；每个物体的范围分 9 格，每格目标约 {N / 9:.0f} 条。格子里的数字是该格实际条数。", fontsize=10.5, color=INK2, ha="left",
         va="center")

# ---- 桌面俯视：勺、叉的初始位置和每格条数，盘子每格条数 ----
ax = fig.add_subplot(gs[:, :2])
style(ax)
ax.set_aspect("equal")
for u, side, col in (("spoon", "left", BLUE), ("fork", "right", ORANGE)):
    poly = np.array(R[f"{u}_polygon"])
    ax.add_patch(Polygon(poly[:, ::-1], closed=True, fill=False, edgecolor=col, linewidth=1.4, joinstyle="round"))
    xy = np.array([r["sides"][side]["xy"] for r in rows])
    ax.scatter(xy[:, 1], xy[:, 0], s=9, color=col, alpha=0.5, linewidths=0, zorder=2)
    xc, yc = R["cells"][u]["x_cuts"], R["cells"][u]["y_cuts"]
    cnt = collections.Counter(r["sides"][side]["cell"] for r in rows)
    for i in range(3):
        for j in range(3):
            ax.add_patch(Rectangle((yc[i][j], xc[i]), yc[i][j + 1] - yc[i][j], xc[i + 1] - xc[i], fill=False, edgecolor=MUTED, linewidth=0.7,
                                   zorder=3))
            ax.text((yc[i][j] + yc[i][j + 1]) / 2, (xc[i] + xc[i + 1]) / 2, str(cnt[3 * i + j]), ha="center", va="center", fontsize=13,
                    color=INK, path_effects=HALO, zorder=5)
    lab = {"spoon": "勺子（左手抓）", "fork": "叉子（右手抓）"}[u]
    ax.text(poly[:, 1].mean(), poly[:, 0].max() + 0.012, f"{lab}  每格 {min(cnt.values())}–{max(cnt.values())} 条", ha="center", va="bottom",
            fontsize=11, color=INK)
x0, x1, y0, y1 = R["plate_box"]
cnt = collections.Counter(r["cells"]["plate"] for r in rows)
xs, ys = np.linspace(x0, x1, 4), np.linspace(y0, y1, 4)
for i in range(3):
    for j in range(3):
        ax.add_patch(Rectangle((ys[j], xs[i]), ys[j + 1] - ys[j], xs[i + 1] - xs[i], facecolor=AQUA, alpha=0.13, edgecolor="none", zorder=1))
        ax.add_patch(Rectangle((ys[j], xs[i]), ys[j + 1] - ys[j], xs[i + 1] - xs[i], fill=False, edgecolor=MUTED, linewidth=0.7, zorder=3))
        ax.text((ys[j] + ys[j + 1]) / 2, (xs[i] + xs[i + 1]) / 2, str(cnt[3 * i + j]), ha="center", va="center", fontsize=13, color=INK,
                path_effects=HALO, zorder=5)
ax.add_patch(Rectangle((y0, x0), y1 - y0, x1 - x0, fill=False, edgecolor=AQUA, linewidth=1.4, zorder=4))
ax.text((y0 + y1) / 2, x1 + 0.012, f"盘子中心  每格 {min(cnt.values())}–{max(cnt.values())} 条", ha="center", va="bottom", fontsize=11, color=INK)
ax.text((y0 + y1) / 2, x0 - 0.012, "（盘子只记录了格子号，没有逐条坐标，所以不画点）", ha="center", va="top", fontsize=8.5, color=MUTED)
ax.set_xlim(0.40, -0.32)   # 左手边（y 为正）画在左边
ax.set_ylim(0.33, 0.73)
ax.set_xlabel("y（m）  ← 机器人左手边          右手边 →", color=INK2, fontsize=10)
ax.set_ylabel("x（m）  ↑ 离机器人更远", color=INK2, fontsize=10)
ax.grid(color=GRID, linewidth=0.6, zorder=0)
ax.set_axisbelow(True)

# ---- 回放用的是哪条真机示范 ----
for k, (side, col, lab) in enumerate((("left", BLUE, "左手（勺子）"), ("right", ORANGE, "右手（叉子）"))):
    a = fig.add_subplot(gs[k, 2])
    style(a)
    c = collections.Counter(r["params"]["demo"][side] for r in rows)
    items = sorted(c.items(), key=lambda t: -t[1])
    v = [n for _, n in items]
    a.bar(range(len(v)), v, width=0.72, color=col, linewidth=0)
    mean = N / len(v)
    a.axhline(mean, color=INK2, linewidth=0.9, linestyle=(0, (4, 3)))
    a.text(len(v) - 0.5, mean, f"平均 {mean:.0f}", ha="right", va="bottom", fontsize=8.5, color=INK2)
    a.set_title(f"{lab}回放的真机示范：共用到 {len(v)} 条，按次数从多到少排", fontsize=10.5, color=INK, loc="left", pad=6)
    a.set_xticks([])
    a.set_ylabel("被用到的次数", color=INK2, fontsize=9)
    a.grid(axis="y", color=GRID, linewidth=0.6)
    a.set_axisbelow(True)
    top = "、".join(f"#{d}（{n}）" for d, n in items[:3])
    low = "、".join(f"#{d}（{n}）" for d, n in items[-3:])
    a.text(0.985, 0.93, f"最多：{top}\n最少：{low}", transform=a.transAxes, ha="right", va="top", fontsize=9, color=INK2, linespacing=1.5)

# ---- 朝向 ----
a = fig.add_subplot(gs[2, 2])
style(a)
bins = np.linspace(-45, 45, 19)
for side, col, lab in (("left", BLUE, "勺子"), ("right", ORANGE, "叉子")):
    yaw = [r["sides"][side]["yaw_deg"] for r in rows]
    h, _ = np.histogram(yaw, bins)
    a.stairs(h, bins, color=col, linewidth=2)
    a.text(bins[-1] + 1, h[-1], lab, color=INK, fontsize=9.5, va="center", ha="left")
a.axhline(N / 18, color=INK2, linewidth=0.9, linestyle=(0, (4, 3)))
a.text(-45, N / 18, f"均匀时每档 {N / 18:.0f}", ha="left", va="bottom", fontsize=8.5, color=INK2)
a.set_xlim(-47, 55)
a.set_ylim(0, None)
a.set_xticks(range(-45, 46, 15))
a.set_title("初始朝向（度，每档 5°）", fontsize=10.5, color=INK, loc="left", pad=6)
a.set_ylabel("条数", color=INK2, fontsize=9)
a.grid(axis="y", color=GRID, linewidth=0.6)
a.set_axisbelow(True)

up = {s: sum(r["sides"][s]["face_up"] for r in rows) for s in ("left", "right")}
T = sorted(r["T"] for r in rows)
hosts = collections.Counter(r["source"]["host"] for r in rows)
foot = (f"正面朝上：勺子 {up['left'] / N:.0%}、叉子 {up['right'] / N:.0%}（目标各 50%）    回合长度：{T[0]}–{T[-1]} 步，中位 {T[N // 2]} 步    "
        f"来自机器：" + "、".join(f"{h} {n}" for h, n in hosts.most_common()))
fig.text(0.045, 0.028, foot, fontsize=9.5, color=INK2, ha="left", va="center")
fig.savefig(out_p, facecolor=SURF)
print("saved", out_p)
