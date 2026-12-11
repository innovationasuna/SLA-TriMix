"""合并后数据的摆放分布图（通用版）。给用户看九宫格是否均匀。
用法：uv run -q --no-project --with matplotlib --with numpy python plot_dist.py <任务> <数据目录> <region.json> <out.png> <标题>
数据目录里放 H200 outputs/sim_finalize/<任务>_grid9_<批次>/merged/ 的 episodes_meta.jsonl（必需）和 distractor_counts.jsonl（可选）。
table_rearrangement 是旧版合并脚本的格式（物体在 sides 里、盘子只有格子号），单独适配；其余任务用新版格式（cells / layout / extra）。
region.json 两种写法都认：<物体>_polygon + cells.<物体>，或 <物体>.{polygon,x_cuts,y_cuts}。"""
import collections
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager, patheffects
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Polygon, Rectangle

task, data_dir, region_p, out_p, title = sys.argv[1:6]
font_manager.fontManager.addfont("/System/Library/Fonts/STHeiti Medium.ttc")
plt.rcParams.update({"font.family": "Heiti TC", "axes.unicode_minus": False, "font.size": 10})
SURF, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]   # dataviz 参考色板 1–3 号，validate_palette 通过
SEQ = LinearSegmentedColormap.from_list("seq_blue", [SURF, "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])   # 单色由浅到深
HALO = [patheffects.withStroke(linewidth=2.6, foreground=SURF)]
NAMES = {"pipette": "移液枪", "beaker": "烧杯", "milk": "牛奶盒", "basket": "篮子", "tube": "试管", "rack": "试管架", "mixer": "搅拌器",
         "main": "铃", "bell": "铃", "plate": "盘子中心", "spoon": "勺子（左手抓）", "fork": "叉子（右手抓）", "cup": "杯子", "bottle": "瓶子",
         "drawer": "抽屉柜", "cabinet": "柜子（把手中心）", "tomato": "番茄", "left": "左管", "right": "右管", "pen": "笔", "holder": "笔筒"}
HANDS = {"left": "左手", "right": "右手"}

rows = [json.loads(l) for l in open(os.path.join(data_dir, "episodes_meta.jsonl"))]
R = json.load(open(region_p))
N = len(rows)
short = lambda k: NAMES.get(k, k).split("（")[0]

# ---- 每个物体：格子号、坐标、朝向、范围 ----
objs = []
if task == "table_rearrangement":
    for u, side in (("spoon", "left"), ("fork", "right")):
        objs.append(dict(key=u, cell=[r["sides"][side]["cell"] for r in rows], xy=np.array([r["sides"][side]["xy"] for r in rows]),
                         yaw=[r["sides"][side]["yaw_deg"] for r in rows], poly=np.array(R[f"{u}_polygon"]), cuts=R["cells"][u]))
    x0, x1, y0, y1 = R["plate_box"]
    objs.append(dict(key="plate", cell=[r["cells"]["plate"] for r in rows], xy=None, yaw=None, poly=None, box=(x0, x1, y0, y1),
                     note="（盘子只记录了格子号，没有逐条坐标，所以不画点）"))
    demos = {"左手": [r["params"]["demo"]["left"] for r in rows], "右手": [r["params"]["demo"]["right"] for r in rows]}
    extra_foot = "正面朝上：勺子 {:.0%}、叉子 {:.0%}（目标各 50%）".format(*[sum(r["sides"][s]["face_up"] for r in rows) / N for s in ("left", "right")])
else:
    lay = [r["layout"] for r in rows]
    for u in rows[0]["cells"]:
        if isinstance(lay[0].get(u), dict) and "xy" in lay[0][u]:      # 第四种写法（item_assembly）：layout.<物体>.{xy,yaw}，范围是 <物体>.outline + 9 个格子多边形
            objs.append(dict(key=u, cell=[r["cells"][u] for r in rows], xy=np.array([l[u]["xy"] for l in lay]), yaw=[l[u]["yaw"] for l in lay],
                             poly=np.array(R[u]["outline"]), cuts=None, cell_polys=[np.array(c) for c in R[u]["cells"]]))
            continue
        if u in R.get("boxes", {}):      # 第五种写法（drawer）：boxes.<物体> = [x0, x1, y0, y1]，均分 3×3；柜子的点是把手中心
            xk = {"cabinet": "handle_xy"}.get(u, f"{u}_xy")
            objs.append(dict(key=u, cell=[r["cells"][u] for r in rows], xy=np.array([l[xk] for l in lay]), yaw=[l[f"{u}_yaw_deg"] for l in lay],
                             poly=None, cuts=None, box=tuple(R["boxes"][u])))
            continue
        if isinstance(lay[0].get("xy"), dict) and u in lay[0]["xy"] and "polygons" in (R.get(u) or {}):
            # 第六种写法（water）：layout.xy.<物体>，范围是 <物体>.polygons[0].outer + 9 个格子的 box [x0, x1, y0, y1]
            objs.append(dict(key=u, cell=[r["cells"][u] for r in rows], xy=np.array([l["xy"][u] for l in lay]), yaw=None,
                             poly=np.array(R[u]["polygons"][0]["outer"]), cuts=None,
                             cell_polys=[np.array([[b[0], b[2]], [b[0], b[3]], [b[1], b[3]], [b[1], b[2]]]) for b in (c["box"] for c in R[u]["cells"])]))
            continue
        # 范围：<物体>.{polygon,x_cuts,y_cuts}；只有一个物体时也可以直接写在顶层（按铃）
        reg = R[u] if isinstance(R.get(u), dict) and "x_cuts" in R[u] else (R if len(rows[0]["cells"]) == 1 and "x_cuts" in R else None)
        poly = reg["polygon"] if reg else R.get(f"{u}_polygon")
        if f"{u}_region" in R:      # 第三种写法（sample_loading）：<物体>_region 是 GeoJSON 多边形，切分线在 <物体>_grid_cuts
            poly, reg = R[f"{u}_region"]["coordinates"][0], R[f"{u}_grid_cuts"]
        xk = f"{u}_xy" if f"{u}_xy" in lay[0] else {"main": "bell_xy", "mixer": "mixer_cross_xy"}.get(u)
        yk = next((k for k in (f"{u}_yaw_deg", f"{u}_yaw") if lay[0].get(k) is not None), None)
        objs.append(dict(key=u, cell=[r["cells"][u] for r in rows],
                         xy=np.array([l[xk] for l in lay]) if xk in lay[0] else None,
                         yaw=[l[yk] for l in lay] if yk else None,
                         poly=np.array(poly) if poly is not None else None, cuts=reg or R.get("cells", {}).get(u)))
    if isinstance(lay[0].get("xy"), dict):      # water：杯子不在账本的格子里，按落点所在的格统计，仅供参考
        for u in lay[0]["xy"]:
            if u in rows[0]["cells"] or "polygons" not in (R.get(u) or {}):
                continue
            xy = np.array([l["xy"][u] for l in lay])
            boxes = [c["box"] for c in R[u]["cells"]]
            cell = [next((n for n, b in enumerate(boxes) if b[0] <= x <= b[1] and b[2] <= y <= b[3]), -1) for x, y in xy]
            objs.append(dict(key=u, cell=cell, xy=xy, yaw=None, poly=np.array(R[u]["polygons"][0]["outer"]), cuts=None, ledger=False,
                             cell_polys=[np.array([[b[0], b[2]], [b[0], b[3]], [b[1], b[3]], [b[1], b[2]]]) for b in boxes]))
    d0 = (rows[0].get("extra") or {}).get("demo")
    if isinstance(d0, dict):
        demos = {HANDS[k]: [r["extra"]["demo"][k] for r in rows] for k in ("left", "right") if isinstance(d0.get(k), int)}
    elif d0 is not None:
        demos = {"": [r["extra"]["demo"] for r in rows]}
    else:
        demos = {}
    extra_foot = ""
    ex0 = rows[0].get("extra") or {}
    if "hole" in ex0:           # sample_loading：插进架子的哪个孔、纠偏类型
        hc = collections.Counter(r["extra"]["hole"] for r in rows).most_common()
        extra_foot = f"插的孔：用到 {len(hc)} 个，最多 #{hc[0][0]}（{hc[0][1]} 条）、#{hc[1][0]}（{hc[1][1]} 条）"
    if "handle_h_cm" in lay[0]:  # drawer：把手高度 4 档
        hh = collections.Counter(l["handle_h_cm"] for l in lay)
        extra_foot = "把手高度（cm）：" + "、".join(f"{k} {v} 条" for k, v in sorted(hh.items()))
    if "bottle_id" in lay[0]:   # water：瓶子款式
        bc = collections.Counter(l["bottle_id"] for l in lay)
        extra_foot = "瓶子款式：" + "、".join(f"{k} {v / N:.0%}" for k, v in sorted(bc.items(), key=lambda t: -t[1]))
    if "correction" in ex0:
        cc = collections.Counter(r["extra"]["correction"] for r in rows)
        extra_foot += "    纠偏回合：" + "、".join(f"{'无' if k == 'none' else k} {v / N:.0%}" for k, v in cc.most_common())
pair = len(objs) == 2 and all(o.get("ledger", True) for o in objs)
panels = (["demo"] if demos else []) + (["yaw"] if any(o["yaw"] is not None for o in objs) else []) + (["pair"] if pair else [])
dc_p = os.path.join(data_dir, "distractor_counts.jsonl")
if os.path.exists(dc_p):
    panels.append("dist")


def style(ax):
    ax.set_facecolor(SURF)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelsize=8.5, length=3)


H = 9.4 if len(panels) <= 3 else 11.4
fig = plt.figure(figsize=(15, H), dpi=160, facecolor=SURF)
gs = fig.add_gridspec(max(len(panels), 1), 3, width_ratios=[1, 1, 0.95], left=0.045, right=0.985, top=1 - 0.94 / H, bottom=1.12 / H, wspace=0.16,
                      hspace=0.5)
fig.text(0.045, 1 - 0.36 / H, title, fontsize=15, color=INK, ha="left", va="center")
fig.text(0.045, 1 - 0.68 / H, f"共 {N} 条；每个物体的范围分 9 格，每格目标约 {N / 9:.0f} 条。格子里的数字是该格实际条数。", fontsize=10.5, color=INK2,
         ha="left", va="center")

# ---- 桌面俯视 ----
ax = fig.add_subplot(gs[:, :2])
style(ax)
ax.set_aspect("equal")
ext = []
for k, o in enumerate(objs):
    col = SERIES[k % 3]
    cnt = collections.Counter(c for c in o["cell"] if c >= 0)
    lab = f"{NAMES.get(o['key'], o['key'])}  每格 {min(cnt.values())}–{max(cnt.values())} 条"
    if not o.get("ledger", True):   # 格号是按落点算出来的；和账本里的物体逐条相同时说明两者用同一个格号
        lab += f"（与{short(objs[0]['key'])}同一个格号）" if list(o["cell"]) == list(objs[0]["cell"]) else "（按落点所在的格统计）"
    if o.get("box"):
        x0, x1, y0, y1 = o["box"]
        xs, ys = np.linspace(x0, x1, 4), np.linspace(y0, y1, 4)
        cells = [((ys[j], xs[i]), ys[j + 1] - ys[j], xs[i + 1] - xs[i]) for i in range(3) for j in range(3)]
        for c in cells:
            ax.add_patch(Rectangle(*c, facecolor=col, alpha=0.13, edgecolor="none", zorder=1))
        ax.add_patch(Rectangle((y0, x0), y1 - y0, x1 - x0, fill=False, edgecolor=col, linewidth=1.4, zorder=4))
        top, ymid = x1, (y0 + y1) / 2
        ext += [(x0, y0), (x1, y1)]
        if o.get("xy") is not None:
            ax.scatter(o["xy"][:, 1], o["xy"][:, 0], s=9, color=col, alpha=0.5, linewidths=0, zorder=2)
        if o.get("note"):
            ax.text(ymid, x0 - 0.012, o["note"], ha="center", va="top", fontsize=8.5, color=MUTED)
    elif o.get("cell_polys"):
        cells = []
        ax.add_patch(Polygon(o["poly"][:, ::-1], closed=True, fill=False, edgecolor=col, linewidth=1.4, joinstyle="round", zorder=4))
        top, ymid = o["poly"][:, 0].max(), o["poly"][:, 1].mean()
        ext += [tuple(p) for p in o["poly"]]
        ax.scatter(o["xy"][:, 1], o["xy"][:, 0], s=9, color=col, alpha=0.5, linewidths=0, zorder=2)
        for n, cp in enumerate(o["cell_polys"]):
            ax.add_patch(Polygon(cp[:, ::-1], closed=True, fill=False, edgecolor=MUTED, linewidth=0.7, joinstyle="round", zorder=3))
            pts = o["xy"][np.array(o["cell"]) == n]             # 数字放在该格实际落点的中心，格子形状不规则时也不会跑到格外
            cx, cy = (pts[:, 0].mean(), pts[:, 1].mean()) if len(pts) else (cp[:, 0].mean(), cp[:, 1].mean())
            ax.text(cy, cx, str(cnt[n]), ha="center", va="center", fontsize=13, color=INK, path_effects=HALO, zorder=5)
    else:
        xc, yc = o["cuts"]["x_cuts"], o["cuts"]["y_cuts"]
        cells = [((yc[i][j], xc[i]), yc[i][j + 1] - yc[i][j], xc[i + 1] - xc[i]) for i in range(3) for j in range(3)]
        if o["poly"] is not None:
            ax.add_patch(Polygon(o["poly"][:, ::-1], closed=True, fill=False, edgecolor=col, linewidth=1.4, joinstyle="round"))
            top, ymid = o["poly"][:, 0].max(), o["poly"][:, 1].mean()
            ext += [tuple(p) for p in o["poly"]]
        else:
            top, ymid = xc[-1], (yc[1][0] + yc[1][-1]) / 2
        ext += [(xc[0], min(r[0] for r in yc)), (xc[-1], max(r[-1] for r in yc))]
        if o["xy"] is not None:
            ax.scatter(o["xy"][:, 1], o["xy"][:, 0], s=9, color=col, alpha=0.5, linewidths=0, zorder=2)
    for n, c in enumerate(cells):
        ax.add_patch(Rectangle(*c, fill=False, edgecolor=MUTED, linewidth=0.7, zorder=3))
        ax.text(c[0][0] + c[1] / 2, c[0][1] + c[2] / 2, str(cnt[n]), ha="center", va="center", fontsize=13, color=INK, path_effects=HALO, zorder=5)
    ax.text(ymid, top + 0.012, lab, ha="center", va="bottom", fontsize=11, color=INK)
ext = np.array(ext)
ax.set_xlim(ext[:, 1].max() + 0.05, ext[:, 1].min() - 0.05)   # 左手边（y 为正）画在左边
ax.set_ylim(ext[:, 0].min() - 0.05, ext[:, 0].max() + 0.06)
ax.set_xlabel("y（m）  ← 机器人左手边          右手边 →", color=INK2, fontsize=10)
ax.set_ylabel("x（m）  ↑ 离机器人更远", color=INK2, fontsize=10)
ax.grid(color=GRID, linewidth=0.6, zorder=0)
ax.set_axisbelow(True)

# ---- 右列 ----
for slot, kind in enumerate(panels):
    a = fig.add_subplot(gs[slot, 2])
    style(a)
    if kind == "demo":      # 回放用了哪条真机示范：每只手一条"按次数从多到少排"的阶梯线
        notes = []
        for k, (lab, ids) in enumerate(demos.items()):
            items = sorted(collections.Counter(ids).items(), key=lambda t: -t[1])
            v = [n for _, n in items]
            if len(demos) == 1:
                a.bar(range(len(v)), v, width=0.72, color=SERIES[k], linewidth=0)
            else:
                a.stairs(v, np.arange(len(v) + 1), color=SERIES[k], linewidth=2)
                a.text(len(v) + 0.6, v[-1] + (3 if k == 0 else -1), lab, color=INK, fontsize=9.5, va="center", ha="left")
            notes.append(f"{lab + '：' if lab else ''}用到 {len(v)} 条，最多 #{items[0][0]}（{items[0][1]} 次），最少 #{items[-1][0]}（{items[-1][1]} 次）")
            mean = N / len(v)
        a.axhline(mean, color=INK2, linewidth=0.9, linestyle=(0, (4, 3)))
        a.text(0, mean, f"平均 {mean:.0f}", ha="left", va="bottom", fontsize=8.5, color=INK2)
        a.set_title("回放用的真机示范：每条被用到的次数，从多到少排", fontsize=10.5, color=INK, loc="left", pad=6)
        a.text(0.985, 0.93, "\n".join(notes), transform=a.transAxes, ha="right", va="top", fontsize=9, color=INK2, linespacing=1.5)
        a.set_xticks([])
        a.set_xlim(-1, max(len(set(i)) for i in demos.values()) * 1.1 + 1)
        a.set_ylabel("次数", color=INK2, fontsize=9)
    elif kind == "yaw":
        yawed = [(k, o) for k, o in enumerate(objs) if o["yaw"] is not None]
        allyaw = np.concatenate([o["yaw"] for _, o in yawed])
        lo, hi = np.floor(allyaw.min() / 5) * 5, np.ceil(allyaw.max() / 5) * 5
        step = 5 if hi - lo <= 120 else 10
        bins = np.arange(lo, hi + 0.1, step)
        for k, o in yawed:
            h, _ = np.histogram(o["yaw"], bins)
            a.stairs(h, bins, color=SERIES[k % 3], linewidth=2)
            edge = np.nonzero(h)[0][-1]
            a.text(bins[edge + 1] + (hi - lo) * 0.012, h[edge], short(o["key"]), color=INK, fontsize=9.5, va="center", ha="left")
        a.set_xlim(lo - (hi - lo) * 0.02, hi + (hi - lo) * 0.13)
        a.set_ylim(0, None)
        a.set_title(f"初始朝向（度，每档 {step}°）", fontsize=10.5, color=INK, loc="left", pad=6)
        a.set_ylabel("条数", color=INK2, fontsize=9)
    elif kind == "pair":    # 两个物体的格子组合
        M = np.zeros((9, 9), int)
        for ca, cb in zip(objs[0]["cell"], objs[1]["cell"]):
            M[ca, cb] += 1
        a.imshow(M, cmap=SEQ, vmin=0, vmax=max(M.max(), 1), aspect="auto")
        for i in range(9):
            for j in range(9):
                a.text(j, i, str(M[i, j]), ha="center", va="center", fontsize=7.5, color="#ffffff" if M[i, j] > 0.55 * M.max() else INK)
        a.set_xticks(range(9)); a.set_yticks(range(9))
        a.set_xlabel(f"{short(objs[1]['key'])}的格子号", color=INK2, fontsize=9)
        a.set_ylabel(f"{short(objs[0]['key'])}的格子号", color=INK2, fontsize=9)
        a.tick_params(length=0)
        for s in a.spines.values():
            s.set_visible(False)
        nz = M[M > 0]
        a.set_title(f"格子组合的条数：{len(nz)} 种组合，每种 {nz.min()}–{nz.max()} 条（81 种均分时约 {N / 81:.0f}）", fontsize=10.5, color=INK, loc="left",
                    pad=6)
        continue
    elif kind == "dist":
        placed = [d["placed"] for d in map(json.loads, open(dc_p)) if d.get("requested") is not None]
        h = collections.Counter(placed)
        a.bar(range(11), [h.get(i, 0) for i in range(11)], width=0.72, color=SERIES[0], linewidth=0)
        share = [sum(h.get(i, 0) for i in rng) / len(placed) for rng in (range(0, 1), range(1, 4), range(4, 8), range(8, 11))]
        a.set_title(f"干扰物件数（按每次重置统计，共 {len(placed)} 次，含没存下的回合）", fontsize=10.5, color=INK, loc="left", pad=6)
        a.text(0.985, 0.93, "0 / 1–3 / 4–7 / 8–10 件\n目标 15 / 35 / 30 / 20%\n实际 " + " / ".join(f"{s:.0%}" for s in share), transform=a.transAxes,
               ha="right", va="top", fontsize=9, color=INK2, linespacing=1.5)
        a.set_xticks(range(11))
        a.set_xlabel("实际摆上的件数", color=INK2, fontsize=9)
        a.set_ylabel("次数", color=INK2, fontsize=9)
    a.grid(axis="y", color=GRID, linewidth=0.6)
    a.set_axisbelow(True)

T = sorted((r.get("T") or r["source"]["length"]) for r in rows)
hosts = collections.Counter(r["source"]["host"] for r in rows)
pa = [r.get("plan_attempts") or 1 for r in rows]
foot = (extra_foot + "    " if extra_foot else "") + (
    f"回合长度：{T[0]}–{T[-1]} 步，中位 {T[N // 2]} 步    规划一次就成：{sum(p == 1 for p in pa) / N:.0%}")
fig.text(0.045, 0.42 / H, foot, fontsize=9.5, color=INK2, ha="left", va="center")
top_hosts = hosts.most_common(12)
host_txt = "、".join(f"{h} {n}" for h, n in top_hosts) + (f" 等 {len(hosts)} 台" if len(hosts) > len(top_hosts) else "")
fig.text(0.045, 0.18 / H, "来自机器：" + host_txt, fontsize=9.5, color=INK2, ha="left", va="center")
fig.savefig(out_p, facecolor=SURF)
print("saved", out_p)
