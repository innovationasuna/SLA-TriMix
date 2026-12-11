"""Convert an official real-robot dataset (cobotmagic_Real_<task>, LeRobot v2.1) to the
layout of the official sim datasets (cobotmagic_Sim_<task>), which the official pi0.5 config
(LeRobotEmbodiChainDataConfig / pi05_base_robosynchallenge_full) reads as-is:

  observation.state [32] -> observation.qpos [14]   (left 6 joints + gripper, right 6 joints + gripper)
  action            [32] -> action           [14]   (indices 0-6 and 16-22, same order as sim qpos)
  observation.images.<cam> -> <cam>.color           (mp4 files hard-linked, not re-encoded)

Values are not rescaled (real gripper stays in its own units). End-effector dims are dropped.
--freeze-left-arm (click_bell only): the left arm does not move in that task, but rare sensor
jitter (~1e-3 rad) makes its delta actions mostly exactly 0 with a few outliers, which the
quantile normalization blows up by ~1e3. Freezing sets the left arm (6 joints + gripper) in both
qpos and action to the episode's first-frame value, so its delta actions are exactly 0. Raises if
the left arm moves by more than --freeze-max-dev.

--ee-pose (for SLA's end-effector config): also write observation.ee_pose / action.ee_pose [16] =
left xyz + quaternion (x, y, z, w) + gripper, then the same for the right arm, the layout of SLA's Piper
transforms. The pose is the recorded left/right_ee_* (link6 in the arm base frame; rot6d = first two columns
of the rotation matrix, row-major [r00, r01, r10, r11, r20, r21], checked against URDF forward kinematics);
grippers are the 14-dim ones (also frozen with --freeze-left-arm).

Usage: python convert_real_to_qpos14.py <src dataset dir> <dst dataset dir> [--freeze-left-arm] [--ee-pose]
"""
import argparse
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

IDX = list(range(0, 7)) + list(range(16, 23))
CAMS = ("cam_high", "cam_left_wrist", "cam_right_wrist")
VEC_KEYS = {"observation.state": "observation.qpos", "action": "action"}
EE_KEYS = {"observation.state": "observation.ee_pose", "action": "action.ee_pose"}
EE_NAMES = [f"{arm}_{n}" for arm in ("left", "right")
            for n in ("ee_x", "ee_y", "ee_z", "ee_qx", "ee_qy", "ee_qz", "ee_qw", "gripper")]


def rot6d_to_quat(r6):
    """(N, 6) row-major first two columns [r00, r01, r10, r11, r20, r21] -> (N, 4) quaternions (x, y, z, w)."""
    x, y = r6[:, [0, 2, 4]], r6[:, [1, 3, 5]]
    x = x / np.linalg.norm(x, axis=1, keepdims=True)
    y = y - x * np.sum(x * y, axis=1, keepdims=True)
    y = y / np.linalg.norm(y, axis=1, keepdims=True)
    m = np.stack([x, y, np.cross(x, y)], axis=2)  # columns x, y, z
    q = np.empty((len(m), 4))
    for i, r in enumerate(m):  # Shepperd's method
        tr = np.trace(r)
        if tr > 0:
            s = 2 * np.sqrt(tr + 1)
            q[i] = [(r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s, s / 4]
        else:
            k = int(np.argmax(np.diag(r)))
            j, l = (k + 1) % 3, (k + 2) % 3
            s = 2 * np.sqrt(1 + r[k, k] - r[j, j] - r[l, l])
            q[i, k], q[i, j], q[i, l] = s / 4, (r[j, k] + r[k, j]) / s, (r[l, k] + r[k, l]) / s
            q[i, 3] = (r[l, j] - r[j, l]) / s
    return q


def ee_pose16(v32, q14):
    """Raw 32-dim state/action -> [left xyz, quat, gripper, right xyz, quat, gripper] using the 14-dim grippers."""
    out = []
    for off, g in ((0, 6), (16, 13)):
        out += [v32[:, off + 7:off + 10], rot6d_to_quat(v32[:, off + 10:off + 16]), q14[:, g:g + 1]]
    return np.concatenate(out, axis=1).astype(np.float32)


def rename_key(k):
    if k in VEC_KEYS:
        return VEC_KEYS[k]
    for c in CAMS:
        if k == f"observation.images.{c}":
            return f"{c}.color"
    return k


def vec_stats(x):
    return {"min": x.min(0).tolist(), "max": x.max(0).tolist(), "mean": x.mean(0).tolist(),
            "std": x.std(0).tolist(), "count": [int(len(x))]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    ap.add_argument("--freeze-left-arm", action="store_true")
    ap.add_argument("--freeze-max-dev", type=float, default=0.01)
    ap.add_argument("--ee-pose", action="store_true")
    args = ap.parse_args()
    src, dst = args.src, args.dst
    if dst.exists():
        raise SystemExit(f"{dst} exists; remove it first")
    info = json.loads((src / "meta/info.json").read_text())
    assert info["codebase_version"] == "v2.1", info["codebase_version"]
    names = info["features"]["observation.state"]["names"]
    names = names[0] if isinstance(names[0], list) else names
    assert len(names) == 32 and names[6] == "left_gripper" and names[22] == "right_gripper", names

    tmp = dst.with_name(dst.name + ".partial")
    if tmp.exists():
        shutil.rmtree(tmp)  # leftover of a failed run of this script
    (tmp / "meta").mkdir(parents=True)

    # parquet: slice state/action, optionally freeze the left arm
    ep_vec = {}
    all_q, all_a, all_qe, all_ae, max_dev = [], [], [], [], 0.0
    for f in sorted((src / "data").rglob("*.parquet")):
        t = pq.read_table(f)
        q32 = np.stack(t.column("observation.state").to_numpy(zero_copy_only=False)).astype(np.float64)
        a32 = np.stack(t.column("action").to_numpy(zero_copy_only=False)).astype(np.float64)
        q, a = q32[:, IDX].astype(np.float32), a32[:, IDX].astype(np.float32)
        if args.freeze_left_arm:
            c = q[0, :7].copy()
            dev = float(max(np.abs(q[:, :7] - c).max(), np.abs(a[:, :7] - c).max()))
            max_dev = max(max_dev, dev)
            if dev > args.freeze_max_dev:
                raise SystemExit(f"{f}: left arm moves by {dev:.4f} > {args.freeze_max_dev}")
            q[:, :7] = c
            a[:, :7] = c
            q32[:, :16] = q32[0, :16]  # left joints, gripper and ee pose
            a32[:, :16] = q32[0, :16]
        if args.ee_pose:
            qe, ae = ee_pose16(q32, q), ee_pose16(a32, a)
        cols = {}
        for name in t.column_names:
            if name == "observation.state":
                cols["observation.qpos"] = pa.FixedSizeListArray.from_arrays(pa.array(q.reshape(-1)), 14)
                if args.ee_pose:
                    cols["observation.ee_pose"] = pa.FixedSizeListArray.from_arrays(pa.array(qe.reshape(-1)), 16)
            elif name == "action":
                cols["action"] = pa.FixedSizeListArray.from_arrays(pa.array(a.reshape(-1)), 14)
                if args.ee_pose:
                    cols["action.ee_pose"] = pa.FixedSizeListArray.from_arrays(pa.array(ae.reshape(-1)), 16)
            else:
                cols[name] = t.column(name)
        out = tmp / f.relative_to(src)
        out.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.table(cols), out)
        ep = int(t.column("episode_index")[0].as_py())
        ep_vec[ep] = (q, a, qe, ae) if args.ee_pose else (q, a)
        all_q.append(q)
        all_a.append(a)
        if args.ee_pose:
            all_qe.append(qe)
            all_ae.append(ae)

    # videos: same files, renamed key directory
    for mp4 in sorted((src / "videos").rglob("*.mp4")):
        rel = mp4.relative_to(src / "videos")
        chunk, key, fname = rel.parts
        out = tmp / "videos" / chunk / rename_key(key) / fname
        out.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(mp4, out)
        except OSError:
            shutil.copy2(mp4, out)

    # metadata
    feats = {}
    for k, v in info["features"].items():
        v = dict(v)
        if k in VEC_KEYS:
            v["shape"] = [14]
            v["names"] = [names[i] for i in IDX]
        feats[rename_key(k)] = v
        if args.ee_pose and k in EE_KEYS:
            feats[EE_KEYS[k]] = {**v, "shape": [16], "names": EE_NAMES}
    info["features"] = feats
    (tmp / "meta/info.json").write_text(json.dumps(info, indent=4))
    for name in ("episodes.jsonl", "tasks.jsonl"):
        shutil.copy2(src / "meta" / name, tmp / "meta" / name)

    with open(src / "meta/episodes_stats.jsonl") as fi, open(tmp / "meta/episodes_stats.jsonl", "w") as fo:
        for line in fi:
            e = json.loads(line)
            q, a, *ee = ep_vec[e["episode_index"]]
            st = {rename_key(k): v for k, v in e["stats"].items() if k not in VEC_KEYS}
            st["observation.qpos"], st["action"] = vec_stats(q), vec_stats(a)
            if ee:
                st["observation.ee_pose"], st["action.ee_pose"] = vec_stats(ee[0]), vec_stats(ee[1])
            e["stats"] = st
            fo.write(json.dumps(e) + "\n")
    if (src / "meta/stats.json").exists():
        s = json.loads((src / "meta/stats.json").read_text())
        s = {rename_key(k): v for k, v in s.items() if k not in VEC_KEYS}
        s["observation.qpos"] = vec_stats(np.concatenate(all_q))
        s["action"] = vec_stats(np.concatenate(all_a))
        if args.ee_pose:
            s["observation.ee_pose"] = vec_stats(np.concatenate(all_qe))
            s["action.ee_pose"] = vec_stats(np.concatenate(all_ae))
        (tmp / "meta/stats.json").write_text(json.dumps(s, indent=4))

    (tmp / "meta/conversion.json").write_text(json.dumps({
        "source": str(src.resolve()), "script": "scripts/convert_real_to_qpos14.py",
        "kept_indices": IDX, "freeze_left_arm": args.freeze_left_arm, "ee_pose": args.ee_pose,
        "freeze_max_dev_seen": max_dev if args.freeze_left_arm else None,
        "episodes": len(ep_vec), "frames": int(sum(len(q) for q in all_q)),
    }, indent=2))
    tmp.rename(dst)
    print(f"done {dst}: {len(ep_vec)} episodes, {sum(len(q) for q in all_q)} frames"
          + (f", left arm frozen (max dev {max_dev:.5f})" if args.freeze_left_arm else ""))


if __name__ == "__main__":
    main()
