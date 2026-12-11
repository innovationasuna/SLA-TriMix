"""Convert a sim dataset collected with EmbodiChain (LeRobot v2.1, after
RoboSynChallenge/scripts/convert_lerobot3.0_to_2.1.py) to the layout the pi0.5 config reads.

  observation.state [14] -> observation.qpos [14]   (values unchanged)
  action            [14] -> action           [14]   label[t] = commanded action[t+1]; the last frame
                                                     keeps its own command
  observation.images.<cam> -> <cam>.color           (mp4 files hard-linked, not re-encoded)

Label (decided 2026-11-05, confirmed 2026-11-11): the joint and gripper commands sent during
collection, shifted one row forward, for all 14 dims; grippers are the 0-1 commands.
EmbodiChain records each row after the step, so the action stored in row t is the command that
produced state[t]; the command issued from the observation of frame t is the one in row t+1.

The earlier rule (label[t] = state[t+1]) is gone on purpose: during a grasp the measured gripper
stops at the object's width, so the label never asked the gripper to close and a policy trained
on pure sim data did not grip.

Usage: python convert_sim_to_qpos14.py <src dataset dir> <dst dataset dir>
"""
import argparse
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from convert_real_to_qpos14 import rename_key, vec_stats, VEC_KEYS


def shifted_command(a):
    """label[t] = a[t+1], the last frame keeps a[-1] (a = the commands stored with the episode)."""
    return np.concatenate([a[1:], a[-1:]], axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    args = ap.parse_args()
    src, dst = args.src, args.dst
    if dst.exists():
        raise SystemExit(f"{dst} exists; remove it first")
    info = json.loads((src / "meta/info.json").read_text())
    assert info["codebase_version"] == "v2.1", info["codebase_version"]
    for k in VEC_KEYS:
        assert info["features"][k]["shape"] == [14], (k, info["features"][k]["shape"])

    tmp = dst.with_name(dst.name + ".partial")
    if tmp.exists():
        shutil.rmtree(tmp)  # leftover of a failed run of this script
    (tmp / "meta").mkdir(parents=True)

    ep_vec, all_q, all_a = {}, [], []
    for f in sorted((src / "data").rglob("*.parquet")):
        t = pq.read_table(f)
        eps = set(t.column("episode_index").to_pylist())
        fi = np.asarray(t.column("frame_index").to_pylist())
        assert len(eps) == 1 and (fi == np.arange(len(fi))).all(), f"{f}: one episode per file, frames in order"
        q = np.stack(t.column("observation.state").to_numpy(zero_copy_only=False)).astype(np.float32)
        a = shifted_command(np.stack(t.column("action").to_numpy(zero_copy_only=False)).astype(np.float32))
        cols = {}
        for name in t.column_names:
            if name == "observation.state":
                cols["observation.qpos"] = pa.FixedSizeListArray.from_arrays(pa.array(q.reshape(-1)), 14)
            elif name == "action":
                cols["action"] = pa.FixedSizeListArray.from_arrays(pa.array(a.reshape(-1)), 14)
            else:
                cols[name] = t.column(name)
        out = tmp / f.relative_to(src)
        out.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.table(cols), out)
        ep_vec[eps.pop()] = (q, a)
        all_q.append(q)
        all_a.append(a)

    for mp4 in sorted((src / "videos").rglob("*.mp4")):
        chunk, key, fname = mp4.relative_to(src / "videos").parts
        out = tmp / "videos" / chunk / rename_key(key) / fname
        out.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(mp4, out)
        except OSError:
            shutil.copy2(mp4, out)

    info["features"] = {rename_key(k): v for k, v in info["features"].items()}
    (tmp / "meta/info.json").write_text(json.dumps(info, indent=4))
    for name in ("episodes.jsonl", "tasks.jsonl"):
        shutil.copy2(src / "meta" / name, tmp / "meta" / name)
    with open(src / "meta/episodes_stats.jsonl") as fi, open(tmp / "meta/episodes_stats.jsonl", "w") as fo:
        for line in fi:
            e = json.loads(line)
            q, a = ep_vec[e["episode_index"]]
            st = {rename_key(k): v for k, v in e["stats"].items() if k not in VEC_KEYS}
            st["observation.qpos"], st["action"] = vec_stats(q), vec_stats(a)
            e["stats"] = st
            fo.write(json.dumps(e) + "\n")
    if (src / "meta/stats.json").exists():
        s = json.loads((src / "meta/stats.json").read_text())
        s = {rename_key(k): v for k, v in s.items() if k not in VEC_KEYS}
        s["observation.qpos"] = vec_stats(np.concatenate(all_q))
        s["action"] = vec_stats(np.concatenate(all_a))
        (tmp / "meta/stats.json").write_text(json.dumps(s, indent=4))

    (tmp / "meta/conversion.json").write_text(json.dumps({
        "source": str(src.resolve()), "script": "scripts/convert_sim_to_qpos14.py",
        "action": "commanded action of the next row; last frame keeps its own command",
        "episodes": len(ep_vec), "frames": int(sum(len(q) for q in all_q)),
    }, indent=2))
    tmp.rename(dst)
    print(f"done {dst}: {len(ep_vec)} episodes, {sum(len(q) for q in all_q)} frames")


if __name__ == "__main__":
    main()
