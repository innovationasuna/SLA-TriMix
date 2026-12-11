"""Write the library-distractor settings into the random configs of the 10 tasks.

Run from RoboSynChallenge/:
    python scripts/make_distractor_cfgs.py [--exclude ../asset_libs/distractor_lib/TASK_EXCLUDE.json]
                                           [--count 10 10] [--tasks click_bell ...] [--check]

Per task (configs/<task>/random/gym_config.json):
* the official 2-slot event ``randomize_distractor_slots`` is replaced by ``random_distractors``
  (``place_distractors_for_task``, events.py), placed just before ``prepare_extra_attr`` so that every task object
  already has its pose; ``count`` items per episode, look-alikes of the task objects excluded (TASK_EXCLUDE.json,
  shipped with the distractor library);
* every interval event (light and materials, every 10 steps) gets a reset copy ``<name>_at_reset``, so the first
  frames of an episode are randomized too;
* ``distractor_1`` is dropped and ``distractor_0`` becomes the template of the library items.

The files are edited in place as text (only the touched members change, the hand formatting is kept). Running it
again with the same settings changes nothing; ``--check`` only reports the files that would change.
"""
import argparse
import json
import re

TASKS = ["click_bell", "drawer_open_place", "handle_basket", "item_assembly", "items_handover",
         "manipulate_pipette", "mixer_operating", "sample_loading", "table_rearrangement", "water_pouring"]

TEMPLATE = {"uid": "distractor_0",
            "shape": {"shape_type": "Mesh", "fpath": "robosynchallenge/Distractor/PaperCup/paper_cup.ply", "compute_uv": True},
            "attrs": {"mass": 0.05, "contact_offset": 0.003, "rest_offset": 0.001, "restitution": 0.01,
                      "max_depenetration_velocity": 10.0, "min_position_iters": 32, "min_velocity_iters": 8},
            "init_pos": [0.5, 0.0, -20.0], "body_scale": [1.0, 1.0, 1.0]}
# robot arms at the initial pose (forward kinematics of the arm collision meshes, init_qpos +-0.06 rad):
# nothing under the arm bases, at most 15 cm under the forearms
HEIGHT_LIMITS = [{"region": [[0.19, 0.235], [0.285, 0.365]], "max_h": 0.0},
                 {"region": [[0.19, -0.365], [0.285, -0.235]], "max_h": 0.0},
                 {"region": [[0.28, 0.18], [0.44, 0.40]], "max_h": 0.15},
                 {"region": [[0.28, -0.40], [0.44, -0.18]], "max_h": 0.15}]
# task-specific extras (everything else is shared)
EXTRA = {
    # 5 cm from the plate rim (real table demos)
    "table_rearrangement": {"clear_by_uid": {"plate": 0.05}},
    # the pipette is picked up as a whole (root and plunger)
    "manipulate_pipette": {"attach_whole": ["pipette"]},
}


def event_params(g, task, exclude, count):
    task_uids = [o["uid"] for o in g.get("rigid_object", []) + g.get("articulation", [])
                 if not o["uid"].startswith("distractor")]
    cam = next(s for s in g["sensor"] if s["uid"] == "cam_high")
    params = {
        "entity_cfgs": [{"uid": "distractor_0"}],
        "library_index_path": "../asset_libs/distractor_lib/ASSET_INDEX.json",
        "exclude_items": sorted(exclude.get(task, [])),
        "pool_size": 80, "pool_seed": None,
        "hide_position": [0.0, 0.0, -10.0],
        "count": list(count),
        "task_uids": task_uids,
        "table_uid": "table", "table_z": 0.825,
        # the whole table top (x 0.225-1.225, y +-0.5) less 2 cm, as RoboTwin 2.0
        "region": [[0.245, -0.48], [1.205, 0.48]], "footprint_inside_region": True,
        "clear_obj": 0.03, "max_tries": 600, "clear_path": 0.04, "path_z_margin": 0.02,
        "min_gap": 0.02, "z_rotation_range": [-180.0, 180.0],
        "visible_cameras": [{"eye": cam["extrinsics"]["eye"], "target": cam["extrinsics"]["target"],
                             "up": cam["extrinsics"]["up"], "intr": cam["intrinsics"], "margin": 8}],
        "height_limits": HEIGHT_LIMITS,
        "settle_steps": 20, "settle_max_rot_deg": 1.0, "settle_max_move": 0.002, "settle_retries": 3,
        "physics_update_step": 1,
        # data generation: an episode in which the arm pushed a distractor (2 cm, or tipped it 15 deg) is not saved
        "fail_if_moved": {"xy": 0.02, "dz": 0.02, "tilt_deg": 15.0},
    }
    params.update(EXTRA.get(task, {}))
    return params


def expected(g, task, exclude, count):
    """The config as JSON after the change."""
    g = json.loads(json.dumps(g))
    ev = g["env"]["events"]
    params = event_params(g, task, exclude, count)
    new = {}
    for k, v in ev.items():
        if k.endswith("_at_reset") or k in ("randomize_distractor_slots", "random_distractors"):
            continue
        if k == "prepare_extra_attr":
            new["random_distractors"] = {"func": "place_distractors_for_task", "mode": "reset", "params": params}
        new[k] = v
        if v.get("mode") == "interval":
            new[k + "_at_reset"] = {"func": v["func"], "mode": "reset", "params": v["params"]}
    g["env"]["events"] = new
    g["rigid_object"] = [o for o in g["rigid_object"] if not o["uid"].startswith("distractor")] + [TEMPLATE]
    return g


# ---------------------------------------------------------------- text editing (keeps the formatting)
def dumps(v, ind=0, width=120):
    """JSON in the style of the configs: 4-space indent, short containers on one line."""
    s = json.dumps(v, ensure_ascii=False)
    if not isinstance(v, (dict, list)) or not v:
        return s
    inline_ok = isinstance(v, list) or not any(isinstance(x, (dict, list)) for x in v.values()) or \
        len(v) == 1 and not isinstance(next(iter(v.values())), dict)
    if inline_ok and ind + len(s) <= width:
        if not (isinstance(v, list) and any(isinstance(x, dict) and any(isinstance(y, (dict, list)) for y in x.values())
                                            for x in v)):
            return s
    pad, pad1 = " " * ind, " " * (ind + 4)
    if isinstance(v, dict):
        items = [f"{pad1}{json.dumps(k, ensure_ascii=False)}: {dumps(x, ind + 4, width)}" for k, x in v.items()]
        return "{\n" + ",\n".join(items) + "\n" + pad + "}"
    items = [f"{pad1}{dumps(x, ind + 4, width)}" for x in v]
    return "[\n" + ",\n".join(items) + "\n" + pad + "]"


def block_end(text, start):
    """End of the JSON container that starts at text[start]."""
    depth, i, instr = 0, start, False
    while True:
        c = text[i]
        if instr:
            if c == "\\":
                i += 1
            elif c == '"':
                instr = False
        elif c == '"':
            instr = True
        elif c in "{[":
            depth += 1
        elif c in "}]":
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1


def find_member(text, key):
    """(line start, value start, value end, indent) of the object member "key": {...}, or None."""
    m = re.search(r'\n([ \t]*)"' + re.escape(key) + r'"\s*:\s*', text)
    if not m:
        return None
    return m.start(), m.end(), block_end(text, m.end()), m.group(1)


def find_element(text, uid):
    """(line start, value start, value end, indent) of the array element {"uid": uid, ...}, or None."""
    m = re.search(r'\n([ \t]*)\{\s*"uid"\s*:\s*"' + re.escape(uid) + '"', text)
    if not m:
        return None
    s = text.index("{", m.start())
    return m.start(), s, block_end(text, s), m.group(1)


def cut(text, loc):
    a, _, b, _ = loc
    rest = text[b:]
    if rest.lstrip().startswith(","):
        b += rest.index(",") + 1
    else:  # last member: drop the comma before it
        a = text.rfind(",", 0, a)
    return text[:a] + text[b:]


def put_member(text, key, value, before=None, after=None):
    """Replace member `key`, or insert it before member `before` / after member `after`."""
    loc = find_member(text, key)
    if loc:
        _, s, e, ind = loc
        return text[:s] + dumps(value, len(ind)) + text[e:]
    if before:
        a, _, _, ind = find_member(text, before)
        return text[:a] + f'\n{ind}"{key}": {dumps(value, len(ind))},' + text[a:]
    _, _, e, ind = find_member(text, after)
    return text[:e] + f',\n{ind}"{key}": ' + dumps(value, len(ind)) + text[e:]


def rewrite(text, new):
    ev = new["env"]["events"]
    if find_member(text, "randomize_distractor_slots"):
        text = cut(text, find_member(text, "randomize_distractor_slots"))
    text = put_member(text, "random_distractors", ev["random_distractors"], before="prepare_extra_attr")
    for k, v in ev.items():
        if k.endswith("_at_reset"):
            text = put_member(text, k, v, after=k[: -len("_at_reset")])
    while True:
        extra = re.search(r'"uid"\s*:\s*"(distractor_[1-9]\d*)"', text)
        if not extra:
            break
        text = cut(text, find_element(text, extra.group(1)))
    _, s, e, ind = find_element(text, "distractor_0")
    text = text[:s] + dumps(TEMPLATE, len(ind)) + text[e:]
    return text


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--exclude", default="../asset_libs/distractor_lib/TASK_EXCLUDE.json")
    ap.add_argument("--count", type=int, nargs=2, default=[10, 10], metavar=("LO", "HI"))
    ap.add_argument("--tasks", nargs="+", default=TASKS)
    ap.add_argument("--check", action="store_true", help="only report the files that would change")
    a = ap.parse_args()
    exclude = json.load(open(a.exclude, encoding="utf-8"))["tasks"]
    for t in a.tasks:
        path = f"configs/{t}/random/gym_config.json"
        text = open(path, encoding="utf-8").read()
        new = expected(json.loads(text), t, exclude, a.count)
        out = rewrite(text, new)
        assert json.loads(out) == new, f"{t}: text edit does not match the expected config"
        changed = out != text
        if changed and not a.check:
            open(path, "w", encoding="utf-8").write(out)
        print(f"{t}: {'changed' if changed else 'unchanged'} (task objects {new['env']['events']['random_distractors']['params']['task_uids']}, "
              f"{len(new['env']['events']['random_distractors']['params']['exclude_items'])} excluded items)")


if __name__ == "__main__":
    main()
