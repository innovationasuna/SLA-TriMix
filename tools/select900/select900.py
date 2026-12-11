"""Stage 1 per-task selection (user 11-14 01:5x via 28: "每个任务取不要纠偏的，质量最高的900条"; rules by 28):
1 pool = merged episodes without corrections (click_bell params.miss / params.corr_b false; manipulate_pipette,
  sample_loading extra.correction empty or 'none'; other tasks all).
2 quality score (higher = worse; each term turned into a 0-1 rank score within the task, ties averaged):
  0.4 longest still run in the middle of the episode (qpos14 actions, joints |d| < 0.002 and grippers < 0.005 between
      consecutive rows, as static_ends.py; runs touching the first or the last row are not counted)
  0.2 length above the task median (shorter than the median = 0)
  0.2 tightest clearance (min over the clearance entries; smaller = worse; tasks without the field: 0)
  0.2 plan_attempts > 1 (0/1, used as is)
3 balance: target 100 per object per grid cell; while above N, take the (object, cell) with the most episodes and drop
  its worst-scored episode, preferring episodes whose every object cell is above 100.
4 output <dataset>/meta/selected900.json and meta/train_frames.s900.json (non-selected episodes: []; selected episodes
  keep the ranges of --base if given, e.g. item_assembly's still exclusion, otherwise whole).
Usage: python select900.py <task> <dataset dir> <episodes_meta.jsonl> [--n 900] [--base <train_frames json>]
"""
import argparse, collections, json
import numpy as np, pyarrow.parquet as pq
ap = argparse.ArgumentParser()
ap.add_argument('task'); ap.add_argument('ds'); ap.add_argument('meta')
ap.add_argument('--n', type=int, default=900); ap.add_argument('--base')
# --no-ranges (11-14, user: no frame-level filtering): write only selected900.json, no train_frames.s900.json
ap.add_argument('--no-ranges', action='store_true')
a = ap.parse_args()
JI = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]; GI = [6, 13]
meta = [json.loads(l) for l in open(a.meta)]
eps = {json.loads(l)['episode_index']: json.loads(l)['length'] for l in open(f'{a.ds}/meta/episodes.jsonl')}
assert len(meta) == len(eps) and all(m['episode_index'] in eps for m in meta)


def corrected(m):
    if a.task == 'click_bell':
        p = m.get('params') or {}
        return bool(p.get('miss') or p.get('corr_b'))
    if a.task in ('manipulate_pipette', 'sample_loading', 'water_pouring'):
        return (m.get('extra') or {}).get('correction') not in (None, 'none', '')
    return False


LIST_IN_M = {'item_assembly'}      # clearance lists [value, step, ...] are mm except item_assembly (metres)


def clearance_min(c):
    """Tightest clearance in mm over the entries: lists [value, step, ...] (mm, item_assembly m) or dicts with
    m / mm / min_m (drawer's right_clear_step holds a step, not a distance, and is skipped)."""
    vals = []
    for name, v in (c or {}).items():
        if isinstance(v, list) and v and isinstance(v[0], (int, float)):
            vals.append(float(v[0]) * (1000.0 if a.task in LIST_IN_M else 1.0))
        elif isinstance(v, dict) and not name.endswith('_step'):
            for k, f in (('mm', 1.0), ('min_mm', 1.0), ('m', 1000.0), ('min_m', 1000.0)):
                if isinstance(v.get(k), (int, float)):
                    vals.append(float(v[k]) * f); break
    return min(vals) if vals else None


def mid_still(e, n):
    A = np.stack(pq.read_table(f'{a.ds}/data/chunk-{e // 1000:03d}/episode_{e:06d}.parquet').column('action').to_pylist())
    d = np.abs(np.diff(A, axis=0))
    st = (d[:, JI].max(1) < 0.002) & (d[:, GI].max(1) < 0.005)     # st[i]: row i+1 == row i
    best, i = 0, 0
    while i < len(st):
        if st[i]:
            j = i
            while j < len(st) and st[j]: j += 1
            first, last = i, j          # rows i .. j are equal
            if first > 0 and last < n - 1:
                best = max(best, j - i + 1)
            i = j
        else:
            i += 1
    return best


pool = [m for m in meta if not corrected(m)]
n_corr = len(meta) - len(pool)
med_len = float(np.median([eps[m['episode_index']] for m in pool]))
raw = {}
for m in pool:
    e = m['episode_index']; n = eps[e]
    raw[e] = {'mid_still': mid_still(e, n), 'len_over': max(0.0, n - med_len), 'clearance_mm': clearance_min(m.get('clearance')),
              'plan_retry': int((m.get('plan_attempts') or 1) > 1), 'length': n, 'cells': m.get('cells') or {}}


def rank01(vals, invert=False):
    ks = list(vals); x = np.array([vals[k] for k in ks], float)
    order = x.argsort(kind='mergesort'); r = np.empty(len(x)); r[order] = np.arange(len(x))
    for v in np.unique(x):                      # average ranks for ties
        idx = np.flatnonzero(x == v); r[idx] = r[idx].mean()
    r = r / max(1, len(x) - 1)
    return dict(zip(ks, (1 - r) if invert else r))


R_still = rank01({e: v['mid_still'] for e, v in raw.items()})
R_len = rank01({e: v['len_over'] for e, v in raw.items()})
has_cl = [e for e, v in raw.items() if v['clearance_mm'] is not None]
R_cl = rank01({e: raw[e]['clearance_mm'] for e in has_cl}, invert=True) if has_cl else {}
for e, v in raw.items():
    parts = {'mid_still': 0.4 * R_still[e], 'length': 0.2 * R_len[e], 'clearance': 0.2 * R_cl.get(e, 0.0),
             'plan_retry': 0.2 * v['plan_retry']}
    v['score'] = round(sum(parts.values()), 4); v['parts'] = {k: round(x, 4) for k, x in parts.items()}

objs = sorted({o for v in raw.values() for o in v['cells']})
count = collections.Counter((o, v['cells'][o]) for v in raw.values() for o in objs if o in v['cells'])
kept = set(raw); dropped = []
while len(kept) > a.n:
    (o, c), cnt = max(count.items(), key=lambda kv: (kv[1], kv[0]))
    cand = [e for e in kept if raw[e]['cells'].get(o) == c]
    pref = [e for e in cand if all(count[(oo, raw[e]['cells'][oo])] > 100 for oo in objs if oo in raw[e]['cells'])]
    pick = max(pref or cand, key=lambda e: (raw[e]['score'], e))
    top = max(raw[pick]['parts'], key=raw[pick]['parts'].get) if raw[pick]['score'] > 0 else 'none (score 0)'
    dropped.append({'episode_index': pick, 'cell': f'{o}:{c}', 'cell_count': cnt, 'score': raw[pick]['score'],
                    'main_factor': top, 'all_cells_over_100': bool(pref)})
    kept.discard(pick)
    for oo in objs:
        if oo in raw[pick]['cells']:
            count[(oo, raw[pick]['cells'][oo])] -= 1
sel = sorted(kept)
base = {int(k): v for k, v in json.load(open(a.base)).items()} if a.base else {}
ranges = {str(e): [] for e in eps if e not in kept}
for e in sel:
    if e in base:
        ranges[str(e)] = base[e]
if not a.no_ranges:
    json.dump(ranges, open(f'{a.ds}/meta/train_frames.s900.json', 'w'))
cells_out = {o: {str(c): count[(o, c)] for (oo, c) in sorted(count) if oo == o} for o in objs}
frames_sel = sum(eps[e] for e in sel)
starts = sum(eps[e] for e in sel if e not in base) + sum(s1 - s0 for e in sel if e in base for s0, s1 in base[e])
reasons = collections.Counter(d['main_factor'] for d in dropped)
out = {'task': a.task, 'merged_meta': a.meta, 'n_merged': len(meta), 'n_corrections_excluded': n_corr, 'pool': len(pool),
       'n_selected': len(sel), 'selected': sel, 'frames_selected': frames_sel, 'training_starts': starts,
       'median_length_pool': med_len, 'cells': cells_out, 'dropped': dropped, 'dropped_main_factor': dict(reasons),
       'weights': {'mid_still': 0.4, 'length': 0.2, 'clearance': 0.2, 'plan_retry': 0.2},
       'episodes': {str(e): {k: raw[e][k] for k in ('score', 'parts', 'mid_still', 'len_over', 'clearance_mm', 'plan_retry', 'length')}
                    for e in sorted(raw)}}
json.dump(out, open(f'{a.ds}/meta/selected900.json', 'w'), indent=1)
mm = {o: (min(v.values()), max(v.values())) for o, v in cells_out.items()}
print(f'{a.task}: merged {len(meta)}, corrections {n_corr}, pool {len(pool)}, selected {len(sel)}, cells min-max {mm}, '
      f'dropped by factor {dict(reasons)}, frames {frames_sel}, training starts {starts}, '
      f'clearance field {"yes" if has_cl else "no"}')
