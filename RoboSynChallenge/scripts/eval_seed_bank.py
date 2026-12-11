"""Expert-feasible seed banks; policy outcomes never affect membership."""
import hashlib
import json
import os
from pathlib import Path
import secrets
import tempfile

COUNT = 100


def contract(task, setting, gym_config, action_config, source_files):
    # Cache validity requires the actual task/planner source, not its version label.
    digest = hashlib.sha256()
    for label, path in sorted(source_files):
        digest.update(label.encode())
        digest.update(Path(path).read_bytes())
    return dict(task=task, setting=setting, gym_config=gym_config,
                action_config=action_config, source_digest=digest.hexdigest())


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix='.seed-')
    try:
        with os.fdopen(fd, 'w') as stream:
            json.dump(data, stream, indent=2)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def validate(doc, expected):
    if doc.get('schema_version') != 1 or doc.get('contract') != expected:
        raise ValueError('Seed bank contract changed; use a new eval_seed_bank_dir or random mode.')
    rows = doc['accepted']
    seeds = [row['seed'] for row in rows]
    if (len(seeds) != COUNT or len(set(seeds)) != COUNT
            or any(type(s) is not int or not 0 <= s <= 100000 for s in seeds)
            or any(row.get('feasible') is not True or row.get('expert_plan_steps', 0) <= 0 for row in rows)):
        raise ValueError('Seed bank must contain 100 unique expert-feasible seeds.')
    return rows


def prepare(mode, bank_path, run_dir, expected, episodes, check, draw=None):
    """Fixed: create/reuse 100 seeds. Random: fresh episode cohort, never publish."""
    if mode not in ('fixed', 'random'):
        raise ValueError('eval_seed_mode must be fixed or random')
    if not 1 <= episodes <= COUNT:
        raise ValueError('Seed-bank evaluation supports 1..100 episodes')
    bank_path, run_dir = Path(bank_path), Path(run_dir)
    draw = draw or (lambda: secrets.randbelow(100001))
    # Serialize first publication; random mode never touches the bank or its lock.
    if mode == 'fixed':
        import fcntl
        bank_path.parent.mkdir(parents=True, exist_ok=True)
        with bank_path.with_suffix('.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if bank_path.exists():
                doc = json.loads(bank_path.read_text())
                rows = validate(doc, expected)
                selection = dict(mode=mode, reused=True, bank_path=str(bank_path),
                                 accepted=rows[:episodes], screened_accepted_count=0, planning_checks_this_run=0)
            else:
                doc = screen(COUNT, expected, run_dir, check, draw)
                validate(doc, expected)
                write_json(bank_path, doc)
                selection = dict(mode=mode, reused=False, bank_path=str(bank_path),
                                 accepted=doc['accepted'][:episodes],
                                 planning_checks_this_run=doc['candidate_count'],
                                 screened_accepted_count=len(doc['accepted']))
    else:
        doc = screen(episodes, expected, run_dir, check, draw)
        selection = dict(mode=mode, reused=False, bank_path=None,
                         accepted=doc['accepted'], planning_checks_this_run=doc['candidate_count'],
                                 screened_accepted_count=len(doc['accepted']))
    write_json(run_dir / 'seed_selection.json', selection)
    return selection


def screen(count, expected, run_dir, check, draw):
    seen, accepted = set(), []
    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / 'seed_candidates.jsonl').open('x') as audit:
        while len(accepted) < count:
            if len(seen) == 100001:
                raise RuntimeError('Seed space exhausted before finding enough feasible seeds')
            seed = draw()
            if type(seed) is not int or not 0 <= seed <= 100000:
                raise ValueError('Candidate seed outside 0..100000')
            if seed in seen:
                continue
            seen.add(seed)
            result = dict(check(seed), seed=seed)
            audit.write(json.dumps(result) + '\n')
            audit.flush()
            if result['feasible']:
                if result['expert_plan_steps'] <= 0:
                    raise ValueError('Feasible expert plan must be nonempty')
                accepted.append(result)
            print(f"Seed screening: {len(accepted)}/{count} accepted, {len(seen)} candidates", flush=True)
    return dict(schema_version=1, contract=expected, generator='secrets.randbelow(100001)',
                candidate_count=len(seen), accepted=accepted)
