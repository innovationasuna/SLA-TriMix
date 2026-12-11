"""Download the SLA checkpoints listed in checkpoints.yml from Hugging Face (run with the SLA venv).

  policy/sla/.venv/bin/python policy/sla/download_checkpoints.py [--tasks click_bell ...] [--dry-run]

Each distinct (repo, revision, hf_subdir) is fetched once into <local_root>/<hf_subdir> (params/ and assets/ of one
checkpoint step); tasks that share a checkpoint share the download. --dry-run prints the equivalent
huggingface-cli commands instead.
"""

import argparse
import os
import pathlib

import yaml

POLICY_ROOT = pathlib.Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoints-file", default=str(POLICY_ROOT / "checkpoints.yml"))
    parser.add_argument("--tasks", nargs="*", help="only these tasks / default (default: all)")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    table = yaml.safe_load(open(args.checkpoints_file))
    local_root = pathlib.Path(os.path.expanduser(table.get("local_root") or "checkpoints"))
    if not local_root.is_absolute():
        local_root = POLICY_ROOT / local_root
    tasks = dict(table.get("tasks") or {})
    if table.get("default"):
        tasks["default"] = table["default"]
    unknown = sorted(set(args.tasks or ()) - set(tasks))
    if unknown:
        raise SystemExit(f"tasks not in {args.checkpoints_file}: {unknown}")

    wanted = {}
    for task in args.tasks or sorted(tasks):
        entry = tasks[task]
        key = (
            entry.get("hf_repo") or table["hf_repo"],
            entry.get("hf_revision") or table.get("hf_revision") or "main",
            entry["hf_subdir"].strip("/"),
        )
        wanted.setdefault(key, []).append(task)

    for (repo, revision, subdir), names in wanted.items():
        print(f"{repo}@{revision}:{subdir} -> {local_root / subdir}  (tasks: {', '.join(names)})", flush=True)
        if args.dry_run:
            print(
                f"  huggingface-cli download {repo} --revision {revision} --include '{subdir}/*' "
                f"--local-dir {local_root}"
            )
            continue
        from huggingface_hub import snapshot_download

        snapshot_download(repo_id=repo, revision=revision, allow_patterns=[f"{subdir}/*"], local_dir=local_root)
        step_dir = local_root / subdir
        if not (step_dir / "params").is_dir() or not list((step_dir / "assets").glob("*/norm_stats.json")):
            raise SystemExit(f"{step_dir} is missing params/ or assets/<asset>/norm_stats.json")
    print("done", flush=True)


if __name__ == "__main__":
    main()
