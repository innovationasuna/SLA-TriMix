"""Upload finished batches of a collection run to the private ModelScope dataset repo (v2: few commits).

The repo allows 1,000 commits per 24 h (v1 used one commit per batch plus a ledger commit every cycle and hit the
limit on 11-05). v2: every cycle all ready batches plus a ledger snapshot are hard-linked into one staging folder
RUN/.stage and uploaded with a single upload_folder call to <prefix>/; then each batch is checked against the repo
listing (size, sha256) and gets _UPLOADED. The ledger alone is uploaded at most once per --ledger-every seconds.
On the daily-limit error (429) it sleeps for the time the hub asks for.

Original v1 notes:

A batch is a folder RUN/batches/<batch_id>/ that the collector marks with an empty file _READY when
its LeRobot dataset is finalized. Each ready batch is uploaded to <prefix>/<batch_id>/, then every
local file is checked against the repo listing (size and sha256) and _UPLOADED is written with the
check result. Files under RUN/ledger/ are re-uploaded every cycle to <prefix>/_ledger/. Nothing local
is ever deleted by this script.

Usage: ms_uploader.py --run RUN --prefix click_bell/<version>/raw/<host> [--interval 120] [--once]
Token: ~/.config/modelscope_token. The SDK credential cache goes to a private temp dir, so
~/.modelscope/credentials is never touched.
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("MODELSCOPE_CREDENTIALS_PATH", tempfile.mkdtemp(prefix="ms_cred_"))
from modelscope.hub.api import HubApi  # noqa: E402

REPO = "Innovationasuna/robosyn-sim-datasets"
SKIP = {"_READY", "_UPLOADED", "_UPLOAD_FAILED", "run.log"}  # run.log: progress bars, kept locally


def log(*a):
    print(time.strftime("%F %T"), *a, flush=True)


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def remote_files(api, tok, root):
    out, page = {}, 1
    while True:
        r = api.get_dataset_files(REPO, root_path=root, recursive=True, page_number=page, page_size=500, token=tok)
        for x in r:
            if x.get("Type") == "blob":
                out[x["Path"]] = x
        if len(r) < 500:
            return out
        page += 1



def stage_files(run, batches, with_ledger):
    st = run / ".stage"
    shutil.rmtree(st, ignore_errors=True)
    st.mkdir()
    n = 0
    for b in batches:
        for p in b.rglob("*"):
            if p.is_file() and p.name not in SKIP and ".ms_upload_cache" not in p.as_posix():
                q = st / b.name / p.relative_to(b)
                q.parent.mkdir(parents=True, exist_ok=True)
                try:
                    os.link(p, q)
                except OSError:
                    shutil.copy2(p, q)
                n += 1
    if with_ledger:
        (st / "_ledger").mkdir()
        for f in (run / "ledger").glob("*.jsonl"):
            shutil.copy2(f, st / "_ledger" / f.name)  # copy: ledgers are appended while running
            n += 1
    return st, n


def verify(api, tok, prefix, batches, t0):
    rem = remote_files(api, tok, "/" + prefix)
    for b in batches:
        dst = f"{prefix}/{b.name}"
        local = {p.relative_to(b).as_posix(): p for p in b.rglob("*")
                 if p.is_file() and p.name not in SKIP and ".ms_upload_cache" not in p.as_posix()}
        bad = []
        for rel, p in local.items():
            x = rem.get(f"{dst}/{rel}")
            if x is None or int(x["Size"]) != p.stat().st_size or (x.get("Sha256") and x["Sha256"] != sha256(p)):
                bad.append(rel)
        res = {"dst": dst, "files": len(local), "bytes": sum(p.stat().st_size for p in local.values()),
               "seconds": round(time.time() - t0, 1), "mismatch": bad, "time": time.strftime("%F %T"), "uploader": "v2"}
        if bad:
            (b / "_UPLOAD_FAILED").write_text(json.dumps(res, indent=1))
            log("MISMATCH", dst, bad[:5])
        else:
            (b / "_UPLOADED").write_text(json.dumps(res, indent=1))
            (b / "_UPLOAD_FAILED").unlink(missing_ok=True)
            log("uploaded", dst, res["files"], "files", round(res["bytes"] / 2**20, 1), "MiB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--interval", type=int, default=1800)
    ap.add_argument("--ledger-every", type=int, default=3600)
    ap.add_argument("--once", action="store_true")
    a = ap.parse_args()
    tok = open(os.path.expanduser("~/.config/modelscope_token")).read().strip()
    api = HubApi()
    last_ledger, last_sig = 0.0, None
    while True:
        wait = a.interval
        try:
            todo = [b for b in sorted((a.run / "batches").glob("*")) if (b / "_READY").exists() and not (b / "_UPLOADED").exists()]
            led = a.run / "ledger"
            sig = sorted((f.name, f.stat().st_size) for f in led.glob("*.jsonl")) if led.is_dir() else []
            want_ledger = bool(sig) and sig != last_sig and (bool(todo) or time.time() - last_ledger >= a.ledger_every)
            if todo or want_ledger:
                t0 = time.time()
                st, n = stage_files(a.run, todo, want_ledger)
                log("upload", len(todo), "batches,", n, "files, ledger", want_ledger)
                api.upload_folder(repo_id=REPO, folder_path=str(st), path_in_repo=a.prefix, repo_type="dataset", token=tok,
                                  commit_message=f"Add {len(todo)} batches to {a.prefix}", disable_tqdm=True,
                                  ignore_patterns=[".ms_upload_cache*"], sync_remote_repo=False)
                if want_ledger:
                    last_ledger, last_sig = time.time(), sig
                if todo:
                    verify(api, tok, a.prefix, todo, t0)
                shutil.rmtree(st, ignore_errors=True)
        except Exception as e:  # network or hub errors: retry next cycle; daily commit limit: wait as asked
            msg = str(e)
            log("ERROR", type(e).__name__, msg[:300])
            m = re.search(r"try again after (\d+) second", msg)
            if m:
                wait = max(wait, int(m.group(1)) + 60)
                log("commit limit: sleeping", wait, "s")
        if a.once:
            break
        if (a.run / "_STOP_UPLOADER").exists():
            log("stop file found")
            break
        time.sleep(wait)


if __name__ == "__main__":
    sys.exit(main())
