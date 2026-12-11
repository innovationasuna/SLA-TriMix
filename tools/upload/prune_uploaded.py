"""Delete the data/ folder of batches whose upload was verified (RUN/batches/<id>/_UPLOADED with no mismatch).
Keeps batch.json, gym_config.json, distractors.jsonl, run.log and the markers. Writes RUN/logs/pruned.log.
Usage: prune_uploaded.py <RUN> [--dry]"""
import json, os, shutil, sys, time
run, dry = sys.argv[1], "--dry" in sys.argv
freed, n, skipped = 0, 0, []
for b in sorted(os.listdir(run + "/batches")):
    d = os.path.join(run, "batches", b)
    up = os.path.join(d, "_UPLOADED")
    if not os.path.exists(up) or not os.path.isdir(d + "/data"):
        continue
    r = json.load(open(up))
    if r.get("mismatch") or not r.get("files"):
        skipped.append(b); continue
    size = sum(os.path.getsize(os.path.join(p, f)) for p, _, fs in os.walk(d + "/data") for f in fs)
    if not dry:
        shutil.rmtree(d + "/data")
        with open(run + "/logs/pruned.log", "a") as f:
            f.write("%s %s data %d bytes (uploaded %s to %s)\n" % (time.strftime("%F %T"), b, size, r["time"], r["dst"]))
    freed += size; n += 1
print("dry" if dry else "deleted", n, "data dirs, %.1f GiB" % (freed / 2**30), "skipped(mismatch)", skipped)
