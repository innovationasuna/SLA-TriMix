"""Fetch the large resources this repository needs, from ModelScope, the official upstream, or a local copy.

Sub-commands (all idempotent; every file is checked against a known md5 before it is used):
  embodichain  --root <d> [--source auto|modelscope|hf|<dir or .tar>]
      The 5 EmbodiChain asset zips the 10 competition tasks use. Each zip is placed at
      <d>/download/<Prefix>/<zip> and extracted to <d>/extract/<Prefix>, which is exactly the layout
      EmbodiChain's own downloader produces, so EmbodiChain never tries to download them again.
  distractors  --dest <dir> [--source modelscope|<dir or .tar>]
      The distractor asset library (asset_libs/distractor_lib).
  pi05-base    --dest <OPENPI_DATA_HOME>/openpi-assets/checkpoints/pi05_base [--source auto|modelscope|gcs]
      openpi pi05_base checkpoint (gs://openpi-assets/checkpoints/pi05_base) and the PaliGemma tokenizer,
      verified per file against the GCS md5 values.
  sla-weights  --dest <repo>/RoboSynChallenge/policy/sla/checkpoints [--source auto|modelscope|hf]
      SLA_base checkpoint, OmniVGGT and the DINOv2 weights it starts from (Hugging Face haofuly/SLA_base and
      haofuly/SLA_training_component, through hf-mirror.com unless HF_ENDPOINT is set), sha256 per file from
      sla_weights.json; plus the PaliGemma tokenizer when it is missing.
  pack-embodichain --root <d> --out <file.tar>
      Bundle the 5 asset zips (~122 MB) for machines without internet access to either source.
ModelScope: repository from --ms-repo or $ROBOSYN_MS_REPO; token from $MODELSCOPE_API_TOKEN or the file
$ROBOSYN_MS_TOKEN_FILE (default ~/.config/robosyn/modelscope_token). Needs the `modelscope` package
(setup.sh installs it into a separate small venv and runs this script with it).
"""
import argparse, base64, hashlib, json, os, shutil, sys, tarfile, tempfile, urllib.parse, urllib.request, zipfile

HF_PREFIX = os.environ.get("EMBODICHAIN_ASSET_URL", "https://hf-mirror.com/datasets/DexForceAI/embodichain_data/resolve/main/")
# prefix (EmbodiChain class name), sub-path in embodichain_data, md5 (from embodichain/data/assets/*.py)
EMBODICHAIN_ASSETS = [
    ("CobotMagicArm", "robot_assets/CobotMagicArmV4.zip", "8cc54c240c2f26e84e22250c8364b0ec"),
    ("SimResources", "materials/embodisim_resources.zip", "53c054b3ae0857416dc52632eb562c12"),
    ("PaperCup", "obj_assets/PaperCup.zip", "359d13af8c5f31ad3226d8994a1a7198"),
    ("SlidingBoxDrawer", "obj_assets/SlidingBoxDrawer.zip", "b03d9006503d27b75ddeb06d31b2c7a5"),
    ("TableWare", "obj_assets/tableware.zip", "403e340fc0e4996c002ee774f89cd236"),
]
GCS_BUCKET, GCS_PI05 = "openpi-assets", "checkpoints/pi05_base/"
MS_EMBODICHAIN, MS_DISTRACTORS, MS_PI05 = "embodichain_data/", "distractor_lib/", "openpi-assets/checkpoints/pi05_base/"
# SLA weights: our private ModelScope mirror keeps the Hugging Face repos haofuly/<part> under sla/<part>/.
MS_SLA = "sla/"
HF_ENDPOINT = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com").rstrip("/")
# openpi also fetches its tokenizer from GCS at runtime; it is cached at $OPENPI_DATA_HOME/<bucket>/<path>.
TOKENIZER = ("big_vision", "paligemma_tokenizer.model", "FCCtyYVnIKVZ6KhyhLGV4g==")  # bucket, object, md5 (base64)


def md5(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def http_get(url, dest, headers=None):
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    tmp = dest + ".part"
    req = urllib.request.Request(url, headers=headers or {})
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f, 1 << 20)
    os.replace(tmp, dest)


def ms_token():
    tok = os.environ.get("MODELSCOPE_API_TOKEN")
    path = os.path.expanduser(os.environ.get("ROBOSYN_MS_TOKEN_FILE", "~/.config/robosyn/modelscope_token"))
    if not tok and os.path.isfile(path):
        tok = open(path).read().strip()
    return tok


def ms_download(repo, pattern, local_dir):
    """Download files matching `pattern` from a ModelScope model repo into local_dir (keeps repo paths)."""
    from modelscope.hub.api import HubApi
    from modelscope.hub.snapshot_download import snapshot_download
    tok = ms_token()
    if not tok:
        sys.exit(f"ModelScope repo {repo} is private: set MODELSCOPE_API_TOKEN or put the token in "
                 "~/.config/robosyn/modelscope_token (another file: ROBOSYN_MS_TOKEN_FILE)")
    HubApi().login(tok)
    snapshot_download(repo, allow_patterns=[pattern], local_dir=local_dir)


def unpack_source(src, workdir):
    """A local source may be a directory or a .tar; return a directory to search in."""
    if os.path.isdir(src):
        return src
    if os.path.isfile(src) and tarfile.is_tarfile(src):
        with tarfile.open(src) as t:
            t.extractall(workdir)
        return workdir
    sys.exit(f"source {src!r} is neither a directory nor a tar file")


def find_file(root, rel):
    """Look for rel (sub/path/name.zip) under root, also accepting just the basename anywhere below root."""
    p = os.path.join(root, rel)
    if os.path.isfile(p):
        return p
    base = os.path.basename(rel)
    for r, _, fs in os.walk(root):
        if base in fs:
            return os.path.join(r, base)
    return None


def cmd_embodichain(a):
    todo = []
    for prefix, rel, want in EMBODICHAIN_ASSETS:
        z = os.path.join(a.root, "download", prefix, os.path.basename(rel))
        ext = os.path.join(a.root, "extract", prefix)
        if os.path.isfile(z) and md5(z) == want and os.path.isdir(ext) and os.listdir(ext):
            print(f"[ok] {prefix}")
        else:
            todo.append((prefix, rel, want, z, ext))
    if not todo:
        return
    src = a.source
    if src == "auto":  # the ModelScope repo is private: without a token use the public source
        src = "modelscope" if a.ms_repo and ms_token() else "hf"
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as tmp:
        local = None
        if src == "modelscope":
            if not a.ms_repo:
                sys.exit("--ms-repo / ROBOSYN_MS_REPO is not set")
            ms_download(a.ms_repo, MS_EMBODICHAIN + "*", tmp)
            local = os.path.join(tmp, MS_EMBODICHAIN)
        elif src != "hf":
            local = unpack_source(src, tmp)
        for prefix, rel, want, z, ext in todo:
            if local is None:
                print(f"[get] {prefix} <- {HF_PREFIX}{rel}", flush=True)
                http_get(HF_PREFIX + rel, z)
            else:
                f = find_file(local, rel)
                if f is None:
                    sys.exit(f"{rel} not found in source {src}")
                os.makedirs(os.path.dirname(z), exist_ok=True)
                shutil.copyfile(f, z)
            got = md5(z)
            if got != want:
                os.remove(z)
                sys.exit(f"md5 mismatch for {prefix}: {got} != {want}")
            if os.path.isdir(ext):
                shutil.rmtree(ext)
            os.makedirs(ext)
            with zipfile.ZipFile(z) as zf:
                zf.extractall(ext)
            print(f"[new] {prefix}: {os.path.basename(z)} md5 ok, extracted", flush=True)


def cmd_pack(a):
    with tarfile.open(a.out, "w") as t:
        for prefix, rel, want in EMBODICHAIN_ASSETS:
            z = os.path.join(a.root, "download", prefix, os.path.basename(rel))
            if not os.path.isfile(z) or md5(z) != want:
                sys.exit(f"missing or bad zip: {z}")
            t.add(z, arcname=rel)
    print("wrote", a.out)


def cmd_distractors(a):
    idx = os.path.join(a.dest, "ASSET_INDEX.json")
    if os.path.isfile(idx) and os.path.isdir(os.path.join(a.dest, "meshes")):
        n = len(os.listdir(os.path.join(a.dest, "meshes")))
        print(f"[ok] distractor library present ({n} meshes)")
        return
    os.makedirs(os.path.dirname(os.path.abspath(a.dest)), exist_ok=True)
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as tmp:
        if a.source == "modelscope":
            ms_download(a.ms_repo, MS_DISTRACTORS + "*", tmp)
            src = os.path.join(tmp, MS_DISTRACTORS)
        else:
            src = unpack_source(a.source, tmp)
            if not os.path.isfile(os.path.join(src, "ASSET_INDEX.json")):
                cand = [r for r, _, fs in os.walk(src) if "ASSET_INDEX.json" in fs]
                src = cand[0] if cand else src
        if not os.path.isfile(os.path.join(src, "ASSET_INDEX.json")):
            sys.exit("ASSET_INDEX.json not found in the distractor source")
        shutil.copytree(src, a.dest, dirs_exist_ok=True)
    print("[new] distractor library ->", a.dest)


def gcs_list(prefix):
    items, token = [], None
    while True:
        q = f"https://storage.googleapis.com/storage/v1/b/{GCS_BUCKET}/o?prefix={urllib.parse.quote(prefix)}" + (f"&pageToken={token}" if token else "")
        d = json.load(urllib.request.urlopen(q, timeout=60))
        items += d.get("items", [])
        token = d.get("nextPageToken")
        if not token:
            return items


def md5_b64(path):
    return base64.b64encode(bytes.fromhex(md5(path))).decode()


def gcs_ok(path, item):
    """Check a local file against a GCS object record: md5 when GCS has one, otherwise crc32c (composite
    objects carry only crc32c; needs the google-crc32c package), plus the size."""
    if not os.path.isfile(path) or os.path.getsize(path) != int(item["size"]):
        return False
    if "md5Hash" in item:
        return md5_b64(path) == item["md5Hash"]
    import google_crc32c
    c = google_crc32c.Checksum()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            c.update(b)
    return base64.b64encode(c.digest()).decode() == item["crc32c"]


def cmd_pi05(a):
    """pi05_base checkpoint into --dest (= $OPENPI_DATA_HOME/openpi-assets/checkpoints/pi05_base) and the
    PaliGemma tokenizer next to it at $OPENPI_DATA_HOME/big_vision/paligemma_tokenizer.model."""
    data_home = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(a.dest))))
    tok_dest = os.path.join(data_home, TOKENIZER[0], TOKENIZER[1])
    src = a.source
    if src == "auto":  # the ModelScope repo is private: without a token use the public source
        src = "modelscope" if a.ms_repo and ms_token() else "gcs"
    if src == "modelscope":
        with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as tmp:
            ms_download(a.ms_repo, MS_PI05 + "*", tmp)
            ms_download(a.ms_repo, f"{TOKENIZER[0]}/{TOKENIZER[1]}", tmp)
            s = os.path.join(tmp, MS_PI05)
            man = json.load(open(os.path.join(s, ".manifest.json")))
            for it in man:
                rel = it["name"][len(GCS_PI05):]
                if not gcs_ok(os.path.join(s, rel), it):
                    sys.exit(f"checksum mismatch: {rel}")
            t = os.path.join(tmp, TOKENIZER[0], TOKENIZER[1])
            if md5_b64(t) != TOKENIZER[2]:
                sys.exit("md5 mismatch: tokenizer")
            shutil.copytree(s, a.dest, dirs_exist_ok=True)
            os.makedirs(os.path.dirname(tok_dest), exist_ok=True)
            shutil.copyfile(t, tok_dest)
        print(f"[new] pi05_base ({len(man)} files) and tokenizer from ModelScope ->", data_home)
        return
    items = [i for i in gcs_list(GCS_PI05) if not i["name"].endswith("/")]
    os.makedirs(a.dest, exist_ok=True)
    for it in items:
        rel = it["name"][len(GCS_PI05):]
        f = os.path.join(a.dest, rel)
        if gcs_ok(f, it):
            continue
        print(f"[get] {rel} ({int(it['size']) / 1e6:.0f} MB)", flush=True)
        http_get(it["mediaLink"], f)
        if not gcs_ok(f, it):
            sys.exit(f"checksum mismatch: {rel}")
    json.dump([{k: i[k] for k in ("name", "size", "md5Hash", "crc32c") if k in i} for i in items], open(os.path.join(a.dest, ".manifest.json"), "w"), indent=1)
    if not (os.path.isfile(tok_dest) and md5_b64(tok_dest) == TOKENIZER[2]):
        http_get(f"https://storage.googleapis.com/{TOKENIZER[0]}/{TOKENIZER[1]}", tok_dest)
        if md5_b64(tok_dest) != TOKENIZER[2]:
            sys.exit("md5 mismatch: tokenizer")
    print(f"[ok] pi05_base: {len(items)} files and tokenizer verified ->", data_home)


def sha256(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def cmd_sla(a):
    """SLA weights (scripts/setup/sla_weights.json) into --dest (= RoboSynChallenge/policy/sla/checkpoints), laid out
    as SLA's configs expect them: SLA_base/, omnivggt/, dinov2/. Also the PaliGemma tokenizer at
    $OPENPI_DATA_HOME/big_vision/ when it is missing."""
    man = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "sla_weights.json")))
    man.pop("_comment", None)
    src = a.source
    if src == "auto":  # the ModelScope repo is private: without a token use the public source
        src = "modelscope" if a.ms_repo and ms_token() else "hf"

    def target(part, rel):  # SLA_base/<rel>; SLA_training_component/{omnivggt,dinov2}/... -> omnivggt/..., dinov2/...
        return os.path.join(a.dest, "SLA_base", rel) if part == "SLA_base" else os.path.join(a.dest, rel)

    def ok(path, size, digest):
        return os.path.isfile(path) and os.path.getsize(path) == size and sha256(path) == digest

    todo = [(part, rel, size, digest) for part, files in man.items() for rel, (size, digest) in files.items()
            if not ok(target(part, rel), size, digest)]
    if todo:
        print(f"[get] {len(todo)} SLA files ({sum(t[2] for t in todo) / 1e9:.1f} GB) from {src}", flush=True)
    if todo and src == "modelscope":
        os.makedirs(a.dest, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=a.dest, prefix=".download_") as tmp:  # same filesystem: moves, not copies
            parts = sorted({t[0] for t in todo})
            for part in parts:
                rels = [t[1] for t in todo if t[0] == part]
                if len(rels) == len(man[part]):
                    ms_download(a.ms_repo, f"{MS_SLA}{part}/*", tmp)
                else:
                    for rel in rels:
                        ms_download(a.ms_repo, f"{MS_SLA}{part}/{rel}", tmp)
            for part, rel, size, digest in todo:
                f = os.path.join(tmp, MS_SLA, part, rel)
                if not ok(f, size, digest):
                    sys.exit(f"checksum mismatch: {part}/{rel}")
                os.makedirs(os.path.dirname(target(part, rel)), exist_ok=True)
                os.replace(f, target(part, rel))
    elif todo:
        for part, rel, size, digest in todo:
            f = target(part, rel)
            print(f"[get] {part}/{rel} ({size / 1e6:.0f} MB)", flush=True)
            http_get(f"{HF_ENDPOINT}/haofuly/{part}/resolve/main/{rel}", f)
            if not ok(f, size, digest):
                sys.exit(f"checksum mismatch: {part}/{rel}")
    tok = os.path.join(a.openpi_data_home, TOKENIZER[0], TOKENIZER[1])
    if not (os.path.isfile(tok) and md5_b64(tok) == TOKENIZER[2]):
        if src == "modelscope":
            with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as tmp:
                ms_download(a.ms_repo, f"{TOKENIZER[0]}/{TOKENIZER[1]}", tmp)
                os.makedirs(os.path.dirname(tok), exist_ok=True)
                shutil.copyfile(os.path.join(tmp, TOKENIZER[0], TOKENIZER[1]), tok)
        else:
            http_get(f"https://storage.googleapis.com/{TOKENIZER[0]}/{TOKENIZER[1]}", tok)
        if md5_b64(tok) != TOKENIZER[2]:
            sys.exit("md5 mismatch: tokenizer")
    n = sum(len(files) for files in man.values())
    print(f"[ok] SLA: {n} files verified -> {a.dest}; tokenizer -> {tok}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ms-repo", default=os.environ.get("ROBOSYN_MS_REPO"))
    sp = p.add_subparsers(dest="cmd", required=True)
    e = sp.add_parser("embodichain"); e.add_argument("--root", required=True); e.add_argument("--source", default="auto")
    d = sp.add_parser("distractors"); d.add_argument("--dest", required=True); d.add_argument("--source", default="modelscope")
    w = sp.add_parser("pi05-base"); w.add_argument("--dest", required=True); w.add_argument("--source", default="auto")
    k = sp.add_parser("pack-embodichain"); k.add_argument("--root", required=True); k.add_argument("--out", required=True)
    s = sp.add_parser("sla-weights"); s.add_argument("--dest", required=True); s.add_argument("--source", default="auto")
    s.add_argument("--openpi-data-home", default=os.environ.get("OPENPI_DATA_HOME", os.path.expanduser("~/.cache/openpi")))
    a = p.parse_args()
    {"embodichain": cmd_embodichain, "distractors": cmd_distractors, "pi05-base": cmd_pi05, "pack-embodichain": cmd_pack,
     "sla-weights": cmd_sla}[a.cmd](a)


if __name__ == "__main__":
    main()
