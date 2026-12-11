"""Bootstrap a pinned uv binary into <repo>/.tools/uv-package/bin without pip or GitHub access.

Downloads the manylinux x86_64 wheel of uv from a PyPI "simple" index (default: the index in
UV_INDEX_URL / PIP_INDEX_URL, else pypi.org), checks the sha256 given by the index, and extracts
the uv / uvx executables. Standard library only.
Usage: python3 get_uv.py <dest_bin_dir> [version]
"""
import hashlib, io, os, re, stat, sys, urllib.parse, urllib.request, zipfile

dest = sys.argv[1]
version = sys.argv[2] if len(sys.argv) > 2 else "0.8.17"
index = (os.environ.get("UV_INDEX_URL") or os.environ.get("PIP_INDEX_URL") or "https://pypi.org/simple/").rstrip("/") + "/"
page_url = urllib.parse.urljoin(index, "uv/")
html = urllib.request.urlopen(page_url, timeout=60).read().decode()
links = re.findall(r'href="([^"]+)"', html)
pat = re.compile(rf"uv-{re.escape(version)}-py3-none-manylinux[^/#]*x86_64[^/#]*\.whl")
cands = [l for l in links if pat.search(l) and "musllinux" not in l]
if not cands:
    sys.exit(f"no manylinux x86_64 wheel for uv {version} at {page_url}")
href = cands[0]
url = urllib.parse.urljoin(page_url, href.split("#")[0])
want = re.search(r"sha256=([0-9a-f]{64})", href)
print(f"downloading {url}", flush=True)
data = urllib.request.urlopen(url, timeout=600).read()
got = hashlib.sha256(data).hexdigest()
if want and got != want.group(1):
    sys.exit(f"sha256 mismatch for {url}: {got} != {want.group(1)}")
os.makedirs(dest, exist_ok=True)
with zipfile.ZipFile(io.BytesIO(data)) as z:
    for name in z.namelist():
        base = os.path.basename(name)
        if re.search(r"\.data/scripts/(uv|uvx)$", name):
            out = os.path.join(dest, base)
            with open(out, "wb") as f:
                f.write(z.read(name))
            os.chmod(out, os.stat(out).st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
            print("installed", out)
