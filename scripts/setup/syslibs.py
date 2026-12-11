"""Make the system libraries DexSim needs available without root, inside <repo>/.tools.

- libGLU.so.1 (libglu1-mesa) and libusb-1.0.so.0 (libusb-1.0-0): if the host cannot load them, the Ubuntu
  .deb is downloaded from an Ubuntu mirror (default mirrors.aliyun.com, override with UBUNTU_MIRROR)
  and unpacked with dpkg-deb into <repo>/.tools/sysroot (scripts/activate.sh adds it to LD_LIBRARY_PATH).
- Vulkan: if the host has no NVIDIA Vulkan ICD json but libEGL_nvidia.so.0 loads, an ICD json pointing to it
  is written to <repo>/.tools/vulkan/icd.d (scripts/activate.sh exports VK_ICD_FILENAMES when it exists).
- Any other shared library that the .so files under the given package directories (e.g. dexsim) cannot find is
  looked up in a small table of Ubuntu packages and unpacked the same way.
Usage: python3 syslibs.py <repo_root> [package_dir ...]
"""
import ctypes, glob, gzip, os, re, subprocess, sys, tempfile, urllib.request

root = sys.argv[1]
sysroot = os.path.join(root, ".tools", "sysroot")
libdir = os.path.join(sysroot, "usr", "lib", "x86_64-linux-gnu")
mirror = os.environ.get("UBUNTU_MIRROR", "https://mirrors.aliyun.com/ubuntu").rstrip("/")
NEEDED = {"libGLU.so.1": "libglu1-mesa", "libusb-1.0.so.0": "libusb-1.0-0"}
# Ubuntu packages for dependencies that may also be missing (seen: libOpenGL.so.0 on a container with only libGL).
DEPS = {"libOpenGL.so.0": "libopengl0", "libGLdispatch.so.0": "libglvnd0", "libGL.so.1": "libgl1",
        "libGLX.so.0": "libglx0", "libudev.so.1": "libudev1", "libEGL.so.1": "libegl1",
        "libX11.so.6": "libx11-6", "libXext.so.6": "libxext6", "libxcb.so.1": "libxcb1", "libXau.so.6": "libxau6",
        "libXdmcp.so.6": "libxdmcp6", "libbsd.so.0": "libbsd0", "libmd.so.0": "libmd0", "libgomp.so.1": "libgomp1",
        "libvulkan.so.1": "libvulkan1"}


def loadable(name):
    # Checked in a fresh process: the dynamic loader of this process remembers LD_LIBRARY_PATH entries that did
    # not exist when it started (the sysroot on a first run) and never searches them again.
    env = dict(os.environ, LD_LIBRARY_PATH=libdir + ":" + os.environ.get("LD_LIBRARY_PATH", ""))
    for cand in (os.path.join(libdir, name), name):
        r = subprocess.run([sys.executable, "-c", "import ctypes,sys; ctypes.CDLL(sys.argv[1])", cand],
                           env=env, capture_output=True)
        if r.returncode == 0:
            return True
    return False


def codename():
    try:
        for line in open("/etc/os-release"):
            if line.startswith("VERSION_CODENAME="):
                return line.split("=", 1)[1].strip().strip('"')
    except OSError:
        pass
    return "jammy"


_index = {}
_contents = None


def package_of(libname):
    """Ubuntu package that ships usr/lib/x86_64-linux-gnu/<libname>, from the mirror's Contents index (cached)."""
    global _contents
    if libname in DEPS:
        return DEPS[libname]
    if _contents is None:
        cache = os.path.join(root, ".cache", f"ubuntu-Contents-{codename()}-amd64.gz")
        if not os.path.isfile(cache):
            url = f"{mirror}/dists/{codename()}/Contents-amd64.gz"
            print(f"  fetching file index {url}", flush=True)
            os.makedirs(os.path.dirname(cache), exist_ok=True)
            urllib.request.urlretrieve(url, cache + ".part"); os.replace(cache + ".part", cache)
        _contents = {}
        with gzip.open(cache, "rt", errors="ignore") as f:
            for line in f:
                if line.startswith("usr/lib/x86_64-linux-gnu/") and ".so" in line:
                    path, pkgs = line.rsplit(None, 1)
                    _contents.setdefault(os.path.basename(path), pkgs.split(",")[0].split("/")[-1])
    return _contents.get(libname)


def deb_url(pkg):
    code = codename()
    for suite in (f"{code}-updates", code):
        if suite not in _index:
            url = f"{mirror}/dists/{suite}/main/binary-amd64/Packages.gz"
            try:
                _index[suite] = gzip.decompress(urllib.request.urlopen(url, timeout=120).read()).decode(errors="ignore")
            except Exception as e:  # noqa: BLE001
                print(f"  cannot read {url}: {e}")
                _index[suite] = ""
        m = re.search(rf"^Package: {re.escape(pkg)}\n(?:.+\n)*?Filename: (\S+)", _index[suite], re.M)
        if m:
            return f"{mirror}/{m.group(1)}"
    return None


missing = [lib for lib in NEEDED if not loadable(lib)]
for lib in NEEDED:
    print(f"[{'missing' if lib in missing else 'ok'}] {lib}")
def unpack(pkg):
    url = deb_url(pkg)
    if not url:
        sys.exit(f"cannot find {pkg} for {codename()} on {mirror}; install it with the system package manager")
    with tempfile.TemporaryDirectory() as tmp:
        deb = os.path.join(tmp, os.path.basename(url))
        print(f"  fetching {url}", flush=True)
        urllib.request.urlretrieve(url, deb)
        subprocess.run(["dpkg-deb", "-x", deb, sysroot], check=True)


def missing_deps(path):
    env = dict(os.environ, LD_LIBRARY_PATH=libdir + ":" + os.environ.get("LD_LIBRARY_PATH", ""))
    out = subprocess.run(["ldd", path], capture_output=True, text=True, env=env).stdout
    return re.findall(r"^\s*(\S+) => not found", out, re.M)


for lib in missing:
    unpack(NEEDED[lib])
    for _ in range(5):  # resolve missing dependencies of the unpacked library
        deps = missing_deps(os.path.join(libdir, lib))
        if not deps:
            break
        for d in deps:
            if d not in DEPS:
                sys.exit(f"{lib} needs {d}, which is missing and not in the dependency table; install it with the system package manager")
            print(f"  {lib} needs {d}")
            unpack(DEPS[d])
    if not loadable(lib):
        sys.exit(f"{lib} still not loadable after unpacking into {sysroot}")
    print(f"[new] {lib} from {NEEDED[lib]}")

# Shared libraries that the given packages (e.g. dexsim) need but the host lacks.
pkg_dirs = sys.argv[2:]
for _ in range(5):
    need = set()
    for pdir in pkg_dirs:
        for so in glob.glob(os.path.join(pdir, "**", "*.so*"), recursive=True):
            if os.path.isfile(so) and not os.path.islink(so):
                need.update(d for d in missing_deps(so) if not os.path.isfile(os.path.join(os.path.dirname(so), d)))
    # libraries shipped inside the package itself are found at runtime through RPATH/LD_LIBRARY_PATH set by the package
    shipped = {os.path.basename(f) for pdir in pkg_dirs for f in glob.glob(os.path.join(pdir, "**", "*.so*"), recursive=True)}
    need -= shipped
    if not need:
        break
    unknown = []
    for d in sorted(need):
        pkg = package_of(d)
        if not pkg:
            unknown.append(d)
            continue
        print(f"[missing] {d} -> {pkg}")
        unpack(pkg)
    if unknown:
        sys.exit(f"cannot find Ubuntu packages for {unknown}; install them with the system package manager")

icd_dirs = ["/usr/share/vulkan/icd.d", "/etc/vulkan/icd.d"]
host_icd = [f for d in icd_dirs for f in glob.glob(os.path.join(d, "nvidia*.json"))]
if host_icd:
    print(f"[ok] Vulkan ICD {host_icd[0]}")
else:
    try:
        ctypes.CDLL("libEGL_nvidia.so.0")
    except OSError:
        sys.exit("no NVIDIA Vulkan ICD on the host and libEGL_nvidia.so.0 is not loadable (NVIDIA driver libraries missing?)")
    d = os.path.join(root, ".tools", "vulkan", "icd.d")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "nvidia_icd.json"), "w") as f:
        f.write('{"file_format_version": "1.0.0", "ICD": {"library_path": "libEGL_nvidia.so.0", "api_version": "1.3"}}\n')
    print(f"[new] Vulkan ICD {d}/nvidia_icd.json -> libEGL_nvidia.so.0")
