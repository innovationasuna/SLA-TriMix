"""Preload the repository's FFmpeg at interpreter startup (installed into the SLA venv by setup.sh with a .pth file).

torchcodec, LeRobot's video decoder, needs FFmpeg 4-7 shared libraries. On hosts without them setup.sh installs FFmpeg
from conda-forge into .tools/ffmpeg. Its libgobject needs the newer libglib shipped next to it; in the SLA venv some
import loads the system libglib first, and torchcodec then fails with "undefined symbol: g_pointer_bit_unlock_and_set".
Loading FFmpeg's own glib and FFmpeg libraries before anything else avoids that. A .pth hook also covers DataLoader
worker processes, which are spawned and re-import the training script before any of our code runs.

Does nothing unless ROBOSYN_FFMPEG_LIB is set (scripts/activate.sh sla sets it when .tools/ffmpeg exists).
"""
import ctypes
import os
import sys

_LIBS = ("libglib-2.0.so.0", "libgobject-2.0.so.0", "libavutil.so.59", "libswresample.so.5", "libswscale.so.8",
         "libavcodec.so.61", "libavformat.so.61", "libavfilter.so.10", "libavdevice.so.61")

_lib_dir = os.environ.get("ROBOSYN_FFMPEG_LIB")
if _lib_dir:
    try:
        for _name in _LIBS:
            ctypes.CDLL(os.path.join(_lib_dir, _name), mode=ctypes.RTLD_GLOBAL)
    except OSError as _e:
        print(f"[robosyn_ffmpeg_preload] {_e}", file=sys.stderr)
