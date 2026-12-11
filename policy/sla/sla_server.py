"""SLA inference server (runs in the SLA venv, policy/sla/.venv; started by deploy_policy.get_model).

The simulator / robot process and SLA cannot share one Python environment (SLA pins its own JAX, PyTorch and
openpi), so the checkpoint is served on 127.0.0.1 over multiprocessing.connection (standard library on both
sides, HMAC authentication with a per-run key). Messages are plain dicts of bytes / str / tuples, so the two
processes do not need matching NumPy versions.

Requests:
  {"cmd": "infer", "images": {cam_high|cam_left_wrist|cam_right_wrist: array}, "state": array, "prompt": str,
   "simple": optional {"prev": array (k x 14, the unexecuted rest of the previous chunk, row 0 at the time of the new
             chunk's first action), "delay": int, "window": int, "decay": str}  (SimpleRTC, see sla_rtc.py)}
      -> {"actions": array (action_horizon x 14, absolute joint targets), "infer_s": float, "simple": bool}
  {"cmd": "meta"} -> server metadata;  {"cmd": "close"} -> closes this connection
  where array = (raw bytes, dtype str, shape tuple).

Usage: python sla_server.py --ckpt <step dir with params/ and assets/> --config <train config name>
           --ready-file <path> [--port 0] [--warmup-prompt <text>]
The port (0 = any free port) is written with the metadata to --ready-file once the model is loaded and warmed up;
the authentication key comes from the SLA_SERVER_AUTHKEY environment variable (hex).
"""

import argparse
import json
import logging
import os
import threading
import time
import traceback

import sla_inference
import sla_rtc

log = logging.getLogger("sla_server")


def pack(array):
    import numpy as np

    array = np.ascontiguousarray(array)
    return (array.tobytes(), array.dtype.str, tuple(array.shape))


def unpack(packed):
    import numpy as np

    data, dtype, shape = packed
    return np.frombuffer(data, dtype=np.dtype(dtype)).reshape(shape)


def watch_parent(pid, period_s=5.0):
    """Never outlive the evaluation process that started this server (e.g. after it was killed)."""
    while True:
        time.sleep(period_s)
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            log.info("parent process %d is gone; exiting", pid)
            os._exit(0)
        except PermissionError:
            pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--ready-file", required=True)
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--warmup-prompt", default="warm up")
    parser.add_argument("--warmup-runs", type=int, default=2)
    parser.add_argument("--parent-pid", type=int, default=0, help="exit when this process is gone (0: never)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    if args.parent_pid > 0:
        threading.Thread(target=watch_parent, args=(args.parent_pid,), daemon=True).start()

    cache = sla_inference.setup_environment()
    log.info("manifest %s; openpi cache %s", os.environ["SLA_MT_MANIFEST"], cache)

    import numpy as np

    started = time.time()
    sla_rtc.install()  # before the policy (and its jitted sampler) is built; a no-op without a previous chunk
    policy, asset_id = sla_inference.load_policy(args.config, args.ckpt)
    log.info(
        "checkpoint %s (config %s, norm stats %s) loaded in %.1f s",
        args.ckpt,
        args.config,
        asset_id,
        time.time() - started,
    )

    # The first inferences compile the model; run them before reporting ready so no episode pays for it.
    started = time.time()
    dummy = {
        "images": {key: np.zeros((480, 640, 3), np.uint8) for key in ("cam_high", "cam_left_wrist", "cam_right_wrist")},
        "joint_state": np.zeros(14, np.float32),
        "prompt": args.warmup_prompt,
    }
    for _ in range(max(1, args.warmup_runs)):
        actions = np.asarray(policy.infer(dummy)["actions"])
    # The SimpleRTC sampler is a second compiled program (two extra inputs): compile it here too. Shapes do not depend
    # on the previous chunk's length or the window, so this covers every later call.
    sla_rtc.infer(policy, dummy, sla_rtc.simple_rtc_request(actions[10:], actions.shape[0], 0, 10))
    log.info("warm-up done in %.1f s; action chunk %s", time.time() - started, actions.shape)

    from multiprocessing.connection import Listener

    authkey = bytes.fromhex(os.environ["SLA_SERVER_AUTHKEY"])
    listener = Listener(("127.0.0.1", args.port), authkey=authkey)
    meta = {
        "pid": os.getpid(),
        "port": listener.address[1],
        "ckpt": os.path.abspath(args.ckpt),
        "config": args.config,
        "asset_id": asset_id,
        "action_shape": list(actions.shape),
    }
    tmp = args.ready_file + ".tmp"
    with open(tmp, "w") as f:
        json.dump(meta, f)
    os.replace(tmp, args.ready_file)
    log.info("SLA_SERVER_READY %s", meta)

    n_simple = 0
    while True:
        conn = listener.accept()
        log.info("client connected")
        try:
            while True:
                try:
                    request = conn.recv()
                except EOFError:
                    break
                cmd = request.get("cmd")
                if cmd == "close":
                    break
                if cmd == "meta":
                    conn.send(meta)
                    continue
                if cmd != "infer":
                    conn.send({"error": f"unknown cmd {cmd!r}"})
                    continue
                try:
                    obs = {
                        "images": {key: unpack(value) for key, value in request["images"].items()},
                        "joint_state": unpack(request["state"]).astype(np.float32),
                        "prompt": request["prompt"],
                    }
                    simple = request.get("simple")
                    if simple is not None:
                        simple = sla_rtc.simple_rtc_request(
                            unpack(simple["prev"]),
                            actions.shape[0],
                            int(simple.get("delay", 0)),
                            int(simple["window"]),
                            simple.get("decay", "linear"),
                        )
                    t0 = time.perf_counter()
                    out = np.asarray(sla_rtc.infer(policy, obs, simple)["actions"], dtype=np.float32)
                    if simple is not None:
                        n_simple += 1
                        if n_simple == 1 or n_simple % 100 == 0:
                            log.info("SimpleRTC chunks so far: %d", n_simple)
                    conn.send(
                        {"actions": pack(out), "infer_s": time.perf_counter() - t0, "simple": simple is not None}
                    )
                except Exception:  # noqa: BLE001
                    log.exception("inference failed")
                    conn.send({"error": traceback.format_exc()})
        finally:
            conn.close()
            log.info("client disconnected")


if __name__ == "__main__":
    main()
