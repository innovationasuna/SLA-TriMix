"""Bridge and timing check of the policy adapters (policy/sla, policy/pi05) without a robot.

Drives get_model / reset_model / eval as a real-robot evaluation does, in one of two ways:
  feedback  each env.step hands one action to the station and waits for the observation measured after it;
  chunk     each eval() call hands over its whole list of actions at once (its loop `for a in actions: env.step(a)`
            iterates env.action_chunk(actions)); the station executes them and feeds back the observation after each
            one; an action changed after the hand-off, or a list not executed completely, is an error.
The station replays the observations of one LeRobot v2.1 episode (--episode, --episode-index; held at its last frame
when the policy runs longer) or synthetic ones, and gives each action 1/--fps s. Reported: model start-up, time to the
first action, response times (from an observation to the next action / chunk), total duration. With --fail kill|stop
the SLA inference server is killed / stopped after --fail-after actions and the time until eval() fails is reported.
--mock replaces the model by a deterministic stand-in (for the SLA policy, a stand-in server process speaking the
server protocol, so the client's waiting and failure handling are the real ones).
The two drives are simplified models of how the evaluator hands actions over; they add no network round-trip delay.
With synthetic observations the step-wise corrections (vertical grasp, left park, place shift) are never triggered;
replay a real episode with --episode to exercise them.

Run from the repository root with the Python of the policy's client side (NumPy, PyTorch, PyYAML; reading an episode
also needs pyarrow and av; pi0.5 runs in its own environment):
  python policy/sla/scripts/check_real_bridge.py --task handle_basket --mock --mode both
  python policy/sla/scripts/check_real_bridge.py --task handle_basket --mode both --steps 444 \
      --episode <dataset dir> --set checkpoint_path=<step dir> sla_python=<SLA python>
  python policy/sla/scripts/check_real_bridge.py --task handle_basket --mode feedback --fail stop \
      --set checkpoint_path=<step dir> sla_python=<SLA python> server_infer_timeout_s=10
"""

import argparse
import ast
import importlib
import inspect
import json
import os
import queue
import signal
import statistics
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
import types

import numpy as np
import torch
import yaml

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
CAMERAS = ("cam_high", "cam_left_wrist", "cam_right_wrist")
MAX_STEPS = 1000  # actions per real-robot episode


class Stop(BaseException):
    pass


# ---------------------------------------------------------------- observations
def lerobot_episode(root, index):
    """(images {camera: (T, H, W, 3) uint8}, states (T, 14)) of one LeRobot v2.1 episode."""
    import av
    import pyarrow.parquet as pq

    with open(os.path.join(root, "meta", "info.json")) as f:
        info = json.load(f)
    where = {"episode_chunk": index // info["chunks_size"], "episode_index": index}
    table = pq.read_table(os.path.join(root, info["data_path"].format(**where)), columns=["observation.state"])
    states = np.stack(table.column("observation.state").to_numpy(zero_copy_only=False)).astype(np.float32)
    if states.shape[1] != 14:  # joints + grippers only (drop e.g. end-effector poses)
        names = info["features"]["observation.state"]["names"]
        names = names[0] if isinstance(names[0], list) else names
        states = states[:, [i for i, n in enumerate(names) if "joint" in n or "gripper" in n]]
    images = {}
    for cam in CAMERAS:
        path = os.path.join(root, info["video_path"].format(video_key=f"observation.images.{cam}", **where))
        with av.open(path) as video:
            images[cam] = np.stack([frame.to_ndarray(format="rgb24") for frame in video.decode(video=0)])
    if states.shape[1] != 14 or any(len(v) != len(states) for v in images.values()):
        raise ValueError(f"episode {index} of {root}: unexpected state width or frame counts")
    return images, states


def synthetic_episode(frames):
    t = np.arange(frames)
    images = {cam: np.broadcast_to((t * (k + 3) % 256).astype(np.uint8)[:, None, None, None], (frames, 480, 640, 3))
              for k, cam in enumerate(CAMERAS)}
    states = 0.1 * np.sin(0.05 * t[:, None] + np.arange(14)[None]).astype(np.float32)
    states[:, [6, 13]] = 1.0
    return images, states


def observation(images, states, k):
    k = min(k, len(states) - 1)
    return {"sensor": {cam: {"color": torch.from_numpy(images[cam][k][None].copy())} for cam in CAMERAS},
            "robot": {"qpos": torch.from_numpy(states[k][None].copy())}}


# ---------------------------------------------------------------- the env eval() sees
def action_row(value):
    value = value.detach().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)
    value = value.reshape(-1).astype(np.float32)
    if value.shape != (14,) or not np.isfinite(value).all():
        raise ValueError(f"expected 14 finite action values, got {value.shape}")
    return value


class Env:
    """Policy side of the station: observations come in through `inputs`, actions / chunks / errors go out."""

    def __init__(self, instruction):
        self.inputs, self.outputs = queue.Queue(1), queue.Queue(1)
        self.stopped = threading.Event()
        self.steps, self.latest, self.expected, self.cursor = 0, None, None, 0
        self.unwrapped, self.device, self.num_envs = self, "cpu", 1
        self.single_action_space = types.SimpleNamespace(shape=(14,))
        self._current_instruction = instruction

    def get_wrapper_attr(self, name):
        return (lambda: False) if name == "is_task_success" else getattr(self, name)

    def take(self):
        while not self.stopped.is_set():
            try:
                return self.inputs.get(timeout=0.1)
            except queue.Empty:
                pass
        raise Stop()

    def action_chunk(self, actions):
        actions = list(actions)
        values = np.stack([action_row(a) for a in actions])
        count = min(len(values), MAX_STEPS - self.steps)
        self.expected, self.cursor = values[:count].copy(), 0
        self.outputs.put(("actions", self.expected.copy()))
        return actions[:count]

    def step(self, action):
        value = action_row(action)
        if self.expected is not None:
            if self.cursor >= len(self.expected) or not np.array_equal(value, self.expected[self.cursor]):
                raise RuntimeError("env.step with an action that is not the next one of the handed-off chunk")
            self.cursor += 1
        else:
            self.outputs.put(("actions", value[None]))
        self.latest = self.take()
        self.steps += 1
        done = torch.tensor([self.steps >= MAX_STEPS])
        return self.latest, 0.0, torch.tensor([False]), done, {"elapsed_steps": torch.tensor([self.steps])}


def chunked(function):
    """eval() whose action loop `for x in xs: ... = env.step(x)` iterates env.action_chunk(xs)."""
    tree = ast.parse(textwrap.dedent(inspect.getsource(function)))
    body = tree.body[0].body
    loops = [s for s in body if isinstance(s, ast.For) and isinstance(s.target, ast.Name)
             and isinstance(s.iter, ast.Name) and f"env.step({s.target.id})" in ast.unparse(s.body[0])]
    steps = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and ast.unparse(n.func) == "env.step"]
    if len(loops) != 1 or len(steps) != 1:
        raise ValueError("eval() has no single loop over a precomputed list of actions")
    loops[0].iter = ast.parse(f"env.action_chunk({loops[0].iter.id})", mode="eval").body
    namespace = {}
    exec(compile(ast.fix_missing_locations(tree), inspect.getsourcefile(function), "exec"), function.__globals__,
         namespace)
    return namespace[tree.body[0].name]


def run_policy(pkg, evaluate, model, env, chunk, infer_log):
    try:
        pkg.reset_model(model)
        obs = env.take()
        while env.steps < MAX_STEPS:
            before, env.expected = env.steps, None
            infer_log.extend(evaluate(env, model, obs)[3])
            if env.steps == before or (chunk and env.cursor != len(env.expected)):
                raise RuntimeError("eval() did not execute the actions it handed over")
            obs = env.take() if chunk else env.latest
    except Stop:
        pass
    except BaseException as exc:  # noqa: BLE001 - reported to the station like a real bridge does
        env.outputs.put(("error", f"{type(exc).__name__}: {exc}"))


# ---------------------------------------------------------------- station
def run_station(pkg, model, args, mode, images, states, backend_calls):
    env = Env(model.prompt if args.policy == "sla" else model.default_prompt)
    chunk = mode == "chunk"
    infer_log = []
    worker = threading.Thread(target=run_policy, daemon=True,
                              args=(pkg, chunked(pkg.eval) if chunk else pkg.eval, model, env, chunk, infer_log))
    worker.start()
    def send(k):  # False if the policy stopped instead of taking it
        while True:
            try:
                env.inputs.put(observation(images, states, k), timeout=0.1)
                return True
            except queue.Full:
                if not worker.is_alive():
                    return False

    n = min(args.steps or len(states), MAX_STEPS)
    responses, failure, killed_at, k = [], None, None, 0
    start = sent = time.monotonic()
    alive = send(0)
    while k < n and alive:
        try:
            kind, value = env.outputs.get(timeout=args.timeout)
        except queue.Empty:
            failure = f"no response within {args.timeout} s"
            break
        received = time.monotonic()
        if kind == "error":
            failure = value
            break
        responses.append({"action": k, "s": received - sent, "size": len(value), "model_calls": len(backend_calls)})
        for i in range(min(len(value), n - k)):  # execute: 1/fps per action, then report the measured observation
            time.sleep(max(0.0, received + (i + 1) / args.fps - time.monotonic()))
            k += 1
            sent = time.monotonic()
            alive = alive and send(k)
        if chunk and k < n and alive:  # the observation the next eval() call starts from
            sent = time.monotonic()
            alive = send(k)
        if args.fail and killed_at is None and k >= args.fail_after:
            os.kill(model.server.process.pid, signal.SIGKILL if args.fail == "kill" else signal.SIGSTOP)
            killed_at = (time.monotonic(), k)
    if failure is None and not alive:
        try:
            failure = env.outputs.get(timeout=1)[1]
        except queue.Empty:
            failure = "the policy stopped without an error"
    end = time.monotonic()
    env.stopped.set()
    worker.join(timeout=5)
    times = [r["s"] for r in responses]
    with_model = [r for i, r in enumerate(responses) if r["model_calls"] > (responses[i - 1]["model_calls"] if i else 0)]
    result = {
        "mode": mode, "actions": k, "responses": len(responses), "total_s": end - start,
        "first_action_s": times[0] if times else None,
        "response_median_s": statistics.median(times) if times else None,
        "response_p90_s": float(np.percentile(times, 90)) if times else None,
        "response_max_s": max(times) if times else None,
        "with_inference_median_s": statistics.median(r["s"] for r in with_model[1:]) if len(with_model) > 1 else None,
        "slowest": sorted(responses, key=lambda r: -r["s"])[:5],
        "model_calls": len(backend_calls), "model_call_s": [round(s, 4) for s in backend_calls],
        "adapter_inference_s": [round(s, 4) for s in infer_log], "failure": failure, "policy_thread_alive": worker.is_alive(),
    }
    if killed_at is not None:
        result["fail"] = {"signal": args.fail, "after_actions": killed_at[1], "actions_after_signal": k - killed_at[1],
                          "seconds_to_failure": (end - killed_at[0]) if failure else None}
    backend_calls.clear()
    return result


# ---------------------------------------------------------------- stand-in model
def serve_mock(argv):
    """Stand-in for sla_server.py: same arguments, ready file and request protocol; deterministic chunks."""
    from multiprocessing.connection import Listener

    ap = argparse.ArgumentParser()
    for key in ("--ckpt", "--config", "--ready-file", "--warmup-prompt", "--parent-pid"):
        ap.add_argument(key)
    args = ap.parse_args(argv)
    listener = Listener(("127.0.0.1", 0), authkey=bytes.fromhex(os.environ["SLA_SERVER_AUTHKEY"]))
    with open(args.ready_file + ".tmp", "w") as f:
        json.dump({"pid": os.getpid(), "port": listener.address[1], "action_shape": [50, 14]}, f)
    os.replace(args.ready_file + ".tmp", args.ready_file)
    conn = listener.accept()
    while True:
        request = conn.recv()
        if request.get("cmd") == "close":
            return
        data, dtype, shape = request["state"]
        state = np.frombuffer(data, dtype=np.dtype(dtype)).reshape(shape).astype(np.float32)
        time.sleep(float(os.environ.get("CHECK_MOCK_INFER_S", "0.1")))
        actions = np.ascontiguousarray(state[None] + 0.001 * np.arange(50, dtype=np.float32)[:, None])
        conn.send({"actions": (actions.tobytes(), actions.dtype.str, actions.shape), "infer_s": 0.0, "simple": False})


class MockPI0:
    def __init__(self, train_config_name, model_name, checkpoint_id, pi0_step, pytorch_device=None,
                 checkpoint_path=None):
        self.pi0_step, self.pytorch_device, self.horizon = pi0_step, pytorch_device, 50
        self.observation_window = self.instruction = None

    def set_language(self, instruction):
        self.instruction = instruction

    def update_observation_window(self, img_arr, state):
        self.observation_window = {"state": np.asarray(state, np.float32)}

    def get_action(self, simple=None):
        time.sleep(float(os.environ.get("CHECK_MOCK_INFER_S", "0.1")))
        return self.observation_window["state"][None] + 0.001 * np.arange(50, dtype=np.float32)[:, None]

    def reset_obsrvationwindows(self):
        self.observation_window = self.instruction = None


def load_policy(args):
    """(adapter package, model, list of the model back end's call durations)."""
    sys.path.insert(0, ROOT)
    with open(os.path.join(ROOT, "policy", args.policy, "deploy_policy.yml")) as f:
        usr_args = yaml.safe_load(f)
    usr_args["task_name"] = args.task
    for item in args.set:
        key, value = item.split("=", 1)
        usr_args[key] = yaml.safe_load(value)
    if args.mock and args.policy == "pi05":
        sys.modules["pi_model"] = types.SimpleNamespace(PI0=MockPI0)
        usr_args["train_config_name"] = usr_args.get("train_config_name") or "mock"
        usr_args["model_name"] = usr_args.get("model_name") or "mock"
    pkg = importlib.import_module(f"policy.{args.policy}")
    if args.mock and args.policy == "sla":
        dp = sys.modules["policy.sla.deploy_policy"]
        script = os.path.abspath(__file__)

        class Popen(subprocess.Popen):
            def __init__(self, command, **kwargs):
                super().__init__([sys.executable, script, "--serve-mock", *command[2:]], **kwargs)

        dp.subprocess = types.SimpleNamespace(**{**vars(subprocess), "Popen": Popen})
        dp.resolve_checkpoint = lambda settings: (tempfile.gettempdir(), "mock")
        usr_args["sla_python"] = sys.executable
    calls = []
    model = pkg.get_model(usr_args)
    holder, name = (model.server, "infer") if args.policy == "sla" else (model, "get_action")
    inner = getattr(holder, name)

    def timed(*a, **k):
        t = time.monotonic()
        try:
            return inner(*a, **k)
        finally:
            calls.append(time.monotonic() - t)

    setattr(holder, name, timed)
    return pkg, model, calls


def main():
    if sys.argv[1:2] == ["--serve-mock"]:
        return serve_mock(sys.argv[2:])
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--task", required=True)
    ap.add_argument("--policy", choices=("sla", "pi05"), help="default: pi05 for water_pouring, else sla")
    ap.add_argument("--mode", choices=("feedback", "chunk", "both"), default="both")
    ap.add_argument("--episode", help="LeRobot v2.1 dataset directory (default: synthetic observations)")
    ap.add_argument("--episode-index", type=int, default=0)
    ap.add_argument("--steps", type=int, help="actions per run (default: the episode's frames, at most 1000)")
    ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--timeout", type=float, default=120.0, help="station's wait for one response")
    ap.add_argument("--fail", choices=("kill", "stop"), help="SIGKILL / SIGSTOP the SLA server during the run")
    ap.add_argument("--fail-after", type=int, default=30)
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="get_model arguments (YAML values)")
    ap.add_argument("--out", help="write the results as JSON")
    args = ap.parse_args()
    args.policy = args.policy or ("pi05" if args.task == "water_pouring" else "sla")
    if args.fail and args.policy != "sla":
        ap.error("--fail needs the SLA inference server")
    images, states = lerobot_episode(args.episode, args.episode_index) if args.episode else synthetic_episode(300)
    started = time.monotonic()
    pkg, model, calls = load_policy(args)
    report = {"task": args.task, "policy": args.policy, "mock": args.mock, "episode_frames": len(states),
              "model_start_s": time.monotonic() - started, "runs": []}
    calls.clear()  # start-up calls (pi0.5 warm-up)
    try:
        for mode in ("feedback", "chunk") if args.mode == "both" else (args.mode,):
            run = run_station(pkg, model, args, mode, images, states, calls)
            report["runs"].append(run)
            f3 = lambda v: "-" if v is None else f"{v:.3f}"  # noqa: E731
            fail = run.get("fail")
            print(f"[{args.task} {mode}] actions {run['actions']} in {run['total_s']:.1f} s, {run['responses']} hand-overs; "
                  f"first action {f3(run['first_action_s'])} s; response median {f3(run['response_median_s'])} s, p90 "
                  f"{f3(run['response_p90_s'])} s, max {f3(run['response_max_s'])} s; with inference (after the first) "
                  f"median {f3(run['with_inference_median_s'])} s; model calls {run['model_calls']}; failure: "
                  f"{run['failure']}" + (f"; {fail['signal']} after {fail['after_actions']} actions, "
                                         f"{fail['actions_after_signal']} more actions, failure after "
                                         f"{f3(fail['seconds_to_failure'])} s" if fail else ""), flush=True)
            if run["failure"]:
                break
    finally:
        server = getattr(model, "server", None)
        if server is not None:
            server.close()
    if args.out:
        with open(args.out, "w") as f:
            json.dump(report, f, indent=1)


if __name__ == "__main__":
    main()
