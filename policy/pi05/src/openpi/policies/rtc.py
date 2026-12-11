"""Real-time chunking (RTC) bookkeeping for serial action-chunk execution.

Reference: Black, Galliker, Levine, "Real-Time Execution of Action Chunking Flow Policies" (NeurIPS 2025) and
github.com/Physical-Intelligence/real-time-chunking-kinetix (`get_prefix_weights`, `realtime_action`, `eval_flow.py`).

How it is used here: the policy keeps the last chunk it returned (absolute actions, the same units the policy
outputs). Before the next inference the caller says how many of those actions were executed; the rest of the chunk is
shifted to index 0 and the new chunk is guided toward it (see `Pi0.sample_actions`). The first `inference_delay`
actions of the prefix are hard-frozen; the rest of it only gets soft weights.

Switch: `RTCConfig.enabled`. When disabled (default) the policy behaves exactly as before.
"""

import dataclasses
from typing import Literal

import numpy as np

PrefixAttentionSchedule = Literal["linear", "exp", "ones", "zeros"]


@dataclasses.dataclass
class RTCConfig:
    enabled: bool = False
    # Defaults from the reference implementation (eval_flow.py: schedule "exp", max_guidance_weight 5.0).
    prefix_attention_schedule: PrefixAttentionSchedule = "exp"
    max_guidance_weight: float = 5.0
    # Number of actions executed while the next chunk is being computed. 0 for serial execution.
    inference_delay: int = 0


def get_prefix_weights(start: int, end: int, total: int, schedule: PrefixAttentionSchedule) -> np.ndarray:
    """NumPy port of `get_prefix_weights` in the reference code.

    With start=2, end=6, total=10 the output is
        1  1  4/5 3/5 2/5 1/5 0  0  0  0
    `start` (inclusive) is where the chunk starts being allowed to change; `end` (exclusive) is where the chunk stops
    paying attention to the prefix. If `end < start`, `start` is pushed down to `end`.
    """
    start = min(start, end)
    idx = np.arange(total)
    if schedule == "ones":
        w = np.ones(total)
    elif schedule == "zeros":
        w = (idx < start).astype(np.float64)
    elif schedule in ("linear", "exp"):
        w = np.clip((start - 1 - idx) / (end - start + 1) + 1, 0, 1)
        if schedule == "exp":
            w = w * np.expm1(w) / (np.e - 1)
    else:
        raise ValueError(f"Invalid schedule: {schedule}")
    return np.where(idx >= end, 0.0, w)


class RTCChunker:
    """Remembers the previous chunk and builds the RTC request for the next inference."""

    def __init__(self, config: RTCConfig | None = None):
        self.config = config or RTCConfig()
        self.prev: np.ndarray | None = None

    def reset(self) -> None:
        """Call at the start of every episode."""
        self.prev = None

    def request(self, executed: int) -> dict | None:
        """RTC arguments for `Policy.infer(..., rtc=...)`, or None (plain sampling).

        executed: how many actions of the previous chunk were actually sent to the robot since it was returned.
        """
        cfg = self.config
        if not cfg.enabled or self.prev is None:
            return None
        horizon = self.prev.shape[0]
        executed = int(executed)
        if executed <= 0 or executed >= horizon:
            return None
        rest = self.prev[executed:]
        # pad to the full horizon; padded steps get weight 0 (end = horizon - executed), the value does not matter
        prev = np.concatenate([rest, np.repeat(rest[-1:], executed, axis=0)], axis=0)
        weights = get_prefix_weights(cfg.inference_delay, horizon - executed, horizon, cfg.prefix_attention_schedule)
        return {
            "prev_actions": prev.astype(np.float32),
            "time_weights": weights.astype(np.float32),
            "max_guidance_weight": float(cfg.max_guidance_weight),
        }

    def update(self, actions: np.ndarray) -> None:
        """Remember the chunk the policy just returned (full horizon, before slicing to the executed steps)."""
        if self.config.enabled:
            self.prev = np.array(actions, dtype=np.float64, copy=True)


# ---------------- SimpleRTC (HoloBrain-0, arXiv 2602.12062, Sec. 3.4, inference part) ----------------
SimpleDecay = Literal["linear", "quadratic", "exp"]


def simple_rtc_weights(delay: int, window: int, total: int, valid: int, decay: SimpleDecay = "linear") -> np.ndarray:
    """Eq. (7)-(8) of the paper with 1-based positions t = 1..total: rho = 1 for t <= d, 1 - (t - d) / L for
    d < t < d + L, 0 afterwards; w = rho (linear), rho**2 (quadratic) or rho * (e**rho - 1) / (e - 1) (exp).
    Positions past `valid` (where the previous chunk has no actions left) get 0.

    With delay=2, window=4, total=8, valid=8 (linear): 1 1 0.75 0.5 0.25 0 0 0
    """
    t = np.arange(1, total + 1, dtype=np.float64)
    d, L = int(delay), max(int(window), 1)
    rho = np.where(t <= d, 1.0, np.clip(1.0 - (t - d) / L, 0.0, 1.0))
    if decay == "linear":
        w = rho
    elif decay == "quadratic":
        w = rho**2
    elif decay == "exp":
        w = rho * np.expm1(rho) / (np.e - 1)
    else:
        raise ValueError(f"Invalid decay: {decay}")
    return np.where(t <= valid, w, 0.0)


def simple_rtc_request(prev_rest: np.ndarray, horizon: int, delay: int, window: int,
                       decay: SimpleDecay = "linear") -> dict | None:
    """SimpleRTC arguments for `Policy.infer(..., rtc=...)`.

    prev_rest: the not-yet-executed part of the previous chunk, in the policy's output units, aligned so that row 0 is
    the same time step as row 0 of the chunk being computed. Padded to `horizon` by repeating the last row (padded rows
    get weight 0). Returns None (plain sampling) if there is nothing left.
    """
    prev_rest = np.asarray(prev_rest, dtype=np.float64)
    valid = min(len(prev_rest), horizon)
    if valid <= 0:
        return None
    prev = np.concatenate([prev_rest[:valid], np.repeat(prev_rest[valid - 1:valid], horizon - valid, axis=0)], axis=0)
    return {"mode": "simple", "prev_actions": prev.astype(np.float32),
            "time_weights": simple_rtc_weights(delay, window, horizon, valid, decay).astype(np.float32)}
