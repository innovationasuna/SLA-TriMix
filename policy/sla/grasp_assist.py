# ----------------------------------------------------------------------------
# Hand-written corrections of the commanded actions, used by deploy_policy.py for the tasks listed in
# deploy_policy.yml. They read nothing but the observation (joint and gripper readings) and the model's own action
# chunk, and only need NumPy.
#
#   - VerticalGrasp: until the object is grasped and lifted, the gripper axis of one arm is turned vertical while the
#     fingertip position and the horizontal finger direction stay those of the model (6-joint IK from the model's
#     command). Optionally the fingertip target is shifted along the object, away from the robot.
#   - LeftPark: the left arm waits in a raised pose until the right hand has grasped, lifted and set down its object
#     (manipulate_pipette: the pipette is in the beaker), then is handed back to the model.
#   - PlaceShift: while the right hand lowers the object it has grasped and lifted, its fingertip target is moved
#     forward and down by a set distance until the object is released.
#   - gripper_command: per-arm gripper thresholds (close fully below a predicted opening, with optional hysteresis).
#
# Units: joints in rad, lengths in metres. Gripper readings / commands are 0-1 in the adapter; the detectors below
# take the reading as an opening in metres (reading * gripper_width_m).
# ----------------------------------------------------------------------------

import numpy as np

# PiPER arm, modified DH (checked against the robot's end pose); TCP = flange + 0.143 m along the tool z axis.
_A = [0, 0, 285.03, -21.98, 0, 0]
_AL = [0, -np.pi / 2, 0, np.pi / 2, -np.pi / 2, np.pi / 2]
_TH = [0, -np.pi * 172.22 / 180, -102.78 / 180 * np.pi, 0, 0, 0]
_D = [123, 0, 0, 250.75, 0, 91]
_TCP = 0.143


def fk_pose(q):
    """Fingertip position (m) and tool rotation R (columns x, y, z = gripper axis) in the arm base frame."""
    T = np.eye(4)
    for i in range(6):
        ca, sa = np.cos(_AL[i]), np.sin(_AL[i])
        t = q[i] + _TH[i]
        ct, st = np.cos(t), np.sin(t)
        T = T @ np.array(
            [[ct, -st, 0, _A[i]], [st * ca, ct * ca, -sa, -sa * _D[i]], [st * sa, ct * sa, ca, ca * _D[i]], [0, 0, 0, 1]]
        )
    R = T[:3, :3]
    return T[:3, 3] / 1000.0 + _TCP * R[:, 2], R


def pitch_down(R):
    """Angle of the gripper axis below the horizontal (deg); 90 = straight down."""
    return float(np.degrees(np.arcsin(np.clip(-R[2, 2], -1, 1))))


def _rot_err(R, Rt):
    E = Rt @ R.T
    return 0.5 * np.array([E[2, 1] - E[1, 2], E[0, 2] - E[2, 0], E[1, 0] - E[0, 1]])


def target_R(R, a):
    """R with its gripper axis turned by a rad towards straight down (about a horizontal axis, at most all the way)."""
    z, down = R[:, 2], np.array([0.0, 0.0, -1.0])
    ang = np.arccos(np.clip(z @ down, -1, 1))
    a = min(a, ang)
    if ang < 1e-6 or a <= 0:
        return R.copy()
    axis = np.cross(z, down)
    axis /= np.linalg.norm(axis)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    Rr = np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K
    return Rr @ R


def solve(q0, p_t, R_t, iters=12, lim=None):
    """6 joints from q0 that put the fingertip at p_t with rotation R_t (damped least squares).

    Returns (q, position error m, rotation error deg)."""
    q = np.array(q0, float)
    for _ in range(iters):
        p, R = fk_pose(q)
        e = np.r_[p_t - p, 0.3 * _rot_err(R, R_t)]
        if np.linalg.norm(e[:3]) < 2e-4 and np.linalg.norm(e[3:]) < 2e-4:
            break
        J = np.zeros((6, 6))
        for k in range(6):
            dq = np.zeros(6)
            dq[k] = 1e-5
            p2, R2 = fk_pose(q + dq)
            J[:, k] = (np.r_[p_t - p2, 0.3 * _rot_err(R2, R_t)] - e) / -1e-5
        q = q + np.linalg.solve(J.T @ J + 1e-3 * np.eye(6), J.T @ e)
        if lim is not None:
            q = np.clip(q, lim[:, 0], lim[:, 1])
    p, R = fk_pose(q)
    return q, float(np.linalg.norm(p - p_t)), float(np.degrees(np.linalg.norm(_rot_err(R, R_t)) * 2))


class Corrector:
    """Step-by-step vertical correction of one arm's 6 joint commands.

    The correction angle follows weight(model pitch) * (90 deg - model pitch), changing by at most rate_deg per step,
    and every step is solved exactly for that angle (the fingertip does not move), starting from the model's command
    plus the previous step's joint correction so the wrist configuration stays continuous. If the angle is out of
    reach (a joint at its limit) the largest reachable angle is kept; if nothing solves, the correction shrinks by
    15 % per step, so control always returns to the model."""

    def __init__(self, lo=50.0, hi=70.0, rate_deg=1.5, lim=None, shift_rate_m=0.003):
        self.lo, self.hi, self.rate, self.lim = lo, hi, np.radians(rate_deg), lim
        self.shift_rate = shift_rate_m
        self.a = 0.0  # current correction angle (rad)
        self.s = 0.0  # current fingertip shift along the object (m)
        self.delta = np.zeros(6)  # current joint correction
        self.q_prev = None  # the model's previous command

    def step(self, q_model, extra=1.0, shift=0.0):
        """Corrected joints for the model's command q_model. extra scales the correction (1 -> 0 hands back);
        shift moves the fingertip target along the object (the horizontal direction perpendicular to the finger
        closing direction), towards the end away from the robot."""
        q_model = np.array(q_model, float)
        q, info = self._step(q_model, extra, shift)
        self.q_prev = q_model
        return q, info

    def _step(self, q_model, extra, shift):
        p, R = fk_pose(q_model)
        pit = pitch_down(R)
        ang = np.radians(90.0 - pit) if pit < 90 else 0.0
        w = float(np.clip((pit - self.lo) / (self.hi - self.lo), 0.0, 1.0)) * extra
        a = float(np.clip(w * ang, self.a - self.rate, self.a + self.rate))
        y = R[:, 1]
        u = np.array([-y[1], y[0], 0.0])
        nu = np.linalg.norm(u)
        u = u / nu if nu > 1e-6 else np.array([1.0, 0.0, 0.0])
        if u[0] < 0:
            u = -u
        s_t = w * shift if u[0] > 0.5 else 0.0  # no shift if the object lies more than 60 deg off the forward axis
        sh = float(np.clip(s_t, self.s - self.shift_rate, self.s + self.shift_rate))
        info = dict(pitch=pit, a_deg=np.degrees(a), shift_mm=sh * 1000, ok=True)
        if a <= 1e-4 and abs(sh) <= 1e-5:
            self.a, self.s = 0.0, 0.0
            self.delta = 0.85 * self.delta if np.abs(self.delta).max() > np.radians(0.05) else np.zeros(6)
            return q_model + self.delta, info
        own = np.degrees(np.abs(q_model - self.q_prev)).max() if self.q_prev is not None else 0.0
        keep = min(a, self.a)
        for a_try in [a] + [x for x in (keep, keep - self.rate) if 1e-4 < x < a]:
            q, pe, re = solve(q_model + self.delta, p + sh * u, target_R(R, a_try), lim=self.lim)
            jump = np.degrees(np.abs((q - q_model) - self.delta)).max()
            if pe < 3e-3 and re < 2.0 and jump <= max(4.0, 1.5 * own):
                self.a, self.s, self.delta = a_try, sh, q - q_model
                info["a_deg"] = np.degrees(a_try)
                return q, info
        info["ok"] = False
        self.delta = 0.85 * self.delta
        self.a = max(0.0, self.a - self.rate)
        self.s = 0.85 * self.s
        return q_model + self.delta, info


GRASP_DEFAULTS = {
    # Grasped = the gripper reading dropped by at least drop_m within drop_window steps and then stayed within
    # stable_m for frames steps, inside (lo_m, hi_m): the fingers closed and were stopped by an object.
    "lo_m": 0.015,
    "hi_m": 0.060,
    "frames": 8,
    "stable_m": 0.002,
    "drop_m": 0.008,
    "drop_window": 30,
}


def _closed_on_object(grip, c):
    n = int(c["frames"])
    g = grip[-n:]
    return (
        len(g) == n
        and max(g) - min(g) <= c["stable_m"]
        and c["lo_m"] < min(g)
        and max(g) < c["hi_m"]
        and max(grip[-int(c["drop_window"]) :]) - g[-1] >= c["drop_m"]
    )


class VerticalGrasp:
    """Vertical grasp of one arm ("L" or "R") for one episode.

    apply() corrects the actions about to be executed; observe() takes the arm's reading after every executed step.
    Once the gripper has closed on an object and the fingertip is release_m above its lowest point since then, the
    correction fades out over fade_steps and stays off for the rest of the episode. A gripper that opens again by
    reopen_m after closing was not holding anything (or had only pre-closed on the way down): back to "not grasped"."""

    def __init__(self, arm, settings, limits):
        c = dict(GRASP_DEFAULTS, lo_deg=50.0, hi_deg=70.0, rate_deg=1.5, release_m=0.05, fade_steps=20, shift_m=0.0)
        c["reopen_m"] = 0.010
        c.update(settings or {})
        self.c = c
        self.col = 0 if arm == "L" else 7
        self.corrector = Corrector(c["lo_deg"], c["hi_deg"], c["rate_deg"], np.asarray(limits, float))
        self.grip = []
        self.g_grasp = None  # reading when the gripper closed; None = not grasped
        self.z_low = None  # lowest fingertip height since then
        self.fade_k = None  # step at which the hand-back started
        self.k = 0  # executed steps
        self.log = []  # (step, event) for the adapter's log line

    def apply(self, actions, ahead=0):
        """Correct this arm's 6 joints in the (n, 14) actions that are executed next, in place (`ahead` steps after
        the next one when it is computed in advance)."""
        s = self.col
        for i in range(len(actions)):
            extra = 1.0
            if self.fade_k is not None:
                extra = max(0.0, 1.0 - (self.k + ahead + i - self.fade_k) / max(1, int(self.c["fade_steps"])))
            actions[i, s : s + 6], _ = self.corrector.step(actions[i, s : s + 6], extra, float(self.c["shift_m"]))

    def ready_steps(self):
        """How many next actions apply() already gives their final values: the readings can change them only through
        fade_k, which a reading sets at the earliest the step after the one that detects the grasp, and which first
        changes the action two steps after the reading that sets it."""
        if self.fade_k is not None:
            return 1 << 30
        return 2 if self.g_grasp is not None else 3

    def observe(self, joints, grip_m):
        """After every executed step: the arm's 6 joint readings (rad) and gripper opening (m)."""
        c = self.c
        self.k += 1
        if self.fade_k is not None:
            return
        z = float(fk_pose(np.asarray(joints, float))[0][2])
        self.grip.append(float(grip_m))
        if self.g_grasp is None:
            if _closed_on_object(self.grip, c):
                self.g_grasp, self.z_low = float(np.median(self.grip[-int(c["frames"]) :])), z
                self.log.append((self.k, f"closed at {self.g_grasp * 1000:.0f} mm"))
            return
        if self.grip[-1] > self.g_grasp + c["reopen_m"]:
            self.g_grasp = self.z_low = None
            self.log.append((self.k, "reopened"))
            return
        self.z_low = min(self.z_low, z)
        if z - self.z_low >= c["release_m"]:
            self.fade_k = self.k
            self.log.append((self.k, f"lifted {(z - self.z_low) * 100:.1f} cm, handing back"))


class LeftPark:
    """Left arm parked in a raised pose until the right hand has set its object down, for one episode.

    Phases, from the right arm's readings only (no absolute heights): "approach" until the right gripper has closed on
    an object (see GRASP_DEFAULTS); "carry" until the right fingertip has risen by rise_m, come down by fall_m from
    its highest point and stopped (within still_tol_m for still_frames steps with at most still_z_m of vertical
    motion, or for still_long_frames steps) with the object still in the gripper (reading >= hold_min_m); then
    "released". Until "released", the left arm (6 joints + gripper) of every chunk is the park pose, reached from the
    episode's first reading over ramp_steps; the first chunk inferred after that fades from the park pose to the
    model's commands over fade_steps. If the right hand is not seen setting the object down, the left arm is handed
    back after max_steps executed steps anyway, so a missed detection cannot keep it parked for the whole episode."""

    def __init__(self, settings, left_limits):
        c = dict(
            GRASP_DEFAULTS,
            joints_deg=[-0.2, 47.9, -30.8, -95.0, 38.4, 97.8],
            gripper=0.4,
            up_m=0.05,
            ramp_steps=40,
            fade_steps=10,
            rise_m=0.10,
            fall_m=0.10,
            still_frames=20,
            still_tol_m=0.015,
            still_z_m=0.008,
            still_long_frames=30,
            hold_min_m=0.033,
            max_steps=500,
        )
        c.update(settings or {})
        self.c = c
        base = np.radians(np.asarray(c["joints_deg"], float))
        joints = base
        if float(c["up_m"] or 0.0) > 0:  # the park pose with its fingertip raised by up_m, same orientation
            p0, R0 = fk_pose(base)
            q, pe, re = solve(base, p0 + np.array([0.0, 0.0, float(c["up_m"])]), R0, iters=30, lim=np.asarray(left_limits))
            if pe < 2e-3 and re < 1.0:
                joints = q
        self.pose = np.r_[joints, float(c["gripper"])]
        self.left0 = None  # the left arm's 7 readings at the episode's first observation
        self.phase = "approach"
        self.tip, self.grip = [], []
        self.z_grasp = self.z_peak = None
        self.k = 0  # executed steps
        self.k_back = None  # step at which the hand-back started
        self.log = []

    def apply(self, chunk, left_reading, off=0):
        """The chunk (n, 14) with its left arm replaced by the park pose (or fading back to the model); row off is
        executed next, as step k + 1. left_reading: the left arm's 7 values of the current observation."""
        a = np.array(chunk, float)
        if self.left0 is None:
            self.left0 = np.asarray(left_reading, float)[:7].copy()
        if self.phase != "released":
            ramp = max(1, int(self.c["ramp_steps"]))
            for i in range(len(a)):
                w = min(1.0, (self.k + max(0, i - off) + 1) / ramp)
                a[i, 0:7] = self.left0 + w * (self.pose - self.left0)
            return a
        if self.k_back is None:
            self.k_back = self.k
            self.log.append((self.k, "left arm handed back"))
        n = max(1, int(self.c["fade_steps"]))
        for i in range(off, len(a)):
            w = (self.k + (i - off) + 1 - self.k_back) / (n + 1)
            if w >= 1.0:
                break
            a[i, 0:7] = self.pose + w * (a[i, 0:7] - self.pose)
        return a

    def observe(self, right_joints, right_grip_m):
        """After every executed step: the right arm's 6 joint readings (rad) and gripper opening (m)."""
        c = self.c
        self.k += 1
        self.tip.append(fk_pose(np.asarray(right_joints, float))[0])
        self.grip.append(float(right_grip_m))
        z = self.tip[-1][2]
        if self.phase != "released" and self.k >= int(c["max_steps"]):
            self.phase = "released"
            self.log.append((self.k, f"not set down within {int(c['max_steps'])} steps"))
        elif self.phase == "approach":
            if _closed_on_object(self.grip, c):
                self.z_grasp = self.z_peak = z
                self.phase = "carry"
                self.log.append((self.k, f"right gripper closed at {self.grip[-1] * 1000:.0f} mm"))
        elif self.phase == "carry":
            self.z_peak = max(self.z_peak, z)
            if self.z_peak - self.z_grasp >= c["rise_m"] and self.z_peak - z >= c["fall_m"]:
                for n, zt in ((int(c["still_frames"]), c["still_z_m"]), (int(c["still_long_frames"]), 1.0)):
                    if len(self.tip) < n:
                        continue
                    w = np.asarray(self.tip[-n:])
                    held = all(c["hold_min_m"] <= x < c["hi_m"] for x in self.grip[-n:])
                    if np.linalg.norm(w - w[-1], axis=1).max() < c["still_tol_m"] and np.ptp(w[:, 2]) <= zt and held:
                        self.phase = "released"
                        self.log.append((self.k, f"right hand set down after {(self.z_peak - z) * 100:.0f} cm descent"))
                        break


# Joint-correction penalties of place_ik: the right wrist often passes j5 = 0 (singular) while placing; without the
# penalties on j4 and j6 they turn by more than ten degrees to keep the orientation exact.
_PLACE_W = np.array([1e-4, 1e-4, 1e-4, 0.1, 1e-3, 0.1])


def place_ik(q0, p_t, R_t, q_model, lim, iters=15):
    """6 joints from q0 that put the fingertip at p_t and keep the rotation near R_t, staying close to q_model."""
    q = np.array(q0, float)
    for _ in range(iters):
        p, R = fk_pose(q)
        e = np.r_[p_t - p, 0.3 * _rot_err(R, R_t)]
        J = np.zeros((6, 6))
        for k in range(6):
            dq = np.zeros(6)
            dq[k] = 1e-5
            p2, R2 = fk_pose(q + dq)
            J[:, k] = (np.r_[p_t - p2, 0.3 * _rot_err(R2, R_t)] - e) / -1e-5
        step = np.linalg.solve(J.T @ J + np.diag(_PLACE_W), J.T @ e - _PLACE_W * (q - q_model))
        q = np.clip(q + step, lim[:, 0], lim[:, 1])
    p, R = fk_pose(q)
    return q, float(np.linalg.norm(p - p_t)), float(np.degrees(np.linalg.norm(_rot_err(R, R_t)) * 2))


class PlaceShift:
    """Right-hand place shift for one episode (mixer_operating: the beaker is set down a little short of the mixer).

    States, from the right arm's readings only: "wait" until the gripper has closed on the object (reading stable
    inside (grip_lo_m, grip_hi_m) after closing); "held" until the fingertip is lift_m above its lowest point since
    then; "lifted" until it has come down descend_m from its highest point; "placing": the fingertip target moves
    forward (away from the robot) by dx_m and down by dz_m, at most rate_m per step, orientation kept; when the gripper
    opens (reading reopen_m above the held one) or loses the object (lost_m below) the shift is kept for hold_steps
    more steps and then removed at the same rate; no further shift in the episode. apply() corrects one action right
    before it is executed (or `ahead` steps before); a step that does not solve ends the shift and the joint correction decays by 15 % a step."""

    def __init__(self, settings, limits):
        c = dict(
            dx_m=0.0,
            dz_m=0.0,
            grip_lo_m=0.058,
            grip_hi_m=0.072,
            lost_m=0.006,
            reopen_m=0.010,
            lift_m=0.08,
            descend_m=0.03,
            rate_m=0.002,
            hold_steps=3,
            frames=8,
            stable_m=0.002,
            drop_m=0.008,
            drop_window=30,
        )
        c.update(settings or {})
        self.c = c
        self.lim = np.asarray(limits, float)
        self.goal = np.array([float(c["dx_m"]), 0.0, -float(c["dz_m"])])
        self.off = np.zeros(3)  # shift currently applied (arm base frame, m)
        self.delta = np.zeros(6)  # current joint correction of the right arm
        self.q_prev = None
        self.grip = []
        self.state = "wait"  # wait -> held -> lifted -> placing -> released -> done
        self.g_hold = self.z_low = self.z_peak = None
        self.k = 0  # executed steps
        self.k_rel = None
        self.log = []

    def _target(self, k):
        if self.state == "placing" or (self.state == "released" and k - self.k_rel < int(self.c["hold_steps"])):
            return self.goal
        return np.zeros(3)

    def ready_steps(self):
        """How many next actions apply() already gives their final values: only "placing" and the hold steps after the
        release change the target; from "wait" a reading reaches "placing" three readings later at the earliest, from
        "held" two, from "lifted" one; a release keeps the target for hold_steps more steps."""
        if self.state in ("released", "done"):
            return 1 << 30
        if self.state == "placing":
            return int(self.c["hold_steps"]) + 1
        return {"wait": 3, "held": 2, "lifted": 1}[self.state]

    def apply(self, action, ahead=0):
        """Correct the right arm's 6 joints of the (14,) action that is executed next, in place (`ahead` steps after
        the next one when it is computed in advance)."""
        k = self.k + ahead
        r = float(self.c["rate_m"])
        self.off = self.off + np.clip(self._target(k) - self.off, -r, r)
        if np.abs(self.off).max() < 1e-5:
            self.off = np.zeros(3)
        q_model = np.array(action[7:13], float)
        own = np.degrees(np.abs(q_model - self.q_prev)).max() if self.q_prev is not None else 0.0
        self.q_prev = q_model
        if not self.off.any():
            if self.delta.any():
                action[7:13] = q_model + self.delta
                self.delta = 0.85 * self.delta if np.abs(self.delta).max() > np.radians(0.05) else np.zeros(6)
            return
        p, R = fk_pose(q_model)
        q, pe, re = place_ik(q_model + self.delta, p + self.off, R, q_model, self.lim)
        jump = np.degrees(np.abs((q - q_model) - self.delta)).max()
        if pe < 4e-3 and re < 3.0 and jump <= max(3.0, 1.5 * own):
            self.delta = q - q_model
            action[7:13] = q
            return
        self.log.append((k, f"shift does not solve ({pe * 1000:.1f} mm, {re:.1f} deg), stopped"))
        self.state, self.off = "done", np.zeros(3)
        action[7:13] = q_model + self.delta
        self.delta = 0.85 * self.delta

    def observe(self, joints, grip_m):
        """After every executed step: the right arm's 6 joint readings (rad) and gripper opening (m)."""
        c = self.c
        self.k += 1
        if self.state == "done":
            return
        z = float(fk_pose(np.asarray(joints, float))[0][2])
        g = float(grip_m)
        self.grip.append(g)
        if self.state == "wait":
            if _closed_on_object(self.grip, dict(c, lo_m=c["grip_lo_m"], hi_m=c["grip_hi_m"])):
                self.g_hold, self.z_low, self.state = float(np.median(self.grip[-int(c["frames"]) :])), z, "held"
                self.log.append((self.k, f"closed at {self.g_hold * 1000:.0f} mm"))
            return
        if self.state in ("held", "lifted", "placing") and (g > self.g_hold + c["reopen_m"] or g < self.g_hold - c["lost_m"]):
            if self.state == "placing":
                self.state, self.k_rel = "released", self.k
                self.log.append((self.k, f"released with a shift of {np.round(self.off * 1000, 1).tolist()} mm"))
            else:
                self.log.append((self.k, f"gripper at {g * 1000:.0f} mm before placing, waiting for a new grasp"))
                self.state, self.g_hold = "wait", None
            return
        if self.state == "held":
            self.z_low = min(self.z_low, z)
            if z - self.z_low >= c["lift_m"]:
                self.state, self.z_peak = "lifted", z
        elif self.state == "lifted":
            self.z_peak = max(self.z_peak, z)
            if self.z_peak - z >= c["descend_m"]:
                self.state = "placing"
                self.log.append((self.k, f"lowering, shifting by {np.round(self.goal * 1000, 1).tolist()} mm"))
        elif (
            self.state == "released"
            and self.k - self.k_rel >= int(c["hold_steps"])
            and not self.off.any()
            and not self.delta.any()
        ):
            self.state = "done"


def gripper_command(value, rule, latch, arm):
    """Gripper command (0-1) for the model's predicted opening `value` under one arm's threshold rule.

    rule keys (0-1, all optional): close_below - at or below it the command is close_to (default 0, fully closed);
    open_above (> close_below) - once closed by the threshold, the gripper stays at close_to until the prediction
    exceeds it (hysteresis); full_open_above - at or above it the command is 1 (fully open).
    latch: dict keeping, per arm, whether the threshold has closed the gripper (updated in execution order)."""
    value = float(value)
    if not rule:
        return value
    full = float(rule.get("full_open_above") or 0.0)
    if full > 0 and value >= full:
        latch[arm] = False
        return 1.0
    below = float(rule.get("close_below") or 0.0)
    if below <= 0:
        return value
    shut = float(rule.get("close_to") or 0.0)
    open_above = float(rule.get("open_above") or 0.0)
    if open_above <= below:
        return shut if value <= below else value
    if latch.get(arm):
        if value > open_above:
            latch[arm] = False
            return value
        return shut
    if value <= below:
        latch[arm] = True
        return shut
    return value
