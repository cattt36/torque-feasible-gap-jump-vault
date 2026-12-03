"""One policy owner, one PD command, one motor writer. No DDS or GUI in this module."""
import copy
from dataclasses import dataclass

import numpy as np

from gv_odom import rot


@dataclass(frozen=True)
class PDCommand:
    q: np.ndarray
    kp: np.ndarray
    kd: np.ndarray
    eff: np.ndarray

    def torque(self, q, dq):
        # Same explicit, effort-limited PD as GVPolicy.pd_torque.
        return np.clip(self.kp * (self.q - q) - self.kd * dq, -self.eff, self.eff)


class LocoGVSwitch:
    """PASSIVE -> RAMP -> LOCO -> PREPARE -> GV -> RETURN -> LOCO.

    A stop is latched DAMP, never a request to switch to locomotion in mid-air.
    The fixed course origin is the pelvis floor projection at the first `stand`.
    """
    def __init__(self, runner, loco, ramp_s=3.0, blend_s=1.0, finish_s=1.5, hold_policy=None, choices=None):
        self.r, self.loco = runner, loco
        self.dt = runner.pol.cdt
        if not np.isclose(self.dt, loco.dt):
            raise ValueError("GV and loco policy rates must match")
        self.ramp_s, self.blend_s, self.finish_s = ramp_s, blend_s, finish_s
        self.mode, self.reason = "PASSIVE", ""
        self.command = self.make(runner.q0, np.zeros(29), np.zeros(29), runner.eff)
        self.base_plan = copy.deepcopy(runner.plan)
        self.velocity = np.zeros(3)
        self.velocity_until = -np.inf
        self.done_at = None
        self.used = False
        self.transitions = []
        self.last_out = None
        self.zero_since = None
        self.hold_policy = hold_policy
        self.choices = choices or {}
        self.selected_key = None
        for other, _ in self.choices.values():
            if (other.pol.meta["joint_names"] != runner.pol.meta["joint_names"]
                    or not np.array_equal(other.eff, runner.eff) or other.pol.cdt != self.dt):
                raise ValueError("Both presets must share joint order, torque limits and frequency")

    @staticmethod
    def make(q, kp, kd, eff):
        arrays = [np.array(v, float, copy=True) for v in (q, kp, kd, eff)]
        if any(a.shape != (29,) or not np.isfinite(a).all() for a in arrays):
            raise ValueError("Invalid PD command")
        if any((a < 0).any() for a in arrays[1:]) or (arrays[3] <= 0).any():
            raise ValueError("Invalid gains/limits")
        for a in arrays:
            a.flags.writeable = False
        return PDCommand(*arrays)

    def change(self, mode, now):
        self.mode, self.since = mode, now
        self.transitions.append((float(now), mode))

    def damp(self, reason, now):
        if self.mode != "DAMP":
            self.reason = reason
            self.change("DAMP", now)
        self.velocity[:] = 0
        self.command = self.make(np.zeros(29), np.zeros(29), np.full(29, 2.0), self.r.eff)

    def request(self, command, state, now):
        if command in ("d", "q"):
            self.damp("operator stop", now)
            return
        if self.mode == "DAMP":
            raise ValueError("Damping is latched; restart after inspecting the stop")
        if command == "s" and self.mode == "PASSIVE":
            self.anchor_pos = np.asarray(state.ext_pos, float).copy()
            self.anchor_yaw = float(state.ext_yaw)
            self.from_command = self.make(state.q, self.loco.kp, self.loco.kd, self.loco_limits)
            self.loco.reset()
            self.change("RAMP", now)
        elif command in ("g", "j", "v") and self.mode == "LOCO":
            if self.used:
                raise ValueError("This fixed-course run was consumed; reposition and restart")
            if self.zero_since is None or now - self.zero_since < 1.0:
                raise ValueError("Stop loco velocity for at least 1 second before GV")
            if np.max(np.abs(state.dq)) > 1.5 or np.linalg.norm(state.gyro) > 0.6:
                raise ValueError("Robot has not settled yet")
            if command in ("j", "v"):
                if command not in self.choices:
                    raise ValueError("Requested preset is not loaded")
                self.r, self.hold_policy = self.choices[command]
                self.base_plan = copy.deepcopy(self.r.plan)
                self.selected_key = command
            self.velocity[:] = 0
            self.from_command = self.command
            if self.hold_policy is not None:
                p = self.takeover_plan(state)
                self.hold_policy.reset(p["course_map"], self.r.z, state, pose_source="ext",
                                       hold=3600., start_yaw=p["start_yaw"])
            self.change("PREPARE", now)
        else:
            raise ValueError(f"Command {command!r} is not allowed in {self.mode}")

    @property
    def loco_limits(self):
        return np.minimum(self.r.eff, self.loco.eff)

    def set_velocity(self, velocity, now):
        v = np.asarray(velocity, float)
        if self.mode != "LOCO" or v.shape != (3,) or not np.isfinite(v).all():
            raise ValueError("Velocity is only accepted in LOCO and must be three finite values")
        self.velocity = np.clip(v, [-0.3, -0.2, -0.5], [0.3, 0.2, 0.5])
        self.velocity_until = now + 0.5  # deadman: external input must be refreshed

    def mix(self, a, b, fraction):
        t = np.clip(fraction, 0, 1)
        return self.make((1-t)*a.q+t*b.q, (1-t)*a.kp+t*b.kp, (1-t)*a.kd+t*b.kd,
                         np.minimum(a.eff, b.eff))

    def takeover_plan(self, state):
        # Keep the fixed world layout when the pelvis moved slightly during standing/preparation.
        # This is a coordinate transform using odometry, not mapping or obstacle detection.
        p = copy.deepcopy(self.base_plan)
        yaw0 = self.anchor_yaw - p["start_yaw"]
        c, s = np.cos(yaw0), np.sin(yaw0)
        delta = np.asarray(state.ext_pos)[:2] - self.anchor_pos[:2]
        dx, dy = np.array([[c, s], [-s, c]]) @ delta
        for box in p["course_map"]["boxes"]:
            box["center"][0] -= float(dx)
            box["center"][1] -= float(dy)
        p["start_yaw"] = float(np.arctan2(np.sin(state.ext_yaw-yaw0), np.cos(state.ext_yaw-yaw0)))
        if abs(p["start_yaw"]) > np.radians(6) or np.hypot(dx, dy) > 0.10:
            raise ValueError("GV start moved >10 cm or >6 degrees from the fixed start mark")
        return p

    def start_gv(self, state):
        self.r.plan = self.takeover_plan(state)
        self.r.start(state)
        self.used, self.done_at = True, None

    def tick(self, state, now, odom_age=0.0):
        if self.mode in ("DAMP", "PASSIVE"):
            return self.command
        try:
            values = [state.q, state.dq, state.quat, state.gyro, state.tau, state.imu_dv,
                      state.ext_pos, state.ext_yaw]
            if any(v is None or not np.isfinite(v).all() for v in values):
                raise ValueError("Invalid robot state or external pose")
            norm = np.linalg.norm(state.quat)
            if not 0.9 < norm < 1.1:
                raise ValueError("Invalid IMU quaternion")
            if rot(state.quat/norm)[2, 2] < 0.5:
                raise ValueError("tilt > 60 deg")
            if not np.isfinite(odom_age) or odom_age > 0.05:
                raise ValueError("External odometry older than 50 ms")
            if now > self.velocity_until:
                self.velocity[:] = 0
            if np.any(self.velocity):
                self.zero_since = None
            elif self.zero_since is None:
                self.zero_since = now
            elapsed = now - self.since
            if self.mode == "RAMP":
                target = self.make(self.loco.q0, self.loco.kp, self.loco.kd, self.loco_limits)
                self.command = self.mix(self.from_command, target, elapsed/self.ramp_s)
                if elapsed >= self.ramp_s:
                    self.loco.reset()
                    self.change("LOCO", now)
            elif self.mode == "LOCO":
                self.command = self.make(self.loco.target(state, self.velocity), self.loco.kp,
                                         self.loco.kd, self.loco_limits)
            elif self.mode == "PREPARE":
                # Both policies remain closed loop during blending. The separate GV preview
                # is held on frame 0; the actual Runner still starts only after its pose check.
                alpha = np.clip(elapsed/self.ramp_s, 0, 1)
                balance = self.loco.target(state, np.zeros(3))
                if self.hold_policy is None:
                    hold_target = self.r.q0
                else:
                    preview = self.hold_policy.step(state)
                    if preview["stop"]:
                        raise ValueError(preview["stop"])
                    hold_target = preview["q_target"]
                target = (1-alpha)*balance + alpha*hold_target
                self.command = self.make(target, (1-alpha)*self.loco.kp+alpha*self.r.kp,
                                         (1-alpha)*self.loco.kd+alpha*self.r.kd,
                                         np.minimum(self.loco_limits, self.r.eff))
                if elapsed >= self.ramp_s + 0.5 and np.max(np.abs(state.q-self.r.q0)) <= 0.15:
                    self.start_gv(state)
                    self.change("GV", now)
                elif elapsed > self.ramp_s + 5:
                    raise ValueError("Timed out reaching GV frame-0 pose")
            elif self.mode == "GV":
                out = self.r.step(state)
                self.last_out = out
                pol = self.r.pol
                # Same parallel odometry freeze guard as sdk2_g1_example.G1.policy_loop.
                pg, yg = pol.odo_gv.update(state.q, state.quat, state.imu_dv, self.dt, state.gyro, state.tau)
                pol.log.setdefault("pose_gv", []).append(np.r_[pg, yg])
                pol.log.setdefault("odom_age", []).append(odom_age)
                face = min((c[0]-h[0] for c, h, mat in pol.boxes if not mat), default=np.inf)
                if out["pose"][0] < face-0.3 and np.linalg.norm(pg[:2]-out["pose"][:2]) > 1:
                    raise ValueError("External odometry differs from leg odometry by >1 m")
                if out["stop"]:
                    raise ValueError(out["stop"])
                self.command = self.make(out["q_target"], self.r.kp, self.r.kd, self.r.eff)
                if out["done"]:
                    if self.done_at is None:
                        self.done_at = now
                    if now-self.done_at >= self.finish_s:
                        self.from_command = self.command
                        self.velocity[:] = 0
                        self.loco.reset()
                        self.change("RETURN", now)
            elif self.mode == "RETURN":
                target = self.make(self.loco.target(state, np.zeros(3)), self.loco.kp,
                                   self.loco.kd, self.loco_limits)
                self.command = self.mix(self.from_command, target, elapsed/self.blend_s)
                if elapsed >= self.blend_s:
                    self.change("LOCO", now)
        except Exception as exc:
            self.damp(f"{type(exc).__name__}: {exc}", now)
        return self.command
