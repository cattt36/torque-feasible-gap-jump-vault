"""GapJumpVault robot runtime: numpy + onnxruntime + mujoco (forward kinematics of the odometry only),
no torch / mjlab.  Observation identical to the training env (checked against the export trace by gv_deploy_check.py).

  pol = GVPolicy(export_dir)                                # policy.onnx + policy_meta.json + scene.mjb
  pol.reset(course, z_table, state0, pose_source="gv")       # at the takeover (robot standing in the frame-0 pose)
  every 20 ms:
      out = pol.step(state)          # -> dict(q_target [29], tau [29] (PD, clipped), frame, hold, pose, scan_min, stop)
  low-level thread (>= 500 Hz): tau = pol.pd_torque(q_target, q, dq)  -> motor command kp = kd = 0, tau_ff = tau
                                (the torque clip at the effort limit of the policy model happens HERE, never above it)
  pol.save_log(path)                                          # every step: state, obs, action, tau, pose, odometry

course: dict(boxes=[dict(center=[x, y, z], half=[hx, hy, hz], mat=bool), ...], infl=0.10) in the course frame (x along
        the runway, origin = pelvis start position on the floor, as gv_course_map / course_measure.py writes it).
        The mat parts get the safety margin infl (m) at both ends in the height scan; the odometry uses the true size.
state:  GVState (policy joint order of meta["joint_names"]).
pose_source: "gv" (gv_odom.GVOdometry: encoders + IMU + tau_est) or "ext" (state.ext_pos / ext_yaw from the Unitree
        onboard odometry or a LIO, converted to the course frame by gv_odom.ExtOdom).
Stop conditions (out["stop"] != ""): tilt > 60 deg, or the pose has left the course map by > 2 m -> damping mode.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field

import numpy as np

from gv_odom import ExtOdom, GVOdometry, rot, yaw_of


@dataclass
class GVState:
    gyro: np.ndarray            # [3] pelvis IMU angular velocity, body frame
    quat: np.ndarray            # [4] pelvis IMU orientation wxyz
    q: np.ndarray               # [29] joint positions
    dq: np.ndarray              # [29] joint velocities
    tau: np.ndarray             # [29] measured joint torque (lowstate tau_est)
    imu_dv: np.ndarray          # [3] world-frame IMU velocity increment since the last control step (gv_odom.ImuDv)
    ext_pos: np.ndarray | None = None   # external odometry position (pose_source "ext")
    ext_yaw: float | None = None
    t: float = field(default_factory=time.monotonic)


class GVPolicy:
    def __init__(self, export_dir, threads=2, providers=("CPUExecutionProvider",)):
        import onnxruntime as ort
        self.ex = export_dir
        self.meta = m = json.load(open(os.path.join(export_dir, "policy_meta.json")))
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        self.sess = ort.InferenceSession(os.path.join(export_dir, "policy.onnx"), so, providers=list(providers))
        self.default_q, self.scale, self.offset = (np.array(m[k], float) for k in ("default_joint_pos", "action_scale",
                                                                                   "action_offset"))
        self.kp, self.kd, self.eff = (np.array(m[k], float) for k in ("kp", "kd", "effort_limit"))
        sc = m["scan"]
        gx, gy = np.meshgrid(np.array(sc["x"]), np.array(sc["y"]), indexing="ij")
        self.gx, self.gy = gx.reshape(-1), gy.reshape(-1)
        self.clamp = sc["clamp"]
        self.layout = m["obs_layout"]
        self.cdt = m["sim"]["control_dt"]
        self.odo_gv = None

    # ------------------------------------------------------------------ setup
    def reset(self, course, z_table, s: GVState, pose_source="gv", hold=None, odo_cfg=None, start_yaw=0.0):
        """start_yaw [rad]: heading of the robot in the course frame at the takeover (from the LiDAR course axis,
        gv_session.py); 0 = facing +x exactly"""
        self.course = course
        self.boxes = [(np.array(b["center"], float), np.array(b["half"], float), bool(b.get("mat"))) for b in course["boxes"]]
        self.infl = float(course.get("infl", 0.10))
        self.z = np.asarray(z_table, np.float32)
        self.H = int(round((self.meta["hold_s"] if hold is None else hold) / self.cdt))
        self.k = 0
        self.last = np.zeros(self.meta["act_dim"], np.float32)
        self.hist = {}
        self.pose_source = pose_source
        start = np.zeros(3)
        if self.odo_gv is None:
            self.odo_gv = GVOdometry(self.ex, [], **(odo_cfg or {}))
        self.odo_gv.boxes = [(c, h) for c, h, _ in self.boxes]
        # pelvis height above the floor from the stance-foot kinematics (also for "ext": the height scan is relative
        # to the pelvis, an external odometry only gives the displacement from the start; fix, before
        # the ext start height was 0)
        p_gv, y_gv = self.odo_gv.reset(s.q, s.quat, start, float(start_yaw))
        if pose_source == "gv":
            self.odo = self.odo_gv
            self.pos, self.yaw = p_gv, y_gv
        else:
            self.odo = ExtOdom()
            self.pos, self.yaw = self.odo.reset(s.ext_pos, s.ext_yaw, p_gv, float(start_yaw))
            self._z0 = None
        self.log = {k: [] for k in ("t", "q", "dq", "tau_meas", "gyro", "quat", "obs", "action", "q_target", "pose",
                                    "frame", "fz")}
        return self

    # ------------------------------------------------------------------ observation
    def height_scan(self, pos, yaw):
        c, s = np.cos(yaw), np.sin(yaw)
        wx = pos[0] + c * self.gx - s * self.gy
        wy = pos[1] + s * self.gx + c * self.gy
        h = np.zeros(len(wx))
        for cen, half, mat in self.boxes:
            hx = half[0] + (self.infl if mat else 0.0)
            inside = (np.abs(wx - cen[0]) <= hx) & (np.abs(wy - cen[1]) <= half[1])
            h = np.where(inside, np.maximum(h, cen[2] + half[2]), h)
        return np.clip(h - pos[2], *self.clamp)

    def observe(self, s: GVState, frame):
        q = np.asarray(s.quat, float) / np.linalg.norm(s.quat)
        v = {"base_ang_vel": np.asarray(s.gyro, float),
             "projected_gravity": rot(q).T @ np.array([0.0, 0.0, -1.0]),
             "joint_pos": np.asarray(s.q, float) - self.default_q, "joint_vel": np.asarray(s.dq, float),
             "actions": self.last.astype(float), "heading": np.array([np.sin(self.yaw), np.cos(self.yaw)]),
             "height_scan": self.height_scan(self.pos, self.yaw)}
        for off in self.meta["z_offsets"]:
            v[f"z_{off}"] = self.z[min(frame + off, len(self.z) - 1)]
        parts = []
        for t in self.layout:
            x = np.asarray(v[t["name"]], float).reshape(-1)
            if t["history"] > 0:
                if t["name"] not in self.hist:
                    self.hist[t["name"]] = [x] * t["history"]
                self.hist[t["name"]] = self.hist[t["name"]][1:] + [x]
                x = np.concatenate(self.hist[t["name"]])
            parts.append(x)
        return np.concatenate(parts).astype(np.float32)

    # ------------------------------------------------------------------ control
    def pd_torque(self, q_target, q, dq):
        """explicit joint PD, clipped at the effort limit of the policy model (= sim2sim explicit PD)"""
        return np.clip(self.kp * (q_target - q) - self.kd * dq, -self.eff, self.eff)

    def step(self, s: GVState):
        if self.k > 0:
            if self.pose_source == "gv":
                self.pos, self.yaw = self.odo.update(s.q, s.quat, s.imu_dv, self.cdt, s.gyro, s.tau)
            else:
                p, self.yaw = self.odo.update(s.ext_pos, s.ext_yaw)
                self.pos = p
        frame = min(max(0, self.k - self.H + 1), len(self.z) - 1)
        obs = self.observe(s, frame)
        a = self.sess.run(None, {"obs": obs[None]})[0][0]
        self.last = a.astype(np.float32)
        qt = self.offset + self.scale * a
        tau = self.pd_torque(qt, np.asarray(s.q, float), np.asarray(s.dq, float))
        up = rot(np.asarray(s.quat, float) / np.linalg.norm(s.quat))[2, 2]
        stop = ""
        if up < np.cos(np.deg2rad(60)):   # 60 deg (= the fall criterion of the evaluations); the vault reference itself tilts the pelvis 43 deg
            stop = "tilt > 60 deg"
        xs = [c[0] for c, _, _ in self.boxes] or [0.0]
        if not (-2.0 < self.pos[0] < max(xs) + 4.0) or abs(self.pos[1]) > 2.0:
            stop = stop or "pose outside the course map"
        L = self.log
        for k_, v_ in (("t", s.t), ("q", s.q), ("dq", s.dq), ("tau_meas", s.tau), ("gyro", s.gyro), ("quat", s.quat),
                       ("obs", obs), ("action", a), ("q_target", qt), ("pose", np.r_[self.pos, self.yaw]),
                       ("frame", frame), ("fz", getattr(self.odo, "fz", np.zeros(3)))):
            L[k_].append(np.array(v_, copy=True))
        self.k += 1
        return dict(q_target=qt, tau=tau, frame=frame, hold=self.k <= self.H, pose=np.r_[self.pos, self.yaw],
                    scan_min=float(obs[-len(self.gx):].min()), stop=stop, done=frame >= len(self.z) - 1)

    def save_log(self, path):
        np.savez_compressed(path, **{k: np.array(v) for k, v in self.log.items()},
                            course=json.dumps(self.course), meta=json.dumps(dict(export=self.ex, H=self.H)),
                            effort_limit=self.eff)
        return path
