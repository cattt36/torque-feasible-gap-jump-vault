"""Course-frame pose of the robot for the GapJumpVault height scan.  Runs on the robot and in sim2sim.

The height scan needs the pelvis position (x, y, z) and yaw in the frame of the course map (LiDAR measurement at the
start, robot start pose = map origin).  Two sources, same use:

  ExtOdom      an external odometry (Unitree onboard odometry rt/odommodestate | rt/lf/odommodestate, or a LIO):
               course pose = start pose (x) relative transform since the takeover.
  GVOdometry   own estimator from joint encoders + IMU (fallback if the onboard odometry is not published in the
               low-level / debug mode).  v2 (after v1 = pure contact odometry lost 2-3 m over the run: running strides and
               the pit jump have flight phases):
               - velocity: IMU propagation v += dv (dv = integral of R a + g over the control step, from the 500 Hz IMU on
                 the robot / every physics step in sim2sim);
               - stance: a candidate contact point (7 sole spheres per foot, right palm) whose kinematic velocity agrees
                 with the IMU velocity (|v_leg - v| < gate) and that is near the MAPPED surface (floor, box top) is the
                 anchor; the pelvis follows it by forward kinematics, the velocity is pulled to the leg velocity, the
                 anchor height is snapped to the map surface at touchdown (no height drift);
               - flight: no such point -> IMU integration only.

  o = GVOdometry(export_dir, course_boxes)        # boxes: [(center[3], half[3])] of the measured course map
  o.reset(q, imu_quat, start_pos, start_yaw)      # at the takeover; start = (x, y, *) / yaw in the map frame
  every control step: pos, yaw = o.update(q, imu_quat, dv, dt)
q = joint angles in the policy joint order, imu_quat wxyz (pelvis IMU), dv = world-frame velocity increment of the IMU
over the step (accumulate R(quat_i) acc_i dt_i + g dt_i at the IMU rate).
"""
from __future__ import annotations

import json
import os
import re

import mujoco
import numpy as np

G_VEC = np.array([0.0, 0.0, -9.81])


def yaw_of(q):
    w, x, y, z = q
    return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def qz(a):
    return np.array([np.cos(a / 2), 0.0, 0.0, np.sin(a / 2)])


def qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def rot(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


class ImuDv:
    """accumulates the world-frame velocity increment between two control steps at the IMU rate"""

    def __init__(self):
        self.dv = np.zeros(3)

    def add(self, imu_quat, acc_body, dt):
        self.dv += (rot(np.asarray(imu_quat, float) / np.linalg.norm(imu_quat)) @ np.asarray(acc_body, float) + G_VEC) * dt

    def take(self):
        v, self.dv = self.dv, np.zeros(3)
        return v


class ExtOdom:
    """external odometry (position + yaw in its own frame) -> course frame"""

    def reset(self, src_pos, src_yaw, start_pos, start_yaw):
        self.p0, self.y0 = np.asarray(src_pos, float).copy(), float(src_yaw)
        self.s0, self.sy0 = np.asarray(start_pos, float).copy(), float(start_yaw)
        return self.s0.copy(), self.sy0

    def update(self, src_pos, src_yaw):
        d = np.asarray(src_pos, float) - self.p0
        a = self.sy0 - self.y0
        c, s = np.cos(a), np.sin(a)
        p = self.s0 + np.array([c * d[0] - s * d[1], s * d[0] + c * d[1], d[2]])
        return p, self.sy0 + (float(src_yaw) - self.y0)


class GVOdometry:
    """v3: contact from the joint torques (wrench at the foot / hand by the limb Jacobian, F = -J^-T tau), so the
    stance decision does not depend on the velocity estimate (v2 with a velocity gate never recovered once it had
    declared a flight with a wrong velocity)."""
    LIMBS = (("left_ankle_roll_link", r"left_(hip|knee|ankle)_.*", r"robot/left_foot[1-7]_collision"),
             ("right_ankle_roll_link", r"right_(hip|knee|ankle)_.*", r"robot/right_foot[1-7]_collision"),
             ("right_wrist_yaw_link", r"right_(shoulder|elbow|wrist)_.*", r"robot/right_hand_collision"))

    def __init__(self, export_dir, boxes, f_on=(180.0, 180.0, 60.0), f_off=(60.0, 60.0, 30.0), k_leg=(0.05, 0.05), clr_max=0.15,
                 snap_max=0.4, imu_offset=(0.04525, 0.0, -0.08339)):
        meta = json.load(open(os.path.join(export_dir, "policy_meta.json")))
        self.m = mujoco.MjModel.from_binary_path(os.path.join(export_dir, "scene.mjb"))
        self.d = mujoco.MjData(self.m)
        M = self.m
        jn = meta["joint_names"]
        jid = [mujoco.mj_name2id(M, mujoco.mjtObj.mjOBJ_JOINT, "robot/" + j) for j in jn]
        self.qadr = np.array([M.jnt_qposadr[j] for j in jid])
        nm = lambda i: mujoco.mj_id2name(M, mujoco.mjtObj.mjOBJ_GEOM, i) or ""  # noqa: E731
        self.limb = []
        for body, jre, gre in self.LIMBS:
            js = [i for i, j in enumerate(jn) if re.fullmatch(jre, j)]
            self.limb.append(dict(body=mujoco.mj_name2id(M, mujoco.mjtObj.mjOBJ_BODY, "robot/" + body), j=np.array(js),
                                  dof=np.array([M.jnt_dofadr[jid[i]] for i in js]),
                                  geoms=[g for g in range(M.ngeom) if re.fullmatch(gre, nm(g))]))
        self.pts = [g for L in self.limb for g in L["geoms"]]
        self.pt_limb = np.array([k for k, L in enumerate(self.limb) for _ in L["geoms"]])
        self.rad = np.array([M.geom_size[i][0] for i in self.pts])
        self.boxes = [(np.asarray(c, float), np.asarray(h, float)) for c, h in boxes]
        self.f_on, self.f_off, self.k_leg, self.snap_max = np.array(f_on), np.array(f_off), None, snap_max
        kl = np.atleast_1d(np.asarray(k_leg, float))       # gain of the leg velocity (xy, z): IMU carries z better
        self.k_leg = np.array([kl[0], kl[0], kl[-1]])
        self.clr_max = clr_max
        self.r_imu = np.asarray(imu_offset, float)          # pelvis origin -> IMU, pelvis frame (G1 imu_in_pelvis)
        self.jp, self.jr = np.zeros((3, M.nv)), np.zeros((3, M.nv))

    def surface(self, xy):
        """mapped surface height under each xy (floor 0)"""
        h = np.zeros(len(xy))
        for c, hf in self.boxes:
            inside = (np.abs(xy[:, 0] - c[0]) <= hf[0]) & (np.abs(xy[:, 1] - c[1]) <= hf[1])
            h = np.where(inside, np.maximum(h, c[2] + hf[2]), h)
        return h

    def _kin(self, q, quat, tau=None):
        """lowest point of every candidate geom relative to the pelvis (world axes); vertical contact force per limb"""
        d = self.d
        d.qpos[0:3] = 0.0
        d.qpos[3:7] = quat
        d.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.m, d)
        p = np.array([d.geom_xpos[i] for i in self.pts])
        p[:, 2] -= self.rad
        fz = np.zeros(len(self.limb))
        if tau is not None:
            mujoco.mj_comPos(self.m, d)
            for k, L in enumerate(self.limb):
                mujoco.mj_jacBody(self.m, d, self.jp, self.jr, L["body"])
                J = np.vstack([self.jp[:, L["dof"]], self.jr[:, L["dof"]]])          # 6 x n
                w = np.linalg.lstsq(J.T, -np.asarray(tau, float)[L["j"]], rcond=None)[0]
                fz[k] = w[2]
        return p, fz

    def _att(self, imu_quat):
        return qmul(qz(self.yaw0 - self.imu_yaw0), imu_quat)

    def _anchor(self, rel, i, snap):
        self.ai = int(i)
        a = self.pos + rel[i]
        if snap:
            s = self.surface(a[None, :2])[0]
            if abs(a[2] - s) < self.snap_max:
                a[2] = s
        self.anchor = a

    def _lowest(self, rel, limb, pos):
        idx = np.where(self.pt_limb == limb)[0]
        w = pos[None] + rel[idx]
        return int(idx[np.argmin(w[:, 2] - self.surface(w[:, :2]))])

    def reset(self, q, imu_quat, start_pos, start_yaw):
        imu_quat = np.asarray(imu_quat, float) / np.linalg.norm(imu_quat)
        self.yaw0, self.imu_yaw0 = float(start_yaw), yaw_of(imu_quat)
        self.quat = self._att(imu_quat)
        rel, _ = self._kin(np.asarray(q, float), self.quat)
        self.pos = np.asarray(start_pos, float).copy()
        i = int(np.argmin(rel[:, 2]))
        self.pos[2] = self.surface(self.pos[None, :2])[0] - rel[i, 2]       # pelvis height from the stance foot
        self._anchor(rel, i, snap=True)
        self.contact = np.array([True, True, False])
        self.vel, self.lever, self.rel_prev = np.zeros(3), np.zeros(3), rel
        self.flight, self.n_flight, self.n_flight_steps = False, 0, 0
        self.fz = np.zeros(3)
        return self.pos.copy(), self.yaw0

    def update(self, q, imu_quat, dv, dt, gyro=None, tau=None):
        imu_quat = np.asarray(imu_quat, float) / np.linalg.norm(imu_quat)
        self.quat = self._att(imu_quat)
        dv = np.asarray(dv, float)                       # IMU yaw drift ignored (seconds): same yaw offset for dv
        a = self.yaw0 - self.imu_yaw0
        c, s = np.cos(a), np.sin(a)
        dv = np.array([c * dv[0] - s * dv[1], s * dv[0] + c * dv[1], dv[2]])
        if gyro is not None:                             # IMU lever arm: v_pelvis = v_imu - w x (R r)
            R = rot(self.quat)
            lever = np.cross(R @ np.asarray(gyro, float), R @ self.r_imu)
            dv = dv - (lever - self.lever)
            self.lever = lever
        rel, fz = self._kin(np.asarray(q, float), self.quat, tau)
        self.fz = fz
        v_leg = -(rel - self.rel_prev) / dt              # pelvis velocity if point i were fixed
        v_pred = self.vel + dv
        al = self.pt_limb[self.ai]
        # a limb can only touch down near the mapped surface (swing-leg inertia gives spurious forces in the air)
        p_ref = self.pos + (self.vel + v_pred) * 0.5 * dt if self.flight else self.anchor - rel[self.ai]
        w = p_ref[None] + rel
        clr = w[:, 2] - self.surface(w[:, :2])
        near = np.array([clr[self.pt_limb == k].min() < self.clr_max for k in range(len(self.limb))])
        new = (~self.contact) & (fz > self.f_on) & near
        self.contact = np.where(self.contact, fz > self.f_off, new)
        if self.contact.any():
            if self.flight or not self.contact[al]:      # touchdown after a flight / the anchored limb lifted off
                L = int(np.argmax(np.where(self.contact, fz, -np.inf)))
                p_ref = self.pos + (self.vel + v_pred) * 0.5 * dt if self.flight else self.anchor - rel[self.ai]
                self.pos = p_ref
                self._anchor(rel, self._lowest(rel, L, p_ref), snap=self.flight or bool(new[L]) or L < 2)
                self.flight = False
            else:                                        # rolling over the sole: the pivot moves, no jump
                j = self._lowest(rel, al, self.anchor - rel[self.ai])
                if j != self.ai:
                    w = self.anchor - rel[self.ai] + rel
                    if w[j, 2] < w[self.ai, 2] - 0.003:
                        self.pos = self.anchor - rel[self.ai]
                        self._anchor(rel, j, snap=False)
            self.pos = self.anchor - rel[self.ai]
            self.vel = v_pred + self.k_leg * (v_leg[self.ai] - v_pred)
        else:                                            # flight: IMU only
            if not self.flight:
                self.n_flight += 1
            self.flight = True
            self.n_flight_steps += 1
            self.pos = self.pos + (self.vel + v_pred) * 0.5 * dt
            self.vel = v_pred
        self.rel_prev = rel
        return self.pos.copy(), yaw_of(self.quat)
