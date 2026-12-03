"""Sim2sim for GapJumpVault: an exported student (tkfq/export_gv.py) in plain CPU MuJoCo.

  python sim2sim_gv.py parity <export dir>
  python sim2sim_gv.py run <export dir> --scene <scene dir> --zdir <z dir> --clips a,b [--trials 1] [--pd explicit|builtin]
                       [--latency 0,0.02] [--scan-lag 0.02,0.04] [--scan-err 0.05,0.05,0.02] [--infl 0.0]
                       [--hold 0.5] [--seed 0] [--out runs.npz]

Differences from training (MuJoCo-Warp on the GPU): CPU MuJoCo; with --pd explicit (default, as the project-1
sim2sim) the joint PD torque tau = kp (q* - q) - kd dq, clipped to the effort limit, is computed by the controller at
every physics step instead of MuJoCo position actuators; the observation is built here from the MuJoCo state.
Observation (export meta obs_layout): IMU gyro, projected gravity, joint pos - default, joint vel, last action (each
with history), heading (sin / cos pelvis yaw), z_skill at clock + {0, 10, 25, 40}, height scan of the course map
(boxes of the course; optional margin, map error and pose lag as in hnu_tasks/gapvault_distill.py).
Start: standing still in the frame-0 pose, reference clock held --hold s (as on the robot).  Sensor latency
(--latency t_min,t_max): one lag per run, the proprioceptive terms are read from the state that long ago.
Success (as eval_phys): no fall (pelvis z > 0.35 m, |tilt| < 60 deg), no contact with the mat, at the end of the clip
standing past the obstacle (pelvis x > obstacle centre + 0.3 m).
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import mujoco
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))


def qrot_inv(q, v):
    w, x, y, z = q
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                  [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                  [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
    return R.T @ v


def yaw_of(q):
    w, x, y, z = q
    return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


class Sim:
    def __init__(self, ex, pd="explicit", timestep=None):
        self.ex = ex
        self.meta = m = json.load(open(os.path.join(ex, "policy_meta.json")))
        self.model = mujoco.MjModel.from_binary_path(os.path.join(ex, "scene.mjb"))
        self.data = mujoco.MjData(self.model)
        M = self.model
        jid = [mujoco.mj_name2id(M, mujoco.mjtObj.mjOBJ_JOINT, "robot/" + j) for j in m["joint_names"]]
        self.qadr = np.array([M.jnt_qposadr[j] for j in jid])
        self.vadr = np.array([M.jnt_dofadr[j] for j in jid])
        self.act_j = np.array([m["joint_names"].index(j) for j in m["actuator_joint"]])   # actuator -> policy joint
        self.kp, self.kd, self.eff = (np.array(m[k]) for k in ("kp", "kd", "effort_limit"))
        self.default_q, self.scale, self.offset = (np.array(m[k]) for k in ("default_joint_pos", "action_scale", "action_offset"))
        s = mujoco.mj_name2id(M, mujoco.mjtObj.mjOBJ_SENSOR, "robot/imu_ang_vel")
        self.gyro = slice(M.sensor_adr[s], M.sensor_adr[s] + 3)
        self.pd = pd
        if pd == "explicit":                     # actuators -> torque motors, the PD runs in the controller
            M.actuator_gaintype[:] = mujoco.mjtGain.mjGAIN_FIXED
            M.actuator_biastype[:] = mujoco.mjtBias.mjBIAS_NONE
            M.actuator_gainprm[:] = 0
            M.actuator_gainprm[:, 0] = 1.0
            M.actuator_biasprm[:] = 0
            M.actuator_ctrllimited[:] = 1
            M.actuator_ctrlrange[:, 0], M.actuator_ctrlrange[:, 1] = -self.eff[self.act_j], self.eff[self.act_j]
        self.dt, self.dec = m["sim"]["timestep"], m["sim"]["decimation"]
        if timestep:                               # finer physics, same 20 ms control step
            self.dec = int(round(self.dt * self.dec / timestep))
            self.dt = M.opt.timestep = timestep
        s = mujoco.mj_name2id(M, mujoco.mjtObj.mjOBJ_SENSOR, "robot/imu_lin_acc")
        self.acc = slice(M.sensor_adr[s], M.sensor_adr[s] + 3)
        self.nominal = dict(mass=M.body_mass.copy(), inertia=M.body_inertia.copy(), friction=M.geom_friction.copy())
        gn = [mujoco.mj_id2name(M, mujoco.mjtObj.mjOBJ_GEOM, i) or "" for i in range(M.ngeom)]
        self._feet_g = np.array([i for i, s in enumerate(gn) if "_foot" in s and s.endswith("_collision")], dtype=int)
        # every other geom (world + the rest of the robot: hand-box contacts take the max of the two, priority 0)
        self._world_g = np.setdiff1d(np.arange(M.ngeom), self._feet_g)
        # hands + the world geoms only (the other robot geoms keep 1.0, so their contacts with the box keep the max 1.0)
        self._hands_w = np.array([i for i, s in enumerate(gn) if "hand" in s or not s.startswith("robot/")], dtype=int)
        self.imu, self.imu_err = None, None
        self.gain = dict(kp=1.0, kd=1.0, eff=1.0)
        sc = m["scan"]
        gx, gy = np.meshgrid(np.array(sc["x"]), np.array(sc["y"]), indexing="ij")
        self.gx, self.gy = gx.reshape(-1), gy.reshape(-1)
        self.half = np.array(sc["half"])
        self.is_mat = np.array(sc["is_mat"], bool)
        self.parts = sc["parts"]
        self.mocap_of = [m["mocap"][f"bridge_{p}/mocap_base"] for p in self.parts]
        mats = [b for b in range(M.nbody) if (mujoco.mj_id2name(M, mujoco.mjtObj.mjOBJ_BODY, b) or "").startswith("bridge_mat")]
        self.mat_geoms = set(g for g in range(M.ngeom) if M.geom_bodyid[g] in mats)
        rob = [b for b in range(M.nbody) if (mujoco.mj_id2name(M, mujoco.mjtObj.mjOBJ_BODY, b) or "").startswith("robot/")]
        self.robot_geoms = set(g for g in range(M.ngeom) if M.geom_bodyid[g] in rob)
        ck = torch.load(m["student"], map_location="cpu", weights_only=False)
        from distill_train import student_from_ckpt
        self.pol = student_from_ckpt(ck, m["act_dim"], "cpu")
        self.layout = m["obs_layout"]

    # ------------------------------------------------------------------ course / start
    def set_course(self, bridge_json):
        b = json.load(open(bridge_json))
        for p, k in zip(self.parts, self.mocap_of):
            if p in b["parts"]:
                self.data.mocap_pos[k] = b["parts"][p]["center"]
            else:
                self.data.mocap_pos[k] = [0.0, 0.0, -10.0]
            self.data.mocap_quat[k] = [1.0, 0.0, 0.0, 0.0]
        return b

    def set_start(self, motion_npz):
        r = np.load(motion_npz)
        d = self.data
        d.qpos[:] = 0
        d.qvel[:] = 0
        d.qpos[0:3] = r["body_pos_w"][0, 0]
        d.qpos[3:7] = r["body_quat_w"][0, 0]
        d.qpos[self.qadr] = r["joint_pos"][0]
        mujoco.mj_forward(self.model, d)

    # ------------------------------------------------------------------ observation
    def map_boxes(self, err=None, infl=0.0):
        """the course map as the robot knows it (same error model as scan())"""
        out = []
        for i, k in enumerate(self.mocap_of):
            c = np.array(self.data.mocap_pos[k], float)
            if c[2] < -5:
                continue
            h = self.half[i].copy()
            if infl and self.is_mat[i]:
                h[0] += infl
            if err is not None:
                c[0] += err[0] if self.is_mat[i] else err[1]
                if not self.is_mat[i]:
                    c[2] += err[2]
            out.append((c, h))
        return out

    def scan(self, pos, quat, err=None, lagxy=None, infl=0.0, yaw=None):
        yaw = yaw_of(quat) if yaw is None else yaw
        c, s = np.cos(yaw), np.sin(yaw)
        pxy = pos[:2] if lagxy is None else lagxy
        wx = pxy[0] + c * self.gx - s * self.gy
        wy = pxy[1] + s * self.gx + c * self.gy
        cen = np.array([self.data.mocap_pos[k] for k in self.mocap_of], float)
        half = self.half.copy()
        if infl:
            half[:, 0] += infl * self.is_mat
        dz = np.zeros(len(cen))
        if err is not None:
            cen[:, 0] += np.where(self.is_mat, err[0], err[1])
            dz = (~self.is_mat) * err[2]
        inside = (np.abs(wx[:, None] - cen[None, :, 0]) <= half[None, :, 0]) & \
                 (np.abs(wy[:, None] - cen[None, :, 1]) <= half[None, :, 1]) & (cen[None, :, 2] > -5.0)
        top = (cen[:, 2] + half[:, 2] + dz)[None, :]
        h = np.where(inside, top, 0.0).max(1)
        h = np.maximum(h, 0.0)
        return np.clip(h - pos[2], *self.meta["scan"]["clamp"])

    def terms(self, prop, frame, z, scan):
        """prop: dict of the proprioceptive values (possibly delayed)"""
        v = dict(prop)
        for off in self.meta["z_offsets"]:
            v[f"z_{off}"] = z[min(frame + off, len(z) - 1)]
        v["height_scan"] = scan
        return v

    def prop(self, last_action):
        d = self.data
        q = d.qpos[3:7].copy()
        return {"base_ang_vel": d.sensordata[self.gyro].copy(),
                "projected_gravity": qrot_inv(q, np.array([0.0, 0.0, -1.0])),
                "joint_pos": d.qpos[self.qadr] - self.default_q, "joint_vel": d.qvel[self.vadr].copy(),
                "actions": last_action.copy(), "heading": np.array([np.sin(yaw_of(q)), np.cos(yaw_of(q))])}

    def build(self, v, hist):
        parts = []
        for t in self.layout:
            x = np.asarray(v[t["name"]], float).reshape(-1)
            if t["history"] > 0:
                if t["name"] not in hist:
                    hist[t["name"]] = [x] * t["history"]
                hist[t["name"]] = hist[t["name"]][1:] + [x]
                x = np.concatenate(hist[t["name"]])
            parts.append(x)
        return np.concatenate(parts).astype(np.float32)

    def act(self, obs):
        with torch.no_grad():
            return self.pol(torch.from_numpy(obs)[None]).numpy()[0].astype(np.float64)

    # ------------------------------------------------------------------ physics
    def physics(self, target):
        d, M = self.data, self.model
        for _ in range(self.dec):
            if self.pd == "explicit":
                q, dq = d.qpos[self.qadr], d.qvel[self.vadr]
                g = self.gain
                lim = self.eff * min(g["eff"], 1.0)              # never above the real effort limit
                tau = np.clip(g["kp"] * self.kp * (target - q) - g["kd"] * self.kd * dq, -lim, lim)
                d.ctrl[:] = tau[self.act_j]
            else:
                d.ctrl[:] = target[self.act_j]
            mujoco.mj_step(M, d)
            if self.imu is not None:          # IMU at the physics rate -> world-frame velocity increment
                a_ = d.sensordata[self.acc]
                if self.imu_err is not None:      # accelerometer bias + white noise (sensor_noise)
                    a_ = a_ + self.imu_err[0] + self.imu_err[2].normal(0, self.imu_err[1], 3)
                self.imu.add(d.qpos[3:7], a_, self.dt)

    def mat_contact(self):
        d = self.data
        for i in range(d.ncon):
            g1, g2 = d.contact[i].geom1, d.contact[i].geom2
            if (g1 in self.mat_geoms and g2 in self.robot_geoms) or (g2 in self.mat_geoms and g1 in self.robot_geoms):
                return True
        return False

    def tau_now(self):
        """applied joint torque of the last physics step, policy joint order (robot: lowstate tau_est)"""
        tau = np.zeros(len(self.eff))
        tau[self.act_j] = self.data.ctrl if self.pd == "explicit" else self.data.actuator_force
        return tau

    def tau_meas(self, sn, rng):
        """torque as the robot measures it (lowstate tau_est): relative gain error per joint and run + noise"""
        t = self.tau_now()
        if not sn or not (sn.get("tau_rel") or sn.get("tau_abs")):
            return t
        if getattr(self, "_tau_gain_run", None) is not rng:
            self._tau_gain_run, self._tau_gain = rng, 1 + rng.uniform(-1, 1, len(t)) * sn.get("tau_rel", 0.0)
        return t * self._tau_gain + rng.normal(0, sn.get("tau_abs", 0.0), len(t))

    def tau_ratio(self):
        """applied joint torque / effort limit (policy joint order) of the last physics step"""
        if self.pd == "explicit":
            tau = np.zeros(len(self.eff))
            tau[self.act_j] = self.data.ctrl
        else:
            tau = np.zeros(len(self.eff))
            tau[self.act_j] = self.data.actuator_force
        return np.abs(tau) / self.eff

    # ------------------------------------------------------------------ one run
    def apply_dr(self, dr, rng):
        """dr: friction (lo, hi) scale, mass (lo, hi) scale per body, kp / kd / eff (lo, hi) scale; restored first"""
        M, n = self.model, self.nominal
        M.body_mass[:], M.body_inertia[:], M.geom_friction[:] = n["mass"], n["inertia"], n["friction"]
        self.gain = dict(kp=1.0, kd=1.0, eff=1.0)
        if not dr:
            return {}
        out = {}
        if "friction" in dr:
            f = rng.uniform(*dr["friction"])
            M.geom_friction[:, 0] = n["friction"][:, 0] * f
            out["friction"] = f
        for k, sel in (("fric_feet", self._feet_g), ("fric_world", self._world_g), ("fric_hands", self._hands_w)):   # diagnosis split
            if k in dr:
                f = rng.uniform(*dr[k])
                M.geom_friction[sel, 0] = n["friction"][sel, 0] * f
                out[k] = f
        if "mass" in dr:
            s = rng.uniform(*dr["mass"], size=M.nbody)
            M.body_mass[:] = n["mass"] * s
            M.body_inertia[:] = n["inertia"] * s[:, None]
            out["mass_total"] = float(M.body_mass.sum() / n["mass"].sum())
        for k in ("kp", "kd", "eff"):
            if k in dr:
                self.gain[k] = out[k] = float(rng.uniform(*dr[k]))
        return out

    def run(self, motion_npz, bridge_json, z, hold=0.5, latency=(0.0, 0.0), scan_lag=(0.0, 0.0), scan_err=None,
            infl=0.0, rng=None, extra=1.0, record=True, pose="true", odo_err=None, dr=None, push=None, q0_noise=0.0, odo_cfg=None,
            sensor_noise=None):
        """pose: "true" (simulator pose), "gv" (gv_odom.GVOdometry from encoders + IMU), "param" (true pose + odo_err:
        dict off=(dx, dy, dz) m, yaw deg, scale = relative error of the travelled x, walk = random walk m/sqrt(s),
        each drawn U(-v, v) per run).  push: dict t=(lo, hi) s after the hold, v=(vx, vy) max m/s, one kick per run.
        q0_noise: std of the start joint offsets (rad) from the clip frame-0 pose."""
        rng = rng or np.random.default_rng(0)
        b = self.set_course(bridge_json)
        self.set_start(motion_npz)
        drv = self.apply_dr(dr, rng)
        if q0_noise:
            self.data.qpos[self.qadr] += rng.normal(0, q0_noise, len(self.qadr))
            mujoco.mj_forward(self.model, self.data)
        T = len(z)
        cdt = self.dt * self.dec
        H = int(round(hold / cdt))
        lag_steps = int(round(rng.uniform(*latency) / cdt))
        slag = rng.uniform(*scan_lag)
        err = None if scan_err is None else rng.uniform(-1, 1, 3) * np.array(scan_err)
        obst = [v for n, v in b["parts"].items() if not n.startswith(("mat", "deck")) and v["center"][2] > -5]
        obst_x = float(obst[0]["center"][0])
        last = np.zeros(self.meta["act_dim"])
        hist, past = {}, []
        rec = dict(qpos=[], mocap_pos=np.array([self.data.mocap_pos[k] for k in range(self.model.nmocap)]), frame=[], tau=[],
                   est=[])
        d = self.data
        p0, y0 = d.qpos[0:3].copy(), yaw_of(d.qpos[3:7])
        pose, _, axes = pose.partition(":")     # "gv:xz" -> estimate only on these axes (others true), yaw true
        if pose in ("gv", "gv_shadow"):
            from gv_odom import GVOdometry
            ck_ = repr(sorted((odo_cfg or {}).items()))
            if getattr(self, "_odo_key", None) != ck_:
                self._odo, self._odo_key = GVOdometry(self.ex, [], **(odo_cfg or {})), ck_
            odo = self._odo
            odo.boxes = self.map_boxes(err, 0.0)
            odo.reset(d.qpos[self.qadr], d.qpos[3:7], np.r_[p0[:2], 0.0], y0)
            from gv_odom import ImuDv
            self.imu = ImuDv()
            sn = sensor_noise or {}
            self.imu_err = (rng.uniform(-1, 1, 3) * sn.get("acc_bias", 0.0), sn.get("acc_std", 0.0), rng) if sn else None
        else:
            self.imu = None
        oe = {}
        if pose == "param" and odo_err:
            oe = {k: rng.uniform(-1, 1, np.shape(v)) * np.asarray(v, float) for k, v in odo_err.items()}
        walk = np.zeros(3)
        kick = None
        if push:
            kick = (H + int(rng.uniform(*push["t"]) / cdt), rng.uniform(-1, 1, 2) * np.asarray(push["v"], float))
        fail, why = False, ""
        n_steps = H + T + int(extra / cdt)
        for k in range(n_steps):
            frame = max(0, k - H + 1)
            p = self.prop(last)
            pos, quat = d.qpos[0:3].copy(), d.qpos[3:7].copy()
            tp = np.r_[pos, yaw_of(quat)]
            yaw_e = None
            if pose in ("gv", "gv_shadow"):
                acc = self.imu.take()
                if k > 0:
                    pos, yaw_e = odo.update(d.qpos[self.qadr], quat, acc, cdt, d.sensordata[self.gyro], self.tau_meas(sensor_noise, rng))
                else:
                    pos, yaw_e = odo.pos.copy(), odo.yaw0
                if record:
                    rec.setdefault("acc", []).append(acc)
                    rec.setdefault("gyro", []).append(d.sensordata[self.gyro].copy())
                    rec.setdefault("taua", []).append(self.tau_now())
                    rec.setdefault("q", []).append(d.qpos.copy())
                if pose == "gv_shadow":                     # estimator runs alongside, the policy sees the truth
                    shadow = np.r_[pos, yaw_e]
                    pos, yaw_e = tp[:3].copy(), None
                elif axes:
                    m_ = np.array([c in axes for c in "xyz"])
                    pos = np.where(m_, pos, tp[:3])
                    yaw_e = None if "w" not in axes else yaw_e
            elif pose == "param" and oe:
                if "walk" in oe:
                    walk += rng.normal(0, 1, 3) * abs(float(oe["walk"])) * np.sqrt(cdt) * np.array([1, 1, 0.3])
                dx = pos - p0
                pos = pos + oe.get("off", 0.0) + walk + np.array([float(oe.get("scale", 0.0)) * dx[0], 0, 0])
                yaw_e = yaw_of(quat) + np.deg2rad(float(oe.get("yaw", 0.0)))
            if yaw_e is not None:
                p["heading"] = np.array([np.sin(yaw_e), np.cos(yaw_e)])
            past.append(p)
            pv = past[max(0, len(past) - 1 - lag_steps)]
            pv = dict(pv, actions=last.copy())
            lagxy = pos[:2] - d.qvel[0:2] * slag if slag > 0 else None
            obs = self.build(self.terms(pv, min(frame, T - 1), z, self.scan(pos, quat, err, lagxy, infl, yaw_e)), hist)
            a = self.act(obs)
            last = a
            if kick is not None and k == kick[0]:
                d.qvel[0:2] += kick[1]
            self.physics(self.offset + self.scale * a)
            if record:
                rec["qpos"].append(self.data.qpos.copy())
                rec["frame"].append(frame)
                rec["tau"].append(self.tau_ratio())
                e_ = shadow if pose == "gv_shadow" else np.r_[pos, yaw_of(quat) if yaw_e is None else yaw_e]
                rec["est"].append(np.r_[e_, tp])   # estimate | truth
            z_p = self.data.qpos[2]
            up = qrot_inv(self.data.qpos[3:7], np.array([0.0, 0.0, 1.0]))[2]
            if z_p < 0.35 or up < 0.5:
                fail, why = True, "fall"
                break
            if self.mat_contact():
                fail, why = True, "mat"
                break
        if not fail:
            px = self.data.qpos[0]
            if px < obst_x + 0.3:
                fail, why = True, "not past the obstacle"
        rec.update(success=not fail, why=why, steps=len(rec["qpos"]), hold_steps=H, lag_steps=lag_steps)
        rec["qpos"] = np.array(rec["qpos"])
        rec["tau"] = np.array(rec["tau"])
        rec["est"] = np.array(rec["est"])
        rec["dr"] = drv
        return rec


def parity(a):
    """Open loop: the trace's MuJoCo states -> our observation vs the training simulator's; closed loop: the same
    start, our controller and physics."""
    sim = Sim(a.export, pd="builtin")
    t = np.load(os.path.join(a.export, "trace.npz"))
    m = sim.meta
    for e, clip in enumerate(m["trace_clips"]):
        z = np.load(os.path.join(m["latent_dir"], f"{clip}_z.npy"))
        done = int(np.argmax(t["done"][:, e])) if t["done"][:, e].any() else len(t["done"])
        hist, errs = {}, []
        o_e = t["env_origins"][e]
        for s in range(min(done, 400)):
            d = sim.data
            d.qpos[:] = t["qpos"][s, e]
            d.qpos[0:3] -= o_e
            d.qvel[:] = t["qvel"][s, e]
            d.mocap_pos[:] = t["mocap_pos"][s, e] - o_e
            d.mocap_quat[:] = t["mocap_quat"][s, e]
            mujoco.mj_forward(sim.model, d)
            d.sensordata[:] = t["sensordata"][s, e]
            last = t["action"][s - 1, e] if s > 0 else np.zeros(m["act_dim"])
            p = sim.prop(last)
            pos, quat = d.qpos[0:3].copy(), d.qpos[3:7].copy()
            obs = sim.build(sim.terms(p, int(t["frame"][s, e]), z, sim.scan(pos, quat)), hist)
            errs.append(np.abs(obs - t["obs"][s, e]))
        E = np.array(errs)
        off = 0
        print(f"{clip}: open-loop observation error over {len(E)} steps (max |diff| per term)")
        for term in sim.layout:
            w = term["total"]
            print(f"   {term['name']:18s} {E[:, off:off + w].max():.2e}  (first step {E[0, off:off + w].max():.2e})")
            off += w
        act_err = []
        for s in range(min(done, 400)):
            act_err.append(np.abs(sim.act(t["obs"][s, e].astype(np.float32)) - t["action"][s, e]).max())
        print(f"   policy on the trace observation: max |action diff| {max(act_err):.2e}")
    # closed loop from the clip start
    for pd in ("builtin", "explicit"):
        s2 = Sim(a.export, pd=pd)
        for e, clip in enumerate(m["trace_clips"]):
            D = m["motion_dir"]
            z = np.load(os.path.join(m["latent_dir"], f"{clip}_z.npy"))
            r = s2.run(os.path.join(D, f"{clip}_motion.npz"), os.path.join(D, f"{clip}_bridge.json"), z, hold=m["hold_s"])
            q = r["qpos"]
            print(f"closed loop ({pd} PD) {clip}: success {r['success']} {r['why']}, steps {r['steps']}, final pelvis x "
                  f"{q[-1, 0]:.2f} z {q[-1, 2]:.2f}, max pelvis z {q[:, 2].max():.2f}, max torque ratio {r['tau'].max():.2f}")
            tq = t["qpos"][:, e]
            n = min(len(q), int(np.argmax(t["done"][:, e])))
            dx = np.abs(q[:n, 0] - (tq[:n, 0] - t["env_origins"][e][0]))
            print(f"   pelvis x vs training simulator over {n} steps: mean |diff| {dx.mean():.3f} m, max {dx.max():.3f} m")


def runs(a):
    sim = Sim(a.export, pd=a.pd)
    rng = np.random.default_rng(a.seed)
    lat = tuple(float(x) for x in a.latency.split(","))
    lag = tuple(float(x) for x in a.scan_lag.split(","))
    err = tuple(float(x) for x in a.scan_err.split(",")) if a.scan_err else None
    out, ok = {}, []
    for clip in a.clips.split(","):
        z = np.load(os.path.join(a.zdir, f"{clip}_z.npy"))
        for k in range(a.trials):
            r = sim.run(os.path.join(a.scene, f"{clip}_motion.npz"), os.path.join(a.scene, f"{clip}_bridge.json"), z,
                        hold=a.hold, latency=lat, scan_lag=lag, scan_err=err, infl=a.infl, rng=rng)
            ok.append(r["success"])
            print(f"{clip} #{k}: success {r['success']} {r['why']}  steps {r['steps']}  max torque ratio {r['tau'].max():.2f}  "
                  f"latency {r['lag_steps'] * 20} ms", flush=True)
            out[f"{clip}__{k}"] = r
    print(f"success {np.mean(ok) * 100:.1f}% of {len(ok)}")
    if a.out:
        np.savez_compressed(a.out, **{f"{n}__{f}": np.asarray(v) for n, r in out.items() for f, v in r.items()
                                      if f in ("qpos", "mocap_pos", "frame", "tau", "success", "hold_steps")})
        print("->", a.out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("parity", "run"))
    ap.add_argument("export")
    ap.add_argument("--scene", default="")
    ap.add_argument("--zdir", default="")
    ap.add_argument("--clips", default="")
    ap.add_argument("--trials", type=int, default=1)
    ap.add_argument("--pd", default="explicit", choices=("explicit", "builtin"))
    ap.add_argument("--latency", default="0,0")
    ap.add_argument("--scan-lag", default="0,0")
    ap.add_argument("--scan-err", default="")
    ap.add_argument("--infl", type=float, default=0.0)
    ap.add_argument("--hold", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    torch.set_num_threads(1)
    (parity if a.cmd == "parity" else runs)(a)


if __name__ == "__main__":
    main()
