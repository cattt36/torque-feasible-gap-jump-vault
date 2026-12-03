"""Check of the robot runtime gv_deploy.py in the deploy venv (mujoco + onnxruntime, no torch).

  python gv_deploy_check.py parity <export>       observation of the runtime vs the training env trace, onnx vs torch action
  python gv_deploy_check.py closed <export> --scene <scene dir> --zdir <z dir> [--courses 5] [--trials 2]
         closed loop in plain MuJoCo: runtime + own odometry (pose_source gv), PD at the physics rate through
         GVPolicy.pd_torque, IMU dv at the physics rate, tau_est = applied torque; success as sim2sim_gv.
"""
import argparse
import json
import os
import sys

import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from gv_deploy import GVPolicy, GVState  # noqa: E402
from gv_odom import ImuDv, rot, yaw_of  # noqa: E402


class Plant:
    def __init__(self, ex):
        self.meta = m = json.load(open(os.path.join(ex, "policy_meta.json")))
        self.M = M = mujoco.MjModel.from_binary_path(os.path.join(ex, "scene.mjb"))
        self.d = mujoco.MjData(M)
        jid = [mujoco.mj_name2id(M, mujoco.mjtObj.mjOBJ_JOINT, "robot/" + j) for j in m["joint_names"]]
        self.qadr = np.array([M.jnt_qposadr[j] for j in jid])
        self.vadr = np.array([M.jnt_dofadr[j] for j in jid])
        self.act_j = np.array([m["joint_names"].index(j) for j in m["actuator_joint"]])
        eff = np.array(m["effort_limit"])
        M.actuator_gaintype[:] = mujoco.mjtGain.mjGAIN_FIXED
        M.actuator_biastype[:] = mujoco.mjtBias.mjBIAS_NONE
        M.actuator_gainprm[:] = 0
        M.actuator_gainprm[:, 0] = 1.0
        M.actuator_biasprm[:] = 0
        M.actuator_ctrllimited[:] = 1
        M.actuator_ctrlrange[:, 0], M.actuator_ctrlrange[:, 1] = -eff[self.act_j], eff[self.act_j]
        sid = lambda n: mujoco.mj_name2id(M, mujoco.mjtObj.mjOBJ_SENSOR, n)  # noqa: E731
        self.gyro = slice(M.sensor_adr[sid("robot/imu_ang_vel")], M.sensor_adr[sid("robot/imu_ang_vel")] + 3)
        self.acc = slice(M.sensor_adr[sid("robot/imu_lin_acc")], M.sensor_adr[sid("robot/imu_lin_acc")] + 3)
        parts = m["scan"]["parts"]
        self.mocap_of = [m["mocap"][f"bridge_{p}/mocap_base"] for p in parts]
        self.parts = parts
        mats = [b for b in range(M.nbody) if (mujoco.mj_id2name(M, mujoco.mjtObj.mjOBJ_BODY, b) or "").startswith("bridge_mat")]
        self.mat_geoms = set(g for g in range(M.ngeom) if M.geom_bodyid[g] in mats)
        rob = [b for b in range(M.nbody) if (mujoco.mj_id2name(M, mujoco.mjtObj.mjOBJ_BODY, b) or "").startswith("robot/")]
        self.robot_geoms = set(g for g in range(M.ngeom) if M.geom_bodyid[g] in rob)
        self.dt, self.dec = m["sim"]["timestep"], m["sim"]["decimation"]
        self.tau = np.zeros(len(eff))
        self.imu = ImuDv()

    def state(self):
        d = self.d
        return GVState(gyro=d.sensordata[self.gyro].copy(), quat=d.qpos[3:7].copy(), q=d.qpos[self.qadr].copy(),
                       dq=d.qvel[self.vadr].copy(), tau=self.tau.copy(), imu_dv=self.imu.take())

    def step(self, pol, q_target):
        d = self.d
        for _ in range(self.dec):
            self.tau = pol.pd_torque(q_target, d.qpos[self.qadr], d.qvel[self.vadr])
            d.ctrl[:] = self.tau[self.act_j]
            mujoco.mj_step(self.M, d)
            self.imu.add(d.qpos[3:7], d.sensordata[self.acc], self.dt)

    def mat_contact(self):
        d = self.d
        for i in range(d.ncon):
            g1, g2 = d.contact[i].geom1, d.contact[i].geom2
            if (g1 in self.mat_geoms and g2 in self.robot_geoms) or (g2 in self.mat_geoms and g1 in self.robot_geoms):
                return True
        return False


def course_from_bridge(bj, origin_xy):
    """course map in the course frame (origin = pelvis start xy) from the scene's bridge json"""
    boxes = []
    for n, v in bj["parts"].items():
        c = np.array(v["center"], float)
        if c[2] < -5:
            continue
        c[:2] -= origin_xy
        boxes.append(dict(center=c.tolist(), half=list(v["half"]), mat=n.startswith("mat")))
    return dict(boxes=boxes, infl=0.10)


def parity(a):
    pol = GVPolicy(a.export)
    t = np.load(os.path.join(a.export, "trace.npz"))
    m = pol.meta
    P = Plant(a.export)
    for e, clip in enumerate(m["trace_clips"]):
        z = np.load(os.path.join(m["latent_dir"], f"{clip}_z.npy"))
        n = int(np.argmax(t["done"][:, e])) if t["done"][:, e].any() else len(t["done"])
        n = min(n, 400)
        o_e = t["env_origins"][e]
        bj = json.load(open(os.path.join(m["motion_dir"], f"{clip}_bridge.json")))
        # course frame = world here (true pose, no margin) so that the runtime scan equals the training scan
        pol.boxes = [(np.array(v["center"], float), np.array(v["half"], float), k.startswith("mat"))
                     for k, v in bj["parts"].items() if v["center"][2] > -5]
        pol.infl, pol.z, pol.hist = 0.0, z.astype(np.float32), {}
        err_o, err_a = [], []
        for s in range(n):
            qp = t["qpos"][s, e].copy()
            qp[0:3] -= o_e
            pol.last = (t["action"][s - 1, e] if s > 0 else np.zeros(m["act_dim"])).astype(np.float32)
            pol.pos, pol.yaw = qp[0:3], yaw_of(qp[3:7])
            st = GVState(gyro=t["sensordata"][s, e][P.gyro], quat=qp[3:7], q=qp[P.qadr], dq=t["qvel"][s, e][P.vadr],
                         tau=np.zeros(29), imu_dv=np.zeros(3))
            o = pol.observe(st, int(t["frame"][s, e]))
            err_o.append(np.abs(o - t["obs"][s, e]).max())
            ac = pol.sess.run(None, {"obs": t["obs"][s, e][None].astype(np.float32)})[0][0]
            err_a.append(np.abs(ac - t["action"][s, e]).max())
        print(f"{clip}: {n} steps, max |obs runtime - training env| {max(err_o):.2e}, max |onnx - torch action| {max(err_a):.2e}")


def closed(a):
    pol = GVPolicy(a.export)
    P = Plant(a.export)
    clips = sorted(f[:-11] for f in os.listdir(a.scene) if f.endswith("_motion.npz"))[:a.courses]
    ok = []
    for clip in clips:
        z = np.load(os.path.join(a.zdir, f"{clip}_z.npy"))
        bj = json.load(open(os.path.join(a.scene, f"{clip}_bridge.json")))
        r = np.load(os.path.join(a.scene, f"{clip}_motion.npz"))
        obst_x = [v["center"][0] for n, v in bj["parts"].items() if not n.startswith("mat") and v["center"][2] > -5][0]
        for k in range(a.trials):
            d = P.d
            mujoco.mj_resetData(P.M, d)
            for p_, mk in zip(P.parts, P.mocap_of):
                d.mocap_pos[mk] = bj["parts"][p_]["center"] if p_ in bj["parts"] else [0, 0, -10]
                d.mocap_quat[mk] = [1, 0, 0, 0]
            d.qpos[0:3], d.qpos[3:7] = r["body_pos_w"][0, 0], r["body_quat_w"][0, 0]
            d.qpos[P.qadr] = r["joint_pos"][0]
            mujoco.mj_forward(P.M, d)
            o_xy = d.qpos[0:2].copy()
            P.imu.take()
            P.tau[:] = 0
            pol.reset(course_from_bridge(bj, o_xy), z, P.state(), pose_source="gv")
            why, tmax, perr = "", 0.0, 0.0
            for _ in range(pol.H + len(z) + 50):
                out = pol.step(P.state())
                if out["stop"]:
                    why = "stop: " + out["stop"]
                    break
                P.step(pol, out["q_target"])
                tmax = max(tmax, float(np.max(np.abs(P.tau) / pol.eff)))
                perr = max(perr, abs(out["pose"][0] + o_xy[0] - d.qpos[0]))
                up = rot(d.qpos[3:7])[2, 2]
                if d.qpos[2] < 0.35 or up < 0.5:
                    why = "fall"
                    break
                if P.mat_contact():
                    why = "mat"
                    break
            if not why and d.qpos[0] < obst_x + 0.3:
                why = "not past the obstacle"
            ok.append(not why)
            print(f"{clip} #{k}: {'success' if not why else why}  max torque/limit {tmax:.2f}  max |x err| {perr:.3f}",
                  flush=True)
            if a.log:
                pol.save_log(os.path.join(a.log, f"log_{clip[-5:]}_{k}.npz"))
    print(f"runtime closed loop: success {np.mean(ok) * 100:.0f}% of {len(ok)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("parity", "closed"))
    ap.add_argument("export")
    ap.add_argument("--scene", default="")
    ap.add_argument("--zdir", default="")
    ap.add_argument("--courses", type=int, default=5)
    ap.add_argument("--trials", type=int, default=2)
    ap.add_argument("--log", default="")
    a = ap.parse_args()
    (parity if a.cmd == "parity" else closed)(a)


if __name__ == "__main__":
    main()
