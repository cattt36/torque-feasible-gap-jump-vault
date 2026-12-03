"""Check of the deployment package in plain MuJoCo: the robot-side code path end to end.

  python gv_pkg_check.py <model dir> [--trials 10] [--jitter 0.05] [--latency 0.02]

For the configurations of the real experiment on the recommended site (mat 1.15 m, start -> mat 2.17 m, mat far edge ->
box face 5.44 m, box y +0.45 m): gv_session plan (course typed in = what the LiDAR should measure) -> router decision
-> Runner (GVPolicy + own odometry, pose_source gv) on a MuJoCo plant with the props placed with +-jitter, PD at the
physics rate through Runner.torque (clipped), sensor latency U(0, latency) on the proprioception.  Prints the decision
and the success per configuration, the max torque / limit and the odometry error at the box.
"""
import argparse
import json
import os
import sys
import types

import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gv_session as GS  # noqa: E402
from gv_deploy import GVState  # noqa: E402
from gv_deploy_check import Plant  # noqa: E402
from gv_odom import rot  # noqa: E402

SITE = dict(near=2.166, pit=1.15, gap=5.444, y_box=0.45)
CONFIGS = [("C1", 0.61, "jump", "jump"), ("C2", 0.61, "vault", "vault"), ("C3", 0.81, "vault", "vault"),
           ("C4", 0.81, "jump", "vault (override)"), ("C4s", 0.81, "jump", "refuse (strict)")]


def place(P, cmap):
    d, M = P.d, P.M
    mats = [p for p in P.parts if p.startswith("mat")]
    box = "block" if "block" in P.parts else [p for p in P.parts if not p.startswith("mat")][0]
    for p_, mk in zip(P.parts, P.mocap_of):
        d.mocap_pos[mk], d.mocap_quat[mk] = [0, 0, -10], [1, 0, 0, 0]
    for b in cmap["boxes"]:
        c, h = np.array(b["center"]), np.array(b["half"])
        if b["mat"]:   # tiles of 0.4 m spread over the mat length (as the training scenes)
            n = len(mats)
            for i, p_ in enumerate(mats):
                x = c[0] - h[0] + 0.2 + i * (2 * h[0] - 0.4) / max(n - 1, 1)
                d.mocap_pos[P.mocap_of[P.parts.index(p_)]] = [x, c[1], 0.025]
        else:          # the scene box has half height 0.5: centre so that the top is at the course height
            d.mocap_pos[P.mocap_of[P.parts.index(box)]] = [c[0], c[1], 2 * h[2] - 0.5]
    return box


def run_one(P, r, cmap_true, rng, latency, pose="gv"):
    d = P.d
    mujoco.mj_resetData(P.M, d)
    place(P, cmap_true)
    d.qpos[0:3], d.qpos[3:7] = [0.0, 0.0, 0.8], [1, 0, 0, 0]
    d.qpos[P.qadr] = r.q0
    mujoco.mj_forward(P.M, d)
    foot = min(d.xpos[b][2] for b in range(P.M.nbody) if "ankle_roll" in (mujoco.mj_id2name(P.M, mujoco.mjtObj.mjOBJ_BODY, b) or ""))
    d.qpos[2] -= foot - 0.035
    mujoco.mj_forward(P.M, d)
    P.imu.take()
    P.tau[:] = 0
    s0 = P.state()
    s0.ext_pos, s0.ext_yaw = d.qpos[0:3].copy(), 0.0
    r.start(s0)
    lag = int(round(rng.uniform(0, latency) / r.pol.cdt))
    past = []
    obs_x = [b["center"][0] for b in cmap_true["boxes"] if not b["mat"]][0]
    why, tmax, xerr = "", 0.0, 0.0
    for _ in range(r.pol.H + len(r.z) + 50):
        past.append(P.state())
        s = past[max(0, len(past) - 1 - lag)]
        s = GVState(gyro=s.gyro, quat=s.quat, q=s.q, dq=s.dq, tau=s.tau, imu_dv=past[-1].imu_dv,
                    ext_pos=d.qpos[0:3].copy(), ext_yaw=float(np.arctan2(2 * (d.qpos[3] * d.qpos[6] + d.qpos[4] * d.qpos[5]), 1 - 2 * (d.qpos[5] ** 2 + d.qpos[6] ** 2))))
        out = r.step(s)
        if out["stop"]:
            why = "stop: " + out["stop"]
            break
        for _k in range(P.dec):          # PD at the physics rate on the latest target, clipped
            P.tau = r.torque(d.qpos[P.qadr], d.qvel[P.vadr])
            d.ctrl[:] = P.tau[P.act_j]
            mujoco.mj_step(P.M, d)
            P.imu.add(d.qpos[3:7], d.sensordata[P.acc], P.dt)
        tmax = max(tmax, float(np.max(np.abs(P.tau) / r.eff)))
        if abs(d.qpos[0] - obs_x) < 0.5:
            xerr = max(xerr, abs(out["pose"][0] - d.qpos[0]))
        if d.qpos[2] < 0.35 or rot(d.qpos[3:7])[2, 2] < 0.5:
            why = "fall"
            break
        if P.mat_contact():
            why = "mat touch"
            break
    if not why and d.qpos[0] < obs_x + 0.3:
        why = "not past the box"
    return why, tmax, xerr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--trials", type=int, default=10)
    ap.add_argument("--jitter", type=float, default=0.05)
    ap.add_argument("--latency", type=float, default=0.02)
    ap.add_argument("--pose", default="gv", choices=("gv", "ext"), help="ext = true pose as external odometry")
    ap.add_argument("--configs", default="")
    a = ap.parse_args()
    P = Plant(a.model)
    rng = np.random.default_rng(0)
    for cid, h, pref, expect in CONFIGS:
        if a.configs and cid not in a.configs.split(","):
            continue
        c = dict(pit=SITE["pit"], h=h, near=SITE["near"], obs=SITE["near"] + SITE["pit"] + SITE["gap"] + GS.THICK / 2)
        args = types.SimpleNamespace(site="", bag="", frames=0, course=f"{c['pit']},{c['h']},{c['near']},{c['obs']}",
                                     y_box=SITE["y_box"], yaw_deg=0.0, pref=pref, strict=cid.endswith("s"),
                                     out=f"/tmp/plan_{cid}.json")
        print(f"===== {cid}: box {h} m, instruction '{pref}'{' (strict)' if args.strict else ''}, expected {expect}")
        GS.plan(args)
        p = json.load(open(args.out))
        if not p["go"]:
            continue
        r = GS.Runner(a.model, p, pose_source=a.pose)
        ok, tm, xe = [], [], []
        for k in range(a.trials):
            j = rng.uniform(-1, 1, 3) * a.jitter        # real placement error of mat x, box x, box y (the plan keeps the nominal)
            cm = json.loads(json.dumps(p["course_map"]))
            cm["boxes"][0]["center"][0] += j[0]
            cm["boxes"][1]["center"][0] += j[1]
            cm["boxes"][1]["center"][1] += j[2]
            why, tmax, xerr = run_one(P, r, cm, rng, a.latency, a.pose)
            ok.append(not why)
            tm.append(tmax)
            xe.append(xerr)
            print(f"   #{k}: {'success' if not why else why}   max torque/limit {tmax:.2f}   odometry |x err| at the box {xerr:.3f} m", flush=True)
        print(f"   {cid}: success {np.mean(ok) * 100:.0f} % ({sum(ok)}/{len(ok)}), max torque/limit {max(tm):.2f}, "
              f"mean odometry x err at the box {np.mean(xe):.3f} m")


if __name__ == "__main__":
    main()
