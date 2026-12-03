"""GapJumpVault on the robot: one run = PLAN (LiDAR course measurement -> router) + RUN (student policy).

PLAN (laptop or robot PC, before every run, robot standing still at the start for >= 3 s while the LiDAR records):
  python gv_session.py plan --bag <ros2 bag dir or .db3 of /utlidar/cloud_livox_mid360> --pref jump|vault|either
                            [--strict] [--site site.json] [--out plan.json]
  python gv_session.py plan --course pit,h,near,obs [--yaw-deg 0] ...      (course typed in, e.g. from the tape)
  -> prints the measured course, the feasibility of both strategies and the decision (GO jump / GO vault / REFUSE),
     writes plan.json (course map, selected motion, z table, frame-0 joint pose, start heading).

RUN (inside the robot control program, see sdk2_g1_example.py):
  r = Runner(model_dir, "plan.json", pose_source="gv")
  q0 = r.q0                         # bring the robot to this standing pose first (stand controller), then hold still
  r.start(state)                    # takeover; state = gv_deploy.GVState
  every 20 ms:   out = r.step(state)            # out["stop"] != "" -> damping; out["done"] -> hand over
  every 2 ms:    tau = r.torque(q, dq)          # explicit PD on the latest target, |tau| <= effort limit ALWAYS
  r.save("log.npz")

Course frame: origin on the floor under the robot's pelvis at the start, x along the course (normal of the box front
face), y to the left.  Site calibration (site.json, sec. 4 of the README): LiDAR x offset to the pelvis, LiDAR yaw
offset, box-top over-read of the LiDAR.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
PKG = os.path.dirname(HERE)
LIB = os.path.join(PKG, "library")
THICK, WIDTH = 0.306, 1.40          # box as trained (thickness along the course, width)
MAT_W = 1.72                        # mat width (real tiles)
SITE_DEFAULT = dict(lidar_x=0.0, lidar_yaw_deg=0.0, top_bias=[[0.0, 0.0]], mat_dy=-0.30, infl=0.10)
NAME = {"S": "jump", "L": "vault"}


# ---------------------------------------------------------------------------------------------------- course
def course_params(m, site):
    """course_measure.measure() output -> router course (pit, h, near, obs) + lateral positions + start heading"""
    if not (m.get("mat") and m.get("box") and m.get("top")):
        raise RuntimeError(f"LiDAR: mat or box not found (mat {bool(m.get('mat'))}, box {bool(m.get('box'))}, "
                           f"top {bool(m.get('top'))}) -> check the props / record longer")
    dx = float(site["lidar_x"])
    near, far, face = m["mat"]["near"] + dx, m["mat"]["far"] + dx, m["box"]["x"] + dx
    raw = float(m["top"]["p95"])
    tb = np.array(site["top_bias"], float).reshape(-1, 2)          # rows (raw reading, over-read) from the calibration
    o = np.argsort(tb[:, 0])
    h = raw - float(np.interp(raw, tb[o, 0], tb[o, 1]))
    yaw = -np.radians(float(m["yaw"]) - float(site["lidar_yaw_deg"]))  # robot heading in the course frame
    return dict(pit=far - near, h=h, near=near, obs=face + THICK / 2, y_box=float(m["box"]["y"]),
                y_mat=float(m["box"]["y"]) + float(site["mat_dy"]), yaw=float(yaw), h_raw=raw)


def course_map(c, infl):
    """course params -> GVPolicy course (boxes in the course frame)"""
    mat = dict(center=[c["near"] + c["pit"] / 2, c["y_mat"], 0.025], half=[c["pit"] / 2, MAT_W / 2, 0.025], mat=True)
    box = dict(center=[c["obs"], c["y_box"], c["h"] / 2], half=[THICK / 2, WIDTH / 2, c["h"] / 2], mat=False)
    return dict(boxes=[mat, box], infl=float(infl))


def measure_bag(path, site, frames=None):
    import course_measure as cm
    import real_scan as rs
    dbs = [path] if path.endswith(".db3") else sorted(glob.glob(os.path.join(path, "**", "*.db3"), recursive=True))
    if not dbs:
        raise FileNotFoundError(f"no .db3 in {path}")
    fr, _ = rs.read_bag(dbs[0])
    if frames:
        fr = fr[-frames:]
    if len(fr) < 30:
        print(f"WARNING: only {len(fr)} LiDAR frames (< 3 s): the mat far edge is unreliable, record >= 3 s standing still")
    m = cm.measure(np.concatenate(fr))
    return course_params(m, site), m, len(fr)


# ---------------------------------------------------------------------------------------------------- router
def route(c, pref="", strict=False):
    import make_e2e as M
    from router3 import Router
    rt = Router(os.path.join(LIB, "layouts"), os.path.join(LIB, "z"), os.path.join(LIB, "envelope_r3.json"))
    d = rt.route(dict(pit=c["pit"], h=c["h"], near=c["near"], obs=c["obs"]), {"jump": "S", "vault": "L"}.get(pref, ""), strict)
    if not d["strategy"]:
        return d, None
    t = d["trial"]
    kq = min(M.KS, key=lambda v: abs(v - t["k"]))
    clip = f"{t['trial']}_k{round(kq * 100):03d}{M.tag(t['dh'])}"
    if not os.path.exists(os.path.join(LIB, "z", f"{clip}_z.npy")):
        clip = f"{t['trial']}_k{round(kq * 100):03d}"
    return d, clip


def plan(a):
    site = dict(SITE_DEFAULT, **(json.load(open(a.site)) if a.site and os.path.exists(a.site) else {}))
    if a.bag:
        c, m, n = measure_bag(a.bag, site, a.frames)
        print(f"LiDAR: {n} frames, sensor {m['height']:.3f} m above the floor, course axis {m['yaw']:+.1f} deg in the sensor frame")
    else:
        pit, h, near, obs = (float(v) for v in a.course.split(","))
        c = dict(pit=pit, h=h, near=near, obs=obs, y_box=a.y_box, y_mat=a.y_box + site["mat_dy"], yaw=np.radians(a.yaw_deg), h_raw=h)
    print(f"course: mat {c['near']:.3f} .. {c['near'] + c['pit']:.3f} m (length {c['pit']:.3f}), box front face "
          f"{c['obs'] - THICK / 2:.3f} m (mat far edge -> face {c['obs'] - THICK / 2 - c['near'] - c['pit']:.3f}), "
          f"box top {c['h']:.3f} m (LiDAR {c['h_raw']:.3f}), box centre y {c['y_box']:+.3f} m, robot heading {np.degrees(c['yaw']):+.1f} deg")
    if abs(np.degrees(c["yaw"])) > 6.0:
        print("STOP: robot heading > 6 deg off the course -> re-place the robot")
        return 2
    d, clip = route(c, a.pref, a.strict)
    for z, j in d["judge"].items():
        print(f"   {NAME[z]:5s}: {'feasible    ' if j['feasible'] else 'NOT feasible'} (validated success {j['p_succ'] * 100:.0f} %, "
              f"leg saturation {j['p_leg'] * 100:.0f} %)" + (f"  <- {j['why']}" if j["why"] else ""))
    out = dict(course=c, course_map=course_map(c, site["infl"]), pref=a.pref, strict=a.strict, go=bool(clip),
               judge=d["judge"], site=site)
    if clip:
        mot = np.load(os.path.join(LIB, "frame0.npz"))
        out.update(strategy=NAME[d["strategy"]], clip=clip, z_table=f"z/{clip}_z.npy", overridden=d["overridden"],
                   q0=mot[clip].tolist(), start_yaw=c["yaw"], trial=d["trial"])
        print(f"-> GO: {NAME[d['strategy']]}" + ("  [instruction overridden by the course]" if d["overridden"] else "")
              + f"   motion {clip}")
    else:
        print(f"-> REFUSE: {d.get('why', '')}")
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"wrote {a.out}")
    return 0 if clip else 1


# ---------------------------------------------------------------------------------------------------- runner
class Runner:
    """the robot side of one run (no ROS / torch); see the module doc"""

    def __init__(self, model_dir, plan_json, pose_source="gv"):
        from gv_deploy import GVPolicy
        self.plan = p = json.load(open(plan_json)) if isinstance(plan_json, str) else plan_json
        if not p.get("go"):
            raise RuntimeError("plan says REFUSE: nothing to run")
        self.pol = GVPolicy(model_dir)
        self.z = np.load(os.path.join(LIB, p["z_table"]))
        self.q0 = np.array(p["q0"], float)
        self.pose_source = pose_source
        self.q_target = self.q0.copy()
        self.kp, self.kd, self.eff = self.pol.kp, self.pol.kd, self.pol.eff
        self.started = False

    def start(self, s):
        err = np.abs(np.asarray(s.q, float) - self.q0).max()
        if err > 0.15:
            raise RuntimeError(f"robot not in the frame-0 pose (max joint error {err:.2f} rad > 0.15): stand it up first")
        self.pol.reset(self.plan["course_map"], self.z, s, pose_source=self.pose_source, start_yaw=self.plan["start_yaw"])
        self.started = True

    def step(self, s):
        out = self.pol.step(s)
        self.q_target = out["q_target"]
        return out

    def torque(self, q, dq):
        """|tau| <= effort limit of the model, always (clip inside GVPolicy.pd_torque)"""
        return self.pol.pd_torque(self.q_target, np.asarray(q, float), np.asarray(dq, float))

    def stand_torque(self, q, dq, q_goal, scale=1.0):
        """PD to a standing pose with the policy gains (bring-up / after the run), clipped the same way"""
        return np.clip(scale * (self.kp * (q_goal - np.asarray(q, float)) - self.kd * np.asarray(dq, float)), -self.eff, self.eff)

    def damping(self, dq, kd=2.0):
        return np.clip(-kd * np.asarray(dq, float), -self.eff, self.eff)

    def save(self, path):
        return self.pol.save_log(path)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("plan")
    p.add_argument("--bag", default="")
    p.add_argument("--frames", type=int, default=0, help="use only the last N LiDAR frames (10 Hz)")
    p.add_argument("--course", default="", help="pit,h,near,obs instead of --bag")
    p.add_argument("--y-box", type=float, default=0.45)
    p.add_argument("--yaw-deg", type=float, default=0.0)
    p.add_argument("--pref", default="either", choices=("jump", "vault", "either"))
    p.add_argument("--strict", action="store_true")
    p.add_argument("--site", default=os.path.join(PKG, "site.json"))
    p.add_argument("--out", default="plan.json")
    a = ap.parse_args()
    if not a.bag and not a.course:
        ap.error("--bag or --course")
    sys.exit(plan(a))


if __name__ == "__main__":
    main()
