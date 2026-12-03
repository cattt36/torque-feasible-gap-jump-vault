"""Sim2sim robustness sweep of the GapJumpVault deployment candidate on the recommended real layout.

  python gv_robust.py sweep [--conds a,b] [--courses 10] [--trials 3] [--procs 16]   -> OUT/robust.json + table
  python gv_robust.py drift [--courses 5]          pose error of gv_odom.GVOdometry along the run (closed loop on it)

Courses: the first --courses courses (+-5 cm placement jitter) of the site sets of the recommended layout:
box 0.61 m jump (siteK4S) / vault (siteK4L), box 0.81 m vault (siteK6RL) [and jump siteK6RS, refused by the router,
for information].  CPU MuJoCo, explicit PD, effort-clipped torque (sim2sim_gv.Sim).
REAL = sensor latency U(0, 20 ms), map pose lag U(20, 40 ms), map error U(+-5 cm mat x, +-5 cm box x, +-2 cm box top),
map margin: the mat is 10 cm longer at each end in the robot's map (as the "real" condition of the training evaluations).
"""
import argparse
import json
import os
import sys
import time
import zlib
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
H = "/root/gpufree-data/hnu_v2"
D = f"{H}/data/tkfq"
EXPORT = os.environ.get("HNU_GV_EXPORT", f"{H}/deploy_exports/gv/z19u_K4S")
OUT = os.environ.get("HNU_ROBUST_OUT", f"{H}/runs/sim2sim_gv/robust_Q")
SETS = [("box61_jump", "siteK4S"), ("box61_vault", "siteK4L"), ("box81_vault", "siteK6RL"), ("box81_jump*", "siteK6RS")]
REAL = dict(latency=(0.0, 0.02), scan_lag=(0.02, 0.04), scan_err=(0.05, 0.05, 0.02), infl=0.10)
SN = dict(acc_bias=0.05, acc_std=0.2, tau_rel=0.10, tau_abs=1.0)   # IMU bias m/s^2, noise per 5 ms sample, tau_est error
DR = dict(friction=(0.5, 1.25), mass=(0.9, 1.1), kp=(0.9, 1.1), kd=(0.8, 1.2), eff=(0.9, 1.0))
CONDS = {
    "truth":        dict(),
    "real":         dict(REAL),
    "real_gvodom":  dict(REAL, pose="gv"),
    "gv_x":         dict(REAL, pose="gv:x"),
    "gvn_k1":       dict(REAL, pose="gv", sensor_noise=SN, odo_cfg=dict(k_leg=(1.0, 0.05))),
    "gvn_k02":      dict(REAL, pose="gv", sensor_noise=SN, odo_cfg=dict(k_leg=(0.2, 0.05))),
    "gvn_k01":      dict(REAL, pose="gv", sensor_noise=SN, odo_cfg=dict(k_leg=(0.1, 0.05))),
    "gvn_k005":     dict(REAL, pose="gv", sensor_noise=SN, odo_cfg=dict(k_leg=(0.05, 0.05))),
    "gv_k01":       dict(REAL, pose="gv", odo_cfg=dict(k_leg=(0.1, 0.05))),
    "gv_k005":      dict(REAL, pose="gv", odo_cfg=dict(k_leg=(0.05, 0.05))),
    "gv_z":         dict(REAL, pose="gv:z"),
    "gv_xyz":       dict(REAL, pose="gv:xyz"),
    "gv_xz":        dict(REAL, pose="gv:xz"),
    "x_off5":       dict(REAL, pose="param", odo_err=dict(off=(0.05, 0.0, 0.0))),
    "x_off10":      dict(REAL, pose="param", odo_err=dict(off=(0.10, 0.0, 0.0))),
    "x_off15":      dict(REAL, pose="param", odo_err=dict(off=(0.15, 0.0, 0.0))),
    "y_off10":      dict(REAL, pose="param", odo_err=dict(off=(0.0, 0.10, 0.0))),
    "z_off3":       dict(REAL, pose="param", odo_err=dict(off=(0.0, 0.0, 0.03))),
    "z_off6":       dict(REAL, pose="param", odo_err=dict(off=(0.0, 0.0, 0.06))),
    "scale2":       dict(REAL, pose="param", odo_err=dict(scale=0.02)),
    "scale5":       dict(REAL, pose="param", odo_err=dict(scale=0.05)),
    "scale10":      dict(REAL, pose="param", odo_err=dict(scale=0.10)),
    "yaw3":         dict(REAL, pose="param", odo_err=dict(yaw=3.0)),
    "yaw6":         dict(REAL, pose="param", odo_err=dict(yaw=6.0)),
    "walk5":        dict(REAL, pose="param", odo_err=dict(walk=0.05)),
    "dr":           dict(REAL, dr=DR),
    "dr_fric":      dict(REAL, dr=dict(friction=DR["friction"])),
    "dr_mass":      dict(REAL, dr=dict(mass=DR["mass"])),
    "dr_kp":        dict(REAL, dr=dict(kp=DR["kp"])),
    "dr_kd":        dict(REAL, dr=dict(kd=DR["kd"])),
    "dr_eff":       dict(REAL, dr=dict(eff=DR["eff"])),
    "real_nomargin": dict(REAL, infl=0.0),
    "real_noerr":   dict(REAL, scan_err=None),
    "push03":       dict(REAL, push=dict(t=(0.0, 3.0), v=(0.3, 0.3))),
    "q0noise":      dict(REAL, q0_noise=0.03),
    "dt2.5ms":      dict(REAL, timestep=0.0025),
    "all":          dict(REAL, pose="gv", sensor_noise=SN, dr=DR, q0_noise=0.03),
    "all_nodr":     dict(REAL, pose="gv", sensor_noise=SN, q0_noise=0.03, push=dict(t=(0.0, 3.0), v=(0.3, 0.3))),
    "real_gvn":     dict(REAL, pose="gv", sensor_noise=SN),
    # diagnosis: fixed common gain / friction factors, with and without the REAL perception errors
    "kp090":        dict(REAL, dr=dict(kp=(0.9, 0.9))),
    "kp110":        dict(REAL, dr=dict(kp=(1.1, 1.1))),
    "kd080":        dict(REAL, dr=dict(kd=(0.8, 0.8))),
    "kd120":        dict(REAL, dr=dict(kd=(1.2, 1.2))),
    "fric050":      dict(REAL, dr=dict(friction=(0.5, 0.5))),
    "t_kp090":      dict(dr=dict(kp=(0.9, 0.9))),
    "t_kp110":      dict(dr=dict(kp=(1.1, 1.1))),
    "t_fric050":    dict(dr=dict(friction=(0.5, 0.5))),
    # explicit PD at the 5 ms physics step vs a fine step (the robot's motor drivers close the PD loop at kHz)
    "t_kp110_dt1":  dict(dr=dict(kp=(1.1, 1.1)), timestep=0.001),
    "t_kd080":      dict(dr=dict(kd=(0.8, 0.8))),
    "t_kd080_dt1":  dict(dr=dict(kd=(0.8, 0.8)), timestep=0.001),
    "t_dt1":        dict(timestep=0.001),
    "kp090_dt1":    dict(REAL, dr=dict(kp=(0.9, 0.9)), timestep=0.001),
    # diagnosis z28u (truth 100, real 65): REAL split into its single parts
    "lat_only":     dict(latency=REAL["latency"]),
    "lat20":        dict(latency=(0.02, 0.02)),
    "lag_only":     dict(scan_lag=REAL["scan_lag"]),
    "err_only":     dict(scan_err=REAL["scan_err"]),
    "infl_only":    dict(infl=REAL["infl"]),
    "real_nolat":   dict(REAL, latency=(0.0, 0.0)),
    # decomposition of "all" (own leg odometry + noise + DR + q0 noise): without the own odometry (true pose,
    # or a pose with a 1 % scale + 5 cm x error as a stand-in for the onboard odometry), and with feet friction >= 0.6
    "all_true":     dict(REAL, dr=DR, q0_noise=0.03),
    "all_odo1":     dict(REAL, pose="param", odo_err=dict(off=(0.05, 0.0, 0.0), scale=0.01), dr=DR, q0_noise=0.03),
    "all_fr06":     dict(REAL, pose="gv", sensor_noise=SN, dr=dict(DR, friction=(0.6, 1.25)), q0_noise=0.03),
    "all_true_fr06": dict(REAL, dr=dict(DR, friction=(0.6, 1.25)), q0_noise=0.03),
    **{f"t_fric{int(f * 100):03d}": dict(dr=dict(friction=(f, f))) for f in (0.6, 0.7, 0.8, 0.9)},
    **{f"t_ffeet{int(f * 100):03d}": dict(dr=dict(fric_feet=(f, f))) for f in (0.5, 0.6, 0.7)},
    **{f"t_fworld{int(f * 100):03d}": dict(dr=dict(fric_world=(f, f))) for f in (0.5, 0.6, 0.7)},
    **{f"t_fhand{int(f * 100):03d}": dict(dr=dict(fric_hands=(f, f))) for f in (0.45, 0.6, 0.7)},
}
# HNU_ROBUST_DT: physics step of every condition without its own (e.g. 0.001: explicit PD closer to the motor drivers)
_DT = float(os.environ["HNU_ROBUST_DT"]) if os.environ.get("HNU_ROBUST_DT") else None

_SIMS = {}


def sim_for(ts):
    from sim2sim_gv import Sim
    if ts not in _SIMS:
        _SIMS[ts] = Sim(EXPORT, pd="explicit", timestep=ts)
    return _SIMS[ts]


def courses(n):
    out = []
    for name, s in SETS:
        sc = f"{D}/ref_{s}_kall/GapJumpVault"
        clips = sorted(f[:-11] for f in os.listdir(sc) if f.endswith("_motion.npz"))[:n]
        out += [(name, sc, f"{D}/z_gv1/Z3_{s}", c) for c in clips]
    return out


def job(args):
    import torch
    torch.set_num_threads(1)
    cond, (name, sc, zd, clip), t, seed = args
    c = dict(CONDS[cond])
    sim = sim_for(c.pop("timestep", _DT))
    rng = np.random.default_rng(seed)
    z = np.load(f"{zd}/{clip}_z.npy")
    r = sim.run(f"{sc}/{clip}_motion.npz", f"{sc}/{clip}_bridge.json", z, hold=0.5, rng=rng, **c)
    e = r["est"]
    perr = np.abs(e[:, 0:3] - e[:, 4:7]).max(0) if len(e) else np.zeros(3)
    tx = e[:, 4] if len(e) else np.zeros(1)
    bj = json.load(open(f"{sc}/{clip}_bridge.json"))
    ox = [v["center"][0] for n, v in bj["parts"].items() if not n.startswith("mat") and v["center"][2] > -5][0]
    at = {}
    for nm_, xx in (("pit-0.5", bj["pit"]["x_near"] - 0.5), ("box-1.5", ox - 1.5), ("box-0.5", ox - 0.5)):
        i = int(np.argmax(tx > xx)) if (tx > xx).any() else -1
        at[nm_] = float(e[i, 0] - e[i, 4]) if i >= 0 else None
    return dict(cond=cond, set=name, clip=clip, t=t, success=bool(r["success"]), why=r["why"],
                tau_max=float(r["tau"].max()), tau_sat=float((r["tau"] >= 0.999).mean()),
                pose_err_max=[float(x) for x in perr], dx_at=at)


def table(res):
    conds = list(dict.fromkeys(r["cond"] for r in res))
    sets = [s for s, _ in SETS]
    lines = ["%-13s" % "condition" + "".join("%13s" % s for s in sets) + "%10s%9s%9s%9s" % ("mean*", "tau_max", "|dx|pit", "|dx|box")]
    for c in conds:
        rr = [r for r in res if r["cond"] == c]
        row = "%-13s" % c
        main = []
        for s in sets:
            x = [r["success"] for r in rr if r["set"] == s]
            row += "%13s" % (f"{np.mean(x) * 100:.0f}% /{len(x)}" if x else "-")
            if x and not s.endswith("*"):
                main += x
        row += "%9.1f%%" % (np.mean(main) * 100) + "%9.2f" % max(r["tau_max"] for r in rr)
        for kk in ("pit-0.5", "box-0.5"):
            v = [abs(r["dx_at"][kk]) for r in rr if r.get("dx_at", {}).get(kk) is not None]
            row += "%9.3f" % (np.median(v) if v else np.nan)
        lines.append(row)
    lines.append("mean* = the three router-accepted strategies (box81_jump* is refused by the router, information only); "
                 "tau_max = max |joint torque| / effort limit (clipped, never above 1); |dx|pit, |dx|box = median over runs of the x error "
                 "of the pose behind the height scan 0.5 m before the pit and before the obstacle")
    return "\n".join(lines)


def sweep(a):
    os.makedirs(OUT, exist_ok=True)
    cs = courses(a.courses)
    conds = a.conds.split(",") if a.conds else list(CONDS)
    jobs = [(c, cr, t, zlib.crc32(f"{c}|{cr[0]}|{cr[3]}|{t}".encode())) for c in conds for cr in cs for t in range(a.trials)]
    t0 = time.time()
    res = []
    with Pool(a.procs) as p:
        for i, r in enumerate(p.imap_unordered(job, jobs, chunksize=1)):
            res.append(r)
            if (i + 1) % 100 == 0:
                print(f"{i + 1}/{len(jobs)}  {time.time() - t0:.0f} s", flush=True)
    f = f"{OUT}/robust{a.tag}.json"
    old = json.load(open(f)) if os.path.exists(f) and a.conds else []
    res = [r for r in old if r["cond"] not in conds] + res
    json.dump(res, open(f, "w"))
    tb = table(res)
    open(f"{OUT}/robust{a.tag}.txt", "w").write(tb + "\n")
    print(tb)


def drift(a):
    import torch
    torch.set_num_threads(4)
    sim = sim_for(None)
    rng = np.random.default_rng(0)
    for name, sc, zd, clip in courses(a.courses):
        z = np.load(f"{zd}/{clip}_z.npy")
        r = sim.run(f"{sc}/{clip}_motion.npz", f"{sc}/{clip}_bridge.json", z, rng=rng, pose="gv", **REAL)
        e = r["est"]
        dx = e[:, 0] - e[:, 4]
        dz = e[:, 2] - e[:, 6]
        x = e[:, 4] - e[0, 4]
        k = [int(np.argmax(x > v)) if (x > v).any() else -1 for v in (2.0, 4.0, 6.0, 8.0)]
        print(f"{name:12s} {clip[-16:]}: success {r['success']} {r['why']:5s} | x err at 2/4/6/8 m travelled "
              + " ".join(f"{dx[i]:+.3f}" if i >= 0 else "  -   " for i in k)
              + f" | max |dx| {np.abs(dx).max():.3f} |dz| {np.abs(dz).max():.3f} flights {sim._odo.n_flight}", flush=True)
        if a.save:
            np.save(f"{OUT}/drift_{name}_{clip[-5:]}.npy", e)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("sweep", "drift"))
    ap.add_argument("--conds", default="")
    ap.add_argument("--courses", type=int, default=10)
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--procs", type=int, default=16)
    ap.add_argument("--tag", default="")
    ap.add_argument("--save", action="store_true")
    a = ap.parse_args()
    (sweep if a.cmd == "sweep" else drift)(a)


if __name__ == "__main__":
    main()
