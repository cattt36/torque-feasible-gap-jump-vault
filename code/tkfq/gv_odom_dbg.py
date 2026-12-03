"""Debug / tuning of gv_odom.GVOdometry on recorded sim2sim runs (policy on the true pose).
  python gv_odom_dbg.py rec    -> OUT/odo_rec.npz  (q, acc, truth, contacts of the true run per course)
  python gv_odom_dbg.py eval [--flight-acc 3.5] [--thr 0.03]   offline replay, error statistics
"""
import argparse
import os
import sys

import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gv_robust as R  # noqa: E402


def rec(a):
    import torch
    torch.set_num_threads(4)
    sim = R.sim_for(None)
    M = sim.model
    out = {}
    for name, sc, zd, clip in R.courses(a.courses):
        z = np.load(f"{zd}/{clip}_z.npy")
        rng = np.random.default_rng(0)
        # contacts of the true run: re-run step by step through Sim.run is not exposed -> record from qpos afterwards
        r = sim.run(f"{sc}/{clip}_motion.npz", f"{sc}/{clip}_bridge.json", z, rng=rng, pose="gv_shadow", **R.REAL)
        key = f"{name}__{clip[-5:]}"
        out[key + "__q"] = np.array(r["q"])
        out[key + "__acc"] = np.array(r["acc"])
        out[key + "__gyro"] = np.array(r["gyro"])
        out[key + "__tau"] = np.array(r["taua"])
        out[key + "__est"] = r["est"]
        out[key + "__boxes"] = np.array([np.r_[c, h] for c, h in sim._odo.boxes])
        print(key, r["success"], r["why"], len(r["q"]), flush=True)
    np.savez_compressed(f"{R.OUT}/odo_rec.npz", **out)


def evaluate(a):
    from gv_odom import GVOdometry
    f = np.load(f"{R.OUT}/odo_rec.npz")
    keys = sorted(set(k.rsplit("__", 1)[0] for k in f.files))
    meta_q = None
    for key in keys:
        q, acc, est, bx, gy, ta = (f[key + s] for s in ("__q", "__acc", "__est", "__boxes", "__gyro", "__tau"))
        o = GVOdometry(R.EXPORT, [(b[:3], b[3:]) for b in bx], f_on=(a.fon, a.fon, 60.0), clr_max=a.clr, k_leg=a.k_leg)
        if meta_q is None:
            meta_q = o.qadr
        tr = est[:, 4:8]
        n = len(q)
        e = np.zeros((n, 3))
        fl = np.zeros(n, bool)
        FZ, AI = np.zeros((n, 3)), np.zeros(n, int)
        o.reset(q[0][o.qadr], q[0][3:7], np.r_[tr[0, :2], 0.0], tr[0, 3])
        e[0] = o.pos
        for k in range(1, n):
            p, _ = o.update(q[k][o.qadr], q[k][3:7], acc[k], 0.02, gy[k] if a.lever else None, ta[k])
            e[k] = p
            fl[k] = o.flight
            FZ[k], AI[k] = o.fz, o.ai
        dx = e[:, 0] - tr[:, 0]
        dz = e[:, 2] - tr[:, 2]
        x = tr[:, 0] - tr[0, 0]
        ks = [int(np.argmax(x > v)) if (x > v).any() else -1 for v in (2.0, 4.0, 6.0, 8.0)]
        print(f"{key:24s} n {n:4d} flight steps {fl.sum():3d} ({o.n_flight} phases) | dx at 2/4/6/8 m "
              + " ".join(f"{dx[i]:+.3f}" if i >= 0 else "   -  " for i in ks) + f" | max|dx| {np.abs(dx).max():.3f} "
              f"max|dz| {np.abs(dz).max():.3f}")
        if a.verbose:
            for k in range(0, n, a.every):
                print(f"   k {k:4d} x {tr[k, 0]:6.2f} z {tr[k, 2]:.3f} est x {e[k, 0]:6.2f} z {e[k, 2]:.3f} |dv| "
                      f"{np.linalg.norm(acc[k]):5.1f} flight {int(fl[k])} fz " + str(np.round(FZ[k]).astype(int)) + f" anchor {AI[k]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("rec", "eval"))
    ap.add_argument("--courses", type=int, default=2)
    ap.add_argument("--fon", type=float, default=180.0)
    ap.add_argument("--clr", type=float, default=0.15)
    ap.add_argument("--k-leg", type=float, default=0.8)
    ap.add_argument("--lever", type=int, default=1)
    ap.add_argument("--thr", type=float, default=0.03)
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--every", type=int, default=5)
    a = ap.parse_args()
    (rec if a.cmd == "rec" else evaluate)(a)


if __name__ == "__main__":
    main()
