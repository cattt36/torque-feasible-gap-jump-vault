"""why is real_gvodom 70 % at 1 ms physics but 89 % at 5 ms?  Policy on the true pose (gv_shadow), the
own odometry runs alongside; error of the estimate vs the truth per course, at both physics steps.
  HNU_GV_EXPORT=... python odo_dt_diag.py [--courses 10]"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gv_robust as R  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--courses", type=int, default=10)
a = ap.parse_args()
import torch  # noqa: E402
torch.set_num_threads(4)
for ts in (None, 0.001):
    sim = R.sim_for(ts)
    rows = []
    for name, sc, zd, clip in R.courses(a.courses):
        z = np.load(f"{zd}/{clip}_z.npy")
        r = sim.run(f"{sc}/{clip}_motion.npz", f"{sc}/{clip}_bridge.json", z, rng=np.random.default_rng(0),
                    pose="gv_shadow", record=True, **R.REAL)
        e = np.asarray(r["est"])                      # est x y z yaw | truth x y z yaw
        dxy = np.linalg.norm(e[:, 0:2] - e[:, 4:6], axis=1)
        dz = np.abs(e[:, 2] - e[:, 6])
        dx = e[:, 0] - e[:, 4]
        rows.append((name, clip[-5:], r["success"], dxy.max(), dxy[-1], dx[np.argmax(np.abs(dx))], dz.max()))
        print(f"dt {ts or 0.005}  {name:14s} {clip[-5:]}  ok {int(r['success'])}  max|dxy| {dxy.max():.3f}  "
              f"end {dxy[-1]:.3f}  max dx {rows[-1][5]:+.3f}  max|dz| {dz.max():.3f}", flush=True)
    m = np.array([x[3:] for x in rows], float)
    print(f"== dt {ts or 0.005}: mean max|dxy| {m[:, 0].mean():.3f}  mean end {m[:, 1].mean():.3f}  "
          f"mean max|dz| {m[:, 3].mean():.3f}", flush=True)
