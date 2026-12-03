"""Which cuboid obstacles fit under the stage-1 reference motions?

For every QC-pass clip: lowest point of the robot (all collision geoms except the right hand / forearm
that vaults on the block) over an along-run window of length D centred at the obstacle, for several D.
A cuboid of depth D can be at most that high without touching the reference.

Usage: python box_envelope.py <ref_dir>
"""
import glob
import json
import os
import sys

import mujoco
import numpy as np

from mjlab.asset_zoo.robots.unitree_g1.g1_constants import get_spec
from pit_foot_height import geom_low

DEPTHS = (0.05, 0.10, 0.20, 0.30, 0.40, 0.50)


def main():
    ref = sys.argv[1]
    m = get_spec().compile()
    d = mujoco.MjData(m)
    col = [g for g in range(m.ngeom) if m.geom_contype[g] or m.geom_conaffinity[g]]
    arm = [g for g in col if any(k in m.body(m.geom_bodyid[g]).name for k in ("right_wrist", "right_elbow"))]
    body = [g for g in col if g not in arm]
    for size in "LS":
        H, tops, shifts = [], [], []
        for f in sorted(glob.glob(os.path.join(ref, size, "*_report.json"))):
            rep = json.load(open(f))
            if not rep["qc_pass"]:
                continue
            Q = np.load(f.replace("_report.json", "_Dynamics.npz"))["qpos"]
            xo = rep["obstacle"]["x"]
            sel = np.where(np.abs(Q[:, 0] - xo) < 1.2)[0]
            X, Z = [], []
            for t in sel:
                d.qpos[:] = Q[t]
                mujoco.mj_kinematics(m, d)
                for g in body:
                    X.append(d.geom_xpos[g][0] - xo)
                    Z.append(geom_low(m, d, g))
            X, Z = np.array(X), np.array(Z)
            # geoms are extended bodies: widen the window by 5 cm on each side
            row = [Z[np.abs(X) <= D / 2 + 0.05].min() for D in DEPTHS]
            # best along-run shift of the box for the 0.30 m depth (the obstacle need not sit where it was captured)
            best = max(((Z[np.abs(X - s) <= 0.20].min(), s) for s in np.arange(-0.3, 0.31, 0.05)), key=lambda v: v[0])
            H.append(row)
            tops.append(rep["obstacle"]["top_z"])
            shifts.append(best)
        H = np.array(H)
        print(f"== size {size}: {len(H)} clips, obstacle top in the scene {np.median(tops):.3f} m")
        print("   depth D (m)        :", "  ".join(f"{D:5.2f}" for D in DEPTHS))
        for name, fn in (("min over clips", lambda a: a.min(0)), ("p10", lambda a: np.percentile(a, 10, 0)), ("median", lambda a: np.median(a, 0))):
            print(f"   max box height {name:15s}:", "  ".join(f"{v:5.2f}" for v in fn(H)))
        b = np.array([v[0] for v in shifts])
        s = np.array([v[1] for v in shifts])
        print(f"   depth 0.30 with the best along-run shift: height median {np.median(b):.2f} (p10 {np.percentile(b, 10):.2f}), shift median {np.median(s):+.2f} m")


if __name__ == "__main__":
    main()
