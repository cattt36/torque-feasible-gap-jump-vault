"""Lowest point of the robot (feet and all other collision geoms) above the ground while it is over the
pit span, per stage-1 reference clip.  Used to choose the thickness of the "no-step" mat that stands in
for the pit on the real robot.

Usage: python pit_foot_height.py <ref_dir>      (ref_dir/{L,S}/<clip>_Dynamics.npz + _report.json)
"""
import glob
import json
import os
import sys

import mujoco
import numpy as np

from mjlab.asset_zoo.robots.unitree_g1.g1_constants import get_spec


def geom_low(m, d, g):
    """lowest world z of collision geom g (sphere / capsule / box / cylinder; others: bounding sphere)."""
    p, R, s, t = d.geom_xpos[g], d.geom_xmat[g].reshape(3, 3), m.geom_size[g], m.geom_type[g]
    if t == mujoco.mjtGeom.mjGEOM_SPHERE:
        return p[2] - s[0]
    if t in (mujoco.mjtGeom.mjGEOM_CAPSULE, mujoco.mjtGeom.mjGEOM_CYLINDER):
        return p[2] - abs(R[2, 2]) * s[1] - s[0]
    if t == mujoco.mjtGeom.mjGEOM_BOX:
        return p[2] - float(np.abs(R[2]) @ s)
    return p[2] - m.geom_rbound[g]


def main():
    ref = sys.argv[1]
    m = get_spec().compile()
    d = mujoco.MjData(m)
    col = [g for g in range(m.ngeom) if m.geom_contype[g] or m.geom_conaffinity[g]]
    foot = [g for g in col if "ankle_roll" in m.body(m.geom_bodyid[g]).name]
    print("collision geoms", len(col), "foot geoms", len(foot))
    for size in "LS":
        rows = []
        for f in sorted(glob.glob(os.path.join(ref, size, "*_report.json"))):
            rep = json.load(open(f))
            if not rep["qc_pass"]:
                continue
            Q = np.load(f.replace("_report.json", "_Dynamics.npz"))["qpos"]
            x0, x1 = rep["pit"]["x_near"], rep["pit"]["x_far"]
            lo_foot, lo_any, prof = np.inf, np.inf, {}
            for q in Q:
                d.qpos[:] = q
                mujoco.mj_kinematics(m, d)
                for g in col:
                    x = d.geom_xpos[g][0]
                    if not (x0 <= x <= x1):
                        continue
                    z = geom_low(m, d, g)
                    lo_any = min(lo_any, z)
                    if g in foot:
                        lo_foot = min(lo_foot, z)
                        b = int(10 * (x - x0) / (x1 - x0))        # tenths of the pit length
                        prof[b] = min(prof.get(b, np.inf), z)
            rows.append((rep["trial"], x1 - x0, lo_foot, lo_any, [prof.get(b, np.nan) for b in range(10)]))
        A = np.array([[r[1], r[2], r[3]] for r in rows])
        P = np.array([r[4] for r in rows])
        print(f"== size {size}: {len(rows)} clips, pit length {A[:,0].min():.2f}-{A[:,0].max():.2f} m")
        print("   lowest foot point over the pit: min %.3f  p10 %.3f  med %.3f  max %.3f" % (A[:, 1].min(), np.percentile(A[:, 1], 10), np.median(A[:, 1]), A[:, 1].max()))
        print("   lowest point of any body      : min %.3f  med %.3f" % (A[:, 2].min(), np.median(A[:, 2])))
        print("   foot-height profile along the pit (tenths; min / median over clips):")
        print("     min", np.round(np.nanmin(P, 0), 3).tolist())
        print("     med", np.round(np.nanmedian(P, 0), 3).tolist())
        for margin in (0.0, 0.05, 0.10):
            inner = P[:, 1:9] if margin == 0.05 else (P[:, 2:8] if margin == 0.10 else P)
            print(f"   mat shortened by {int(2*margin*100)} % of the pit length: lowest foot min {np.nanmin(inner):.3f} med {np.nanmedian(np.nanmin(inner, 1)):.3f}")


if __name__ == "__main__":
    main()
