"""Why do runs fail at the obstacle: pelvis height relative to the reference and obstacle contact before the failure.

  python fail_height.py <eval dir> <scene dir> [clip name regex]

Per group of clips (size, dh): failed runs whose failure frame lies in the obstacle zone; of those the share with a
body-obstacle contact (> 1 N) in the last 0.5 s, and the pelvis height minus the reference pelvis height at the
failure frame (median, quartiles).  Negative = the robot is lower than the size-matched reference.
"""
import glob
import json
import os
import re
import sys

import numpy as np


def main():
    ev, scene = sys.argv[1:3]
    pat = re.compile(sys.argv[3]) if len(sys.argv) > 3 else None
    groups = {}
    for f in sorted(glob.glob(os.path.join(ev, "rollout_*.npz"))):
        clip = os.path.basename(f)[8:-4].replace("_push", "")
        if pat and not pat.search(clip):
            continue
        d = np.load(f, allow_pickle=True)
        m = np.load(os.path.join(scene, f"{clip}_motion.npz"))
        lay = json.load(open(os.path.join(scene, f"{clip}_layout.json")))
        ref_z = m["body_pos_w"][:, 0, 2]
        ref_x = m["body_pos_w"][:, 0, 0]
        size = "Large" if "Large" in clip else "Small"
        dh = re.search(r"_h([pm])(\d+)", clip)
        dh = 0 if not dh else (1 if dh.group(1) == "p" else -1) * int(dh.group(2))
        g = groups.setdefault((size, dh), dict(runs=0, fail=0, obst=0, contact=0, dz=[], dx=[]))
        ox = lay["obstacle"]["x"]
        for r in range(d["success"].shape[0]):
            g["runs"] += 1
            if d["success"][r]:
                continue
            g["fail"] += 1
            s = int(d["fail_step"][r])
            fr = int(d["frame"][min(s, len(d["frame"]) - 1), r])
            fr = min(fr, len(ref_z) - 1)
            if ox is not None and not (ox - 1.0 <= ref_x[fr] <= ox + 1.0):
                continue
            g["obst"] += 1
            lo = max(0, s - 25)
            g["contact"] += bool((d["obst_body_force"][lo:s + 1, r] > 1.0).any())
            z0 = d["root_pos"][0, r, 2] - ref_z[int(d["frame"][0, r])]   # floor offset of the env
            g["dz"].append(d["root_pos"][min(s, len(d["root_pos"]) - 1), r, 2] - z0 - ref_z[fr])
    print(f"{ev}")
    print("   size   dh[cm]   runs  failed  at obstacle  with body contact  pelvis z - reference at failure [m] (q25 / median / q75)")
    for (size, dh), g in sorted(groups.items()):
        q = np.percentile(g["dz"], [25, 50, 75]) if g["dz"] else [np.nan] * 3
        print(f"   {size}  {dh:+5d}   {g['runs']:5d}  {g['fail']:5d}   {g['obst']:5d}        {g['contact']:5d}            {q[0]:+.2f} / {q[1]:+.2f} / {q[2]:+.2f}")


if __name__ == "__main__":
    main()
