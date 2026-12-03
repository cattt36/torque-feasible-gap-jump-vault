"""z tables for course clips that have none yet (layout variants <clip>_k085_r088[_hp05] of make_course.py
--run-mult / --gap-mult): the table of the base clip of the same trial, k and height (<clip>_k085[_hp05]) is reused,
frame by frame through `src_frame` (the layout variants keep the timing, so the tables are normally identical).

  python link_z.py <z table dir> <scene dir>
"""
import glob
import os
import re
import sys

import numpy as np


def main():
    zdir, scene = sys.argv[1:3]
    n, same = 0, 0
    for f in sorted(glob.glob(os.path.join(scene, "*_motion.npz"))):
        clip = os.path.basename(f).replace("_motion.npz", "")
        out = os.path.join(zdir, f"{clip}_z.npy")
        if os.path.exists(out):
            continue
        base = re.sub(r"_[rg]\d{3}(?=_h|$)", "", clip)
        assert base != clip, f"no z table and no base clip for {clip}"
        zb = np.load(os.path.join(zdir, f"{base}_z.npy"))
        sb, s = np.load(os.path.join(scene, f"{base}_motion.npz"))["src_frame"], np.load(f)["src_frame"]
        assert len(sb) == len(zb), (clip, len(sb), len(zb))
        if len(s) == len(sb) and np.allclose(s, sb, atol=1e-3):
            z, same = zb, same + 1
        else:
            z = zb[np.abs(sb[None, :] - s[:, None]).argmin(1)]
        np.save(out, z)
        n += 1
    print(f"{zdir}: {n} tables added ({same} with the timing of the base clip, {n - same} mapped through src_frame)")


if __name__ == "__main__":
    main()
