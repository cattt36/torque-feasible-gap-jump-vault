"""Cross-trial z tables: every course clip gets the z_skill table of ANOTHER trial of the same size (a train trial
of the latent split), as at deployment, where the router supplies the z of a stored trial and the course in front
of the robot is a different one.

  python cross_z.py <z table dir (export_z_gv.py)> <out dir> <scene dir> [--shift 1] [--donor <trial>] [--nearest]

The donor table is played from the go signal in its own timing (no alignment to the course); it is cut / padded
with its last frame to the length of the clip.  --shift n takes the n-th next train trial of the same size (cyclic,
sorted by name); --donor fixes one donor per size (a trial name of that size; clips of the other size keep --shift).
--nearest takes the train trial whose course (same k / height variant) is closest to the course of the clip: sum of
the absolute differences of pit near edge, pit far edge and obstacle centre, measured from the start position.
This is the selection a deployed router can make from the measured course.
Output: <out>/<clip>_z.npy, <out>/cross.json (clip -> donor trial).
"""
import argparse
import glob
import json
import os
import re

import numpy as np


def marks(scene, clip):
    lay = json.load(open(os.path.join(scene, clip + "_layout.json")))
    x0 = lay["start_root"][0]
    return np.array([lay["pit"]["tape_near"] - x0, lay["pit"]["tape_far"] - x0, lay["obstacle"]["x"] - x0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("zdir")
    ap.add_argument("out")
    ap.add_argument("scene")
    ap.add_argument("--shift", type=int, default=1)
    ap.add_argument("--donor", action="append", default=[])
    ap.add_argument("--nearest", action="store_true")
    a = ap.parse_args()
    train = sorted(json.load(open(os.path.join(a.zdir, "split.json")))["train"])
    os.makedirs(a.out, exist_ok=True)
    cross, dlen, dmark = {}, [], []
    for f in sorted(glob.glob(os.path.join(a.scene, "*_motion.npz"))):
        clip = os.path.basename(f).replace("_motion.npz", "")
        trial = re.match(r"(GapJumpVault-(?:Large|Small)_\d+)", clip).group(1)
        size = trial.split("_")[0]
        cand = [t for t in train if t.startswith(size) and t != trial
                and os.path.exists(os.path.join(a.zdir, clip.replace(trial, t) + "_z.npy"))]
        fixed = [d for d in a.donor if d.startswith(size) and d != trial]
        if fixed:
            donor = fixed[0]
        elif a.nearest:
            m0 = marks(a.scene, clip)
            cand = [t for t in cand if os.path.exists(os.path.join(a.scene, clip.replace(trial, t) + "_layout.json"))]
            donor = min(cand, key=lambda t: float(np.abs(marks(a.scene, clip.replace(trial, t)) - m0).sum()))
        else:
            ring = sorted(cand + [trial])
            donor = [t for t in ring[ring.index(trial) + 1:] + ring[:ring.index(trial)] if t in cand][a.shift - 1]
        if os.path.exists(os.path.join(a.scene, clip.replace(trial, donor) + "_layout.json")):
            dmark.append(marks(a.scene, clip.replace(trial, donor)) - marks(a.scene, clip))
        z = np.load(os.path.join(a.zdir, clip.replace(trial, donor) + "_z.npy"))
        n = len(np.load(os.path.join(a.zdir, clip + "_z.npy")))
        dlen.append(len(z) - n)
        z = z[:n] if len(z) >= n else np.concatenate([z, np.repeat(z[-1:], n - len(z), 0)])
        np.save(os.path.join(a.out, clip + "_z.npy"), z)
        cross[clip] = donor
    json.dump(cross, open(os.path.join(a.out, "cross.json"), "w"), indent=1)
    d = np.array(dlen) / 50.0
    print(f"{a.out}: {len(cross)} clips; donor length - clip length [s]: min {d.min():+.2f} median {np.median(d):+.2f} max {d.max():+.2f}")
    if dmark:
        m = np.abs(np.array(dmark))
        for i, name in enumerate(("pit near edge", "pit far edge", "obstacle")):
            print(f"   donor course - clip course, {name} from the start [m]: median |d| {np.median(m[:, i]):.3f}  "
                  f"90 % {np.percentile(m[:, i], 90):.3f}  max {m[:, i].max():.3f}")


if __name__ == "__main__":
    main()
