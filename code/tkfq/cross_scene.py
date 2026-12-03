"""Deployment-like course mismatch test: every course (clip B: scene of trial B at some k / obstacle height) is run
with the stored motion of ANOTHER trial A - the train trial of the latent split whose own course (same k / height
variant) is closest to B, as a router would select from the measured course.

  python cross_scene.py <scene dir> <z table dir> <out scene dir> <out z dir>

For clip B the output holds, under the name of B:
  <B>_motion.npz   link to the motion of A (reference of the explicit-reference student, clock, episode length)
  <B>_bridge.json  scene of B moved in x / y so that the start position of B lies on the start position of A
  <B>_layout.json  layout of B moved in the same way (+ "cross": donor clip, shift, course differences)
  <out z dir>/<B>_z.npy  z table of A
Closeness = sum of |differences| of pit near edge, pit far edge and obstacle centre, measured from the start.
Unlike cross_z.py (z of A cut to the clock of B) the whole episode runs on the clock of A.
"""
import argparse
import glob
import json
import os
import re

import numpy as np


def load(scene, clip, kind):
    return json.load(open(os.path.join(scene, f"{clip}_{kind}.json")))


def marks(lay):
    x0 = lay["start_root"][0]
    return np.array([lay["pit"]["tape_near"] - x0, lay["pit"]["tape_far"] - x0, lay["obstacle"]["x"] - x0])


def shift(meta, dx, dy):
    for p in (meta.get("parts") or {}).values():
        p["center"][0] = round(p["center"][0] + dx, 4)
        p["center"][1] = round(p["center"][1] + dy, 4)
    for k in ("x_near", "x_far", "tape_near", "tape_far", "line_near", "line_far"):
        if k in meta["pit"]:
            meta["pit"][k] = round(meta["pit"][k] + dx, 4)
    meta["obstacle"]["x"] = round(meta["obstacle"]["x"] + dx, 4)
    meta["obstacle"]["y"] = round(meta["obstacle"]["y"] + dy, 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene")
    ap.add_argument("zdir")
    ap.add_argument("out")
    ap.add_argument("zout")
    a = ap.parse_args()
    train = sorted(json.load(open(os.path.join(a.zdir, "split.json")))["train"])
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(a.zout, exist_ok=True)
    lays = {os.path.basename(f)[:-len("_layout.json")]: json.load(open(f))
            for f in glob.glob(os.path.join(a.scene, "*_layout.json"))}
    cross, dm = {}, []
    for clip in sorted(lays):
        trial = re.match(r"(GapJumpVault-(?:Large|Small)_\d+)", clip).group(1)
        size = trial.split("_")[0]
        cand = [t for t in train if t.startswith(size) and t != trial and clip.replace(trial, t) in lays
                and os.path.exists(os.path.join(a.zdir, clip.replace(trial, t) + "_z.npy"))]
        if not cand:
            continue
        m0 = marks(lays[clip])
        donor = min(cand, key=lambda t: float(np.abs(marks(lays[clip.replace(trial, t)]) - m0).sum()))
        dclip = clip.replace(trial, donor)
        la = lays[dclip]
        dx, dy = (la["start_root"][i] - lays[clip]["start_root"][i] for i in (0, 1))
        b, lay = load(a.scene, clip, "bridge"), load(a.scene, clip, "layout")
        shift(b, dx, dy), shift(lay, dx, dy)
        d = marks(la) - m0
        lay["start_root"], lay["end_root"] = la["start_root"], la["end_root"]
        lay["cross"] = dict(motion_of=dclip, shift_xy=[round(dx, 4), round(dy, 4)],
                            donor_minus_course=dict(pit_near=round(float(d[0]), 4), pit_far=round(float(d[1]), 4),
                                                    obstacle=round(float(d[2]), 4)))
        json.dump(b, open(os.path.join(a.out, f"{clip}_bridge.json"), "w"), indent=1)
        json.dump(lay, open(os.path.join(a.out, f"{clip}_layout.json"), "w"), indent=1)
        dst = os.path.join(a.out, f"{clip}_motion.npz")
        if os.path.lexists(dst):
            os.remove(dst)
        os.symlink(os.path.realpath(os.path.join(a.scene, f"{dclip}_motion.npz")), dst)
        np.save(os.path.join(a.zout, f"{clip}_z.npy"), np.load(os.path.join(a.zdir, f"{dclip}_z.npy")))
        cross[clip] = dclip
        dm.append(d)
    json.dump(cross, open(os.path.join(a.zout, "cross.json"), "w"), indent=1)
    m = np.abs(np.array(dm))
    print(f"{a.out}: {len(cross)} of {len(lays)} courses")
    for i, name in enumerate(("pit near edge", "pit far edge", "obstacle")):
        print(f"   stored course - real course, {name} from the start [m]: median |d| {np.median(m[:, i]):.3f}  "
              f"90 % {np.percentile(m[:, i], 90):.3f}  max {m[:, i].max():.3f}")


if __name__ == "__main__":
    main()
