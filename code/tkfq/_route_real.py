"""dry run: the router (make_e2e.select) on a course measured by course_measure.py on the real site"""
import json, os, sys, glob, re
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_e2e as me
scene, zdir = sys.argv[1], sys.argv[2]
split = json.load(open(os.path.join(zdir, "split.json")))
alltr = sorted({re.match(r"(GapJumpVault-(?:Large|Small)_\d+)", os.path.basename(f)).group(1) for f in glob.glob(os.path.join(scene, "*_k085_layout.json"))})
lib = {t: e for t, e in me.library(scene, alltr).items() if t in set(split["train"])}
print("library", len(lib), "trials; stored courses at k = 0.70 / 1.00 (near, far, obstacle centre, top):")
for sz in "SL":
    m = np.array([[e["m"][0], e["m"][-1]] for e in lib.values() if e["size"] == sz])
    print(f"  {sz}: k0.70 median {np.round(np.median(m[:, 0], 0), 2)}  k1.00 median {np.round(np.median(m[:, 1], 0), 2)}")
for name, c in (("real c5 (box 0.61, custom thickness 0.31 assumed)", dict(pit=1.15, h=0.61, near=2.165, obs=8.275 + 0.153)),
                ("real c8 (box 0.81)", dict(pit=1.15, h=0.81, near=2.165, obs=8.273 + 0.153)),
                ("real c5 as read by the LiDAR (pit 1.18, top 0.638)", dict(pit=1.18, h=0.638, near=2.165, obs=8.275 + 0.153)),
                ("real c8 as read by the LiDAR (pit 1.18, top 0.856)", dict(pit=1.18, h=0.856, near=2.165, obs=8.273 + 0.153))):
    print("\n" + name, c)
    for sz in "SL":
        sub = {t: e for t, e in lib.items() if e["size"] == sz}
        s = me.select(c, sub)
        print(f"  best {'jump ' if sz == 'S' else 'vault'}: {s['trial']} k {s['k']:.2f} dh {s['dh']:+.2f} violation {s['violation']} cost {s['cost']} stored near/far/obs {np.round(s['stored'], 2)}")
    s = me.select(c, lib)
    print(f"  router v1: {s['trial']} ({'vault' if s['size'] == 'L' else 'jump'}), accept {s['violation'] <= 1e-6 and s['cost'] <= 0.4}")
    # where should the robot stand so that the pit centre matches the stored course, and what is left for the obstacle
    for sz in "SL":
        best = None
        for t, e in lib.items():
            if e["size"] != sz:
                continue
            for shift in np.arange(-1.5, 1.51, 0.05):          # robot starts `shift` further back
                cc = dict(c, near=c["near"] + shift, obs=c["obs"] + shift)
                s2 = me.select(cc, {t: e})
                if best is None or (s2["violation"], s2["cost"]) < (best[0]["violation"], best[0]["cost"]):
                    best = (s2, shift)
        s2, shift = best
        print(f"  with a free start line, best {'jump ' if sz == 'S' else 'vault'}: start {shift:+.2f} m further back, {s2['trial']} k {s2['k']:.2f} violation {s2['violation']} cost {s2['cost']}")
