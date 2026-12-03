"""Copy of a GapJumpVault scene set whose REAL mat (the pit) is shorter by a margin at each end.  Motions are linked.

  python make_margin.py <src scene dir> <dst scene dir> --margin 0.05

Simulates a course map made with a safety margin: the robot is told a pit that is `margin` longer at each end than the
real one.  The layout files (and so the reference motion / latent chosen for the clip) keep the original pit; only the
physical mat pieces in *_bridge.json move inwards.  Evaluate with HNU_SCAN_INFL=<margin>, which lets the height scan
show the original (longer) pit again.  Pieces are 0.4 m long, so a real pit cannot get shorter than 0.4 m.
"""
import argparse
import glob
import json
import os


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--margin", type=float, default=0.05)
    a = ap.parse_args()
    os.makedirs(a.dst, exist_ok=True)
    n = clamped = 0
    for f in sorted(glob.glob(os.path.join(a.src, "*_motion.npz"))):
        clip = os.path.basename(f).replace("_motion.npz", "")
        dst = os.path.join(a.dst, os.path.basename(f))
        if not os.path.exists(dst):
            os.symlink(os.path.abspath(f), dst)
        b = json.load(open(os.path.join(a.src, f"{clip}_bridge.json")))
        mats = sorted(k for k in b["parts"] if k.startswith("mat_"))
        cs = [b["parts"][k]["center"][0] for k in mats]
        c0, c1 = min(cs) + a.margin, max(cs) - a.margin
        if c0 > c1:
            c0 = c1 = (c0 + c1) / 2
            clamped += 1
        for i, k in enumerate(mats):
            b["parts"][k]["center"][0] = round(c0 + (c1 - c0) * i / max(len(mats) - 1, 1), 4)
        b["map_margin"] = a.margin
        json.dump(b, open(os.path.join(a.dst, f"{clip}_bridge.json"), "w"), indent=1)
        with open(os.path.join(a.src, f"{clip}_layout.json")) as s, open(os.path.join(a.dst, f"{clip}_layout.json"), "w") as d:
            d.write(s.read())
        n += 1
    print(f"{a.dst}: {n} clips, real mat shorter by {a.margin} m at each end ({clamped} clips at the 0.4 m minimum)")


if __name__ == "__main__":
    main()
