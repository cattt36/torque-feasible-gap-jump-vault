"""Copy of a GapJumpVault scene set with a wider obstacle (robot scale).  Motions are linked, not copied.

  python make_wide.py <src scene dir> <dst scene dir> --width 1.4 [--length 0.306]

Only the lateral size of the cuboid obstacle changes (bridge.json parts `block` / `box20`, layout obstacle.width),
with --length also its length along the runway (the same for the Large and the Small obstacle);
its centre, length and height stay.
"""
import argparse
import glob
import json
import os


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--width", type=float, default=1.4)
    ap.add_argument("--length", type=float, default=None, help="one obstacle length (along the runway) for both sizes")
    a = ap.parse_args()
    os.makedirs(a.dst, exist_ok=True)
    n = 0
    for f in sorted(glob.glob(os.path.join(a.src, "*_motion.npz"))):
        clip = os.path.basename(f).replace("_motion.npz", "")
        dst = os.path.join(a.dst, os.path.basename(f))
        if not os.path.exists(dst):
            os.symlink(os.path.abspath(f), dst)
        b = json.load(open(os.path.join(a.src, f"{clip}_bridge.json")))
        for k in ("block", "box20"):
            b["parts"][k]["half"][1] = a.width / 2
            if a.length:
                b["parts"][k]["half"][0] = a.length / 2
        if isinstance(b.get("obstacle"), dict) and "width" in b["obstacle"]:
            b["obstacle"]["width"] = a.width
        json.dump(b, open(os.path.join(a.dst, f"{clip}_bridge.json"), "w"), indent=1)
        lay = json.load(open(os.path.join(a.src, f"{clip}_layout.json")))
        lay["obstacle"]["width"] = a.width
        if a.length:
            lay["obstacle"]["len_top"] = lay["obstacle"]["len_base"] = a.length
        json.dump(lay, open(os.path.join(a.dst, f"{clip}_layout.json"), "w"), indent=1)
        n += 1
    print(f"{a.dst}: {n} clips, obstacle width {a.width} m, length {a.length or 'unchanged'}")


if __name__ == "__main__":
    main()
