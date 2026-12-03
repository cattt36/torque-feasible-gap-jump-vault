"""Training set with several obstacle heights per clip (geometry augmentation, step 1 of the passable-range work).

Every clip of the source set appears once per height change dh: the obstacle top is moved by dh and the reference is
moved with it during the flight over the obstacle (make_variants.adapt_motion).  dh = 0 is the source clip itself.
Clip names: <clip>_hp05 (+5 cm), <clip>_hm10 (-10 cm), <clip> (unchanged).  Robot scale.

Usage: python make_augset.py <src_scene_dir> <out_scene_dir> --large=-0.10,-0.05,0,0.05,0.10 --small=0,0.05,0.10,0.15
"""
import argparse
import glob
import json
import os

from make_variants import adapt_motion, vary


def tag(dh):
    return "" if dh == 0 else f"_h{'p' if dh > 0 else 'm'}{abs(round(dh * 100)):02d}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--large", default="-0.10,-0.05,0,0.05,0.10")
    ap.add_argument("--small", default="0,0.05,0.10,0.15")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    dhs = {"L": [float(x) for x in args.large.split(",")], "S": [float(x) for x in args.small.split(",")]}
    n = {}
    for f in sorted(glob.glob(os.path.join(args.src, "*_bridge.json"))):
        clip = os.path.basename(f)[:-len("_bridge.json")]
        size = json.load(open(f))["size"]
        for dh in dhs[size]:
            b = json.load(open(f))
            lay = json.load(open(os.path.join(args.src, f"{clip}_layout.json")))
            x_obs = lay["obstacle"]["x"]
            if not (vary(b, dh, 0.0) and vary(lay, dh, 0.0)):
                continue
            name = clip + tag(dh)
            b["clip"], b["source_clip"] = name, clip
            lay["trial"], lay["source_clip"] = name, clip
            dst, src = os.path.join(args.out, f"{name}_motion.npz"), os.path.abspath(os.path.join(args.src, f"{clip}_motion.npz"))
            if os.path.lexists(dst):
                os.remove(dst)
            if dh != 0:
                k_to, k_ld = adapt_motion(src, dst, x_obs, dh)
                lay["variant"].update(adapted=True, flight_frames=[k_to, k_ld])
            else:
                os.symlink(src, dst)
            json.dump(b, open(os.path.join(args.out, f"{name}_bridge.json"), "w"), indent=1)
            json.dump(lay, open(os.path.join(args.out, f"{name}_layout.json"), "w"), indent=1)
            n[(size, dh)] = n.get((size, dh), 0) + 1
    for (size, dh), c in sorted(n.items()):
        print(f"   {size} dh {dh * 100:+4.0f} cm: {c} clips")
    print(f"{args.out}: {sum(n.values())} clips")


if __name__ == "__main__":
    main()
