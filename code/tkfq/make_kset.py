"""One training set from several course scalings (make_course.py k = pit length / run-up speed factor): every clip
appears once per k, so that a single policy covers the pit lengths.  Motions are linked, the scene files copied
with the new clip name <clip>_k085.

Usage: python make_kset.py <data_root> <ref_tag> <out_scene_dir> 0.70 0.85 1.0
   reads <data_root>/ref_<ref_tag>_k<k>/GapJumpVault
"""
import glob
import json
import os
import sys


def main():
    root, tag, out = sys.argv[1:4]
    tag, _, lt = tag.partition("+")  # v5+r088: layout variant sets ref_v5r088_k<k>, clip names <clip>_k085_r088
    os.makedirs(out, exist_ok=True)
    n = 0
    for k in sys.argv[4:]:
        src = os.path.join(root, f"ref_{tag}{lt}_k{k}", "GapJumpVault")
        sfx = f"_k{round(float(k) * 100):03d}" + (f"_{lt}" if lt else "")
        lens = []
        for f in sorted(glob.glob(os.path.join(src, "*_bridge.json"))):
            clip = os.path.basename(f)[:-len("_bridge.json")]
            b, lay = json.load(open(f)), json.load(open(os.path.join(src, f"{clip}_layout.json")))
            name = clip + sfx
            b["clip"], b["source_clip"], lay["trial"], lay["source_clip"] = name, clip, name, clip
            json.dump(b, open(os.path.join(out, f"{name}_bridge.json"), "w"), indent=1)
            json.dump(lay, open(os.path.join(out, f"{name}_layout.json"), "w"), indent=1)
            dst = os.path.join(out, f"{name}_motion.npz")
            if os.path.lexists(dst):
                os.remove(dst)
            os.symlink(os.path.abspath(os.path.join(src, f"{clip}_motion.npz")), dst)
            lens.append((b["size"], b["pit"]["length"]))
            n += 1
        for s in "LS":
            v = [x[1] for x in lens if x[0] == s]
            print(f"   k {k} {s}: {len(v)} clips, mat length {min(v):.2f}-{max(v):.2f} m (mean {sum(v) / len(v):.2f})")
    print(f"{out}: {n} clips")


if __name__ == "__main__":
    main()
