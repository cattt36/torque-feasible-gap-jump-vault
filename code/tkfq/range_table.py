"""Table of the passable-range sweep (range_sweep.sh): rows = obstacle top change, columns = mat length change.

Usage: python range_table.py <runs/expert_eval/range_<run>> [--metric success_rate|success_no_body_contact]
"""
import argparse
import glob
import json
import os
import re

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--metric", default="success_rate")
    args = ap.parse_args()
    res = {}
    for f in glob.glob(os.path.join(args.dir, "dh*_dl*", "eval_GapJumpVault.json")):
        m = re.search(r"dh([-+0-9.]+)_dl([-+0-9.]+)", f)
        s = json.load(open(f))
        for size in ("Large", "Small"):
            v = [c[args.metric] for c in s["clips"] if f"-{size}_" in c["clip"]]
            res[(size, float(m.group(1)), float(m.group(2)))] = (float(np.mean(v)) if v else float("nan"), len(v))
    for size in ("Large", "Small"):
        dhs = sorted({k[1] for k in res if k[0] == size}, reverse=True)
        dls = sorted({k[2] for k in res if k[0] == size})
        print(f"== {size}: {args.metric} [%], rows = obstacle top change [cm], columns = mat length change [cm]")
        print("         " + "".join(f"{dl * 100:+7.0f}" for dl in dls))
        for dh in dhs:
            row = "".join(f"{res[(size, dh, dl)][0] * 100:7.0f}" if (size, dh, dl) in res else "      -" for dl in dls)
            print(f"   {dh * 100:+5.0f} " + row)


if __name__ == "__main__":
    main()
