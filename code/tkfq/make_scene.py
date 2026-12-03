"""Simulation scene of the gap-jump + vault task for the mjlab tracking env (bridge-part mechanism of
hnu_tasks/bridge.py: per-clip mocap boxes of fixed size, placed from <clip>_bridge.json).

The pit needs real depth (the robot has to see it with a depth sensor), so the course is built from two
decks of height DECK_H standing on the floor; the pit is the gap between them and the reference is
raised by DECK_H.  The vault obstacle stands on the second deck:
  size L  block            box under the top face of the vaulting block
  size S  bar + bar_base   thin wall up to the bar height and the low box it stands on
Parts that a clip does not use are parked below the floor.

Output dir: <out>/<clip>_motion.npz (raised), <clip>_bridge.json, <clip>_layout.json, clips.csv
"""
import argparse
import glob
import json
import os
import shutil

import numpy as np

DECK_H = float(os.environ.get("TKFQ_DECK_H", "0.30"))
HIDDEN_Z = -10.0
LA, LB, WY = 6.0, 7.0, 2.0          # deck half lengths (before / after the pit) and half width
BLOCK_HALF = [0.153, 0.385, 0.40]   # median size-L block in robot scale: top length 0.306, width 0.77
BAR_HALF = [0.024, 0.32, 0.25]      # size-S hurdle wall
BASE_HALF = [0.12, 0.32, 0.09]      # size-S base box


def box(center, half):
    return dict(type="box", center=[round(float(v), 4) for v in center], half=[float(v) for v in half], yaw=0.0, pitch=0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--all", action="store_true", help="also clips that failed the stage-1 QC")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rows = [["clip", "size", "subject", "frames_50hz", "pit_len", "pit_x_near", "obst_kind", "obst_x", "obst_top", "hand_support"]]
    for size in "LS":
        for f in sorted(glob.glob(os.path.join(args.ref, size, "*_report.json"))):
            rep = json.load(open(f))
            if not rep["qc_pass"] and not args.all:
                continue
            key = rep["trial"]
            lay = json.load(open(f.replace("_report.json", "_layout.json")))
            m = dict(np.load(f.replace("_report.json", "_motion.npz")))
            m["body_pos_w"] = m["body_pos_w"].copy()
            m["body_pos_w"][..., 2] += DECK_H
            np.savez_compressed(os.path.join(args.out, f"{key}_motion.npz"), **m)
            pit, ob = lay["pit"], lay["obstacle"]
            yc = float(np.median(m["body_pos_w"][:, 0, 1]))
            hid = [0.0, 0.0, HIDDEN_Z]
            top = DECK_H + ob["top_z"]
            parts = {
                "deck_a": box([pit["x_near"] - LA, yc, DECK_H / 2], [LA, WY, DECK_H / 2]),
                "deck_b": box([pit["x_far"] + LB, yc, DECK_H / 2], [LB, WY, DECK_H / 2]),
                "block": box([ob["x"], ob["y"], top - BLOCK_HALF[2]] if size == "L" else hid, BLOCK_HALF),
                "bar": box([ob["x"], ob["y"], top - BAR_HALF[2]] if size == "S" else hid, BAR_HALF),
                "bar_base": box([ob["x"], ob["y"], DECK_H + ob.get("base_h", 0.16) - BASE_HALF[2]] if size == "S" else hid, BASE_HALF),
            }
            json.dump(dict(clip=key, size=size, deck_h=DECK_H, parts=parts, pit=pit, obstacle=ob,
                           hand_support=lay["hand_support"]), open(os.path.join(args.out, f"{key}_bridge.json"), "w"), indent=1)
            shutil.copy(f.replace("_report.json", "_layout.json"), os.path.join(args.out, f"{key}_layout.json"))
            rows.append([key, size, rep["subject"], len(m["joint_pos"]), pit["length"], pit["x_near"], ob["kind"], ob["x"], ob["top_z"],
                         int(lay["hand_support"] is not None)])
    with open(os.path.join(args.out, "clips.csv"), "w") as fo:
        fo.write("\n".join(",".join(map(str, r)) for r in rows) + "\n")
    print("clips:", len(rows) - 1, "deck height", DECK_H)


if __name__ == "__main__":
    main()
