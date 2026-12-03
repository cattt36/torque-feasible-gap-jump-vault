"""Results of a multi-geometry teacher or student per course scaling k (make_kset.py clips <clip>_k085) and obstacle
height change dh (make_augset.py clips <clip>_hp05 / _hm10).

Usage: python aug_table.py <eval_dir> <scene_dir>
One line per size, k and dh: mat length [m], obstacle top [m], clips, completion, completion without body contact,
hand peak (median over the clips), share of the completed runs without a saturated torque step.
Works for clean and disturbed evaluations (eval_GapJumpVault[_push_noise].json, rollout_<clip>[_push].npz).
"""
import glob
import json
import os
import re
import sys

import numpy as np


def main():
    ev, scene = sys.argv[1], sys.argv[2]
    s = json.load(open(sorted(glob.glob(os.path.join(ev, "eval_GapJumpVault*.json")))[0]))
    sfx = "_push" if s["push"] else ""
    rows = {}
    for c in s["clips"]:
        clip = c["clip"]
        m = re.search(r"_h([pm])(\d+)$", clip)
        dh = 0 if not m else (1 if m.group(1) == "p" else -1) * int(m.group(2))
        mk = re.search(r"_k(\d{3})(?:_[rg]\d{3})?(?:_h[pm]\d+)?$", clip)
        k = mk.group(1) if mk else "-"
        size = "Large" if "-Large_" in clip else "Small"
        lay = json.load(open(os.path.join(scene, f"{clip}_layout.json")))
        top, mat = lay["obstacle"]["top_z"], lay.get("pit", {}).get("length", float("nan"))
        nosat = None
        f = os.path.join(ev, f"rollout_{clip}{sfx}.npz")
        if os.path.exists(f):
            z = np.load(f, allow_pickle=True)
            v = z["valid"] & z["success"][None]
            back = np.zeros_like(v)
            back[:-1] = z["frame"][1:] < z["frame"][:-1]
            v = v & ~(np.cumsum(back, 0) > 0)
            sat = ((z["tau_ratio"] >= 0.99) & v).any(0)
            nosat = (int((z["success"] & ~sat).sum()), int(z["success"].sum()))
        rows.setdefault((size, k, dh), []).append((c["success_rate"], c["success_no_body_contact"], c.get("hand_peak_bw") or 0.0, top, mat, nosat))
    print(f"{ev}: overall completion {s['success_rate'] * 100:.1f}% (push {s['push']}, noise {s['noise']})")
    print("   size     k   dh[cm]  mat[m]  top[m]  clips  completed  no body contact  hand peak med [BW]  no saturated step (of completed)")
    for (size, k, dh), r in sorted(rows.items()):
        a = np.array([x[:5] for x in r], dtype=float)
        ns = [x[5] for x in r if x[5] is not None]
        nst = f"{100 * sum(x[0] for x in ns) / max(sum(x[1] for x in ns), 1):5.0f}%" if ns else "    -"
        print(f"   {size}  {k:>4s}  {dh:+5d}   {a[:, 4].mean():.2f}    {a[:, 3].mean():.2f}   {len(r):4d}   {a[:, 0].mean() * 100:6.1f}%   "
              f"{a[:, 1].mean() * 100:10.1f}%   {np.median(a[:, 2]):14.2f}      {nst}")


if __name__ == "__main__":
    main()
