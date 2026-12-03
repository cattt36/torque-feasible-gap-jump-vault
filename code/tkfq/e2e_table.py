"""Success map of an end-to-end course test (make_e2e.py scenes evaluated with eval_gapvault.py, physical criterion).

  python e2e_table.py <eval dir> <e2e scene dir>

Rows: obstacle height bins, columns: pit length bins; each cell: success % (number of courses, strategy j = jump /
v = vault / m = mixed).  Courses outside the range of the router (forced) are also listed separately.
"""
import glob
import json
import os
import sys

import numpy as np


def main():
    ev, scene = sys.argv[1:3]
    s = json.load(open(sorted(glob.glob(os.path.join(ev, "eval_GapJumpVault*.json")))[0]))
    idx = {r["clip"]: r for r in json.load(open(os.path.join(scene, "e2e_index.json"))) if r["clip"]}
    rows = [(idx[c["clip"]], c["success_rate"]) for c in s["clips"] if c["clip"] in idx]
    print(f"{ev}: overall {s['success_rate'] * 100:.1f}% (push {s['push']}, noise {s['noise']}), {len(rows)} courses")
    for name, sel in (("in range", lambda r: r["in_range"]), ("out of range (forced)", lambda r: not r["in_range"]),
                      ("in range, jump", lambda r: r["in_range"] and r["selected"]["size"] == "S"),
                      ("in range, vault", lambda r: r["in_range"] and r["selected"]["size"] == "L"),
                      ("in range, course of a held-out trial", lambda r: r["in_range"] and r["course"].get("base_held_out", False)),
                      ("in range, stored course differs > 0.2 m", lambda r: r["in_range"] and r["selected"]["cost"] > 0.2)):
        v = [x for r, x in rows if sel(r)]
        if v:
            print(f"   {name:42s} {np.mean(v) * 100:5.1f}%  ({len(v)} courses)")
    pe, he = np.arange(0.5, 1.61, 0.1), np.arange(0.3, 1.01, 0.1)
    print("   top[m] \\ pit[m] " + "".join(f"{pe[j]:.1f}-{pe[j + 1]:.1f}   " for j in range(len(pe) - 1)))
    for i in range(len(he) - 2, -1, -1):
        line = f"   {he[i]:.1f}-{he[i + 1]:.1f}        "
        for j in range(len(pe) - 1):
            cell = [(r, x) for r, x in rows if pe[j] <= r["course"]["pit"] < pe[j + 1] and he[i] <= r["course"]["h"] < he[i + 1]]
            if not cell:
                line += "    .      "
                continue
            st = {r["selected"]["size"] for r, _ in cell}
            line += f"{np.mean([x for _, x in cell]) * 100:4.0f}{'m' if len(st) > 1 else ('v' if 'L' in st else 'j')}({len(cell):2d})  "
        print(line)


if __name__ == "__main__":
    main()
