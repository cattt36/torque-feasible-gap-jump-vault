"""real-site layouts that the router accepts: for a pit length and obstacle height, the start-to-pit and
pit-to-obstacle distances of the feasible library trials (jump / vault), and the layout that suits both best"""
import json, os, sys, glob, re
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_e2e as me
scene, zdir = sys.argv[1], sys.argv[2]
TH = 0.306
split = json.load(open(os.path.join(zdir, "split.json")))
alltr = sorted({re.match(r"(GapJumpVault-(?:Large|Small)_\d+)", os.path.basename(f)).group(1) for f in glob.glob(os.path.join(scene, "*_k085_layout.json"))})
lib = {t: e for t, e in me.library(scene, alltr).items() if t in set(split["train"])}
def feas(pit, h, sz):
    out = []
    for t, e in lib.items():
        if e["size"] != sz:
            continue
        s = me.select(dict(pit=pit, h=h), {t: e})
        if s["violation"] <= 1e-6:
            n, f, o = s["stored"]
            out.append((t, (n + f) / 2, o))
    return out
print("distances [m]: start (pelvis) -> mat near edge | mat far edge -> obstacle FRONT face (obstacle 0.306 m thick); n = feasible library trials")
print(" pit   h   | jump: n  start->mat (min-med-max)  mat->face (min-med-max) | vault: n  start->mat            mat->face           | one layout for both: start->mat  mat->face  (each strategy off by)")
for pit in (0.58, 0.8, 0.9, 1.0, 1.15):
    for h in (0.4, 0.5, 0.6, 0.7, 0.8):
        row = f"{pit:5.2f} {h:4.1f} |"
        fs = {}
        for sz in "SL":
            F = fs[sz] = feas(pit, h, sz)
            if not F:
                row += f"        0  {'-':^24s} {'-':^22s} |"
                continue
            near = np.array([c - pit / 2 for _, c, _ in F])
            gap = np.array([o - TH / 2 - (c + pit / 2) for _, c, o in F])
            q = lambda v: "-".join(f"{x:.2f}" for x in (v.min(), np.median(v), v.max()))
            row += f"       {len(F):2d}  {q(near):^24s} {q(gap):^22s} |"
        if fs["S"] and fs["L"]:
            d, a, b = min(((abs(a[1] - b[1]) + abs(a[2] - b[2])), a, b) for a in fs["S"] for b in fs["L"])
            c, o = (a[1] + b[1]) / 2, (a[2] + b[2]) / 2
            row += f"  {c - pit / 2:5.2f}  {o - TH / 2 - c - pit / 2:5.2f}   ({d / 2:.2f} m; {a[0][-9:]} / {b[0][-9:]})"
        print(row)
