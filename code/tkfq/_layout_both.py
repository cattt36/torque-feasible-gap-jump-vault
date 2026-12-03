"""one real layout for BOTH strategies (the instruction decides): distance rule from the e2ej5 test (e2e_dist.py):
run-up 0 .. +0.35 m longer than stored, pit -> obstacle stretch -0.35 .. +0.10 m of the stored one (safe box; the
student holds >= ~88 % deploy in -0.1 .. +0.5 / -0.5 .. +0.2).  Strategy ranges = validated envelope of router v2."""
import json, os, sys, glob, re
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_e2e as me
scene, zdir = sys.argv[1], sys.argv[2]
TH = 0.306
RUN, GAP = (0.0, 0.35), (-0.35, 0.10)
split = json.load(open(os.path.join(zdir, "split.json")))
alltr = sorted({re.match(r"(GapJumpVault-(?:Large|Small)_\d+)", os.path.basename(f)).group(1) for f in glob.glob(os.path.join(scene, "*_k085_layout.json"))})
lib = {t: e for t, e in me.library(scene, alltr).items() if t in set(split["train"])}
def cands(pit, h, sz):
    S = [me.select(dict(pit=pit, h=h), {t: e}) for t, e in lib.items() if e["size"] == sz]
    v0 = min(s["violation"] for s in S)
    return [(s["trial"][-9:], (s["stored"][0] + s["stored"][1]) / 2 - pit / 2, s["stored"][2] - TH / 2 - (s["stored"][0] + s["stored"][1]) / 2 - pit / 2, s["violation"])
            for s in S if s["violation"] <= v0 + 0.02]          # (trial, stored start->near edge, stored far edge->face)
print("pit   h  | start->mat near edge | mat far edge->box face | jump trial (run, gap off) | vault trial (run, gap off) | pairs that fit")
for pit in (0.9, 1.0, 1.1, 1.15, 1.2, 1.3):
    for h in (0.5, 0.6, 0.7):
        if h < 0.6 and pit > 1.4:
            continue
        best, n = None, 0
        for a in cands(pit, h, "S"):
            for b in cands(pit, h, "L"):
                lo_n, hi_n = max(a[1], b[1]) + RUN[0], min(a[1], b[1]) + RUN[1]
                lo_g, hi_g = max(a[2], b[2]) + GAP[0], min(a[2], b[2]) + GAP[1]
                if lo_n <= hi_n and lo_g <= hi_g:
                    n += 1
                    slack = min(hi_n - lo_n, hi_g - lo_g)
                    if best is None or slack > best[0]:
                        best = (slack, (lo_n + hi_n) / 2, (lo_g + hi_g) / 2, a, b)
        if best is None:
            print(f"{pit:4.2f} {h:3.1f} |  no pair of trials fits")
            continue
        _, near, gap, a, b = best
        print(f"{pit:4.2f} {h:3.1f} |        {near:5.2f}         |         {gap:5.2f}          | {a[0]} ({near - a[1]:+.2f}, {gap - a[2]:+.2f}) v{a[3]:.2f} | {b[0]} ({near - b[1]:+.2f}, {gap - b[2]:+.2f}) v{b[3]:.2f} | {n}")
