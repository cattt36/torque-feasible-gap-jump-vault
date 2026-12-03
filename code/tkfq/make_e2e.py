"""End-to-end course test for GapJumpVault (framework integration, ): random courses, a router that
selects the stored motion from the measured course, scenes for eval_gapvault.py.

  python make_e2e.py <library scene dir> <z table dir> <out scene dir> <out z dir> [--n 1000] [--mode family|grid]
                     [--seed 0] [--jitter 0.2] [--tol 0.4]

Course = what a one-shot measurement at the standing start gives (robot scale, from the start position):
  near   distance to the near edge of the pit (mat)        pit   pit (mat) length
  obs    distance to the obstacle centre                    h     obstacle top height
Library = the train trials of the latent split (z tables), each stored at the course scales k = 0.70 / 0.85 / 1.0
(landmarks interpolated linearly in k) and usable for obstacle heights top + [-0.15, +0.10] (Large, vault) or
top + [0, +0.30] (Small, jump).

Router (select): for every library trial the scale k at which its stored mat is MARGIN (0.1 m) longer than the
measured pit; the trial is feasible if k is within 0.70-1.0 and the height within its range; among the feasible
trials the one whose stored course is closest (|pit centre| + |obstacle| difference) is taken.  No feasible trial
or a difference above --tol -> refuse.  The strategy (jump / vault) is the size of the selected trial.

--mode family  courses from the family of the captured courses: a random trial (all 57, also held-out ones), random
               k and height within the trained range, pit shortened by MARGIN, pit and obstacle moved by +-jitter.
--mode grid    pit length 0.5-1.6 m x obstacle height 0.3-1.0 m uniformly, also outside the passable range; the
               router is forced to its best guess (smallest range violation) so that the map shows where it fails.
--mode grid2   as grid, but the distances do not depend on the forced strategy: those of a random train trial of the
               WHOLE library (jump or vault) at the scale that fits the pit, moved by +-jitter each, so --force S and
               --force L with the same seed give the SAME courses: every course is run once with the best jump and once with the best vault trial
               (router3.py fits and tests the final router on such pairs).

Output per accepted (or forced) course, named <selected trial>_e<number>: motion (link to the stored clip of the
selected trial at the nearest stored k / height: clock, start pose, reference of the explicit-reference student),
bridge / layout json with the real course, z table of the selected trial; <out scene dir>/e2e_index.json.
"""
import argparse
import glob
import json
import os
import re

import numpy as np

KS = (0.70, 0.85, 1.00)
DH = {"L": (-0.15, 0.10), "S": (0.0, 0.30)}
MARGIN = 0.10
# selection rule "v3": range violation and distance mismatch are traded off, with the asymmetric distance
# tolerance measured on set e2ej5 (e2e_dist.py): a run-up shorter than stored and a pit -> obstacle stretch longer than
# stored hurt, the opposite directions hardly do.  Accepted if violation <= VTOL and both mismatches inside RUN_OK / GAP_OK.
RULE = "v1"   # "r3" (router3.py): trial within a strategy = lowest score among the trials inside the distance windows
RUN_OK, GAP_OK, VTOL = (-0.10, 0.50), (-0.50, 0.20), 0.02


def dist_cost(dp, dg):
    return (3.0 * -dp if dp < 0 else 0.5 * dp) + (2.0 * dg if dg > 0 else 0.5 * -dg)


def dist_ok(s):
    return bool(RUN_OK[0] <= s["d_pit"] <= RUN_OK[1] and GAP_OK[0] <= s["d_gap"] <= GAP_OK[1])


# router r3 (sets e2er3a / e2er3b inside the validated envelope): the jump trials tolerate a much wider
# run-up mismatch than the vault trials (jump >= 86 % for -0.3 .. +0.8 m; vault needs -0.1 .. +0.5 m and falls quickly
# when the pit -> obstacle stretch is more than 0.2 m longer than stored), so the windows that decide FEASIBILITY are
# per strategy; the trial choice (rule r3) keeps the common windows above as its first preference.
WIN = {"S": ((-0.30, 0.80), (-0.50, 0.20)), "L": (RUN_OK, GAP_OK)}


def dist_feasible(s):
    (r0, r1), (g0, g1) = WIN[s["size"]]
    return bool(r0 <= s["d_pit"] <= r1 and g0 <= s["d_gap"] <= g1)


def accept3(s):
    return bool(s["violation"] <= VTOL and RUN_OK[0] <= s["d_pit"] <= RUN_OK[1] and GAP_OK[0] <= s["d_gap"] <= GAP_OK[1])


def library(scene, trials):
    out = {}
    for t in trials:
        rows, size = [], None
        for k in KS:
            f = os.path.join(scene, f"{t}_k{round(k * 100):03d}_layout.json")
            if not os.path.exists(f):
                rows = None
                break
            lay = json.load(open(f))
            x0, size = lay["start_root"][0], lay["size"]
            rows.append((lay["pit"]["x_near"] - x0, lay["pit"]["x_far"] - x0, lay["obstacle"]["x"] - x0, lay["obstacle"]["top_z"]))
        if rows:
            out[t] = dict(size=size, m=np.array(rows))
    return out


def at(e, k):
    """near edge, far edge, obstacle centre (from the start), obstacle top of the stored course at scale k"""
    return np.array([np.interp(k, KS, e["m"][:, i]) for i in range(4)])


def select(c, lib):
    best = None
    for t, e in lib.items():
        mat = e["m"][:, 1] - e["m"][:, 0]
        want = c["pit"] + MARGIN
        k = float(np.interp(want, mat, KS))
        lo, hi = DH[e["size"]]
        dh = c["h"] - e["m"][0, 3]
        viol = max(0.0, mat[0] - want) + max(0.0, want - mat[-1]) + max(0.0, lo - dh) + max(0.0, dh - hi)
        near, far, obs, _ = at(e, k)
        cost = 0.0 if c.get("near") is None else abs(c["near"] + c["pit"] / 2 - (near + far) / 2) + abs(c["obs"] - obs)
        dp = 0.0 if c.get("near") is None else c["near"] + c["pit"] / 2 - (near + far) / 2
        dg = 0.0 if c.get("near") is None else (c["obs"] - obs) - dp
        cand = dict(trial=t, size=e["size"], k=k, dh=float(np.clip(dh, lo, hi)), violation=round(float(viol), 4),
                    cost=round(float(cost), 4), stored=[float(near), float(far), float(obs)],
                    d_pit=round(float(dp), 4), d_gap=round(float(dg), 4), score=round(float(3.0 * viol + dist_cost(dp, dg)), 4))
        key = {"v3": lambda s: (not accept3(s), s["score"]), "r3": lambda s: (not dist_ok(s), s["score"])}.get(
            RULE, lambda s: (s["violation"], s["cost"]))
        if best is None or key(cand) < key(best):
            best = cand
    return best


def tag(dh):
    c = int(round(dh * 100 / 5.0)) * 5
    return "" if c == 0 else f"_h{'p' if c > 0 else 'm'}{abs(c):02d}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene")
    ap.add_argument("zdir")
    ap.add_argument("out")
    ap.add_argument("zout")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--mode", default="family", choices=("family", "grid", "grid2"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--jitter", type=float, default=0.2)
    ap.add_argument("--tol", type=float, default=0.4)
    ap.add_argument("--force", default="", choices=("", "S", "L"), help="grid mode: only jump (S) or only vault (L) trials")
    ap.add_argument("--course", default="", help="pit,h,near,obs [m]: this course n times (near = start to mat near edge, obs = start to obstacle centre), forced")
    ap.add_argument("--select", default="v1", choices=("v1", "v3", "r3"), help="trial selection rule (see RULE)")
    a = ap.parse_args()
    global RULE
    RULE = a.select
    ok = (lambda s: accept3(s)) if RULE in ("v3", "r3") else (lambda s: s["violation"] <= 1e-6 and s["cost"] <= a.tol)
    rng = np.random.default_rng(a.seed)
    split = json.load(open(os.path.join(a.zdir, "split.json")))
    alltr = sorted({re.match(r"(GapJumpVault-(?:Large|Small)_\d+)", os.path.basename(f)).group(1)
                    for f in glob.glob(os.path.join(a.scene, "*_k085_layout.json"))})
    full = library(a.scene, alltr)
    lib = {t: e for t, e in full.items() if t in set(split["train"])}
    whole = [lib[t] for t in sorted(lib)]                                # train library before --force (grid2)
    if a.force:
        lib = {t: e for t, e in lib.items() if e["size"] == a.force}
    print(f"library: {len(lib)} train trials ({sum(e['size'] == 'L' for e in lib.values())} vault, "
          f"{sum(e['size'] == 'S' for e in lib.values())} jump); course trials {len(full)}")
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(a.zout, exist_ok=True)
    index, n_ref = [], 0
    for i in range(a.n):
        if a.course:                                 # one given course (a real site), small placement jitter
            pit, h, near, obs = (float(v) for v in a.course.split(","))
            c = dict(pit=pit, h=h, near=float(near + rng.uniform(-a.jitter, a.jitter)), obs=float(obs + rng.uniform(-a.jitter, a.jitter)))
            s = select(c, lib)
            accept = True
        elif a.mode == "family":
            base = alltr[rng.integers(len(alltr))]
            e = full[base]
            kb = rng.uniform(KS[0], KS[-1])
            near, far, obs, top = at(e, kb)
            lo, hi = DH[e["size"]]
            c = dict(pit=float(far - near - MARGIN), h=float(top + rng.uniform(lo, hi)),
                     near=float(near + MARGIN / 2 + rng.uniform(-a.jitter, a.jitter)),
                     obs=float(obs + rng.uniform(-a.jitter, a.jitter)), base=base, base_k=float(kb),
                     base_held_out=base not in lib)
            s = select(c, lib)
            accept = ok(s)
        elif a.mode == "grid2":
            c = dict(pit=float(rng.uniform(0.5, 1.6)), h=float(rng.uniform(0.3, 1.0)))
            e = whole[rng.integers(len(whole))]
            near, far, obs, _ = at(e, float(np.interp(c["pit"] + MARGIN, e["m"][:, 1] - e["m"][:, 0], KS)))
            c["near"] = float(near + (far - near - c["pit"]) / 2 + rng.uniform(-a.jitter, a.jitter))
            c["obs"] = float(obs + rng.uniform(-a.jitter, a.jitter))
            s = select(c, lib)
            accept = True                            # forced
        else:
            c = dict(pit=float(rng.uniform(0.5, 1.6)), h=float(rng.uniform(0.3, 1.0)))
            s = select(c, lib)                       # best guess from pit length and height alone
            c["near"] = float(s["stored"][0] + (s["stored"][1] - s["stored"][0] - c["pit"]) / 2
                              + rng.uniform(-a.jitter, a.jitter))
            c["obs"] = float(s["stored"][2] + rng.uniform(-a.jitter, a.jitter))
            s = select(c, lib)
            accept = True                            # forced; in_range tells whether the router would accept
        rec = dict(course=c, selected=s, in_range=bool(ok(s)), clip=None)
        index.append(rec)
        if not accept:
            n_ref += 1
            continue
        t, size = s["trial"], s["size"]
        kq = min(KS, key=lambda v: abs(v - s["k"]))
        tmpl = f"{t}_k{round(kq * 100):03d}{tag(s['dh'])}"
        if not os.path.exists(os.path.join(a.scene, f"{tmpl}_bridge.json")):
            tmpl = f"{t}_k{round(kq * 100):03d}"
        b = json.load(open(os.path.join(a.scene, f"{tmpl}_bridge.json")))
        lay = json.load(open(os.path.join(a.scene, f"{tmpl}_layout.json")))
        x0 = lay["start_root"][0]
        xn, xf, xo = x0 + c["near"], x0 + c["near"] + c["pit"], x0 + c["obs"]
        mats = sorted(n for n in b["parts"] if n.startswith("mat_"))
        half = b["parts"][mats[0]]["half"][0]
        lo, hi = xn + half, xf - half
        if hi < lo:
            lo = hi = 0.5 * (xn + xf)
        for j, n in enumerate(mats):
            b["parts"][n]["center"][0] = round(lo + (hi - lo) * j / (len(mats) - 1), 4)
        p = b["parts"]["block" if size == "L" else "box20"]
        p["center"][0], p["center"][2] = round(xo, 4), round(c["h"] - p["half"][2], 4)
        for meta in (b, lay):
            meta["pit"].update(x_near=round(xn, 4), x_far=round(xf, 4), length=round(c["pit"], 4),
                               tape_near=round(xn, 4), tape_far=round(xf, 4), tape_length=round(c["pit"], 4))
            meta["obstacle"].update(x=round(xo, 4), top_z=round(c["h"], 4))
        name = f"{t}_e{i:04d}"
        b["clip"], lay["trial"] = name, name
        lay["e2e"] = dict(course=c, selected=s, template=tmpl, in_range=rec["in_range"])
        json.dump(b, open(os.path.join(a.out, f"{name}_bridge.json"), "w"), indent=1)
        json.dump(lay, open(os.path.join(a.out, f"{name}_layout.json"), "w"), indent=1)
        dst = os.path.join(a.out, f"{name}_motion.npz")
        if os.path.lexists(dst):
            os.remove(dst)
        os.symlink(os.path.realpath(os.path.join(a.scene, f"{tmpl}_motion.npz")), dst)
        np.save(os.path.join(a.zout, f"{name}_z.npy"), np.load(os.path.join(a.zdir, f"{tmpl}_z.npy")))
        rec["clip"] = name
    json.dump(index, open(os.path.join(a.out, "e2e_index.json"), "w"), indent=1)
    acc = [r for r in index if r["clip"]]
    cost = np.array([r["selected"]["cost"] for r in acc])
    print(f"{a.out}: {len(acc)} courses written, {n_ref} refused; in range {sum(r['in_range'] for r in index)} of {len(index)}; "
          f"strategy vault {sum(r['selected']['size'] == 'L' for r in acc)} / jump {sum(r['selected']['size'] == 'S' for r in acc)}; "
          f"stored-course difference median {np.median(cost):.3f} m, 90 % {np.percentile(cost, 90):.3f} m, max {cost.max():.3f} m")
    if a.mode == "family" and not a.course:
        own = sum(r["selected"]["trial"] == r["course"]["base"] for r in acc)
        print(f"   base trial held out: {sum(r['course']['base_held_out'] for r in acc)}; router took the base trial itself: {own}")


if __name__ == "__main__":
    main()
