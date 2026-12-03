"""Router r3 for GapJumpVault: the single router of the chain instruction -> z_sem -> ROUTER -> z_skill.

  python router3.py fit   --students a,b,c --sets e2er3a,e2er3b --out envelope_r3.json [--succ 0.85] [--leg 0.10]
  python router3.py test  --students a,b,c --sets e2er3c --envelope envelope_r3.json
  python router3.py route <library scene dir> <z table dir> --envelope envelope_r3.json --course pit,h,near,obs [--pref jump|vault] [--strict]

Inputs of the router: the course measured once at the standing start (pit length, obstacle top height, distance
start -> pit near edge, distance start -> obstacle centre; robot scale) and the strategy the instruction asks for
("" = no preference, jump, vault).

Per strategy (jump = Small trials, vault = Large trials):
  1. trial: among the train trials of the strategy the one with the lowest score (make_e2e.select with rule r3:
     3 x range violation + asymmetric distance mismatch), trials inside the distance windows first;
  2. the strategy is feasible if (a) the distance mismatches of that trial are inside the windows of the strategy
     (make_e2e.WIN: jump tolerates more than vault) and (b) the validated envelope gives success >= succ_min and leg saturation <= leg_max at (pit, height).
Envelope: per strategy, cells of 0.1 m pit length x 0.1 m obstacle height with the success with disturbances and the
share of the completed runs with a leg joint at its torque limit, from forced-strategy runs on random courses (sets
made with make_e2e.py --mode grid2 --select r3 --force S / L), only the courses whose trial is inside the distance
windows; counts smoothed with a 3 x 3 kernel (1 2 1 / 2 4 2 / 1 2 1), read by bilinear interpolation.
Kernel model (fit --model kernel, the envelope and the windows in one): the validation courses are kept as they are,
each with pit length, obstacle height and the two distance mismatches of its selected trial; success and leg
saturation at a new course = Gaussian-kernel average over the validation courses near it in these four quantities
(bandwidths by leave-one-out likelihood); feasible if success >= succ_min, leg saturation <= leg_max and the weight of
the validation courses near it is >= nmin (no evidence -> refuse).
Decision: no feasible strategy -> refuse.  The instructed strategy if it is feasible.  Otherwise the feasible strategy
with the highest (success - leg saturation); if that overrides an instruction the decision carries overridden = True
(--strict: refuse instead).

A set name X stands for the pair of scene roots ref_XS_kall / ref_XL_kall (same courses, forced jump / vault) and the
evaluations GapJumpVault_st_<student>_X{S,L}_{cleanP,deployP} (eval_phys.sh with OTAG=_X{S,L}).
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_e2e as M  # noqa: E402
from router_v2 import HE, PE, cell, load, show  # noqa: E402

NAME = {"S": "jump", "L": "vault"}
KER = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], float)


def smooth(a):
    p = np.pad(a, 1)
    return sum(KER[i, j] * p[i:i + a.shape[0], j:j + a.shape[1]] for i in range(3) for j in range(3))


class Envelope:
    def __init__(self, path):
        e = json.load(open(path))
        self.succ_min, self.leg_max, self.meta = e["succ_min"], e["leg_max"], {k: e[k] for k in ("students", "sets", "cond")}
        self.K = None
        if "K" in e:                                 # kernel model (fit --model kernel)
            self.K = {z: {k: np.array(v) for k, v in e["K"][z].items()} for z in "SL"}
            self.bw, self.nmin = {z: np.array(e["bw"][z]) for z in "SL"}, e["nmin"]
            return
        self.t = {z: {k: np.array(e[z][k]) for k in ("succ", "leg", "weight")} for z in "SL"}
        self.pc, self.hc = (PE[:-1] + PE[1:]) / 2, (HE[:-1] + HE[1:]) / 2

    def at(self, z, pit, h):
        """(success, leg saturation, weight = smoothed number of courses) or None outside the validated grid"""
        if not (PE[0] <= pit <= PE[-1] and HE[0] <= h <= HE[-1]):
            return None
        x = float(np.clip((pit - self.pc[0]) / 0.1, 0, len(self.pc) - 1))
        y = float(np.clip((h - self.hc[0]) / 0.1, 0, len(self.hc) - 1))
        j, i = min(int(x), len(self.pc) - 2), min(int(y), len(self.hc) - 2)
        fx, fy = x - j, y - i
        out = []
        for k in ("succ", "leg", "weight"):
            m = self.t[z][k]
            out.append(float((1 - fy) * ((1 - fx) * m[i, j] + fx * m[i, j + 1]) + fy * ((1 - fx) * m[i + 1, j] + fx * m[i + 1, j + 1])))
        return tuple(out)

    def at4(self, z, pit, h, dp, dg, skip=None):
        """kernel model: (success, leg saturation, weight = effective number of validation courses near the query)"""
        k = self.K[z]
        w = np.exp(-0.5 * ((((np.array([pit, h, dp, dg]) - k["X"]) / self.bw[z]) ** 2).sum(1)))
        if skip is not None:
            w[skip] = 0.0
        s = float((w * k["s"]).sum())
        return s / max(float((w * k["n"]).sum()), 1e-9), float((w * k["g"]).sum()) / max(s, 1e-9), float(w.sum())

    def judge(self, z, sel, c):
        """feasibility record of strategy z for course c with its selected trial sel"""
        if self.K is not None:
            p, g, n = self.at4(z, c["pit"], c["h"], sel["d_pit"], sel["d_gap"])
            ok = n >= self.nmin and p >= self.succ_min and g <= self.leg_max
            why = "" if ok else (f"no validation runs near this course (weight {n:.1f})" if n < self.nmin else
                                 f"validated success {p * 100:.0f} %, leg saturation {g * 100:.0f} % "
                                 f"(run-up {sel['d_pit']:+.2f} m, pit to obstacle {sel['d_gap']:+.2f} m vs stored)")
            return dict(feasible=bool(ok), dist_ok=M.dist_feasible(sel), env_ok=bool(ok), p_succ=round(p if n >= self.nmin else 0.0, 4),
                        p_leg=round(g if n >= self.nmin else 1.0, 4), weight=round(n, 2), why=why)
        e = self.at(z, c["pit"], c["h"])
        d = M.dist_feasible(sel)
        if e is None:
            return dict(feasible=False, dist_ok=d, env_ok=False, p_succ=0.0, p_leg=1.0, why="outside the validated grid")
        env = e[0] >= self.succ_min and e[1] <= self.leg_max and e[2] >= 3
        why = [] if d else [f"distances (run-up {sel['d_pit']:+.2f} m, pit to obstacle {sel['d_gap']:+.2f} m vs stored)"]
        if not env:
            why.append(f"envelope (success {e[0] * 100:.0f} %, leg saturation {e[1] * 100:.0f} %)")
        return dict(feasible=bool(d and env), dist_ok=d, env_ok=bool(env), p_succ=round(e[0], 4), p_leg=round(e[1], 4), why="; ".join(why))


def decide(env, c, sel, pref="", strict=False):
    """sel: {"S": selected trial record, "L": ...} of make_e2e.select (rule r3).  -> decision record"""
    j = {z: env.judge(z, sel[z], c) for z in "SL"}
    ok = [z for z in "SL" if j[z]["feasible"]]
    out = dict(strategy=None, trial=None, overridden=False, judge=j)
    if not ok or (strict and pref and pref not in ok):
        out["why"] = "; ".join(f"{NAME[z]}: {j[z]['why']}" for z in "SL" if not j[z]["feasible"])
        return out
    z = pref if pref in ok else max(ok, key=lambda q: j[q]["p_succ"] - j[q]["p_leg"])
    out.update(strategy=z, trial=sel[z], overridden=bool(pref and pref != z))
    return out


class Router:
    def __init__(self, scene, zdir, envelope):
        split = json.load(open(os.path.join(zdir, "split.json")))
        lib = M.library(scene, sorted(split["train"]))
        self.lib = {z: {t: e for t, e in lib.items() if e["size"] == z} for z in "SL"}
        self.env = Envelope(envelope)

    def route(self, c, pref="", strict=False):
        M.RULE = "r3"
        return decide(self.env, c, {z: M.select(c, self.lib[z]) for z in "SL"}, pref, strict)


def pairs(students, st, conds=("deployP",)):
    """set name -> index (jump set), {(cond, z): (success [courses, runs], leg saturation [courses, runs])}"""
    res, idx = {}, {}
    for cond in conds:
        for z in "SL":
            idx[z], su, le = load(students, st + z, cond)
            res[cond, z] = (su, le)
    assert all(abs(x["course"][k] - y["course"][k]) < 1e-9 for x, y in zip(idx["S"], idx["L"]) for k in ("pit", "h", "near", "obs"))
    return idx, res


def fitk(a):
    """kernel model: the validation courses themselves (pit, height, run-up mismatch, pit -> obstacle mismatch of the
    selected trial; successes, runs, completed runs with a saturated leg joint); bandwidths by leave-one-course-out
    likelihood on a small grid"""
    students = a.students.split(",")
    out = dict(succ_min=a.succ, leg_max=a.leg, students=students, sets=a.sets, cond="deployP", nmin=a.nmin, K={}, bw={})
    for z in "SL":
        X, s, n, g = [], [], [], []
        for st in a.sets.split(","):
            idx, su, le = load(students, st + z, "deployP")
            for x, u, l in zip(idx, su, le):
                X.append([x["course"]["pit"], x["course"]["h"], x["selected"]["d_pit"], x["selected"]["d_gap"]])
                s.append(int(u.sum()))
                n.append(len(u))
                g.append(int((l & u).sum()))
        X, s, n, g = np.array(X), np.array(s, float), np.array(n, float), np.array(g, float)
        best = None
        for b1 in (0.06, 0.08, 0.10, 0.14):
            for b2 in (0.10, 0.15, 0.20, 0.30, 0.45):
                bw = np.array([b1, b1, b2, b2])
                d2 = (((X[:, None, :] - X[None, :, :]) / bw) ** 2).sum(2)
                w = np.exp(-0.5 * d2)
                np.fill_diagonal(w, 0.0)
                p = np.clip((w @ s) / np.maximum(w @ n, 1e-9), 0.01, 0.99)
                ll = float((s * np.log(p) + (n - s) * np.log(1 - p)).sum() / n.sum())
                if best is None or ll > best[0]:
                    best = (ll, bw, float(np.median(w.sum(1))))
        out["K"][z] = dict(X=X.tolist(), s=s.tolist(), n=n.tolist(), g=g.tolist())
        out["bw"][z] = best[1].tolist()
        print(f"{NAME[z]}: {len(X)} validation courses x {int(n[0])} runs; bandwidths pit / height {best[1][0]:.2f} m, distances "
              f"{best[1][2]:.2f} m (leave-one-out log-likelihood {best[0]:.4f} per run, median weight {best[2]:.1f} courses)")
    json.dump(out, open(a.out, "w"))
    print(f"   -> {a.out}")
    env = Envelope(a.out)
    for z in "SL":                                # picture of the model: matching distances, and the stretch 0.5 m short
        for dp, dg in ((0.0, 0.0), (0.0, -0.6), (0.4, 0.0), (-0.3, 0.0), (0.0, 0.3)):
            m = np.array([[env.at4(z, p, h, dp, dg) for p in (PE[:-1] + PE[1:]) / 2] for h in (HE[:-1] + HE[1:]) / 2])
            show(f"{NAME[z]}: validated success [%] at run-up {dp:+.1f} m, pit to obstacle {dg:+.1f} m vs stored "
                 f"(. = weight < {a.nmin})", np.where(m[:, :, 2] >= a.nmin, m[:, :, 0], np.nan))


def fit(a):
    if a.model == "kernel":
        return fitk(a)
    students = a.students.split(",")
    out = dict(pit_edges=PE.tolist(), h_edges=HE.tolist(), succ_min=a.succ, leg_max=a.leg, students=students, sets=a.sets,
               cond="deployP", windows={z: [list(w) for w in M.WIN[z]] for z in "SL"})
    sh = (len(HE) - 1, len(PE) - 1)
    for z in "SL":
        n, s, g, k = (np.zeros(sh) for _ in range(4))
        io = {True: [0, 0], False: [0, 0]}
        for st in a.sets.split(","):
            idx, su, le = load(students, st + z, "deployP")
            for x, u, l in zip(idx, su, le):
                d = M.dist_feasible(x["selected"])
                io[d][0] += u.sum()
                io[d][1] += len(u)
                ij = cell(x["course"])
                if ij is None or not d:
                    continue
                n[ij] += len(u)
                s[ij] += u.sum()
                g[ij] += (l & u).sum()
                k[ij] += 1
        N, S, G = smooth(n), smooth(s), smooth(g)
        t = dict(succ=S / np.maximum(N, 1), leg=G / np.maximum(S, 1), weight=smooth(k) / 4, courses=k,
                 raw_succ=s / np.maximum(n, 1), raw_leg=g / np.maximum(s, 1))
        t["ok"] = (t["succ"] >= a.succ) & (t["leg"] <= a.leg) & (t["weight"] >= 3)
        out[z] = {q: np.asarray(v, float).tolist() for q, v in t.items()}
        print(f"{NAME[z]}: trial inside the distance windows {io[True][0] / max(io[True][1], 1) * 100:.1f}% success "
              f"({io[True][1] // max(len(students) * 8, 1)} courses), outside {io[False][0] / max(io[False][1], 1) * 100:.1f}% "
              f"({io[False][1] // max(len(students) * 8, 1)} courses)   [all pit lengths and heights, with disturbances]")
        show(f"{NAME[z]}: success with disturbances [%], smoothed (courses inside the distance windows)", t["succ"])
        show(f"{NAME[z]}: completed runs with a leg joint saturated [%], smoothed", t["leg"])
        show(f"{NAME[z]}: courses per cell", t["courses"], scale=1.0)
    sym = np.empty(sh, dtype=object)
    for i in range(sh[0]):
        for j in range(sh[1]):
            s, l = out["S"]["ok"][i][j], out["L"]["ok"][i][j]
            sym[i, j] = "B" if s and l else ("J" if s else ("V" if l else "."))
    show(f"envelope (success >= {a.succ:.2f}, leg saturation <= {a.leg:.2f}): J jump only, V vault only, B both, . refuse", sym)
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"   -> {a.out}")


def test(a):
    students = a.students.split(",")
    env = Envelope(a.envelope)
    idx, res = {}, {}
    for st in a.sets.split(","):
        i1, r1 = pairs(students, st, ("deployP", "cleanP"))
        for z in "SL":
            idx.setdefault(z, []).extend(i1[z])
        for key, (su, le) in r1.items():
            res.setdefault(key, [[], []])
            res[key][0].extend(su)
            res[key][1].extend(le)
    n = len(idx["S"])
    course = [x["course"] for x in idx["S"]]
    sel = [{z: idx[z][i]["selected"] for z in "SL"} for i in range(n)]
    rate = {z: np.array([u.mean() for u in res["deployP", z][0]]) for z in "SL"}
    best = ["S" if rate["S"][i] >= rate["L"][i] else "L" for i in range(n)]
    print(f"test {a.sets}: {n} courses x {len(res['deployP', 'S'][0][0])} runs per strategy; envelope {a.envelope} "
          f"({env.meta['sets']}, students {len(env.meta['students'])})")

    def score(label, dec):
        acc = [i for i in range(n) if dec[i]]
        line = f"   {label:46s} accepted {len(acc) / n * 100:5.1f}%"
        if acc:
            for cond in ("cleanP", "deployP"):
                line += f"  {cond[:-1]} {np.mean([res[cond, dec[i]][0][i].mean() for i in acc]) * 100:5.1f}%"
            su = np.concatenate([res["deployP", dec[i]][0][i] for i in acc])
            le = np.concatenate([res["deployP", dec[i]][1][i] for i in acc])
            line += f"  leg saturation {(le & su).sum() / max(su.sum(), 1) * 100:4.1f}%  jump {sum(dec[i] == 'S' for i in acc) / len(acc) * 100:3.0f}%"
            line += f"  courses below 50 % {np.mean([rate[dec[i]][i] < 0.5 for i in acc]) * 100:4.1f}%"
        print(line)
        return acc

    def v1(i):
        z = min("SL", key=lambda q: (sel[i][q]["violation"], sel[i][q]["cost"]))
        return z if sel[i][z]["violation"] <= 1e-6 and sel[i][z]["cost"] <= 0.4 else None

    def v3(i):
        ok = [z for z in "SL" if M.accept3(sel[i][z])]
        return min(ok, key=lambda q: sel[i][q]["score"]) if ok else None

    def envonly(i):
        ok = [z for z in "SL" if env.judge(z, sel[i][z], course[i])["env_ok"]]
        return max(ok, key=lambda q: env.at(q, course[i]["pit"], course[i]["h"])[0]) if ok else None

    score("all courses, always jump", ["S"] * n)
    score("all courses, always vault", ["L"] * n)
    score("all courses, oracle strategy", best)
    score("range rule v1 (violation 0, difference <= 0.4)", [v1(i) for i in range(n)])
    score("rule v3 (violation <= 0.02, distance windows)", [v3(i) for i in range(n)])
    if env.K is None:
        score("envelope only (no distance check)", [envonly(i) for i in range(n)])
    d0 = [decide(env, course[i], sel[i]) for i in range(n)]
    acc = score("router r3, no instruction preference", [d["strategy"] for d in d0])
    both = [i for i in acc if all(d0[i]["judge"][z]["feasible"] for z in "SL")]
    for z in "SL":
        d = [decide(env, course[i], sel[i], z) for i in range(n)]
        score(f"router r3, instruction '{NAME[z]}'", [x["strategy"] for x in d])
        print(f"      instruction honoured on {np.mean([d[i]['strategy'] == z for i in acc]) * 100:5.1f}% of the accepted courses "
              f"(overridden {np.mean([d[i]['overridden'] for i in acc]) * 100:.1f}%)")
        if both:
            print(f"      courses where both strategies are feasible ({len(both) / n * 100:.1f}% of all): "
                  f"clean {np.mean([res['cleanP', z][0][i].mean() for i in both]) * 100:5.1f}%  "
                  f"deploy {np.mean([rate[z][i] for i in both]) * 100:5.1f}%")
        ds = [decide(env, course[i], sel[i], z, strict=True) for i in range(n)]
        score(f"router r3, instruction '{NAME[z]}', strict", [x["strategy"] for x in ds])
    ref = [i for i in range(n) if not d0[i]["strategy"]]
    if ref:
        b = np.array([rate[best[i]][i] for i in ref])
        print(f"   refused: {len(ref) / n * 100:.1f}% of the courses; success of their better strategy (deploy) {b.mean() * 100:.1f}%; "
              f"refused although it reaches {a.succ:.2f}: {np.mean(b >= a.succ) * 100:.1f}% of the refused ({np.sum(b >= a.succ) / n * 100:.1f}% of all)")
        why = {"no strategy inside the envelope": 0, "no trial inside the distance windows": 0, "no strategy passes both": 0}
        for i in ref:
            dj = [d0[i]["judge"][z] for z in "SL"]
            why["no strategy inside the envelope" if not any(q["env_ok"] for q in dj) else
                "no trial inside the distance windows" if not any(q["dist_ok"] for q in dj) else "no strategy passes both"] += 1
        print("      reason: " + ", ".join(f"{k} {v / len(ref) * 100:.0f}%" for k, v in why.items()))
    low = [i for i in acc if rate[d0[i]["strategy"]][i] < a.succ]
    print(f"   accepted but course success < {a.succ:.2f}: {len(low) / max(len(acc), 1) * 100:.1f}% of the accepted; "
          f"below 0.50: {np.mean([rate[d0[i]['strategy']][i] < 0.5 for i in acc]) * 100:.1f}%")
    orc = [i for i in acc if d0[i]["strategy"] == best[i] or rate[d0[i]["strategy"]][i] >= rate[best[i]][i] - 1e-9]
    print(f"   accepted courses where r3 took the better strategy: {len(orc) / max(len(acc), 1) * 100:.1f}%; mean loss against the "
          f"oracle {np.mean([rate[best[i]][i] - rate[d0[i]['strategy']][i] for i in acc]) * 100:.1f} points")


def route(a):
    r = Router(a.scene, a.zdir, a.envelope)
    pit, h, near, obs = (float(v) for v in a.course.split(","))
    d = r.route(dict(pit=pit, h=h, near=near, obs=obs), {"jump": "S", "vault": "L", "": ""}[a.pref], a.strict)
    for z in "SL":
        j = d["judge"][z]
        s = M.select(dict(pit=pit, h=h, near=near, obs=obs), r.lib[z])
        print(f"   {NAME[z]:5s} {'feasible' if j['feasible'] else 'NOT feasible'}: validated success {j['p_succ'] * 100:.0f} %, leg saturation "
              f"{j['p_leg'] * 100:.0f} %; trial {s['trial']} k {s['k']:.2f}, range violation {s['violation']:.2f}, run-up {s['d_pit']:+.2f} m, "
              f"pit to obstacle {s['d_gap']:+.2f} m" + (f"   <- {j['why']}" if j["why"] else ""))
    if d["strategy"]:
        t = d["trial"]
        print(f"decision: {NAME[d['strategy']]} with {t['trial']} (k {t['k']:.2f}, height offset {t['dh']:+.2f} m)"
              + ("   [instruction overridden]" if d["overridden"] else ""))
    else:
        print(f"decision: REFUSE ({d['why']})")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit")
    t = sub.add_parser("test")
    for p in (f, t):
        p.add_argument("--students", required=True)
        p.add_argument("--sets", required=True)
        p.add_argument("--succ", type=float, default=0.85)
    f.add_argument("--leg", type=float, default=0.10)
    f.add_argument("--out", required=True)
    f.add_argument("--model", default="cells", choices=("cells", "kernel"))
    f.add_argument("--nmin", type=float, default=4.0, help="kernel model: least weight (courses) of validation runs near a course")
    t.add_argument("--envelope", required=True)
    r = sub.add_parser("route")
    r.add_argument("scene")
    r.add_argument("zdir")
    r.add_argument("--envelope", required=True)
    r.add_argument("--course", required=True)
    r.add_argument("--pref", default="", choices=("", "jump", "vault"))
    r.add_argument("--strict", action="store_true")
    a = ap.parse_args()
    {"fit": fit, "test": test, "route": route}[a.cmd](a)


if __name__ == "__main__":
    main()
