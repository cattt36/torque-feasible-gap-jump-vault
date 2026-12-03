"""Router v2 for GapJumpVault: strategy choice and refusal from a VALIDATED operating envelope.

  python router_v2.py --students a,b,c --fit e2egS1,e2egL1 --test e2egS2,e2egL2 [--cond deployP] [--succ 0.85]
                      [--leg 0.10] [--out envelope.json]

Input: forced-strategy grid tests (make_e2e.py --mode grid --force S / L, evaluated with eval_phys.sh, rollouts
saved): the same random courses (pit length x obstacle height) once with the best jump trial and once with the best
vault trial.

Envelope (from the --fit sets, all students pooled): per strategy and cell (0.1 m pit length x 0.1 m obstacle
height) the success rate with disturbances and the share of the completed runs with a leg joint at its torque limit;
a cell is feasible for a strategy if success >= --succ and leg saturation <= --leg.

Router v2: feasible strategies of the cell of the measured course; none -> refuse; the instructed strategy (jump /
vault) if it is feasible, otherwise (or without a preference) the feasible strategy with the higher validated
success.  The stored trial within the strategy is chosen as before (make_e2e.select).

Test (the --test sets = other random courses): every course has the result of both strategies, so the decisions of
router v1 (range rule of make_e2e.select), router v2 and an oracle are scored offline on the same runs.
"""
import argparse
import glob
import json
import os

import numpy as np

E = "/root/gpufree-data/hnu_v2/runs/expert_eval"
D = "/root/gpufree-data/hnu_v2/data/tkfq"
LEG = ("hip", "knee", "ankle")
PE, HE = np.round(np.arange(0.5, 1.61, 0.1), 2), np.round(np.arange(0.3, 1.01, 0.1), 2)


def runs(ev):
    """per clip: success (envs,), completed-or-not leg saturation (envs,), any saturation (envs,)"""
    cache = os.path.join(ev, "e2e_runs.npz")
    if os.path.exists(cache):
        d = np.load(cache, allow_pickle=True)
        return {str(c): (s, g, a) for c, s, g, a in zip(d["clips"], d["succ"], d["leg"], d["any"])}
    out = {}
    for f in sorted(glob.glob(os.path.join(ev, "rollout_*.npz"))):
        clip = os.path.basename(f)[len("rollout_"):].rsplit(".", 1)[0]
        if clip.endswith("_push"):
            clip = clip[:-5]
        d = np.load(f, allow_pickle=True)
        isleg = np.array([any(k in str(n) for k in LEG) for n in d["joint_names"]])
        sat = (d["tau_ratio"] >= 0.99) & d["valid"]
        out[clip] = (d["success"].astype(bool), (sat & isleg[d["tau_joint"]]).any(0), sat.any(0))
    c = sorted(out)
    np.savez(cache, clips=np.array(c), succ=np.array([out[k][0] for k in c]), leg=np.array([out[k][1] for k in c]),
             any=np.array([out[k][2] for k in c]))
    return out


def load(students, st, cond):
    idx = json.load(open(f"{D}/ref_{st}_kall/GapJumpVault/e2e_index.json"))
    succ, leg = [], []
    for s in students:
        r = runs(f"{E}/GapJumpVault_st_{s}_{st}_{cond}")
        succ.append(np.array([r[x["clip"]][0] for x in idx]))
        leg.append(np.array([r[x["clip"]][1] for x in idx]))
    return idx, np.concatenate(succ, 1), np.concatenate(leg, 1)


def cell(c):
    j, i = int(np.floor((c["pit"] - PE[0]) / 0.1 + 1e-9)), int(np.floor((c["h"] - HE[0]) / 0.1 + 1e-9))
    return (i, j) if 0 <= i < len(HE) - 1 and 0 <= j < len(PE) - 1 else None


def table(idx, succ, leg):
    n = np.zeros((len(HE) - 1, len(PE) - 1))
    s, g, k = n.copy(), n.copy(), n.copy()
    for x, su, le in zip(idx, succ, leg):
        ij = cell(x["course"])
        if ij is None:
            continue
        n[ij] += len(su)
        s[ij] += su.sum()
        g[ij] += (le & su).sum()
        k[ij] += 1
    return dict(succ=s / np.maximum(n, 1), leg=g / np.maximum(s, 1), courses=k)


def show(title, m, fmt="{:5.0f}", scale=100.0):
    print(f"   {title}\n   top[m] \\ pit[m] " + "".join(f"{PE[j]:.1f}  " for j in range(len(PE) - 1)))
    for i in range(len(HE) - 2, -1, -1):
        print(f"   {HE[i]:.1f}-{HE[i + 1]:.1f}        " + "".join(
            (fmt.format(m[i, j] * scale) if not isinstance(m[i, j], str) else f"{m[i, j]:>5s}") for j in range(len(PE) - 1)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--students", required=True)
    ap.add_argument("--fit", required=True)
    ap.add_argument("--test", default="")
    ap.add_argument("--cond", default="deployP")
    ap.add_argument("--succ", type=float, default=0.85)
    ap.add_argument("--leg", type=float, default=0.10)
    ap.add_argument("--tol", type=float, default=0.4)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    students = a.students.split(",")
    env = {}
    for z, st in zip("SL", a.fit.split(",")):
        env[z] = table(*load(students, st, a.cond))
        env[z]["ok"] = (env[z]["succ"] >= a.succ) & (env[z]["leg"] <= a.leg) & (env[z]["courses"] >= 3)
        name = "jump" if z == "S" else "vault"
        show(f"{name}: success with disturbances [%] ({st}, {len(students)} students)", env[z]["succ"])
        show(f"{name}: completed runs with a leg joint saturated [%]", env[z]["leg"])
    sym = np.empty(env["S"]["ok"].shape, dtype=object)
    for i in range(sym.shape[0]):
        for j in range(sym.shape[1]):
            s, l = env["S"]["ok"][i, j], env["L"]["ok"][i, j]
            sym[i, j] = "B" if s and l else ("J" if s else ("V" if l else "."))
    show(f"envelope (success >= {a.succ:.2f}, leg saturation <= {a.leg:.2f}): J jump only, V vault only, B both, . refuse", sym)
    if a.out:
        json.dump(dict(pit_edges=PE.tolist(), h_edges=HE.tolist(), succ_min=a.succ, leg_max=a.leg, students=students,
                       fit=a.fit, cond=a.cond,
                       **{z: {k: np.asarray(v, dtype=float).tolist() for k, v in env[z].items()} for z in "SL"}),
                  open(a.out, "w"), indent=1)
        print(f"   -> {a.out}")
    if not a.test:
        return

    res = {}
    for cond in ("deployP", "cleanP"):
        for z, st in zip("SL", a.test.split(",")):
            idx, su, le = load(students, st, cond)
            res[cond, z] = (idx, su, le)
    idxS, idxL = res["deployP", "S"][0], res["deployP", "L"][0]
    n = len(idxS)
    assert all(abs(x["course"]["pit"] - y["course"]["pit"]) < 1e-9 for x, y in zip(idxS, idxL))

    def score(label, dec):
        """dec: per course None (refuse) or 'S' / 'L'"""
        acc = [i for i in range(n) if dec[i]]
        line = f"   {label:44s} accepted {len(acc) / n * 100:5.1f}%"
        if acc:
            for cond in ("cleanP", "deployP"):
                line += f"  {cond[:-1]} {np.mean([res[cond, dec[i]][1][i].mean() for i in acc]) * 100:5.1f}%"
            su = np.concatenate([res["deployP", dec[i]][1][i] for i in acc])
            le = np.concatenate([res["deployP", dec[i]][2][i] for i in acc])
            line += f"  leg saturation {(le & su).sum() / max(su.sum(), 1) * 100:4.1f}%"
            line += f"  jump {sum(dec[i] == 'S' for i in acc) / len(acc) * 100:4.0f}%"
            line += f"  courses below 50 % {np.mean([res['deployP', dec[i]][1][i].mean() < 0.5 for i in acc]) * 100:4.1f}%"
        print(line)
        return acc

    def v2(i, pref):
        ij = cell(idxS[i]["course"])
        ok = [z for z in "SL" if ij is not None and env[z]["ok"][ij]]
        if not ok:
            return None
        return pref if pref in ok else max(ok, key=lambda z: env[z]["succ"][ij])

    def v1(i, force=False):
        cand = [(idxS[i]["selected"], "S"), (idxL[i]["selected"], "L")]
        s, z = min(cand, key=lambda c: (c[0]["violation"], c[0]["cost"]))
        return z if force or (s["violation"] <= 1e-6 and s["cost"] <= a.tol) else None

    best = [max("SL", key=lambda z: res["deployP", z][1][i].mean()) for i in range(n)]
    print(f"test {a.test}: {n} courses x {res['deployP', 'S'][1].shape[1]} runs per strategy")
    score("all courses, always jump", ["S"] * n)
    score("all courses, always vault", ["L"] * n)
    score("all courses, router v1 forced", [v1(i, True) for i in range(n)])
    score("all courses, oracle strategy", best)
    score("router v1 (range rule)", [v1(i) for i in range(n)])
    d0 = [v2(i, "") for i in range(n)]
    acc = score("router v2, no preference", d0)
    for pref, name in (("S", "jump"), ("L", "vault")):
        d = [v2(i, pref) for i in range(n)]
        score(f"router v2, instruction '{name}'", d)
        print(f"      instruction honoured on {np.mean([d[i] == pref for i in acc]) * 100:5.1f}% of the accepted courses")
        both = [i for i in acc if len([z for z in "SL" if env[z]['ok'][cell(idxS[i]['course'])]]) == 2]
        if both:
            print(f"      courses where both strategies are feasible ({len(both) / n * 100:.1f}% of all): "
                  f"clean {np.mean([res['cleanP', pref][1][i].mean() for i in both]) * 100:5.1f}%  "
                  f"deploy {np.mean([res['deployP', pref][1][i].mean() for i in both]) * 100:5.1f}%")
    ref = [i for i in range(n) if not d0[i]]
    if ref:
        b = np.array([res["deployP", best[i]][1][i].mean() for i in ref])
        print(f"   refused by v2: {len(ref) / n * 100:.1f}% of the courses; their oracle-strategy success (deploy) "
              f"{b.mean() * 100:.1f}%; refused although oracle >= {a.succ:.2f}: {np.mean(b >= a.succ) * 100:.1f}% of the refused "
              f"({np.sum(b >= a.succ) / n * 100:.1f}% of all)")
    lowacc = [i for i in acc if res["deployP", d0[i]][1][i].mean() < a.succ]
    print(f"   accepted by v2 but course success < {a.succ:.2f}: {len(lowacc) / max(len(acc), 1) * 100:.1f}% of the accepted")


if __name__ == "__main__":
    main()
