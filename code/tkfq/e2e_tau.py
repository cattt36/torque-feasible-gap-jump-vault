"""Torque saturation map of an end-to-end course test (rollouts of eval_gapvault.py --save-rollouts on a make_e2e.py set).

  python e2e_tau.py <eval dir> <e2e scene dir>

The applied torque is clamped to the joint limit, it never exceeds it; "saturated" = a joint at >= 0.99 x its limit.
Per cell (obstacle height x pit length): share of the COMPLETED runs with at least one saturated control step, and
(second map) the mean number of saturated control steps (20 ms each) per completed run.  Below: the same split by
joint group (legs / waist / arms) and for the courses inside / outside the range of the router.
"""
import glob
import json
import os
import sys

import numpy as np

LEG = ("hip", "knee", "ankle")


def group(name):
    return "leg" if any(k in name for k in LEG) else ("waist" if "waist" in name else "arm")


def main():
    ev, scene = sys.argv[1:3]
    idx = {r["clip"]: r for r in json.load(open(os.path.join(scene, "e2e_index.json"))) if r["clip"]}
    rows = []
    for f in sorted(glob.glob(os.path.join(ev, "rollout_*.npz"))):
        clip = os.path.basename(f)[len("rollout_"):].rsplit(".", 1)[0]
        for suf in ("_push", "_clean", "_nopush"):
            if clip.endswith(suf):
                clip = clip[:-len(suf)]
        if clip not in idx:
            continue
        d = np.load(f, allow_pickle=True)
        names = [str(n) for n in d["joint_names"]]
        sat = (d["tau_ratio"] >= 0.99) & d["valid"]                  # (T, envs)
        succ = d["success"].astype(bool)
        grp = np.array([group(names[j]) for j in d["tau_joint"].reshape(-1)]).reshape(d["tau_joint"].shape)
        rec = dict(r=idx[clip], succ=succ, any=sat.any(0), steps=sat.sum(0))
        for g in ("leg", "waist", "arm"):
            rec[g] = (sat & (grp == g)).any(0)
        rows.append(rec)
    print(f"{ev}: {len(rows)} courses, {sum(len(r['succ']) for r in rows)} runs")

    def stat(sel, label):
        rr = [r for r in rows if sel(r["r"])]
        if not rr:
            return
        s = np.concatenate([r["succ"] for r in rr])
        line = f"   {label:28s} success {s.mean() * 100:5.1f}%  completed runs with a saturated step: "
        line += f"any {np.concatenate([r['any'] for r in rr])[s].mean() * 100:5.1f}%"
        for g in ("leg", "waist", "arm"):
            line += f", {g} {np.concatenate([r[g] for r in rr])[s].mean() * 100:5.1f}%"
        line += f"; saturated steps per completed run {np.concatenate([r['steps'] for r in rr])[s].mean():.2f}"
        print(line + f"  ({len(rr)} courses)")

    stat(lambda r: True, "all")
    stat(lambda r: r["in_range"], "in range")
    stat(lambda r: not r["in_range"], "out of range (forced)")
    stat(lambda r: r["in_range"] and r["selected"]["size"] == "S", "in range, jump")
    stat(lambda r: r["in_range"] and r["selected"]["size"] == "L", "in range, vault")
    pe, he = np.arange(0.5, 1.61, 0.1), np.arange(0.3, 1.01, 0.1)
    for title, key, fmt in (("completed runs with a LEG joint saturated [%]", "leg", "{:5.0f}"),
                            ("completed runs with any joint saturated [%]", "any", "{:5.0f}"),
                            ("saturated steps per completed run", "steps", "{:5.1f}")):
        print(f"   {title}\n   top[m] \\ pit[m] " + "".join(f"{pe[j]:.1f}  " for j in range(len(pe) - 1)))
        for i in range(len(he) - 2, -1, -1):
            line = f"   {he[i]:.1f}-{he[i + 1]:.1f}        "
            for j in range(len(pe) - 1):
                cell = [r for r in rows if pe[j] <= r["r"]["course"]["pit"] < pe[j + 1] and he[i] <= r["r"]["course"]["h"] < he[i + 1]]
                s = np.concatenate([r["succ"] for r in cell]) if cell else np.zeros(0, bool)
                if s.sum() == 0:
                    line += "    ."
                    continue
                v = np.concatenate([r[key] for r in cell])[s].mean()
                line += fmt.format(v * 100 if key != "steps" else v)
            print(line)


if __name__ == "__main__":
    main()
