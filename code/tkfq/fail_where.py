"""Where do the teacher rollouts fail on the gap-jump + vault course?

Reads an eval_gapvault.py output directory (eval_GapJumpVault.json, and rollout_<clip>.npz when the
evaluation ran with --save-rollouts) and the scene directory (<clip>_layout.json, <clip>_motion.npz).

Zones along the runway (canonical x, robot scale), by the reference root position at the failure frame:
  runup     x < pit.x_near - 0.4
  pit       pit.x_near - 0.4 <= x < pit.x_far            (take-off and flight)
  landing   pit.x_far <= x < pit.x_far + 0.8
  between   up to obstacle.x - 1.0
  obstacle  obstacle.x - 1.0 <= x < obstacle.x + 1.0
  after     beyond

Usage: python fail_where.py <eval_dir> <scene_dir>
"""
import glob
import json
import os
import re
import sys

import numpy as np

ZONES = ("runup", "pit", "landing", "between", "obstacle", "after")


def zone(x, lay):
    p, o = lay["pit"], lay["obstacle"]
    if x < p["x_near"] - 0.4:
        return "runup"
    if x < p["x_far"]:
        return "pit"
    if x < p["x_far"] + 0.8:
        return "landing"
    if x < o["x"] - 1.0:
        return "between"
    if x < o["x"] + 1.0:
        return "obstacle"
    return "after"


def main():
    ev, scene = sys.argv[1], sys.argv[2]
    j = json.load(open(sorted(glob.glob(os.path.join(ev, "eval_GapJumpVault*.json")))[0]))
    key = next(k for k, v in j.items() if isinstance(v, list) and v and isinstance(v[0], dict) and "clip" in v[0])
    pc = {p["clip"]: p for p in j[key]}
    lay = {c: json.load(open(os.path.join(scene, c + "_layout.json"))) for c in pc}
    print(f"{ev}: push {j['push']} noise {j['noise']} per-clip {j['per_clip_envs']} overall success {j['success_rate']:.3f}")
    for s in ("Large", "Small"):
        cl = [c for c in pc if s in c]
        r = np.array([pc[c]["success_rate"] for c in cl])
        print(f"== {s}: {len(cl)} clips, success mean {r.mean():.3f}; clips with all runs ok {int((r == 1).sum())}, >= 0.75: {int((r >= 0.75).sum())}, all failed {int((r == 0).sum())}")
        # failure zone from the clip fraction (works without rollouts): reference root x at that frame
        cnt = dict.fromkeys(ZONES, 0)
        for c in cl:
            ref = np.load(os.path.join(scene, c + "_motion.npz"))["body_pos_w"][:, 0, 0]
            for f in pc[c]["fail_frac_of_clip"]:
                cnt[zone(float(ref[min(int(f * len(ref)), len(ref) - 1)]), lay[c])] += 1
        n = sum(cnt.values())
        print("   failures by zone (reference position at the failure frame):", "  ".join(f"{z} {cnt[z]} ({100 * cnt[z] / max(n, 1):.0f}%)" for z in ZONES), f" total {n}")
        worst = sorted(cl, key=lambda c: pc[c]["success_rate"])[:8]
        print("   worst clips:", ", ".join(f"{c.split('_')[-1]}:{pc[c]['success_rate']:.2f}" for c in worst))
        print("   pit length of clips: all-ok %.2f m, others %.2f m (median)" % (
            np.median([lay[c]["pit"]["length"] for c in cl if pc[c]["success_rate"] == 1] or [np.nan]),
            np.median([lay[c]["pit"]["length"] for c in cl if pc[c]["success_rate"] < 1] or [np.nan])))

        # details from the rollouts: how the run ended
        rows = []
        for c in cl:
            f = os.path.join(ev, f"rollout_{c}{'_push' if j['push'] else ''}.npz")
            if not os.path.exists(f):
                continue
            z = np.load(f, allow_pickle=True)
            ref =np.load(os.path.join(scene, c + "_motion.npz"))["body_pos_w"][:, 0]
            for e in np.where(~z["success"])[0]:
                t = int(z["fail_step"][e])
                fr = np.clip(z["frame"][:, e].astype(int), 0, len(ref) - 1)
                org = z["root_pos"][0, e] - ref[fr[0]]
                p = z["root_pos"][t, e] - org
                rows.append((zone(float(ref[fr[t], 0]), lay[c]), p[0] - ref[fr[t], 0], p[2] - ref[fr[t], 2],
                             float(z["anchor_xy_err"][t, e]), p[0] - lay[c]["pit"]["x_far"], p[0] - lay[c]["obstacle"]["x"]))
        # obstacle contact of the completed runs (recorded by eval_gapvault.py; forces in body weights, 327 N)
        pb, ph, tb = [], [], []
        for c in cl:
            f = os.path.join(ev, f"rollout_{c}{'_push' if j['push'] else ''}.npz")
            if not os.path.exists(f):
                continue
            z = np.load(f, allow_pickle=True)
            if "obst_body_force" not in z.files:
                continue
            ok = z["success"]
            fb, fh = z["obst_body_force"] * z["valid"] / 327.0, z["obst_hand_force"] * z["valid"] / 327.0
            pb += fb.max(0)[ok].tolist()
            ph += fh.max(0)[ok].tolist()
            tb += ((fb > 0.003).sum(0)[ok] / 50.0).tolist()
        if pb:
            pb, ph, tb = np.array(pb), np.array(ph), np.array(tb)
            print(f"   completed runs {len(pb)}: body touches obstacle {100 * (pb > 0.003).mean():.0f}% (> 0.2 BW {100 * (pb > 0.2).mean():.0f}%, > 1 BW {100 * (pb > 1).mean():.0f}%), "
                  f"peak when touching med {np.median(pb[pb > 0.003]) if (pb > 0.003).any() else 0:.2f} BW, contact time med {np.median(tb[pb > 0.003]) if (pb > 0.003).any() else 0:.2f} s")
            print(f"   right hand on the block: used {100 * (ph > 0.015).mean():.0f}%, peak med {np.median(ph):.2f} BW, p90 {np.percentile(ph, 90):.2f} BW, runs above 0.5 BW {100 * (ph > 0.5).mean():.0f}%; "
                  f"completed with no body contact and hand <= 0.5 BW: {100 * ((pb <= 0.003) & (ph <= 0.5)).sum() / (len(cl) * j['per_clip_envs']):.0f}% of all runs")
        # torque saturation of the completed runs (tau_ratio = max over joints of |torque| / limit per control step)
        sat_z, n_z, clean_runs, n_runs, jc = dict.fromkeys(ZONES, 0), dict.fromkeys(ZONES, 0), 0, 0, {}
        n_ok, clean_leg, per_run = 0, 0, []
        for c in cl:
            f = os.path.join(ev, f"rollout_{c}{'_push' if j['push'] else ''}.npz")
            if not os.path.exists(f):
                continue
            z = np.load(f, allow_pickle=True)
            if "tau_ratio" not in z.files:
                continue
            ref = np.load(os.path.join(scene, c + "_motion.npz"))["body_pos_w"][:, 0, 0]
            fr = np.clip(z["frame"].astype(int), 0, len(ref) - 1)
            v = z["valid"] & z["success"][None]
            # tau_ratio[t] is taken after control step t. When the clip ends the env resets itself (frame jumps
            # back to 0): from there on the values belong to the freshly reset robot (actuator force left over
            # from the old targets, never applied) -> not counted
            back = np.zeros_like(v)
            back[:-1] = z["frame"][1:] < z["frame"][:-1]
            v = v & ~(np.cumsum(back, 0) > 0)
            sat = (z["tau_ratio"] >= 0.99) & v
            zn_of = np.vectorize(lambda x: zone(float(x), lay[c]))(ref[fr])
            for zn in ZONES:
                sat_z[zn] += int((sat & (zn_of == zn)).sum())
                n_z[zn] += int((v & (zn_of == zn)).sum())
            clean_runs += int((z["success"] & ~sat.any(0)).sum())
            n_runs += len(z["success"])
            n_ok += int(z["success"].sum())
            leg = np.array([bool(re.search("hip|knee|ankle|waist", str(x))) for x in z["joint_names"]])[z["tau_joint"]]
            clean_leg += int((z["success"] & ~(sat & leg).any(0)).sum())
            per_run += sat.sum(0)[z["success"]].tolist()
            for jn, n in zip(*np.unique(z["tau_joint"][sat], return_counts=True)):
                name = str(z["joint_names"][int(jn)]).replace("_joint", "")
                jc[name] = jc.get(name, 0) + int(n)
        if n_runs:
            tot = sum(n_z.values())
            print(f"   torque: steps with a joint at its limit {100 * sum(sat_z.values()) / max(tot, 1):.2f}% of the completed-run steps; "
                  f"completed with no saturated step: {100 * clean_runs / n_runs:.0f}% of all runs")
            print(f"   torque, of the completed runs: no saturated step {100 * clean_runs / max(n_ok, 1):.0f}%, none where the worst joint is a leg/waist joint {100 * clean_leg / max(n_ok, 1):.0f}%; "
                  f"saturated steps per run mean {np.mean(per_run) if per_run else 0:.2f}, max {int(np.max(per_run)) if per_run else 0} (20 ms each)")
            print("   saturated steps by zone (% of that zone's steps):", "  ".join(f"{zn} {100 * sat_z[zn] / max(n_z[zn], 1):.1f}" for zn in ZONES))
            print("   joints at the limit (step counts):", ", ".join(f"{k} {v}" for k, v in sorted(jc.items(), key=lambda kv: -kv[1])[:8]) or "none")
        if rows:
            for zn in ZONES:
                a = np.array([r[1:] for r in rows if r[0] == zn])
                if len(a):
                    print(f"   {zn:8s} n {len(a):3d}: root behind ref (x) med {np.median(a[:, 0]):+.2f} m, root z - ref z med {np.median(a[:, 1]):+.2f} m, "
                          f"anchor xy err med {np.median(a[:, 2]):.2f} m (>= 0.45: {int((a[:, 2] >= 0.45).sum())}), x - pit far edge med {np.median(a[:, 3]):+.2f}, x - obstacle med {np.median(a[:, 4]):+.2f}")


if __name__ == "__main__":
    main()
