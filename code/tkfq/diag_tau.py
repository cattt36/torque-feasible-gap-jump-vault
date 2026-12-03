"""Per-joint torque use of the completed teacher rollouts (eval_gapvault.py --save-rollouts).

For every joint: share of completed-run steps at >= 99 % / >= 90 % of the effort limit and the peak ratio.
For the joints that saturate: where in the clip (zone), the simulated angle against the joint range and
against the reference angle at those steps. Samples after the end-of-clip reset are excluded.

Usage: python diag_tau.py <eval_dir> <scene_dir> [n_detail=4]
"""
import glob
import json
import os
import re
import sys

import mujoco
import numpy as np
from mjlab.asset_zoo.robots.unitree_g1 import g1_constants as gc

from fail_where import ZONES, zone

LIMITS = ((r".*(elbow|shoulder_pitch|shoulder_roll|shoulder_yaw|wrist_roll).*", 25.0), (r".*(hip_pitch|hip_yaw|waist_yaw).*", 88.0),
          (r".*(hip_roll|knee).*", 139.0), (r".*(wrist_pitch|wrist_yaw).*", 5.0), (r".*(waist_pitch|waist_roll|ankle).*", 50.0))


def main():
    ev, scene = sys.argv[1], sys.argv[2]
    nd = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    m = gc.get_spec().compile()
    rng = {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, i): m.jnt_range[i] for i in range(1, m.njnt)}
    j = json.load(open(sorted(glob.glob(os.path.join(ev, "eval_GapJumpVault*.json")))[0]))
    suf = "_push" if j["push"] else ""
    for s in ("Large", "Small"):
        n_ok, sat, o90, peak, names, lim = 0, None, None, None, None, None
        zsat, at_stop, dq, vel = {}, {}, {}, {}
        first, runs, clean_all, clean_leg, n_leg, n_arm = 0, 0, 0, 0, [], []
        for f in sorted(glob.glob(os.path.join(ev, f"rollout_*{s}*{suf}.npz"))):
            c = os.path.basename(f)[8:-4]
            c = c[:-5] if suf and c.endswith("_push") else c
            z = np.load(f, allow_pickle=True)
            if names is None:
                names = [str(x) for x in z["joint_names"]]
                lim = np.array([next(v for p, v in LIMITS if re.fullmatch(p, n)) for n in names])
                sat, o90, peak = np.zeros(len(names)), np.zeros(len(names)), np.zeros(len(names))
            lay = json.load(open(os.path.join(scene, c + "_layout.json")))
            mo = np.load(os.path.join(scene, c + "_motion.npz"))
            ref_x, ref_q = mo["body_pos_w"][:, 0, 0], mo["joint_pos"]
            fr = np.clip(z["frame"].astype(int), 0, len(ref_x) - 1)
            v = z["valid"] & z["success"][None]
            r = np.abs(z["joint_torque"]) / lim
            # joint_torque[t] is taken before control step t. When the clip ends the env resets itself (frame jumps
            # back to 0): that sample belongs to the freshly reset robot (actuator force left over from the old
            # targets, never applied) -> counted separately and excluded
            back = np.zeros_like(v)
            back[1:] = z["frame"][1:] < z["frame"][:-1]
            back = np.cumsum(back, 0) > 0
            first += int(((r >= 0.99).any(-1) & v & back).any(0).sum())
            v = v & ~back
            leg = np.array([bool(re.search("hip|knee|ankle|waist", n)) for n in names])
            s_leg, s_arm = ((r[..., leg] >= 0.99).any(-1) & v), ((r[..., ~leg] >= 0.99).any(-1) & v)
            ok = z["success"]
            runs += int(ok.sum())
            clean_all += int((ok & ~(s_leg | s_arm).any(0)).sum())
            clean_leg += int((ok & ~s_leg.any(0)).sum())
            n_leg += s_leg.sum(0)[ok].tolist()
            n_arm += s_arm.sum(0)[ok].tolist()
            n_ok += int(v.sum())
            sat += ((r >= 0.99) & v[..., None]).sum((0, 1))
            o90 += ((r >= 0.90) & v[..., None]).sum((0, 1))
            peak = np.maximum(peak, (r * v[..., None]).max((0, 1)))
            zn = np.vectorize(lambda x: zone(float(x), lay))(ref_x[fr])
            for k, n in enumerate(names):
                w = (r[..., k] >= 0.99) & v
                if not w.any():
                    continue
                d = zsat.setdefault(n, dict.fromkeys(ZONES, 0))
                for q in ZONES:
                    d[q] += int((w & (zn == q)).sum())
                lo, hi = rng[n]
                q = z["joint_pos"][..., k][w]
                at_stop[n] = at_stop.get(n, 0) + int(((q < lo + 0.03) | (q > hi - 0.03)).sum())
                dq.setdefault(n, []).extend((q - ref_q[fr[w], k]).tolist())
                vel.setdefault(n, []).extend(np.abs(z["joint_vel"][..., k][w]).tolist())
        if names is None:
            continue
        print(f"== {s}: completed-run steps {n_ok}; joint_torque vs tau_ratio check: max ratio {peak.max():.3f}")
        print(f"   completed runs {runs}: {first} have a 'saturated' sample after the end-of-clip reset (artefact, excluded below)")
        print(f"   no saturated step {100 * clean_all / max(runs, 1):.0f}% of completed runs, no saturated leg/waist step {100 * clean_leg / max(runs, 1):.0f}%; "
              f"saturated steps per run (20 ms each): legs+waist mean {np.mean(n_leg):.2f} max {int(np.max(n_leg))}, arms mean {np.mean(n_arm):.2f} max {int(np.max(n_arm))}")
        print("   joint                 limit  >=99%   >=90%   peak   | zones of the saturated steps | at joint stop | sim - ref angle med | |vel| med")
        for k in np.argsort(-o90):
            n = names[k]
            if o90[k] == 0:
                continue
            line = f"   {n.replace('_joint', ''):22s}{lim[k]:5.0f} {100 * sat[k] / n_ok:6.3f}% {100 * o90[k] / n_ok:6.3f}% {peak[k]:6.2f}"
            if n in zsat:
                tot = max(sum(zsat[n].values()), 1)
                line += "   | " + " ".join(f"{q[:3]} {100 * zsat[n][q] / tot:.0f}" for q in ZONES) + f" | {100 * at_stop[n] / tot:.0f}% | {np.median(dq[n]):+.2f} rad | {np.median(vel[n]):.1f} rad/s"
            print(line)
        print(f"   legs + waist only: steps >= 99% {100 * sum(sat[k] for k, n in enumerate(names) if re.search('hip|knee|ankle|waist', n)) / n_ok:.3f}%, "
              f"arms only: {100 * sum(sat[k] for k, n in enumerate(names) if not re.search('hip|knee|ankle|waist', n)) / n_ok:.3f}% (summed over joints)")
        for n in sorted(zsat, key=lambda n: -sum(zsat[n].values()))[:nd]:
            lo, hi = rng[n]
            print(f"   {n}: range [{lo:+.2f}, {hi:+.2f}]")


if __name__ == "__main__":
    main()
