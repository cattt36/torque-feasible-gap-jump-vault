"""Course variants of a reference set for the passable-range test: the same reference motions, but the obstacle top
raised / lowered by dh and the no-step mat lengthened / shortened by dl (symmetric about its centre).

Only the scene changes (<clip>_bridge.json, <clip>_layout.json); the motions are linked, not copied.  Robot scale.

--adapt: the reference is also changed for the new obstacle height: during the flight over the obstacle (last foot
contact before the pelvis passes it -> first foot contact after) the whole body is moved up by dh, blended in and out
over the first / last 30 % of the flight.  Joint angles are untouched (pure translation), take-off and landing
stay where they were.  The hand of the reference meets the new top a few frames late; the tracking policy and the
rollouts recorded from it (next references) take care of that.

Usage: python make_variants.py <src_scene_dir> <out_scene_dir> --dh 0.05 --dl -0.10 [--adapt]
"""
import argparse
import glob
import json
import os

import numpy as np


def adapt_motion(src, dst, x_obs, dh, ramp=0.3):
    z = dict(np.load(src, allow_pickle=True))
    P, fc, fps = z["body_pos_w"].copy(), z["foot_contact"].any(-1), float(z["fps"])
    T = len(P)
    k_obs = int(np.argmax(P[:, 0, 0] > x_obs))
    k_to, k_ld = k_obs, k_obs
    while k_to > 0 and not fc[k_to]:
        k_to -= 1
    while k_ld < T - 1 and not fc[k_ld]:
        k_ld += 1
    n = max(k_ld - k_to, 1)
    u = (np.arange(k_to, k_ld + 1) - k_to) / n
    sm = lambda a: a * a * (3 - 2 * a)
    dz = np.zeros(T)
    dz[k_to:k_ld + 1] = dh * sm(np.clip(u / ramp, 0, 1)) * sm(np.clip((1 - u) / ramp, 0, 1))
    P[:, :, 2] += dz[:, None]
    V = z["body_lin_vel_w"].copy()
    V[:, :, 2] += (np.gradient(dz) * fps)[:, None]
    z["body_pos_w"], z["body_lin_vel_w"] = P.astype(np.float32), V.astype(np.float32)
    np.savez(dst, **z)
    return k_to, k_ld


def vary(meta, dh, dl):
    """meta = bridge.json or layout.json content; returns False when the variant is not buildable"""
    pit, obs = meta["pit"], meta["obstacle"]
    if obs["top_z"] + dh < 0.05 or pit["length"] + dl < 0.45:
        return False
    obs["top_z"] = round(obs["top_z"] + dh, 4)
    for k in ("x_near", "tape_near"):
        pit[k] = round(pit[k] - dl / 2, 4)
    for k in ("x_far", "tape_far"):
        pit[k] = round(pit[k] + dl / 2, 4)
    pit["length"], pit["tape_length"] = round(pit["length"] + dl, 4), round(pit["tape_length"] + dl, 4)
    parts = meta.get("parts")
    if parts:
        for name, p in parts.items():
            if p["center"][2] < -5:
                continue
            if name in ("block", "box20"):
                p["center"][2] = round(p["center"][2] + dh, 4)
        mats = sorted(n for n in parts if n.startswith("mat_"))
        half = parts[mats[0]]["half"][0]
        assert pit["length"] <= 2 * half * len(mats) + 1e-6, "mat pieces would leave a hole"
        lo, hi = pit["x_near"] + half, pit["x_far"] - half
        for i, n in enumerate(mats):
            parts[n]["center"][0] = round(lo + (hi - lo) * i / (len(mats) - 1), 4)
    meta["variant"] = dict(dh=dh, dl=dl)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--dh", type=float, default=0.0, help="obstacle top change [m]")
    ap.add_argument("--dl", type=float, default=0.0, help="mat length change [m]")
    ap.add_argument("--adapt", action="store_true", help="also move the reference up / down with the obstacle top")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    n = 0
    for f in sorted(glob.glob(os.path.join(args.src, "*_bridge.json"))):
        clip = os.path.basename(f)[:-len("_bridge.json")]
        b = json.load(open(f))
        lay = json.load(open(os.path.join(args.src, f"{clip}_layout.json")))
        x_obs = lay["obstacle"]["x"]
        if not (vary(b, args.dh, args.dl) and vary(lay, args.dh, args.dl)):
            continue
        json.dump(b, open(os.path.join(args.out, f"{clip}_bridge.json"), "w"), indent=1)
        json.dump(lay, open(os.path.join(args.out, f"{clip}_layout.json"), "w"), indent=1)
        dst, src = os.path.join(args.out, f"{clip}_motion.npz"), os.path.abspath(os.path.join(args.src, f"{clip}_motion.npz"))
        if os.path.lexists(dst):
            os.remove(dst)
        if args.adapt and args.dh != 0:
            k_to, k_ld = adapt_motion(src, dst, x_obs, args.dh)
            lay["variant"].update(adapted=True, flight_frames=[k_to, k_ld])
            json.dump(lay, open(os.path.join(args.out, f"{clip}_layout.json"), "w"), indent=1)
        else:
            os.symlink(src, dst)
        n += 1
    print(f"{args.out}: {n} clips, dh {args.dh:+.2f} m, dl {args.dl:+.2f} m{', reference adapted' if args.adapt else ''}")


if __name__ == "__main__":
    main()
