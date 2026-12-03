"""Human joint-angle series from the BVH files of both sizes (same definitions for the 57-joint
skeleton of size L and the 26-joint skeleton of size S), for the `kinematics` block of the
annotations (ROM and time of the extremes per segment).

Angles (deg), from joint positions only, so that the two skeleton conventions agree:
  trunk_flexion   angle of hips->neck from the vertical
  hip_flexion     angle between the thigh and the downward trunk axis
  knee_flexion    angle between thigh and shank (0 = straight)
  ankle_dorsi     90 - angle between shank (ankle->knee) and foot (ankle->toe)
  pelvis_tilt     pitch of the pelvis frame about the lateral axis (forward lean of the hips segment)
Also stored: toe / ankle / hand positions (lab frame, m) for obstacle relations.

Size L files contain held frames (zero-order hold of dropped samples): series are evaluated at
the first frame of every hold and linearly interpolated in between.

Usage: python human_kin_from_bvh.py <bvh_dir> <out.npz>
"""
import glob
import os
import re
import sys

import numpy as np

ALIASES = {"toe_L": ("LeftToe", "LeftToeBase"), "toe_R": ("RightToe", "RightToeBase"), "neck": ("Neck",),
           "hips": ("Hips",), "hip_L": ("LeftUpLeg",), "hip_R": ("RightUpLeg",), "knee_L": ("LeftLeg",),
           "knee_R": ("RightLeg",), "ankle_L": ("LeftFoot",), "ankle_R": ("RightFoot",),
           "hand_L": ("LeftHand",), "hand_R": ("RightHand",), "toeend_L": ("LToeEnd",), "toeend_R": ("RToeEnd",)}


def parse_bvh(path):
    with open(path, encoding="utf-8", errors="replace") as f:
        lines = f.read().split("\n")
    names, parents, offsets, chans = [], [], [], []
    stack, i = [], 0
    while not lines[i].startswith("MOTION"):
        tok = lines[i].split()
        if tok and tok[0] in ("ROOT", "JOINT"):
            names.append(tok[1])
            parents.append(stack[-1] if stack else -1)
            cur = len(names) - 1
        elif tok and tok[0] == "End":
            names.append(names[stack[-1]] + "_End" if stack else "End")
            parents.append(stack[-1])
            cur = len(names) - 1
            chans.append([])
        elif tok and tok[0] == "{":
            stack.append(cur)
        elif tok and tok[0] == "}":
            stack.pop()
        elif tok and tok[0] == "OFFSET":
            offsets.append([float(x) for x in tok[1:4]])
        elif tok and tok[0] == "CHANNELS":
            chans.append(tok[2:])
        i += 1
    n = int(lines[i + 1].split()[1])
    dt = float(lines[i + 2].split()[2])
    data = np.array([[float(x) for x in ln.split()] for ln in lines[i + 3 : i + 3 + n] if ln.strip()])
    return names, parents, np.array(offsets), chans, data, dt


def rot(axis, deg):
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    o, z = np.ones_like(a), np.zeros_like(a)
    if axis == "X":
        m = [[o, z, z], [z, c, -s], [z, s, c]]
    elif axis == "Y":
        m = [[c, z, s], [z, o, z], [-s, z, c]]
    else:
        m = [[c, -s, z], [s, c, z], [z, z, o]]
    return np.moveaxis(np.array(m), -1, 0)  # (T,3,3)


def fk(names, parents, offsets, chans, data):
    T = len(data)
    pos = np.zeros((T, len(names), 3))
    R = np.zeros((T, len(names), 3, 3))
    c = 0
    for j, ch in enumerate(chans):
        Rl = np.tile(np.eye(3), (T, 1, 1))
        tr = np.tile(offsets[j], (T, 1))
        for k, name in enumerate(ch):
            v = data[:, c + k]
            if name.endswith("position"):
                tr[:, "XYZ".index(name[0])] = v if parents[j] < 0 else tr[:, "XYZ".index(name[0])] + v
            else:
                Rl = Rl @ rot(name[0], v)
        c += len(ch)
        if parents[j] < 0:
            pos[:, j], R[:, j] = tr, Rl
        else:
            p = parents[j]
            pos[:, j] = pos[:, p] + np.einsum("tij,tj->ti", R[:, p], tr)
            R[:, j] = R[:, p] @ Rl
    return pos, R


def ang(a, b):
    a = a / np.linalg.norm(a, axis=-1, keepdims=True)
    b = b / np.linalg.norm(b, axis=-1, keepdims=True)
    return np.degrees(np.arccos(np.clip((a * b).sum(-1), -1, 1)))


def series(path):
    names, parents, offsets, chans, data, dt = parse_bvh(path)
    T = len(data)
    same = np.abs(np.diff(data[:, :3], axis=0)).max(1) < 1e-9
    keys = np.array([0] + [i + 1 for i in range(T - 1) if not same[i]])
    pos, R = fk(names, parents, offsets, chans, data[keys])
    pos = pos / 100.0  # cm -> m
    P = {}
    for k, cands in ALIASES.items():
        idx = [names.index(c) for c in cands if c in names]
        if idx:
            P[k] = pos[:, idx[0]]
    up = np.array([0.0, 1.0, 0.0])
    trunk = P["neck"] - P["hips"]
    out = {"trunk_flexion": ang(trunk, np.broadcast_to(up, trunk.shape))}
    # pelvis tilt: forward lean of the hips frame's up axis in the plane of travel (lab z-y)
    hup = R[:, names.index("Hips"), :, 1]
    out["pelvis_tilt"] = np.degrees(np.arctan2(-hup[:, 2], hup[:, 1]))
    for s in "LR":
        thigh, shank = P[f"knee_{s}"] - P[f"hip_{s}"], P[f"ankle_{s}"] - P[f"knee_{s}"]
        foot = P[f"toe_{s}"] - P[f"ankle_{s}"]
        out[f"hip_flexion_{s}"] = ang(thigh, -trunk)
        out[f"knee_flexion_{s}"] = ang(thigh, shank)
        out[f"ankle_dorsi_{s}"] = 90.0 - ang(-shank, foot)
    res = {}
    full = np.arange(T)
    for k, v in out.items():
        res[k] = np.interp(full, keys, v).astype(np.float32)
    for k in ("toe_L", "toe_R", "ankle_L", "ankle_R", "hand_L", "hand_R", "hips"):
        res["pos_" + k] = np.stack([np.interp(full, keys, P[k][:, a]) for a in range(3)], 1).astype(np.float32)
    res["fps"] = np.array(1.0 / dt, np.float32)
    res["held_pct"] = np.array(100.0 * same.mean(), np.float32)
    return res


def main():
    src, out = sys.argv[1:3]
    pack = {}
    for f in sorted(glob.glob(os.path.join(src, "*.bvh"))):
        b = os.path.basename(f)
        m = re.fullmatch(r"GapJumpVault-(Large|Small)_(\d{3})_[ABC]\.bvh", b)
        if not m:
            continue
        key = f"GapJumpVault-{m.group(1)}_{m.group(2)}"
        s = series(f)
        for k, v in s.items():
            pack[f"{key}/{k}"] = v
        print(key, len(s["trunk_flexion"]), f"held {float(s['held_pct']):.0f}%", "knee ROM L/R %.0f/%.0f" % (np.ptp(s["knee_flexion_L"]), np.ptp(s["knee_flexion_R"])),
              "trunk max %.0f" % s["trunk_flexion"].max(), flush=True)
    np.savez_compressed(out, **pack)


if __name__ == "__main__":
    main()
