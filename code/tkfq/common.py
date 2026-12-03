"""Shared loaders for the gap-jump + vault task (GapJumpVault, sizes Large = L and Small = S;
old capture names TiaoKengFanQiang / TiaoKengFanQiang-xiao, renamed ).

Size L = GapJumpVault-Large (2.0 m pit, 1.0 m vaulting block, one-hand speed vault)
Size S = GapJumpVault-Small (1.5 m pit, 0.5 m hurdle bar, jumped without hands)

Human lab frame: X lateral, Y up, Z along the runway (the subject runs towards -Z), mm.
Robot frame (retarget / mujoco): X forward, Y left, Z up, m.
"""
from __future__ import annotations

import csv
import glob
import json
import os
import re

import numpy as np

H = os.environ.get("HNU_ROOT", "/root/gpufree-data/hnu_v2")
SRC = os.path.join(H, "data", "tkfq", "src")
HERE = os.path.dirname(os.path.abspath(__file__))

SIZES = {
    "L": dict(jpos="jpos_L", prefix="GapJumpVault-Large_", supp="GapJumpVault-Large_supp.csv", n_steps=6),
    "S": dict(jpos="jpos_S", prefix="GapJumpVault-Small_", supp="GapJumpVault-Small_supp.csv", n_steps=5),
}


def trial_key(size, num):
    return f"{SIZES[size]['prefix']}{num:03d}"


def list_trials(size):
    """-> list of dict(size, num, subject, key, npz)."""
    cfg = SIZES[size]
    out = []
    for f in sorted(glob.glob(os.path.join(SRC, cfg["jpos"], "*_jpos.npz"))):
        b = os.path.basename(f)
        m = re.fullmatch(re.escape(cfg["prefix"]) + r"(\d{3})_([ABC])_jpos\.npz", b)
        if not m:  # e.g. the two old "*-Xiao_*" recordings of 05-21: ignored (user decision )
            continue
        num = int(m.group(1))
        out.append(dict(size=size, num=num, subject=m.group(2), key=trial_key(size, num), npz=f))
    return out


def load_jpos(npz_path, joint_names):
    """Retarget file -> mujoco qpos (T,36) with wxyz root quaternion, fps."""
    meta = json.load(open(npz_path.replace(".npz", ".json"), encoding="utf-8"))
    d = np.load(npz_path)
    Q = d["data"].astype(np.float64)
    names = meta["joint_names"]
    assert names[:7] == ["root_pos_x", "root_pos_y", "root_pos_z", "root_quat_x", "root_quat_y", "root_quat_z", "root_quat_w"]
    assert meta["quaternion_format"] == "xyzw"
    assert names[7:] == list(joint_names), "joint order mismatch"
    out = Q.copy()
    out[:, 3] = Q[:, 6]
    out[:, 4:7] = Q[:, 3:6]
    out[:, 3:7] /= np.linalg.norm(out[:, 3:7], axis=1, keepdims=True)
    return out, float(meta["framerate"])


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def load_supp(size):
    """Per-trial key events from the Supplement table.

    -> {key: dict(steps=[dict(foot, plate, frame, p_mm)], hand=dict(frame, p_mm)|None,
                  takeoff=dict|None, landing=dict(foot, plates, frame, p_mm))}
    Size L: steps 1..6 (step 6 = take-off for the vault), hand on the block top, landing.
    Size S: steps 1..5, separate take-off entry, landing; no hand entry.
    """
    cfg = SIZES[size]
    rows = list(csv.reader(open(os.path.join(HERE, "data", cfg["supp"]), encoding="utf-8")))
    out = {}
    for r in rows[1:]:
        if not r or not r[0].strip():
            continue
        key = r[0].strip()
        steps = []
        c = 1
        n_blocks = cfg["n_steps"] + (1 if size == "S" else 0)
        for _ in range(n_blocks):
            mk, plate, frame, x, y, z = r[c : c + 6]
            steps.append(dict(foot="L" if "LToe" in mk else "R", plate=int(_f(plate)), frame=int(_f(frame)),
                              p_mm=[_f(x), _f(y), _f(z)]))
            c += 6
        hand = None
        if size == "L":
            mk, frame, x, y, z = r[c : c + 5]
            hand = dict(marker=mk.split(":")[-1], frame=int(_f(frame)), p_mm=[_f(x), _f(y), _f(z)])
            c += 5
        mk, pr, pl, frame, x, y, z = r[c : c + 7]
        landing = dict(foot="L" if "LToe" in mk else "R", plates=[int(_f(pr)), int(_f(pl))], frame=int(_f(frame)),
                       p_mm=[_f(x), _f(y), _f(z)])
        takeoff = steps.pop() if size == "S" else steps[-1]
        out[key] = dict(steps=steps, hand=hand, takeoff=takeoff, landing=landing)
    return out


def dehold(Q, max_static=12):
    """Rebuild a trajectory whose source stream dropped frames and was exported with a
    zero-order hold (size L, captured 05-21: about half of the frames in the run repeat the
    previous pose, holds of 2-8 frames, up to 31).

    A hold is a run of frames with an unchanged root xy.  The sample is taken to be valid at the
    first frame of the run; its pose is read at the last frame of the run, because the retarget
    IK is warm-started and keeps converging while the input is held.  Runs longer than
    `max_static` frames are treated as genuinely static (keys at both ends).  Between keys the
    trajectory is re-interpolated with a shape-preserving cubic (PCHIP).

    -> Q_new, info(dict: held_pct, longest_hold, n_keys, hold_len per frame)
    """
    from scipy.interpolate import PchipInterpolator

    T = len(Q)
    same = np.abs(np.diff(Q[:, :2], axis=0)).max(1) < 1e-9
    starts = [0] + [i + 1 for i in range(T - 1) if not same[i]]
    ends = starts[1:] + [T]
    kt, kq = [], []
    hold_len = np.ones(T, int)
    for a, b in zip(starts, ends):
        n = b - a
        hold_len[a:b] = n
        kt.append(a)
        kq.append(Q[b - 1])
        if n > max_static:
            kt.append(b - 1)
            kq.append(Q[b - 1])
    if kt[-1] != T - 1:
        kt.append(T - 1)
        kq.append(Q[T - 1])
    kt, kq = np.array(kt, float), np.array(kq)
    quat = kq[:, 3:7].copy()
    for i in range(1, len(quat)):
        if np.dot(quat[i], quat[i - 1]) < 0:
            quat[i] *= -1
    kq[:, 3:7] = quat
    out = PchipInterpolator(kt, kq, axis=0)(np.arange(T, dtype=float))
    out[:, 3:7] /= np.linalg.norm(out[:, 3:7], axis=1, keepdims=True)
    info = dict(held_pct=float(100.0 * same.mean()), longest_hold=int(hold_len.max()), n_keys=int(len(kt)), hold_len=hold_len)
    return out, info
