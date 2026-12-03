"""Audit: map the human key events (Supplement tables) onto the retargeted G1 motion.

For every trial: FK toe / hand trajectories, estimate the frame offset between the annotation
numbering and the retarget file, fit a 2-D similarity (scale, yaw, translation) human -> robot
from the toe positions at the annotated stance events, and report the residuals.
"""
from __future__ import annotations

import json
import os
import sys

import mujoco
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _s1 import s1  # noqa: E402

TOE_LOCAL, load_robot, fk = s1.TOE_LOCAL, s1.load_robot, s1.fk

from common import H, list_trials, load_jpos, load_supp  # noqa: E402

OUT = os.path.join(H, "data", "tkfq", "audit")


def body_tracks(r, Q):
    m = r.m
    ids = {n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) for n in
           ("left_ankle_roll_link", "right_ankle_roll_link", "left_wrist_yaw_link", "right_wrist_yaw_link", "pelvis", "torso_link")}
    T = len(Q)
    tr = {k: np.zeros((T, 3)) for k in ("L", "R", "LH", "RH", "pelvis", "torso", "com")}
    for t in range(T):
        fk(r, Q[t])
        d = r.d
        for k, b in (("L", "left_ankle_roll_link"), ("R", "right_ankle_roll_link")):
            tr[k][t] = d.xpos[ids[b]] + d.xmat[ids[b]].reshape(3, 3) @ TOE_LOCAL
        tr["LH"][t] = d.xpos[ids["left_wrist_yaw_link"]]
        tr["RH"][t] = d.xpos[ids["right_wrist_yaw_link"]]
        tr["pelvis"][t] = d.xpos[ids["pelvis"]]
        tr["torso"][t] = d.xpos[ids["torso_link"]]
        tr["com"][t] = d.subtree_com[1]
    return tr


def fit_similarity(A, B):
    """B ~= s R A + t (2-D, proper rotation). A, B: (n,2). -> s, yaw, t, residuals."""
    ca, cb = A.mean(0), B.mean(0)
    a, b = A - ca, B - cb
    Hm = a.T @ b
    U, S, Vt = np.linalg.svd(Hm)
    D = np.diag([1.0, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    s = (S * np.diag(D)).sum() / (a**2).sum()
    t = cb - s * R @ ca
    res = np.linalg.norm((s * (R @ A.T).T + t) - B, axis=1)
    return s, np.arctan2(R[1, 0], R[0, 0]), t, res, R


def human_xy(p_mm):
    """Lab (X lateral, Y up, Z runway) -> right-handed ground coords (forward=-Z, left) in m.

    The subject runs towards -Z. With Y up, forward = -Z gives left = -X.
    """
    return np.array([-p_mm[2], -p_mm[0]]) / 1000.0


def analyse(r, tinfo, supp):
    Q, fps = load_jpos(tinfo["npz"], r.joint_names)
    T = len(Q)
    tr = body_tracks(r, Q)
    ev = supp[tinfo["key"]]
    events = [dict(e, kind=f"step{i + 1}") for i, e in enumerate(ev["steps"])]
    if tinfo["size"] == "S":
        events.append(dict(ev["takeoff"], kind="takeoff"))
    events.append(dict(ev["landing"], kind="landing"))
    events = [e for e in events if np.isfinite(e["p_mm"]).all()]
    # offset search: annotated foot should be low and slow at frame + off
    speed = {k: np.linalg.norm(np.gradient(tr[k], axis=0), axis=1) * fps for k in ("L", "R")}
    zmin = min(tr["L"][:, 2].min(), tr["R"][:, 2].min())
    best = None
    for off in range(-900, 200):
        sc, ok = 0.0, True
        for e in events:
            i = e["frame"] - 1 + off
            if i < 0 or i >= T:
                ok = False
                break
            k = e["foot"]
            sc += (tr[k][i, 2] - zmin) + 0.05 * speed[k][i]
        if ok and (best is None or sc < best[0] - 1e-9):
            best = (sc, off)
    if best is None:
        return dict(key=tinfo["key"], error="no valid offset", frames=T)
    # refine: similarity residual over offsets near plateau
    cands = []
    for off in range(-900, 200):
        idx = [e["frame"] - 1 + off for e in events]
        if min(idx) < 0 or max(idx) >= T:
            continue
        A = np.array([human_xy(e["p_mm"]) for e in events])
        B = np.array([tr[e["foot"]][i, :2] for e, i in zip(events, idx)])
        s, yaw, t, res, R = fit_similarity(A, B)
        cands.append((float(np.sqrt((res**2).mean())), off, s, yaw, t, res, R))
    rms, off, s, yaw, t, res, R = min(cands, key=lambda c: c[0])
    out = dict(key=tinfo["key"], size=tinfo["size"], subject=tinfo["subject"], frames=T, fps=fps,
               off_planted=int(best[1]), off_fit=int(off), scale=round(float(s), 4), yaw_deg=round(float(np.degrees(yaw)), 2),
               t=[round(float(x), 4) for x in t], fit_rms_m=round(rms, 4), fit_max_m=round(float(res.max()), 4),
               n_events=len(events))
    # toe height of the annotated foot at the fitted offset, and hand event
    out["toe_z_at_events"] = [round(float(tr[e["foot"]][e["frame"] - 1 + off, 2] - zmin), 3) for e in events]
    out["robot_step_x"] = [round(float(tr[e["foot"]][e["frame"] - 1 + off, 0]), 3) for e in events]
    out["human_fwd_m"] = [round(float(human_xy(e["p_mm"])[0]), 3) for e in events]
    out["ground_z"] = round(float(zmin), 4)
    if ev["hand"] is not None and np.isfinite(ev["hand"]["p_mm"]).all():
        i = int(np.clip(ev["hand"]["frame"] - 1 + off, 0, T - 1))
        hp = s * (R @ human_xy(ev["hand"]["p_mm"])) + t
        out["hand"] = dict(frame=i, human_top_y_m=round(ev["hand"]["p_mm"][1] / 1000, 3),
                           mapped_xy=[round(float(x), 3) for x in hp],
                           robot_RH=[round(float(x), 3) for x in tr["RH"][i]],
                           robot_LH=[round(float(x), 3) for x in tr["LH"][i]],
                           RH_min_dist_xy=round(float(np.linalg.norm(tr["RH"][:, :2] - hp, axis=1).min()), 3),
                           RH_z_at_closest=round(float(tr["RH"][np.argmin(np.linalg.norm(tr["RH"][:, :2] - hp, axis=1)), 2] - zmin), 3))
    out["root_z_max"] = round(float(Q[:, 2].max() - zmin), 3)
    out["root_z_med"] = round(float(np.median(Q[:, 2]) - zmin), 3)
    out["root_x_range"] = [round(float(Q[:, 0].min()), 2), round(float(Q[:, 0].max()), 2)]
    out["root_y_range"] = [round(float(Q[:, 1].min()), 2), round(float(Q[:, 1].max()), 2)]
    v = np.linalg.norm(np.gradient(Q[:, :2], axis=0), axis=1) * fps
    out["root_speed_p99"] = round(float(np.percentile(v, 99)), 2)
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    r = load_robot()
    print("bodies:", [mujoco.mj_id2name(r.m, mujoco.mjtObj.mjOBJ_BODY, i) for i in range(r.m.nbody)])
    allr = []
    for size in ("L", "S"):
        supp = load_supp(size)
        for ti in list_trials(size):
            if ti["key"] not in supp:
                print(json.dumps(dict(key=ti["key"], error="no supplement row")))
                continue
            res = analyse(r, ti, supp)
            allr.append(res)
            print(json.dumps(res), flush=True)
    json.dump(allr, open(os.path.join(OUT, "geometry_audit.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
