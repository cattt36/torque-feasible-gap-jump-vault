"""Stage 1 for the gap-jump + vault task (GapJumpVault-Large / -Small, sizes L and S).

Same "light" treatment as stage1_reference/build_reference.py (low-pass, ground alignment,
force-plate contacts, crop from the ready pause to the stop after landing, contact-aware
inverse dynamics), plus what this task needs:

  * canonical frame  : start root at the origin, runway along +x (the retarget runs towards -x)
  * obstacle layout  : pit and vault obstacle of every trial, mapped from the human lab frame to
                       the robot frame with the per-trial similarity (scale ~0.77 / ~0.80)
  * pit constraint   : every stance sole must lie outside the pit
  * hand support (L) : during the vault the right palm is placed on the block top (arm-only IK)
  * clearance        : no robot collision geom may be inside the obstacle (root lifted if needed)
  * inverse dynamics : sole-corner forces + palm force in friction pyramids (scipy NNLS)

Outputs per trial: <trial>_Dynamics.npz, <trial>_motion.npz (mjlab tracking format, 50 Hz),
<trial>_report.json, <trial>_layout.json.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import mujoco
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import lsq_linear

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _s1 import s1  # noqa: E402
from common import H, HERE, SRC, dehold, list_trials, load_jpos, load_supp  # noqa: E402
from audit_geometry import fit_similarity, human_xy  # noqa: E402

G = 9.81
MU = 0.6
OUT_FPS = 50.0
PALM_LOCAL = np.array([0.11, 0.01, 0.0])  # centre of right_hand_collision capsule in right_wrist_yaw_link
PALM_R = 0.035
HAND_BODY = "right_wrist_yaw_link"
ARM_JOINTS = ("right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint",
              "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint")

# Nominal human-scale obstacle sizes (m).  Pit lengths 2.0 / 1.5 m and obstacle heights 1.0 / 0.5 m are the
# user's values; block / hurdle footprints are estimated from the capture videos.
# line_z_mm: the two tape lines of the pit in the lab frame (Z along the runway, the subject runs to -Z).
# They lie at the facing edges of the take-off and the landing plate (video); plate centres = idle CoP of
# the joint csv (L 4335.6 / 1688.2, S 3777.4 / 1665.7), plates 0.6 m long -> landing-plate edge, + pit length.
NOMINAL = {
    # L: the real block is a trapezoid foam prism (top ~0.40 m, base ~0.75 m along the run); the simulation
    # obstacle is the box under its top face ("square obstacle"), which is what the vault has to clear.
    "L": dict(pit_len=2.0, top_h=1.00, kind="vault_block", len_top=0.40, len_base=0.40, width=1.00, line_z_mm=(3988.0, 1988.0)),
    "S": dict(pit_len=1.5, top_h=0.50, kind="hurdle", len_top=0.06, len_base=0.30, width=0.80, base_h=0.20, line_z_mm=(3466.0, 1966.0)),
}
LIFT_MAX = 0.13     # m, largest root lift applied over the obstacle (beyond that: reported, not fixed)
HAND_CLEAR = 0.01   # m, hand capsules vs the block outside the support interval
CLEAR_MIN = 0.02    # m, required clearance between robot geoms and the vault obstacle
PIT_MARGIN = 0.03   # m between a stance sole and the pit edge
PIT_DEPTH = 0.40    # m, simulation trench depth
HAND_MAX_BW = 0.5   # upper bound of the palm support force in the inverse dynamics (x body weight)
EXCLUDE = {}


# ----------------------------------------------------------------------------- inputs

def read_rigid_bodies():
    out = {}
    with open(os.path.join(HERE, "data", "obstacle_rigid_bodies.csv"), encoding="utf-8") as f:
        for row in csv.DictReader(f):
            out[row["trial"]] = dict(name=row["rigid_body"], p_mm=[float(row["x_mm"]), float(row["y_mm"]), float(row["z_mm"])])
    return out


def read_phase(size, num):
    """-> steps [(foot, t0, t1)], landing (t0, t1) | None  (seconds on the force clock)."""
    if size == "L":
        p = os.path.join(SRC, "phase_L", f"GapJumpVault-Large_{num:03d}_ForcePlate_CleanUp_segmentation.csv")
    else:
        p = os.path.join(SRC, "phase_S", f"GapJumpVault-Small_{num:03d}_segmentation.csv")
    if not os.path.exists(p):
        return [], None
    steps, landing = [], None
    with open(p, encoding="utf-8-sig") as f:
        rows = [r for r in csv.reader(f) if r and not r[0].startswith("#")]
    hdr = rows[0]
    # the phase files have Chinese column names and labels: foot, start time (s), end time (s), left foot, both feet landed
    i_name, i_foot, i_t0, i_t1 = 0, hdr.index("脚"), hdr.index("起始时间(s)"), hdr.index("结束时间(s)")
    for r in rows[1:]:
        if r[i_name].startswith("Step"):
            steps.append((0 if r[i_foot] == "左脚" else 1, float(r[i_t0]), float(r[i_t1])))
        elif r[i_name].startswith("双脚落地"):
            landing = (float(r[i_t0]), float(r[i_t1]))
    return steps, landing


# ----------------------------------------------------------------------------- geometry helpers

def rotz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def to_canonical(r, Q, yaw, p0):
    """Rotate about z by -yaw and translate so that p0 -> origin."""
    R = rotz(-yaw)
    out = Q.copy()
    out[:, :3] = (Q[:, :3] - np.array([p0[0], p0[1], 0.0])) @ R.T
    qz = np.array([np.cos(-yaw / 2), 0, 0, np.sin(-yaw / 2)])
    for t in range(len(Q)):
        q = np.zeros(4)
        mujoco.mju_mulQuat(q, qz, Q[t, 3:7])
        out[t, 3:7] = q
    return out


def poly_signed_dist(P, poly):
    """Signed distance of 2-D points P (n,2) to a convex polygon (ccw vertices): <0 inside."""
    n = len(poly)
    d_in = np.full(len(P), -np.inf)
    d_out = np.full(len(P), np.inf)
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        e = b - a
        nrm = np.array([e[1], -e[0]]) / np.linalg.norm(e)  # outward for ccw
        d_in = np.maximum(d_in, (P - a) @ nrm)
        tt = np.clip(((P - a) @ e) / (e @ e), 0, 1)
        d_out = np.minimum(d_out, np.linalg.norm(P - (a + tt[:, None] * e), axis=1))
    return np.where(d_in <= 0, d_in, d_out)


def obstacle_profile(ob):
    """x-z cross-section polygon(s) of the obstacle (ccw), list of (poly, y_half_width)."""
    xc, top = ob["x"], ob["top_z"]
    lt, lb = ob["len_top"] / 2, ob["len_base"] / 2
    if ob["kind"] == "vault_block":
        return [np.array([[xc - lb, 0.0], [xc + lb, 0.0], [xc + lt, top], [xc - lt, top]])]
    bh = ob["base_h"]
    return [np.array([[xc - lb, 0.0], [xc + lb, 0.0], [xc + lb, bh], [xc - lb, bh]]),
            np.array([[xc - lt, bh], [xc + lt, bh], [xc + lt, top], [xc - lt, top]])]


class Geoms:
    """Collision geoms of the robot as spheres along capsule axes (for clearance checks)."""

    def __init__(self, r):
        m = r.m
        self.items = []
        for g in range(m.ngeom):
            if not (m.geom_contype[g] or m.geom_conaffinity[g]):
                continue
            name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or f"geom{g}"
            if m.geom_bodyid[g] == 0:
                continue
            rad = float(m.geom_size[g, 0])
            half = float(m.geom_size[g, 1]) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE else 0.0
            self.items.append((g, name, rad, half))

    def points(self, d):
        P, Rr, N = [], [], []
        for g, name, rad, half in self.items:
            c = d.geom_xpos[g]
            ax = d.geom_xmat[g].reshape(3, 3)[:, 2]
            for u in ((-1.0, 0.0, 1.0) if half > 0 else (0.0,)):
                P.append(c + u * half * ax)
                Rr.append(rad)
                N.append(name)
        return np.array(P), np.array(Rr), N


def is_hand_geom(n):
    return n.startswith("right_hand") or n.startswith("right_wrist")


def hand_clearance(r, geoms, q, ob):
    """Min signed clearance of the right hand / wrist capsules vs the obstacle at one configuration."""
    r.d.qpos[:] = q
    mujoco.mj_kinematics(r.m, r.d)
    P, Rr, N = geoms.points(r.d)
    sel = np.array([is_hand_geom(n) for n in N])
    P, Rr = P[sel], Rr[sel]
    iny = np.abs(P[:, 1] - ob["y"]) <= ob["width"] / 2 + Rr
    dmin = np.full(len(P), np.inf)
    for poly in obstacle_profile(ob):
        dmin = np.minimum(dmin, poly_signed_dist(P[:, [0, 2]], poly))
    clr = float(np.where(iny, dmin - Rr, np.inf).min())
    # height by which the hand has to rise to be completely above the top plane (points over the footprint)
    over = iny & (np.abs(P[:, 0] - ob["x"]) <= ob["len_top"] / 2 + Rr)
    need = float((ob["top_z"] - (P[over, 2] - Rr[over])).max()) if over.any() else 0.0
    return clr, need


def clearance(r, geoms, Q, ob, skip=None):
    """Min signed clearance (m) robot geoms vs obstacle per frame (negative = penetration)."""
    polys = obstacle_profile(ob)
    T = len(Q)
    out = np.full(T, np.inf)
    worst = [""] * T
    x0, x1 = ob["x"] - ob["len_base"] / 2 - 0.6, ob["x"] + ob["len_base"] / 2 + 0.6
    for t in range(T):
        if not (x0 < Q[t, 0] < x1):
            continue
        r.d.qpos[:] = Q[t]
        mujoco.mj_kinematics(r.m, r.d)
        P, Rr, N = geoms.points(r.d)
        iny = np.abs(P[:, 1] - ob["y"]) <= ob["width"] / 2 + Rr
        dmin = np.full(len(P), np.inf)
        for poly in polys:
            dmin = np.minimum(dmin, poly_signed_dist(P[:, [0, 2]], poly))
        dd = np.where(iny, dmin - Rr, np.inf)
        if skip is not None and skip[t]:
            dd = np.where([is_hand_geom(n) for n in N], np.inf, dd)
        i = int(np.argmin(dd))
        out[t], worst[t] = dd[i], N[i]
    return out, worst


# ----------------------------------------------------------------------------- hand IK

def palm_pos(r, hid):
    return r.d.xpos[hid] + r.d.xmat[hid].reshape(3, 3) @ PALM_LOCAL


def arm_ik(r, q, target, hid, dof_ids, lo, hi, iters=40):
    """Move the palm centre to `target` with the right-arm joints only (damped least squares)."""
    q = q.copy()
    q0 = q.copy()
    jp = np.zeros((3, r.m.nv))
    for _ in range(iters):
        s1.fk(r, q)
        e = target - palm_pos(r, hid)
        if np.linalg.norm(e) < 1e-4:
            break
        mujoco.mj_jac(r.m, r.d, jp, None, palm_pos(r, hid), hid)
        J = jp[:, dof_ids]
        w = 0.02  # posture regularisation towards the retargeted arm
        A = np.vstack([J, w * np.eye(len(dof_ids))])
        b = np.concatenate([e, w * (q0[7:][np.array(dof_ids) - 6] - q[7:][np.array(dof_ids) - 6])])
        dq = np.linalg.lstsq(A, b, rcond=None)[0]
        qa = q[7:][np.array(dof_ids) - 6] + np.clip(dq, -0.2, 0.2)
        q[7 + np.array(dof_ids) - 6] = np.clip(qa, lo + 0.01, hi - 0.01)
    s1.fk(r, q)
    return q, float(np.linalg.norm(target - palm_pos(r, hid)))


# ----------------------------------------------------------------------------- dynamics (NNLS)

RAYS = np.array([[MU, MU, 1.0], [MU, -MU, 1.0], [-MU, MU, 1.0], [-MU, -MU, 1.0]])


def solve_contact_forces(r, q, v, a, contact, phase, hand_on, hid):
    """Per-foot world force (2,3), palm force (3,), joint torques, base residual, qfrc_inverse."""
    m, d = s1.inverse_model(r)
    d.qpos[:] = q
    d.qvel[:] = v
    d.qacc[:] = a
    mujoco.mj_inverse(m, d)
    tau_full = d.qfrc_inverse.copy()
    Js, owners = [], []
    jp = np.zeros((3, m.nv))
    for k, fid in enumerate(r.foot_ids):
        if not contact[k]:
            continue
        corners = s1.CORNER_SETS.get(int(phase[k]), s1.CORNER_SETS[1])
        for p in s1.sole_points(r, fid, d)[corners]:
            mujoco.mj_jac(m, d, jp, None, p, fid)
            Js.append(jp.copy())
            owners.append(k)
    if hand_on:
        p = d.xpos[hid] + d.xmat[hid].reshape(3, 3) @ PALM_LOCAL - np.array([0, 0, PALM_R])
        mujoco.mj_jac(m, d, jp, None, p, hid)
        Js.append(jp.copy())
        owners.append(2)
    foot_f, hand_f = np.zeros((2, 3)), np.zeros(3)
    if not Js:
        return foot_f, hand_f, tau_full[6:].copy(), tau_full[:6].copy(), tau_full
    # f_i = RAYS^T lam_i, lam >= 0  ->  min || sum_i Jb_i^T RAYS^T lam_i - tau_base ||
    cols = []
    for J in Js:
        cols.append(J[:, :6].T @ RAYS.T)  # 6 x 4
    A = np.hstack(cols)
    scale = np.array([1, 1, 1, 3, 3, 3.0])[:, None]  # weight base moments (Nm) vs forces (N)
    A_aug = np.vstack([A * scale, 1e-3 * np.eye(A.shape[1])])
    b_aug = np.concatenate([tau_full[:6] * scale[:, 0], np.zeros(A.shape[1])])
    # the G1 arm (25 N.m shoulder / elbow) cannot carry the body: palm normal force <= HAND_MAX_BW x weight
    ub = np.full(A.shape[1], np.inf)
    for i, o in enumerate(owners):
        if o == 2:
            ub[4 * i : 4 * i + 4] = HAND_MAX_BW * r.mass * G / 4.0
    lam = lsq_linear(A_aug, b_aug, bounds=(0.0, ub), max_iter=200).x
    gen = np.zeros(m.nv)
    for i, J in enumerate(Js):
        fi = RAYS.T @ lam[4 * i : 4 * i + 4]
        gen += J.T @ fi
        if owners[i] == 2:
            hand_f += fi
        else:
            foot_f[owners[i]] += fi
    return foot_f, hand_f, tau_full[6:] - gen[6:], tau_full[:6] - gen[:6], tau_full


# ----------------------------------------------------------------------------- per trial

def process_trial(r, geoms, ti, supp, rbs, out_dir, verbose=False):
    size, key = ti["size"], ti["key"]
    nom = NOMINAL[size]
    Q0, fps = load_jpos(ti["npz"], r.joint_names)
    # trimmed exports start with a reference-pose frame somewhere else in the room: cut it
    jump = np.linalg.norm(np.diff(Q0[:40, :2], axis=0), axis=1)
    lead = int(np.where(jump > 0.15)[0].max()) + 1 if (jump > 0.15).any() else 0
    Q0 = Q0[lead:]
    Q0, hold = dehold(Q0)  # size L: the source stream has held frames; no-op for clean data
    T = len(Q0)
    hid = mujoco.mj_name2id(r.m, mujoco.mjtObj.mjOBJ_BODY, HAND_BODY)
    dof_ids = [r.m.jnt_dofadr[mujoco.mj_name2id(r.m, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in ARM_JOINTS]
    arm_idx = np.array(dof_ids) - 6
    arm_lo, arm_hi = r.lo[arm_idx], r.hi[arm_idx]

    # --- ground offset, kinematic contacts
    # The force plates are slabs lying on the floor (~7 cm): every step on a plate, and the landing, is that
    # much higher than the run-up on the floor.  The simulation ground is flat, so the support height of
    # every stance is measured (slow, low sole) and removed with a smooth offset over time.
    low, speed = s1.detect_kinematic_contacts(r, Q0, fps)
    base = float(np.percentile(low.min(1), 2))
    slow = s1.clean_runs((low - base < 0.12) & (speed < 0.35), 4)
    tk, hk = [], []
    for k in range(2):
        for a, b in s1.intervals(slow[:, k]):
            tk.append(0.5 * (a + b))
            hk.append(float(np.median(low[a : b + 1, k])))
    if len(tk) >= 2:
        order = np.argsort(tk)
        support_h = np.interp(np.arange(T), np.array(tk)[order], np.array(hk)[order])
        support_h = gaussian_filter1d(support_h, 0.12 * fps, mode="nearest")
    else:
        support_h = np.full(T, base)
    Q0[:, 2] -= support_h
    low = low - support_h[:, None]
    ground = float(np.median(support_h))
    plate_step_m = float(np.percentile(support_h, 95) - np.percentile(support_h, 5))
    kin = s1.clean_runs((low < 0.03) & (speed < 0.35), 4)
    planted = (low < 0.04) & (speed < 0.6)
    heading = np.array([np.arctan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2)) for q in Q0[:, 3:7]])

    # --- annotation events (Supplement) -> similarity human -> robot
    sv = supp[key]
    events = [dict(e, kind=f"step{i + 1}") for i, e in enumerate(sv["steps"])]
    if size == "S":
        events.append(dict(sv["takeoff"], kind="takeoff"))
    events.append(dict(sv["landing"], kind="landing"))
    events = [e for e in events if np.isfinite(e["p_mm"]).all()]
    toe = np.zeros((T, 2, 3))
    for t in range(T):
        s1.fk(r, Q0[t])
        for k, fid in enumerate(r.foot_ids):
            toe[t, k] = r.d.xpos[fid] + r.d.xmat[fid].reshape(3, 3) @ s1.TOE_LOCAL
    cands = []
    max_f = max(e["frame"] for e in events)
    for off in range(-max_f, 201):
        idx = [e["frame"] - 1 + off for e in events]
        if min(idx) < 0 or max(idx) >= T:
            continue
        A = np.array([human_xy(e["p_mm"]) for e in events])
        B = np.array([toe[i, 0 if e["foot"] == "L" else 1, :2] for e, i in zip(events, idx)])
        # drop gross outliers of the table (e.g. a mistyped row) with one robust refit
        s, yaw, tt, res, R = fit_similarity(A, B)
        keep = res < max(0.15, 3 * np.median(res))
        if keep.sum() >= 4 and not keep.all():
            s, yaw, tt, res_k, R = fit_similarity(A[keep], B[keep])
            res = np.linalg.norm((s * (R @ A.T).T + tt) - B, axis=1)
        if not (0.6 < s < 0.95):
            continue
        cands.append((float(np.sqrt((res[keep] ** 2).mean())), off, s, yaw, tt, res, keep))
    fit_rms, ann_off, scale, yaw, tvec, res, keep = min(cands, key=lambda c: c[0] + 0.03 * (~c[6]).sum())
    R2 = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])

    def h2r(p_mm):
        return scale * (R2 @ human_xy(p_mm)) + tvec

    # --- force-plate events on the retarget clock
    steps, landing = read_phase(size, ti["num"])
    ev = [(f, int(round(a * fps)), int(round(b * fps))) for f, a, b in steps]
    best_off, best_score = ann_off, -1e9
    if ev:
        # the phase clock is the take clock; trimmed exports are found through the annotation offset
        w35 = int(0.35 * fps)
        offs = list(range(ann_off - w35, ann_off + w35 + 1))
        if abs(ann_off) > 2 * w35:  # trimmed export: its force file (and the phases) restart at the trim point
            offs += list(range(-w35, w35 + 1))
        for off in offs:
            sc = 0.0
            for foot, s, e in ev:
                a, b = s + off, e + off
                if a < 0 or b >= T:
                    sc -= 1.0
                    continue
                sc += planted[a : b + 1, foot].mean() - planted[a : b + 1, 1 - foot].mean() * 0.5
            if sc > best_score + 1e-9:
                best_off, best_score = off, sc
    plate_events = [(f, s + best_off, e + best_off) for f, s, e in ev if 0 <= s + best_off and e + best_off < T]
    plate_match = best_score / max(len(ev), 1) if ev else 0.0
    plate = np.zeros((T, 2), bool)
    for f, s, e in plate_events:
        plate[s : e + 1, f] = True
    contact = kin.copy()
    cover = np.zeros(T, bool)
    for _, s, e in plate_events:
        cover[max(s - 6, 0) : min(e + 7, T)] = True
    contact[cover] = plate[cover]
    contact = s1.clean_runs(contact, 4)

    # --- crop: last quiet moment before the first plate step ... stop after landing
    root_speed = gaussian_filter1d(np.linalg.norm(np.gradient(Q0[:, :2], axis=0), axis=1) * fps, 4)
    first_plate = min((s for _, s, _ in plate_events), default=max(events[0]["frame"] - 1 + ann_off, 0))
    land_f = int(np.clip(sv["landing"]["frame"] - 1 + ann_off, 0, T - 1))
    last_plate = max(max((e for _, _, e in plate_events), default=0), land_f)
    quiet = root_speed < 0.3
    s0 = 0
    for t in range(first_plate, 0, -1):
        if quiet[max(t - int(0.2 * fps), 0) : t].all():
            s0 = max(t - int(0.4 * fps), 0)
            break
    # The subject stands in a T-pose facing away from the runway, turns round, settles in a ready stance and
    # runs: start at the slowest moment after the body faces the runway (before the run-up).
    aligned = np.abs((heading - yaw + np.pi) % (2 * np.pi) - np.pi) < np.radians(20)
    t_al = first_plate
    while t_al > 0 and aligned[t_al - 1]:
        t_al -= 1
    w_end = max(t_al + 1, first_plate - int(0.5 * fps))
    start_mode = "quiet"
    if t_al > s0 or root_speed[s0] > 0.5:
        s0 = max(t_al + int(np.argmin(root_speed[t_al:w_end])) - int(0.15 * fps), t_al)
        start_mode = "slowest_aligned"
    s1_ = min(last_plate + int(2.0 * fps), T - 1)
    for t in range(last_plate + int(0.15 * fps), T):
        if root_speed[t] < 0.5:
            s1_ = min(t + int(0.5 * fps), T - 1)
            break
    Q0, contact, plate = Q0[s0 : s1_ + 1], contact[s0 : s1_ + 1], plate[s0 : s1_ + 1]
    hl = hold["hold_len"][s0 : s1_ + 1]
    moving = root_speed[s0 : s1_ + 1] > 1.0
    hold_rep = dict(held_pct_in_run=round(float(100.0 * (hl[moving] > 1).mean()), 1) if moving.any() else 0.0,
                    longest_hold_in_run=int(hl[moving].max()) if moving.any() else 1)
    T = len(Q0)
    Q0 = s1.smooth_traj(Q0, s1.SMOOTH_IN_SIGMA)

    # --- canonical frame (start root at origin, runway = +x)
    p0 = Q0[0, :2].copy()
    Q0 = to_canonical(r, Q0, yaw, p0)
    Rm = rotz(-yaw)[:2, :2]

    def canon_xy(p_mm):
        return Rm @ (h2r(p_mm) - p0)

    # --- stance bookkeeping (for the pit and the report)
    P = np.zeros((T, 2, 3))
    Rf = np.zeros((T, 2, 3, 3))
    for t in range(T):
        s1.fk(r, Q0[t])
        for k, fid in enumerate(r.foot_ids):
            P[t, k] = r.d.xpos[fid]
            Rf[t, k] = r.d.xmat[fid].reshape(3, 3)
    phase_type = np.zeros((T, 2), int)
    stances = []
    for k in range(2):
        for s, e in s1.intervals(contact[:, k]):
            dz = np.array([((Rf[t, k] @ s1.TOE_LOCAL)[2] - (Rf[t, k] @ s1.HEEL_LOCAL)[2]) for t in range(s, e + 1)])
            ph = np.where(dz < -s1.ROLL_DZ, 2, np.where(dz > s1.ROLL_DZ, 3, 1))
            phase_type[s : e + 1, k] = ph
            mid = (s + e) // 2
            toe_x = max((P[t, k] + Rf[t, k] @ s1.TOE_LOCAL)[0] for t in range(s, e + 1))
            heel_x = min((P[t, k] + Rf[t, k] @ s1.HEEL_LOCAL)[0] for t in range(s, e + 1))
            stances.append(dict(foot="LR"[k], start=int(s), end=int(e), xy=[round(float(v), 4) for v in P[mid, k, :2]],
                                toe_x=round(float(toe_x), 4), heel_x=round(float(heel_x), 4),
                                plate=bool(plate[s : e + 1, k].any())))
    stances.sort(key=lambda d: d["start"])

    # --- pit: between the take-off stance (annotated step 1) and the landing stance (step 2)
    def stance_at(evn):
        f = evn["frame"] - 1 + ann_off - s0
        k = evn["foot"]
        c = [st for st in stances if st["foot"] == k]
        return min(c, key=lambda st: 0 if st["start"] <= f <= st["end"] else min(abs(st["start"] - f), abs(st["end"] - f)))

    def stance_of_plate(i):
        f, a, b = plate_events_c[i]
        c = [st for st in stances if st["foot"] == "LR"[f]]
        return max(c, key=lambda st: min(st["end"], b) - max(st["start"], a))

    plate_events_c = sorted([(f, a - s0, b - s0) for f, a, b in plate_events], key=lambda x: x[1])
    if len(plate_events_c) >= 2:
        st_to, st_ld = stance_of_plate(0), stance_of_plate(1)
    else:
        st_to, st_ld = stance_at(events[0]), stance_at(events[1])
    gap0, gap1 = st_to["toe_x"] + PIT_MARGIN, st_ld["heel_x"] - PIT_MARGIN
    pit_nom = scale * nom["pit_len"]
    # the pit lies between the two tape lines; an edge is moved only where the robot foot would stand in it
    line_near = float(canon_xy([sv["steps"][0]["p_mm"][0], 0.0, nom["line_z_mm"][0]])[0])
    line_far = float(canon_xy([sv["steps"][0]["p_mm"][0], 0.0, nom["line_z_mm"][1]])[0])
    x_near, x_far = max(line_near, gap0), min(line_far, gap1)
    pit_len = x_far - x_near
    pit = dict(x_near=round(x_near, 4), x_far=round(x_far, 4), length=round(pit_len, 4),
               line_near=round(line_near, 4), line_far=round(line_far, 4),
               near_edge_shift=round(x_near - line_near, 4), far_edge_shift=round(x_far - line_far, 4),
               nominal_length=round(pit_nom, 4), free_gap=round(gap1 - gap0, 4), depth=PIT_DEPTH,
               takeoff_foot=st_to["foot"], landing_foot=st_ld["foot"])
    pit_viol = [dict(foot=st["foot"], start=st["start"], toe_x=st["toe_x"], heel_x=st["heel_x"]) for st in stances
                if st["toe_x"] > pit["x_near"] + 1e-6 and st["heel_x"] < pit["x_far"] - 1e-6]

    # --- vault obstacle
    rb = rbs.get(key)
    rb_ok = rb is not None and (size == "L" or rb["name"].startswith("Rigid"))
    if not rb_ok:  # S_007 / S_010: csv of another take was filed under this name -> median S position
        zs = [v["p_mm"][2] for k2, v in rbs.items() if "Small" in k2 and v["name"].startswith("Rigid")]
        rb = dict(name="median_S", p_mm=[float("nan"), 541.0, float(np.median(zs))])
    # along-run position from the rigid body; lateral: block centre (L) or the runner's path (S,
    # the lateral rigid-body origin of the hurdle changed between takes)
    xo = None
    if size == "L":
        xo, yo = canon_xy(rb["p_mm"])
    else:
        to_xy, ld_xy = canon_xy(sv["takeoff"]["p_mm"]), canon_xy(sv["landing"]["p_mm"])
        xo = canon_xy([sv["takeoff"]["p_mm"][0], 0.0, rb["p_mm"][2]])[0]
        i_cross = int(np.argmin(np.abs(Q0[:, 0] - xo)))
        yo = float(Q0[i_cross, 1])
    ob = dict(kind=nom["kind"], x=round(float(xo), 4), y=round(float(yo), 4), top_z=round(scale * nom["top_h"], 4),
              len_top=round(scale * nom["len_top"], 4), len_base=round(scale * nom["len_base"], 4),
              width=round(scale * nom["width"], 4))
    if "base_h" in nom:
        ob["base_h"] = round(scale * nom["base_h"], 4)

    # --- hand support (size L): palm on the block top
    hand_on = np.zeros(T, bool)
    hand_rep = None
    Q2 = Q0.copy()
    if size == "L":
        palm = np.zeros((T, 3))
        for t in range(T):
            s1.fk(r, Q0[t])
            palm[t] = palm_pos(r, hid)
        pv = np.linalg.norm(np.gradient(palm, axis=0), axis=1) * fps
        over = (np.abs(palm[:, 0] - ob["x"]) < ob["len_top"] / 2 + 0.06) & (np.abs(palm[:, 1] - ob["y"]) < ob["width"] / 2 + 0.06)
        f_h = int(np.clip(sv["hand"]["frame"] - 1 + ann_off - s0, 0, T - 1))
        cand = over & (palm[:, 2] - PALM_R < ob["top_z"] + 0.06)
        cand = s1.clean_runs(cand[:, None], 3)[:, 0]
        runs = s1.intervals(cand)
        if runs:
            s, e = min(runs, key=lambda se: 0 if se[0] <= f_h <= se[1] else min(abs(se[0] - f_h), abs(se[1] - f_h)))
            hand_on[s : e + 1] = True
            nb = int(round(0.08 * fps))
            # The G1 arm is shorter than the scaled human arm: a fixed hand hold is out of reach while the body
            # passes, so the palm keeps its retargeted xy and is pressed onto the top plane (sliding support).
            D = np.zeros((T, len(dof_ids)))
            errs = []
            for t in range(max(s - nb, 0), min(e + nb, T - 1) + 1):
                u = 1.0 if s <= t <= e else (1 - (s - t) / nb if t < s else 1 - (t - e) / nb)
                u = float(np.clip(u, 0, 1))
                u = u * u * (3 - 2 * u)
                goal = palm[t].copy()
                goal[2] = (1 - u) * max(palm[t, 2], ob["top_z"] + PALM_R) + u * (ob["top_z"] + PALM_R)
                q, err = arm_ik(r, Q0[t], goal, hid, dof_ids, arm_lo, arm_hi)
                D[t] = q[7:][arm_idx] - Q0[t, 7:][arm_idx]
                if s <= t <= e:
                    errs.append(err)
            D = gaussian_filter1d(D, 1.5, axis=0, mode="nearest")
            Q2[:, 7 + arm_idx] = np.clip(Q0[:, 7 + arm_idx] + D, arm_lo + 0.005, arm_hi - 0.005)
            # before / after the support the hand must stay outside the block: raise the palm where it dips in
            n_fix = 0
            for _ in range(4):
                changed = False
                for t in range(max(s - int(0.6 * fps), 0), min(e + int(0.6 * fps), T - 1) + 1):
                    if s <= t <= e:
                        continue
                    c, need = hand_clearance(r, geoms, Q2[t], ob)
                    if c < HAND_CLEAR:
                        s1.fk(r, Q2[t])
                        goal = palm_pos(r, hid) + np.array([0.0, 0.0, max(need, 0.0) + HAND_CLEAR + 0.005])
                        q, _ = arm_ik(r, Q2[t], goal, hid, dof_ids, arm_lo, arm_hi)
                        D[t] = q[7:][arm_idx] - Q0[t, 7:][arm_idx]
                        changed = True
                        n_fix += 1
                if not changed:
                    break
                D = gaussian_filter1d(D, 1.0, axis=0, mode="nearest")
                Q2[:, 7 + arm_idx] = np.clip(Q0[:, 7 + arm_idx] + D, arm_lo + 0.005, arm_hi - 0.005)
            tgt = np.array([palm[s : e + 1, 0].mean(), palm[s : e + 1, 1].mean(), ob["top_z"] + PALM_R])
            hand_after = min(hand_clearance(r, geoms, Q2[t], ob)[0] for t in range(max(s - int(0.6 * fps), 0), min(e + int(0.6 * fps), T - 1) + 1)
                             if not (s <= t <= e))
            hand_rep = dict(start=int(s), end=int(e), dur_s=round((e - s + 1) / fps, 3),
                            palm_height_before=[round(float(palm[s : e + 1, 2].min() - PALM_R), 3), round(float(palm[s : e + 1, 2].max() - PALM_R), 3)],
                            target=[round(float(v), 4) for v in tgt], ik_err_max_mm=round(float(max(errs)) * 1000, 1),
                            arm_correction_max_rad=round(float(np.abs(D).max()), 3),
                            hand_clearance_outside_support_m=round(float(hand_after), 4), frames_fixed=int(n_fix))

    # --- obstacle clearance; lift the root over the obstacle if some geom still penetrates.
    # The hand / wrist capsules are exempt while the palm approaches, rests on and leaves the top.
    hand_zone = hand_on.copy()
    for s, e in s1.intervals(hand_on):
        hand_zone[max(s - 3, 0) : min(e + 3, T - 1) + 1] = True
    clr0, worst0 = clearance(r, geoms, Q2, ob, hand_zone)
    lift, lift_geom = 0.0, None
    if clr0.min() < CLEAR_MIN:
        i0 = int(np.argmin(clr0))
        lift_geom = worst0[i0]
        nofoot = ~contact.any(1)
        a = i0
        while a > 0 and nofoot[a - 1]:
            a -= 1
        b = i0
        while b < T - 1 and nofoot[b + 1]:
            b += 1
        if b - a >= 6:
            w = np.zeros(T)
            u = (np.arange(a, b + 1) - a) / (b - a)
            w[a : b + 1] = np.clip(np.sin(np.pi * u) / np.sin(np.pi * 0.2), 0.0, 1.0)
            w = gaussian_filter1d(w, 2.0, mode="nearest")
            bad = np.where((clr0 < CLEAR_MIN) & (w > 0.15))[0]
            k = max((CLEAR_MIN - clr0[t]) / w[t] for t in bad) if len(bad) else 0.0
            k = min(k, LIFT_MAX)
            Q2[:, 2] += k * w
            lift = float(k)
    clr, worst = clearance(r, geoms, Q2, ob, hand_zone)
    i_w = int(np.argmin(clr))

    # --- inverse dynamics with feet + palm contacts
    V, A = s1.qvel_qacc(r, Q2, fps)
    nu = len(r.joint_names)
    tau = np.zeros((T, nu))
    foot_force = np.zeros((T, 2, 3))
    hand_force = np.zeros((T, 3))
    residual = np.zeros((T, 6))
    qfrc = np.zeros((T, r.m.nv))
    for t in range(T):
        foot_force[t], hand_force[t], tau[t], residual[t], qfrc[t] = solve_contact_forces(
            r, Q2[t], V[t], A[t], contact[t], phase_type[t], hand_on[t], hid)

    # --- diagnostics
    joint_q = Q2[:, 7:]
    excess = np.maximum(joint_q - r.hi, 0) + np.maximum(r.lo - joint_q, 0)
    mid, half = 0.5 * (r.lo + r.hi), 0.5 * (r.hi - r.lo)
    soft_excess = np.maximum(np.abs(joint_q - mid) - 0.9 * half, 0)
    tau_ratio = np.abs(tau) / r.effort
    vel_ratio = np.abs(V[:, 6:]) / r.vel_limit
    low2 = np.zeros((T, 2))
    com = np.zeros((T, 3))
    for t in range(T):
        s1.fk(r, Q2[t])
        com[t] = r.d.subtree_com[1]
        for k, fid in enumerate(r.foot_ids):
            low2[t, k] = s1.sole_points(r, fid)[:, 2].min()
    selfc = np.array([s1.self_collisions(r, Q2[t]) for t in range(0, T, 2)])
    res_force = np.linalg.norm(residual[:, :3], axis=1)
    weight = r.mass * G
    flight = ~contact.any(1) & ~hand_on
    flights = [dict(start=int(s), end=int(e), dur_s=round((e - s + 1) / fps, 3)) for s, e in s1.intervals(flight) if e - s >= 3]
    root_speed = np.linalg.norm(V[:, :2], axis=1)
    arm_cols = arm_idx
    report = dict(
        trial=key, size=size, subject=ti["subject"], frames=T, fps=fps, crop=[int(s0 + lead), int(s1_ + lead)],
        ground_offset_m=round(ground, 4), plate_step_removed_m=round(plate_step_m, 4), start_mode=start_mode,
        start_root_speed=round(float(np.linalg.norm(V[0, :2])), 3),
        start_heading_deg=round(float(np.degrees(np.arctan2(2 * (Q2[0, 3] * Q2[0, 6] + Q2[0, 4] * Q2[0, 5]), 1 - 2 * (Q2[0, 5] ** 2 + Q2[0, 6] ** 2)))), 1),
        phase_to_file_offset_frames=int(best_off + lead), lead_cut_frames=int(lead), plate_offset_s=round(best_off / fps, 3), plate_match=round(float(plate_match), 3),
        n_plate_events=len(plate_events), annotation_offset_frames=int(ann_off), scale=round(float(scale), 4),
        yaw_deg=round(float(np.degrees(yaw)), 2), fit_rms_m=round(fit_rms, 4), fit_dropped_events=int((~keep).sum()),
        n_stances=len(stances), n_flights=len(flights), source_holds=hold_rep,
        pit=pit, pit_violations=pit_viol, obstacle=ob, hand_support=hand_rep,
        clearance_before_lift_m=round(float(clr0.min()), 4), root_lift_m=round(lift, 4), lift_geom=lift_geom,
        clearance_min_m=round(float(clr.min()), 4), clearance_worst_geom=worst[i_w],
        com_height_max_m=round(float(com[:, 2].max()), 3), root_height_max_m=round(float(Q2[:, 2].max()), 3),
        sole_penetration_max_mm=round(float(max(-low2.min(), 0) * 1000), 2),
        joint_limit_excess_max_rad=round(float(excess.max()), 4),
        soft_limit_frames_pct=round(float((soft_excess > 1e-3).any(1).mean() * 100), 2),
        torque_ratio_max=round(float(tau_ratio.max()), 3),
        torque_over_frames_pct=round(float((tau_ratio > 1).any(1).mean() * 100), 2),
        torque_worst=[(r.joint_names[j], round(float(tau_ratio[:, j].max()), 2), round(float((tau_ratio[:, j] > 1).mean() * 100), 2))
                      for j in np.argsort(-tau_ratio.max(0))[:4]],
        arm_torque_ratio_max_in_support=round(float(tau_ratio[hand_on][:, arm_cols].max()), 3) if hand_on.any() else None,
        hand_force_over_weight_max=round(float(np.linalg.norm(hand_force, axis=1).max() / weight), 3),
        vel_ratio_max=round(float(vel_ratio.max()), 3),
        vel_worst=[(r.joint_names[j], round(float(vel_ratio[:, j].max()), 2)) for j in np.argsort(-vel_ratio.max(0))[:3]],
        root_lin_acc_p99=round(float(np.percentile(np.linalg.norm(A[:, :3], axis=1), 99)), 1),
        residual_stance_p95=round(float(np.percentile(res_force[contact.any(1)], 95) / weight), 3) if contact.any() else 0.0,
        residual_flight_p95=round(float(np.percentile(res_force[flight], 95) / weight), 3) if flight.any() else 0.0,
        base_residual_force_over_weight_p95=round(float(np.percentile(res_force, 95) / weight), 3),
        peak_grf_over_weight=round(float(np.linalg.norm(foot_force, axis=-1).sum(1).max() / weight), 2),
        self_collision_frames=int((selfc[:, 0] > 0).sum() * 2), self_penetration_max_mm=round(float(selfc[:, 1].max() * 1000), 1),
        root_speed_max=round(float(root_speed.max()), 2), root_speed_p95=round(float(np.percentile(root_speed, 95)), 2),
        flights=flights, stances=stances,
    )
    qc_fail = []
    if hold_rep["longest_hold_in_run"] > 12:
        qc_fail.append(f"source hold of {hold_rep['longest_hold_in_run']} frames")
    if report["root_lin_acc_p99"] > 45 or report["root_speed_max"] > 4.6:
        qc_fail.append("root acceleration / speed outlier")
    if report["torque_ratio_max"] > 8:
        qc_fail.append("torque ratio > 8")
    if pit_viol:
        qc_fail.append("stance inside the pit")
    if not plate_events:
        qc_fail.append("no force-plate data for this take")
    if size == "L" and hand_rep is None:
        qc_fail.append("no hand support found")
    if report["clearance_min_m"] < -0.04:
        qc_fail.append("obstacle penetration > 4 cm")
    report["qc_pass"] = not qc_fail
    report["qc_fail"] = qc_fail
    layout = dict(
        trial=key, size=size, qc_pass=not qc_fail, frame="canonical: origin = start root xy on the ground, +x = runway, +y = left, +z = up; robot scale",
        human_to_robot_scale=round(float(scale), 4),
        pit=pit, obstacle=ob,
        human_scale=dict(pit_length_m=nom["pit_len"], obstacle_top_m=nom["top_h"]),
        start_root=[0.0, 0.0, round(float(Q2[0, 2]), 4)], end_root=[round(float(v), 4) for v in Q2[-1, :3]],
        footholds=[dict(foot=st["foot"], xy=st["xy"], t_s=round(st["start"] / fps, 3)) for st in stances],
        hand_support=None if hand_rep is None else dict(hand="R", xyz=hand_rep["target"], t_s=[round(hand_rep["start"] / fps, 3), round(hand_rep["end"] / fps, 3)]),
    )

    os.makedirs(out_dir, exist_ok=True)
    np.savez_compressed(
        os.path.join(out_dir, f"{key}_Dynamics.npz"),
        qpos=Q2, qvel=V, qacc=A, qfrc_inverse=qfrc, actuator_tau=tau,
        actuator_names=np.array(r.joint_names), actuator_joint_names=np.array(r.joint_names),
        actuator_torque_limits=r.effort, actuator_velocity_limits=r.vel_limit, fps=np.array(fps),
        robot_mass_kg=np.array(r.mass), foot_contact=contact, foot_force_world=foot_force,
        hand_contact=hand_on, hand_force_world=hand_force, obstacle_clearance_m=clr,
        base_residual_wrench=residual, joint_limit_excess=excess, joint_limit_names=np.array(r.joint_names),
        sole_min_height_m=low2, source_crop=np.array([s0 + lead, s1_ + lead]), time_scale=np.array(1.0),
    )
    Q50 = s1.resample(r, Q2, fps, OUT_FPS)
    motion = s1.export_mjlab_motion(r, Q50, OUT_FPS)
    idx = np.clip(np.round(np.arange(len(Q50)) * fps / OUT_FPS).astype(int), 0, T - 1)
    motion["foot_contact"] = contact[idx]
    motion["hand_contact"] = hand_on[idx]
    np.savez_compressed(os.path.join(out_dir, f"{key}_motion.npz"), **motion)
    json.dump(report, open(os.path.join(out_dir, f"{key}_report.json"), "w"), indent=1)
    json.dump(layout, open(os.path.join(out_dir, f"{key}_layout.json"), "w"), indent=1)
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(H, "data", "tkfq", "ref_v1"))
    ap.add_argument("--sizes", default="LS")
    ap.add_argument("--trials", nargs="*", default=None)
    args = ap.parse_args()
    r = s1.load_robot()
    geoms = Geoms(r)
    rbs = read_rigid_bodies()
    for size in args.sizes:
        supp = load_supp(size)
        for ti in list_trials(size):
            if args.trials and ti["key"] not in args.trials:
                continue
            if ti["key"] in EXCLUDE or ti["key"] not in supp:
                print(json.dumps(dict(trial=ti["key"], skipped=EXCLUDE.get(ti["key"], "no supplement row"))), flush=True)
                continue
            try:
                rep = process_trial(r, geoms, ti, supp, rbs, os.path.join(args.out, size))
            except Exception as ex:  # keep going, report at the end
                import traceback
                print(json.dumps(dict(trial=ti["key"], error=repr(ex), tb=traceback.format_exc()[-600:])), flush=True)
                continue
            print(json.dumps({k: rep[k] for k in rep if k not in ("flights", "stances")}), flush=True)


if __name__ == "__main__":
    main()
