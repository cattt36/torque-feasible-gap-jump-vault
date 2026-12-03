"""Deployment-like references and scenes for GapJumpVault (user: no torque saturation, start
from standing still as on the real robot, run slower if the robot cannot keep up).

From the stage-1 references (ref_v1/{L,S}/<clip>_motion.npz on flat ground, <clip>_layout.json):

  1. course warp   the along-run axis is compressed by k up to the landing behind the pit (shorter steps,
                   lower speed, shorter pit; timing unchanged), blending to k_obs before the obstacle.
                   Pelvis and feet are mapped through x' = W(x); the legs are re-solved by inverse
                   kinematics, so the stance feet do not slide.
  2. standing start  normal stance (default joint pose, feet parallel, one foot already on its footprint
                   of the first clip frame) held T_HOLD s  ->  blend into the clip over T_BLEND s while
                   the playback speed rises smoothly 0 -> 1 (slow-in, finished 0.3 s before the take-off
                   stance at the pit).
  3. scene         flat floor; the pit is a mat ("no-step zone", thickness --mat) between the tape lines,
                   cut back where the reference sole is more than 2 cm below the mat top; the obstacle is a cuboid of the
                   captured top height (depth 0.306 m for size L, 0.20 m for size S, width 0.80 m).

Output <out>/GapJumpVault/<clip>_motion.npz (+ src_frame), <clip>_bridge.json, <clip>_layout.json,
clips.csv.  Use with HNU_GAPVAULT_ROOT=<out>.

  python make_course.py --ref <ref_v1> --out <dir> --k 0.85 [--k-obs-L 1.0] [--k-obs-S K] [--mat 0.05]
"""
import argparse
import glob
import json
import os
import re

import mujoco
import numpy as np

from mjlab.asset_zoo.robots.unitree_g1 import g1_constants as gc

FPS = 50
FEET = ("left_ankle_roll_link", "right_ankle_roll_link")
T_HOLD = 0.5       # s, normal stance at the head of the reference (training adds a random clock hold)
T_BLEND = 0.8      # s, normal stance -> clip pose
T_SLOW_MAX = 2.0   # s, playback 0 -> 1
T_FULL = 0.3       # s of full-speed playback required before the pelvis reaches the pit
MIN_RUNUP_S = 0.8  # clips whose source reaches the pit sooner start in full run: not usable from standing
STEP_H = 0.05
HIDDEN_Z = -10.0
MAT_PIECE = 0.20   # half length of one mat piece (4 overlapping pieces cover 0.40-1.60 m)
MAT_HALF_W = 0.75
MAT_SINK = 0.02    # the mat is cut back only where the reference sole is more than this below the mat top
BOX_HALF_W = 0.40
BOX_HALF_Z = 0.50  # tall box sunk into the floor: top at any height
T_OUT = 1.0        # s, slow-out of the playback 1 -> 0 after the vault landing (shorter when the capture ends early)
T_BLEND_END = 0.8  # s, clip pose -> normal stance
T_END_HOLD = 1.0   # s, normal stance held at the end of the reference
END_MIN_AFTER = 25           # frames after the vault landing before the clip may be stopped
END_STOP_V = 0.3             # m/s: the performer has stopped
END_TURN = np.radians(40.0)  # pelvis yaw beyond this until the end of the capture = walking back
END_YAW_MAX = np.radians(35.0)
K_MAX = 1.06       # layout augmentation: largest course scale relative to the captured motion
DEPTH = {"L": 0.306, "S": 0.20}
PART = {"L": "block", "S": "box20"}


def smooth(s):
    s = np.clip(s, 0.0, 1.0)
    return s * s * (3 - 2 * s)


def slerp(a, b, s):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = float(a @ b)
    if d < 0:
        b, d = -b, -d
    if d > 0.9995:
        r = a + s * (b - a)
        return r / np.linalg.norm(r)
    th = np.arccos(d)
    return (np.sin((1 - s) * th) * a + np.sin(s * th) * b) / np.sin(th)


def quat_yaw(q):
    return float(np.arctan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2)))


def plan_end(sp, sq, P, fc, xo, fi, zf, bn):
    """Where to stop the clip after the vault (user land, at most a few steps, stand still; no walk
    back, no T-pose).  The capture is cut at the earliest of: performer stopped / start of the walk-back turn /
    arms rising to the T-pose / end of the capture, not earlier than END_MIN_AFTER frames after the landing, and
    moved to a frame with the leading foot planted (the final stance is taken on that foot)."""
    T = len(sp)
    past = sp[:, 0] >= xo
    if not past.any():
        return None
    k_obs = int(np.argmax(past))
    anyc = fc.any(1) if fc.ndim == 2 else fc.astype(bool)
    a = np.where(~anyc[k_obs:])[0]
    k_air = k_obs + int(a[0]) if len(a) else k_obs
    ld = np.where(anyc[k_air:])[0]
    k_land = k_air + int(ld[0]) if len(ld) else k_air
    yaw = np.unwrap(np.array([quat_yaw(q) for q in sq]))
    v = np.linalg.norm(np.gradient(sp[:, :2], 1.0 / FPS, axis=0), axis=1)
    v = np.convolve(v, np.ones(9), "same") / np.convolve(np.ones(T), np.ones(9), "same")
    cand = {"capture end": T - 1}
    i = np.where(v[k_land + 10:] < END_STOP_V)[0]
    if len(i):
        cand["stopped"] = k_land + 10 + int(i[0])
    if abs(yaw[-1]) > END_TURN:
        i = np.where(np.abs(yaw[k_land:]) <= END_TURN)[0]
        cand["turn"] = k_land + (int(i[-1]) if len(i) else 0)
    sh = [bn.index(s_ + "_shoulder_pitch_link") for s_ in ("left", "right")]
    wr = [bn.index(s_ + "_wrist_yaw_link") for s_ in ("left", "right")]
    up = (P[:, wr[0], 2] > P[:, sh[0], 2] - 0.15) & (P[:, wr[1], 2] > P[:, sh[1], 2] - 0.15)
    i = np.where(up[k_land + 15:])[0]
    if len(i):
        cand["arms"] = k_land + int(i[0])            # 0.3 s before both arms are up
    reason = min(cand, key=cand.get)
    s_end = cand[reason]
    k_min = min(T - 1, k_land + END_MIN_AFTER)
    if s_end < k_min:
        s_end, reason = k_min, reason + "+min"
    fa = np.array(fi)
    lead = np.argmax(P[:, fa, 0], axis=1)
    fv = np.linalg.norm(np.gradient(P[:, fa], 1.0 / FPS, axis=0), axis=2)
    planted = (P[np.arange(T), fa[lead], 2] <= zf + 0.03) & (fv[np.arange(T), lead] < 0.4)
    t_ok = next((t for t in range(s_end, k_min - 1, -1) if planted[t]), None)
    if t_ok is None:
        t_ok = next((t for t in range(s_end + 1, min(T, s_end + 20)) if planted[t]), None)
    if t_ok is not None:
        s_end, anchor = t_ok, int(lead[t_ok])
    else:
        anchor, reason = int(np.argmin(P[s_end, fa, 2])), reason + "+nolead"
    n_out = int(np.clip(2 * (s_end - k_land - 3), 10, int(T_OUT * FPS)))
    rate = smooth(1.0 - (np.arange(n_out) + 1) / n_out)
    s0 = int(np.floor(s_end - rate.sum()))
    s_fin = float(s0 + rate.sum())
    n_bl = int(T_BLEND_END * FPS)
    n_end = max(n_out, n_bl)
    return dict(k_obs=k_obs, k_land=k_land, s_end=s_end, s0=s0, s_fin=s_fin, n_out=n_out, n_end=n_end, n_blend=n_bl,
                tau=list(s0 + np.cumsum(rate)) + [s_fin] * (n_end - n_out), anchor=anchor, reason=reason,
                yaw_cut=float(np.degrees(yaw[s_end])), v_cut=float(v[s_end]), dropped_s=(T - 1 - s_end) / FPS)


class G1:
    def __init__(self):
        self.m = gc.get_spec().compile()
        self.d = mujoco.MjData(self.m)
        m = self.m
        self.jn = [m.joint(i).name for i in range(1, m.njnt)]
        self.bn = [m.body(i).name for i in range(1, m.nbody)]
        self.lo, self.hi = m.jnt_range[1:, 0].copy(), m.jnt_range[1:, 1].copy()
        init = gc.get_g1_robot_cfg().init_state.joint_pos
        self.default = np.array([next((v for p, v in init.items() if re.fullmatch(p, j)), 0.0) for j in self.jn])
        leg = lambda side: [i for i, j in enumerate(self.jn) if j.startswith(side) and any(k in j for k in ("hip", "knee", "ankle"))]  # noqa: E731
        self.legs = {FEET[0]: leg("left_"), FEET[1]: leg("right_")}
        self.all_legs = self.legs[FEET[0]] + self.legs[FEET[1]]
        self.fid = {n: m.body(n).id for n in FEET}
        self.foot_geoms = [g for g in range(m.ngeom) if (m.geom_contype[g] or m.geom_conaffinity[g])
                           and "ankle_roll" in m.body(m.geom_bodyid[g]).name]

    def set(self, p, q, jq):
        self.d.qpos[0:3], self.d.qpos[3:7], self.d.qpos[7:] = p, q, jq
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)

    def bodies(self):
        return self.d.xpos[1:].copy(), self.d.xquat[1:].copy()

    def feet(self):
        return {n: (self.d.xpos[b].copy(), self.d.xquat[b].copy()) for n, b in self.fid.items()}

    def leg_ik(self, p, q, jq, targets, iters=40):
        """legs only, pelvis pose fixed: ankle_roll_link position + orientation targets -> (joints, max pos err)"""
        m, d = self.m, self.d
        jq = np.array(jq, float)
        err = 0.0
        for foot, (tp, tq) in targets.items():
            idx = self.legs[foot]
            dofs = [6 + i for i in idx]
            b = self.fid[foot]
            jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
            qe, er = np.zeros(4), np.zeros(3)
            knee = idx[3]
            jq[knee] = max(jq[knee], 0.12)  # a straight knee is singular: start slightly flexed

            def resid(x):
                self.set(p, q, x)
                mujoco.mju_mulQuat(qe, np.asarray(tq, float), np.array([d.xquat[b][0], -d.xquat[b][1], -d.xquat[b][2], -d.xquat[b][3]]))
                mujoco.mju_quat2Vel(er, qe, 1.0)
                return np.concatenate([tp - d.xpos[b], er])

            r = resid(jq)
            lam = 1e-4
            for _ in range(iters):  # Levenberg-Marquardt: a step is kept only if the error decreases
                if np.linalg.norm(r[:3]) < 1e-5 and np.linalg.norm(r[3:]) < 1e-4:
                    break
                self.set(p, q, jq)
                mujoco.mj_jacBody(m, d, jp, jr, b)
                Jm = np.vstack([jp[:, dofs], jr[:, dofs]])
                dq = np.linalg.solve(Jm.T @ Jm + lam * np.eye(6), Jm.T @ r)
                x = jq.copy()
                x[idx] = np.clip(jq[idx] + np.clip(dq, -0.25, 0.25), self.lo[idx], self.hi[idx])
                r2 = resid(x)
                if r2 @ r2 < r @ r:
                    jq, r, lam = x, r2, max(lam / 3, 1e-6)
                else:
                    lam *= 5
            self.set(p, q, jq)
            err = max(err, float(np.linalg.norm(tp - d.xpos[b])))
        return jq, err

    def foot_points(self):
        """(x_lo, x_hi, z_low) of every foot collision geom (capsules along the sole) in the current pose"""
        m, d = self.m, self.d
        out = []
        for g in self.foot_geoms:
            p, R, s = d.geom_xpos[g], d.geom_xmat[g].reshape(3, 3), m.geom_size[g]
            hx = abs(R[0, 2]) * s[1] + s[0]
            out.append((p[0] - hx, p[0] + hx, p[2] - abs(R[2, 2]) * s[1] - s[0]))
        return out


def make_warp(lay, k_pit, k_obs, run_mult=1.0, gap_mult=1.0):
    """run_mult / gap_mult (layout augmentation, ): extra scale of the run-up (start .. 0.8 m before the
    pit, faded out 0.2 m before it) and of the stretch between the pit landing and the obstacle approach.  Timing
    is unchanged, so the start-to-pit and the pit-to-obstacle distance change while the z table of the trial stays
    valid.  A stretch (> 1) never raises the scale above K_MAX of the captured motion."""
    xn = lay["pit"]["x_near"]
    xa = lay["pit"]["x_far"] + 0.6
    xb = max(lay["obstacle"]["x"] - 2.0, xa + 0.5)
    grid = np.linspace(-5.0, 30.0, 7001)
    kk = np.interp(grid, [xa, xb], [k_pit, k_obs])
    if run_mult != 1.0 or gap_mult != 1.0:
        e = min(0.4, 0.45 * (xb - xa))
        mult = (np.interp(grid, [xn - 0.8, xn - 0.2], [run_mult, 1.0])
                * np.interp(grid, [xa, xa + e, xb - e, xb], [1.0, gap_mult, gap_mult, 1.0]))
        kk = np.where(mult > 1.0, np.maximum(kk, np.minimum(kk * mult, K_MAX)), kk * mult)
    W = np.concatenate([[0.0], np.cumsum(0.5 * (kk[1:] + kk[:-1]) * np.diff(grid))])
    W -= np.interp(0.0, grid, W)
    return lambda x: np.interp(x, grid, W)


def process(R, mf, lay, size, k_pit, k_obs, mat_t, stand_end=True, run_mult=1.0, gap_mult=1.0):
    mo = dict(np.load(mf))
    P, Q, J = mo["body_pos_w"].astype(float), mo["body_quat_w"].astype(float), mo["joint_pos"].astype(float)
    T = len(J)
    fi = [R.bn.index(n) for n in FEET]
    k_to = int(np.searchsorted(P[:, 0, 0], lay["pit"]["x_near"]))
    if k_to / FPS < MIN_RUNUP_S:
        return None, dict(reason=f"source reaches the pit after {k_to / FPS:.2f} s (already running at frame 0)")
    W = make_warp(lay, k_pit, k_obs, run_mult, gap_mult)

    # ---- 1. course warp of the source frames
    sp = P[:, 0].copy()
    sp[:, 0] = W(P[:, 0, 0])
    sq = Q[:, 0].copy()
    sj = J.copy()
    ik_err = 0.0
    if abs(k_pit - 1) > 1e-6 or abs(k_obs - 1) > 1e-6 or run_mult != 1.0 or gap_mult != 1.0:
        for t in range(T):
            tg = {n: (np.array([W(P[t, i, 0]), P[t, i, 1], P[t, i, 2]]), Q[t, i]) for n, i in zip(FEET, fi)}
            sj[t], e = R.leg_ik(sp[t], sq[t], J[t], tg)
            ik_err = max(ik_err, e)

    def src(s):
        i = int(np.clip(np.floor(s), 0, T - 1))
        j = min(i + 1, T - 1)
        f = float(np.clip(s - i, 0.0, 1.0))
        return (1 - f) * sp[i] + f * sp[j], slerp(sq[i], sq[j], f), (1 - f) * sj[i] + f * sj[j]

    # ---- 2. timeline: hold, slow-in (with the blend from the stance at its head), clip
    t_slow = float(np.clip(2 * (k_to / FPS - T_FULL), 0.6, T_SLOW_MAX))
    n_slow, n_hold, n_blend = int(t_slow * FPS), int(T_HOLD * FPS), int(T_BLEND * FPS)
    n_blend = min(n_blend, n_slow)
    rate = smooth((np.arange(n_slow) + 1) / n_slow)
    tau = np.cumsum(rate)
    k_rest = int(np.ceil(tau[-1] + 1e-6))
    zf = float(np.percentile(P[:, fi, 2], 5))
    end = plan_end(sp, sq, P, mo["foot_contact"], float(W(lay["obstacle"]["x"])), fi, zf, R.bn) if stand_end else None
    if end is not None and end["s0"] <= k_rest:
        end = None
    k_stop = T if end is None else end["s0"] + 1
    n_eh = 0 if end is None else int(T_END_HOLD * FPS)
    srcs = [0.0] * n_hold + list(tau) + list(np.arange(k_rest, k_stop, dtype=float))
    if end is not None:
        srcs += end["tau"] + [end["s_fin"]] * n_eh

    # ---- 3. normal stance: default joints, the support foot of frame 0 on its (warped) footprint
    R.set(np.zeros(3), np.array([1.0, 0, 0, 0]), R.default)
    f0 = R.feet()
    aL, aR = f0[FEET[0]][0], f0[FEET[1]][0]
    w = 0.5 * (aL[1] - aR[1])
    anc = FEET[int(np.argmin(P[0, fi, 2]))]
    ia = fi[FEET.index(anc)]
    a_xy = np.array([W(P[0, ia, 0]), P[0, ia, 1]])
    sgn = 1.0 if anc == FEET[0] else -1.0               # the pelvis is at -sgn * w of the anchor foot
    ps = np.array([a_xy[0] - aL[0], a_xy[1] - sgn * w, zf - aL[2]])
    qs = np.array([1.0, 0, 0, 0])
    R.set(ps, qs, R.default)
    st = R.feet()
    upper = [i for i in range(len(R.jn)) if i not in R.all_legs]

    NP, NQ, NJ = [], [], []
    for _ in range(n_hold):
        NP.append(ps.copy()), NQ.append(qs.copy()), NJ.append(R.default.copy())
    lead_err = 0.0
    for i in range(n_slow):
        pc, qc, jc = src(tau[i])
        if i >= n_blend:
            NP.append(pc), NQ.append(qc), NJ.append(jc)
            continue
        b = float(smooth((i + 1) / n_blend))
        R.set(pc, qc, jc)
        cf = R.feet()
        tg = {}
        for n in FEET:
            p0, q0 = st[n]
            p1, q1 = cf[n]
            p = (1 - b) * p0 + b * p1
            if n != anc and p1[2] <= zf + 0.03 and np.linalg.norm(p1[:2] - p0[:2]) > 0.05:
                p[2] += STEP_H * np.sin(np.pi * b)      # a step onto its footprint, not a slide
            tg[n] = (p, slerp(q0, q1, b))
        pp, pq = (1 - b) * ps + b * pc, slerp(qs, qc, b)
        jq = (1 - b) * R.default + b * jc
        jq, e = R.leg_ik(pp, pq, jq, tg)
        lead_err = max(lead_err, e)
        NP.append(pp), NQ.append(pq), NJ.append(jq)
    for k in range(k_rest, k_stop):
        NP.append(sp[k]), NQ.append(sq[k]), NJ.append(sj[k])
    # ---- 3b. ending: slow-out of the playback, blend into the normal stance on the leading foot, hold
    end_err, end_info = 0.0, {}
    if end is not None:
        pf, qf, jf = src(end["s_fin"])
        R.set(pf, qf, jf)
        ff = R.feet()
        anc_e, oth = FEET[end["anchor"]], FEET[1 - end["anchor"]]
        # final heading: that of the planted foot, kept within 10 deg of the pelvis heading at the cut (feet toe out)
        yp = quat_yaw(qf)
        psi = float(np.clip(np.clip(quat_yaw(ff[anc_e][1]), yp - np.radians(10), yp + np.radians(10)), -END_YAW_MAX, END_YAW_MAX))
        qe_ = np.array([np.cos(psi / 2), 0.0, 0.0, np.sin(psi / 2)])
        R.set(np.zeros(3), qe_, R.default)
        a0 = R.feet()[anc_e][0]
        pe = np.array([ff[anc_e][0][0] - a0[0], ff[anc_e][0][1] - a0[1], zf - a0[2]])
        R.set(pe, qe_, R.default)
        ste = R.feet()
        arc = bool(ff[oth][0][2] <= zf + 0.03 and np.linalg.norm(ff[oth][0][:2] - ste[oth][0][:2]) > 0.05)
        for i in range(end["n_end"]):
            pc, qc, jc = src(end["tau"][i])
            b = float(smooth((i - (end["n_end"] - end["n_blend"]) + 1) / end["n_blend"]))
            if b <= 0:
                NP.append(pc), NQ.append(qc), NJ.append(jc)
                continue
            R.set(pc, qc, jc)
            cf = R.feet()
            tg = {}
            for n in FEET:
                p = (1 - b) * cf[n][0] + b * ste[n][0]
                if n == oth and arc:
                    p[2] += STEP_H * np.sin(np.pi * b)   # the trailing foot steps up beside the leading foot
                tg[n] = (p, slerp(cf[n][1], ste[n][1], b))
            pp, pq = (1 - b) * pc + b * pe, slerp(qc, qe_, b)
            jq, e = R.leg_ik(pp, pq, (1 - b) * jc + b * R.default, tg)
            end_err = max(end_err, e)
            NP.append(pp), NQ.append(pq), NJ.append(jq)
        for _ in range(n_eh):
            NP.append(pe.copy()), NQ.append(qe_.copy()), NJ.append(R.default.copy())
        end_info = dict(end_reason=end["reason"], end_cut_after_landing_s=round((end["s_end"] - end["k_land"]) / FPS, 2),
                        end_dropped_s=round(end["dropped_s"], 2), end_slow_out_s=round(end["n_out"] / FPS, 2),
                        end_blend_s=T_BLEND_END, end_hold_s=T_END_HOLD, end_anchor_foot=anc_e.split("_")[0],
                        end_yaw_deg=round(float(np.degrees(psi)), 1), end_cut_yaw_deg=round(end["yaw_cut"], 1),
                        end_cut_speed=round(end["v_cut"], 2), end_x_after_obstacle=round(float(pe[0] - W(lay["obstacle"]["x"])), 2),
                        end_ik_err=round(end_err, 5))
    NP, NQ, NJ = np.array(NP), np.array(NQ), np.array(NJ)
    N = len(NJ)

    # ---- 4. forward kinematics, velocities, mat extents
    BP, BQ = np.zeros((N, len(R.bn), 3)), np.zeros((N, len(R.bn), 4))
    xn0, xf0 = float(W(lay["pit"]["x_near"])), float(W(lay["pit"]["x_far"]))
    xn, xf, mid = xn0, xf0, 0.5 * (xn0 + xf0)
    for t in range(N):
        R.set(NP[t], NQ[t], NJ[t])
        BP[t], BQ[t] = R.bodies()
        for lo, hi, z in R.foot_points():
            if z < mat_t - MAT_SINK and hi > xn0 and lo < xf0:
                if 0.5 * (lo + hi) < mid:
                    xn = max(xn, hi)
                else:
                    xf = min(xf, lo)
    conflict = (xn - xn0 > 0.25) or (xf0 - xf > 0.25)
    xn, xf = min(xn, xn0 + 0.25), max(xf, xf0 - 0.25)
    dt = 1.0 / FPS
    jv = np.gradient(NJ, dt, axis=0)
    lv = np.gradient(BP, dt, axis=0)
    av = np.zeros_like(lv)
    qe, wv = np.zeros(4), np.zeros(3)
    for t in range(N):
        a, b = max(t - 1, 0), min(t + 1, N - 1)
        for i in range(BQ.shape[1]):
            q0 = BQ[a, i]
            mujoco.mju_mulQuat(qe, BQ[b, i], np.array([q0[0], -q0[1], -q0[2], -q0[3]]))
            mujoco.mju_quat2Vel(wv, qe, (b - a) * dt)
            av[t, i] = wv
    jv[:n_hold], lv[:n_hold], av[:n_hold] = 0, 0, 0
    if n_eh:
        jv[-n_eh:], lv[-n_eh:], av[-n_eh:] = 0, 0, 0
    si = np.clip(np.round(srcs).astype(int), 0, T - 1)
    fc = mo["foot_contact"][si].copy()
    fc[:n_hold] = True
    if n_eh:
        fc[-n_eh:] = True
    hc = mo["hand_contact"][si].copy() if "hand_contact" in mo else np.zeros(N, bool)
    hc[:n_hold] = False
    if n_eh:
        hc[-n_eh:] = False
    out = dict(fps=np.float64(FPS), joint_pos=NJ.astype(np.float32), joint_vel=jv.astype(np.float32),
               body_pos_w=BP.astype(np.float32), body_quat_w=BQ.astype(np.float32), body_lin_vel_w=lv.astype(np.float32),
               body_ang_vel_w=av.astype(np.float32), foot_contact=fc, hand_contact=hc, src_frame=np.array(srcs, np.float32))

    # ---- 5. layout + scene parts
    ob = lay["obstacle"]
    xo = float(W(ob["x"]))
    yc = float(np.median(BP[:, 0, 1]))
    new = json.loads(json.dumps(lay))
    new["frame"] = lay["frame"] + "; course warped along x (make_course.py)"
    new["pit"].update(kind="mat", thickness=mat_t, x_near=round(xn, 4), x_far=round(xf, 4), length=round(xf - xn, 4),
                      tape_near=round(xn0, 4), tape_far=round(xf0, 4), tape_length=round(xf0 - xn0, 4),
                      sole_conflict=bool(conflict))
    new["obstacle"] = dict(kind="cuboid", x=round(xo, 4), y=ob["y"], top_z=ob["top_z"], len_top=DEPTH[size],
                           len_base=DEPTH[size], width=2 * BOX_HALF_W)
    for f in new.get("footholds", []):
        f["xy"] = [round(float(W(f["xy"][0])), 4), f["xy"][1]]
        f.pop("t_s", None)
    new["start_root"] = [round(float(v), 4) for v in BP[0, 0]]
    new["end_root"] = [round(float(v), 4) for v in BP[-1, 0]]
    k_new = int(np.searchsorted(BP[:, 0, 0], xn0))
    vx = lv[:, 0, 0]
    sm = np.convolve(vx[:k_new + 1], np.ones(9) / 9, "same")
    new["course"] = dict(k_pit=k_pit, k_obs=k_obs, run_mult=run_mult, gap_mult=gap_mult, hold_s=T_HOLD, blend_s=n_blend / FPS, slow_in_s=round(t_slow, 2),
                         lead_frames=n_hold + n_slow, anchor_foot=anc.split("_")[0], source_frames=T, frames=N,
                         source_pit_time_s=round(k_to / FPS, 2), pit_time_s=round(k_new / FPS, 2),
                         speed_at_pit=round(float(vx[max(k_new - 3, 0):k_new + 3].mean()), 2),
                         runup_peak_accel=round(float(np.max(np.diff(sm[4:-4]) * FPS)) if k_new > 20 else 0.0, 2),
                         warp_ik_err=round(ik_err, 5), lead_ik_err=round(lead_err, 5), **end_info)
    box = lambda c, h: dict(type="box", center=[round(float(v), 4) for v in c], half=[float(v) for v in h], yaw=0.0, pitch=0.0)  # noqa: E731
    hid = [0.0, 0.0, HIDDEN_Z]
    c0, c1 = xn + MAT_PIECE, xf - MAT_PIECE
    if c1 < c0:  # mat shorter than one piece: a single piece position (the pieces coincide and stick out symmetrically)
        c0 = c1 = 0.5 * (xn + xf)
    parts = {f"mat_{i}": box([c0 + (c1 - c0) * i / 3.0, yc, mat_t / 2], [MAT_PIECE, MAT_HALF_W, mat_t / 2]) for i in range(4)}
    for s, name in PART.items():
        parts[name] = box([xo, ob["y"], ob["top_z"] - BOX_HALF_Z] if s == size else hid, [DEPTH[s] / 2, BOX_HALF_W, BOX_HALF_Z])
    bridge = dict(clip=lay["trial"], size=size, parts=parts, pit=new["pit"], obstacle=new["obstacle"],
                  hand_support=lay.get("hand_support"))
    return (out, new, bridge), new["course"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=float, default=1.0)
    ap.add_argument("--k-obs-L", type=float, default=1.0, help="speed vault keeps its approach speed")
    ap.add_argument("--k-obs-S", type=float, default=None, help="default: k")
    ap.add_argument("--mat", type=float, default=0.05)
    ap.add_argument("--only", default="LS")
    ap.add_argument("--end", default="stand", choices=("stand", "source"),
                    help="stand: stop after the vault landing and stand still; source: keep the captured ending")
    ap.add_argument("--clips", default="", help="comma-separated clip numbers (debug)")
    ap.add_argument("--run-mult", type=float, default=1.0, help="layout augmentation: extra scale of the run-up")
    ap.add_argument("--gap-mult", type=float, default=1.0, help="layout augmentation: extra scale between pit and obstacle")
    args = ap.parse_args()
    out_dir = os.path.join(args.out, "GapJumpVault")
    os.makedirs(out_dir, exist_ok=True)
    R = G1()
    rows = [["clip", "size", "frames", "pit_len", "tape_len", "pit_x_near", "obst_x", "obst_top", "speed_at_pit", "runup_peak_accel",
             "slow_in_s", "warp_ik_err", "lead_ik_err", "sole_conflict"]]
    ends = []
    skipped = []
    for size in args.only:
        k_obs = args.k_obs_L if size == "L" else (args.k if args.k_obs_S is None else args.k_obs_S)
        for f in sorted(glob.glob(os.path.join(args.ref, size, "*_report.json"))):
            rep = json.load(open(f))
            if not rep["qc_pass"]:
                continue
            key = rep["trial"]
            if args.clips and key[-3:] not in args.clips.split(","):
                continue
            lay = json.load(open(f.replace("_report.json", "_layout.json")))
            res, info = process(R, f.replace("_report.json", "_motion.npz"), lay, size, args.k, k_obs, args.mat, args.end == "stand",
                                args.run_mult, args.gap_mult)
            if res is None:
                skipped.append((key, info["reason"]))
                continue
            mo, new, bridge = res
            ends.append((key, size, info))
            np.savez_compressed(os.path.join(out_dir, f"{key}_motion.npz"), **mo)
            json.dump(new, open(os.path.join(out_dir, f"{key}_layout.json"), "w"), indent=1)
            json.dump(bridge, open(os.path.join(out_dir, f"{key}_bridge.json"), "w"), indent=1)
            rows.append([key, size, info["frames"], new["pit"]["length"], new["pit"]["tape_length"], new["pit"]["x_near"],
                         new["obstacle"]["x"], new["obstacle"]["top_z"], info["speed_at_pit"], info["runup_peak_accel"],
                         info["slow_in_s"], info["warp_ik_err"], info["lead_ik_err"], int(new["pit"]["sole_conflict"])])
    with open(os.path.join(out_dir, "clips.csv"), "w") as fo:
        fo.write("\n".join(",".join(map(str, r)) for r in rows) + "\n")
    A = {s: np.array([[float(v) for v in r[2:]] for r in rows[1:] if r[1] == s]) for s in "LS"}
    print(f"k {args.k}: clips {len(rows) - 1}, skipped {len(skipped)}: {skipped}")
    if args.end == "stand":
        print("clip        len_s  ending: reason        cut after landing  dropped  slow-out  x after obstacle  yaw at cut -> final  speed at cut  IK err")
        for key, size, c in ends:
            if "end_reason" not in c:
                print(f"{key[-9:]}  {c['frames'] / FPS:5.2f}  captured ending kept")
                continue
            print(f"{key[-9:]}  {c['frames'] / FPS:5.2f}  {c['end_reason']:22s} {c['end_cut_after_landing_s']:5.2f} s  {c['end_dropped_s']:5.2f} s  {c['end_slow_out_s']:4.2f} s  "
                  f"{c['end_x_after_obstacle']:5.2f} m   {c['end_cut_yaw_deg']:6.1f} -> {c['end_yaw_deg']:5.1f} deg   {c['end_cut_speed']:4.2f} m/s  {c['end_ik_err']:.4f}")
    for s, a in A.items():
        if len(a):
            print(f"  {s}: n {len(a)}  mat length med {np.median(a[:, 1]):.2f} (min {a[:, 1].min():.2f}, max {a[:, 1].max():.2f}; tape {np.median(a[:, 2]):.2f})  "
                  f"speed at pit med {np.median(a[:, 6]):.2f} m/s  run-up peak accel med {np.median(a[:, 7]):.1f} m/s2  slow-in med {np.median(a[:, 8]):.2f} s  "
                  f"IK err max warp {a[:, 9].max():.4f} lead {a[:, 10].max():.4f}  sole conflicts {int(a[:, 11].sum())}")


if __name__ == "__main__":
    main()
