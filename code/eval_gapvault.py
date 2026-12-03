"""eval_expert.py for the gap-jump + vault task (HNU-Track-GapJumpVault-Scene).

  python eval_gapvault.py --ckpt <model.pt> --per-clip 8 [--push] [--noise] [--save-rollouts] --out <dir>

Every clip is played from its first frame on its own course; success = reaching the last frame without
a termination (falling into the pit ends the episode through the anchor-height termination).

Obstacle contact is recorded on top of that (it does not end an episode): force of any body except the
right hand on the block / bar / bar base, and the right-hand force on the block.  The summary gets
  obstacle_body_contact_rate   share of the completed runs in which a body touched the obstacle (> 1 N)
  obstacle_hard_contact_rate   ... with more than 0.2 body weight
  success_no_body_contact      completed and no body contact
  hand_used_rate, hand_peak_bw right-hand support on the block (completed runs)
  torque_sat_step_share        share of the control steps (completed runs) with a joint at its torque limit
  runs_without_saturation      completed and no joint ever at its limit (share of all runs)
and every clip entry the same per clip.
"""
import os
import sys

import numpy as np
import torch

import gv_ckpt_env

gv_ckpt_env.apply()  # HNU_GV_GEOM from the teacher checkpoint, before the task is registered

import hnu_tasks  # noqa: F401,E402
import hnu_tasks.gapvault as gv  # noqa: E402  (registers the task)
import eval_expert  # noqa: E402

eval_expert.task_id = lambda *a, **k: "HNU-Track-GapJumpVault-Scene"


_JOINTS: list = []

# HNU_GV_PHYS=1: physical criterion instead of the tracking criterion.  The tracking terminations (distance of the
# anchor / end effectors to the size-matched reference) are removed; an episode ends when the robot falls (pelvis
# below 0.30 m or tilted by more than 80 deg), touches the mat or the physics state is bad.  Success = no such
# event until the clip ends AND, 0.1 s before the end, the pelvis is past the obstacle (>= 0.2 m behind its
# centre) after crossing it above its top (not beside it), higher than 0.55 m, tilted by less than 30 deg and
# slower than 0.5 m/s.  This is what a deployed run is
# judged by; a student that clears the obstacle higher or later than the reference is not a failure.
PHYS = os.environ.get("HNU_GV_PHYS", "0") == "1"


def _state(env):
    d = env.scene["robot"].data
    p = d.root_link_pos_w - env.scene.env_origins
    q = d.root_link_quat_w
    up = 1 - 2 * (q[:, 1] ** 2 + q[:, 2] ** 2)  # z component of the pelvis z axis (1 = upright)
    return p, up, torch.norm(d.root_link_lin_vel_w[:, :2], dim=-1)


def fallen(env, min_height: float = 0.30, max_tilt_deg: float = 80.0):
    p, up, _ = _state(env)
    return (p[:, 2] < min_height) | (up < float(np.cos(np.radians(max_tilt_deg))))


def _phys_cfg(env_cfg):
    from mjlab.managers.termination_manager import TerminationTermCfg
    for k in list(env_cfg.terminations):
        if k not in ("time_out", "bad_state", "mat_touch"):
            del env_cfg.terminations[k]
    env_cfg.terminations["fallen"] = TerminationTermCfg(func=fallen)


def _step(env, active, rec):
    if PHYS:
        p, up, v = _state(env)
        rec.setdefault("phys_x", []).append(p[:, 0].clone())
        rec.setdefault("phys_y", []).append(p[:, 1].clone())
        rec.setdefault("phys_z", []).append(p[:, 2].clone())
        rec.setdefault("phys_up", []).append(up.clone())
        rec.setdefault("phys_speed", []).append(v.clone())
    rec.setdefault("obst_body_force", []).append(gv._force(env, "gv_body_")[1].clone())
    rec.setdefault("obst_hand_force", []).append(gv._force(env, "gv_hand_")[1].clone())
    r = gv.torque_ratio(env)
    rec.setdefault("tau_ratio", []).append(r.max(-1).values.clone())
    rec.setdefault("tau_joint", []).append(r.argmax(-1).clone())
    _JOINTS[:] = list(env.scene["robot"].joint_names)
    if os.environ.get("HNU_TAU_CHECK"):  # demanded torque clipped to the limit vs applied torque (should agree)
        lim = gv.effort_limits(env)
        dem = gv.torque_demand(env)
        app = env.scene["robot"].data.qfrc_actuator
        err = ((torch.maximum(torch.minimum(dem, lim), -lim) - app).abs() / lim)
        n = len(rec["tau_ratio"])
        if n in (5, 50, 100, 150, 200, 250):
            print(f"TAU_CHECK step {n}: |clip(demand) - applied| / limit median {err.median():.4f} p99 {err.flatten().quantile(0.99):.4f} "
                  f"max {err.max():.3f}; demand/limit max {(dem.abs() / lim).max():.2f}, applied/limit max {(app.abs() / lim).max():.2f}", flush=True)


def _phys_end(summary, rec, valid, succ, n_clips):
    """Physical criterion: end condition of the runs that survived (succ is changed in place)."""
    import json
    B = len(succ)
    lay = [json.load(open(os.path.join(gv.SCENE_ROOT, gv.TASK, f"{pc['clip']}_layout.json")))["obstacle"]
           for pc in summary["clips"]]
    ox, oy, ow = (np.array([o[k] for o in lay])[np.arange(B) % n_clips] for k in ("x", "y", "width"))
    X, Y = (torch.stack(rec[k]).cpu().numpy() for k in ("phys_x", "phys_y"))
    j = np.argmax((X >= ox[None]) & valid, 0)  # first step with the pelvis at the obstacle centre line
    around = np.abs(Y[j, np.arange(B)] - oy) > ow / 2  # ... beside the obstacle instead of above it
    i = np.maximum(valid.sum(0) - 6, 0)  # 0.1 s before the end (the last recorded values belong to the reset robot)
    at = lambda k: torch.stack(rec[k]).cpu().numpy()[i, np.arange(B)]  # noqa: E731
    bad = dict(not_past_obstacle=at("phys_x") < ox + 0.2, passed_beside_obstacle=around, low=at("phys_z") < 0.55,
               tilted=at("phys_up") < float(np.cos(np.radians(30.0))), moving=at("phys_speed") > 0.5)
    summary["criterion"] = "physical"
    summary["survived_rate"] = float(succ.mean())
    summary["end_condition_failures"] = {k: int((v & succ).sum()) for k, v in bad.items()}
    for v in bad.values():
        succ &= ~v
    summary["success_rate"] = float(succ.mean())
    for c, pc in enumerate(summary["clips"]):
        pc["success_rate"] = float(succ[np.arange(c, B, n_clips)].mean())


def _summary(summary, rec, valid, succ, n_clips):
    if PHYS:
        _phys_end(summary, rec, valid, succ, n_clips)
    fb =torch.stack(rec["obst_body_force"]).cpu().numpy() * valid  # [n, B] N
    fh = torch.stack(rec["obst_hand_force"]).cpu().numpy() * valid
    pb, ph = fb.max(0) / gv.WEIGHT_N, fh.max(0) / gv.WEIGHT_N       # peak per run, body weights
    touch, hard, hand = pb > 1.0 / gv.WEIGHT_N, pb > 0.2, ph > 5.0 / gv.WEIGHT_N

    def stats(idx):
        ok = idx[succ[idx]]
        r = lambda a: float(a[ok].mean()) if len(ok) else None
        return dict(obstacle_body_contact_rate=r(touch), obstacle_hard_contact_rate=r(hard),
                    success_no_body_contact=float((succ[idx] & ~touch[idx]).mean()),
                    success_no_hard_contact=float((succ[idx] & ~hard[idx]).mean()),
                    obstacle_body_peak_bw=float(np.median(pb[ok])) if len(ok) else None,
                    hand_used_rate=r(hand), hand_peak_bw=float(np.median(ph[ok])) if len(ok) else None)

    B = len(succ)
    summary.update(stats(np.arange(B)))
    # torque: share of the control steps of the completed runs with a joint at (>= 0.99 x) its limit / above 0.9 x
    tr = torch.stack(rec["tau_ratio"]).cpu().numpy()
    tj = torch.stack(rec["tau_joint"]).cpu().numpy()
    v = valid & succ[None]
    # the env resets itself when the clip ends: the last two recorded values of a completed run belong to the
    # freshly reset robot (actuator force left over from the old targets, never applied) -> not counted
    v = v & (v[::-1].cumsum(0)[::-1] > 2)
    sat = (tr >= 0.99) & v
    summary.update(torque_sat_step_share=float(sat.sum() / max(v.sum(), 1)),
                   torque_over90_step_share=float(((tr >= 0.9) & v).sum() / max(v.sum(), 1)),
                   runs_without_saturation=float((succ & ~sat.any(0)).mean()),
                   saturated_joints={_JOINTS[j]: int(n) for j, n in zip(*np.unique(tj[sat], return_counts=True))})
    for c, pc in enumerate(summary["clips"]):
        pc.update(stats(np.arange(c, B, n_clips)))


eval_expert.STEP_HOOK = _step
eval_expert.SUMMARY_HOOK = _summary


def _use_student(path):
    """--student <student_N.pt> (distill_gapvault.py): roll out the student instead of the teacher; --ckpt is still
    the teacher checkpoint (it only builds the runner)."""
    ck = torch.load(path, map_location="cuda:0", weights_only=False)
    if ck.get("scan"):
        os.environ["HNU_SCAN"] = ck["scan"]  # the scan grid the student was trained with (read at import)
    from distill_train import student_from_ckpt
    from hnu_tasks.gapvault_distill import add_student_groups
    group = ck["obs_group"]

    def cfg_hook(env_cfg, noise):
        if PHYS:
            _phys_cfg(env_cfg)
        # HNU_GV_LATENT_DIR: other z tables than the ones the student was trained with (cross-trial z, tkfq/cross_z.py)
        add_student_groups(env_cfg, play=not noise, hist=ck.get("hist", 5),
                           latent_dir=os.environ.get("HNU_GV_LATENT_DIR") or ck.get("latent_dir", ""),
                           z_offsets=tuple(ck.get("z_offsets", (0, 10, 25, 40))))

    def policy_hook(env, policy):
        st = student_from_ckpt(ck, env.action_manager.total_action_dim, "cuda:0")
        return lambda obs: st(env.obs_buf[group].float())

    eval_expert.CFG_HOOK, eval_expert.POLICY_HOOK = cfg_hook, policy_hook


if __name__ == "__main__":
    if PHYS:
        eval_expert.CFG_HOOK = lambda env_cfg, noise: _phys_cfg(env_cfg)
    if "--student" in sys.argv:
        i = sys.argv.index("--student")
        _use_student(sys.argv[i + 1])
        del sys.argv[i:i + 2]
    if "--task" not in sys.argv:
        sys.argv += ["--task", gv.TASK]
    if "--motion-dir" not in sys.argv:
        sys.argv += ["--motion-dir", os.path.join(gv.SCENE_ROOT, gv.TASK)]
    eval_expert.main()
