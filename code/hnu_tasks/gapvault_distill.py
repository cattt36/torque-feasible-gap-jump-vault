"""GapJumpVault distillation environment: the tracking teacher's observations plus deployable student observations.

Observation groups (added to the teacher env of gapvault.py, whose "actor" / "critic" groups stay)
  teacher            the teacher actor's observation, noise-free
  student_ref        proprioception (IMU angular velocity, projected gravity, joint pos / vel, last action; history)
                     + reference joint command + height scan                -> explicit-reference student with perception
  student_ref_blind  the same without the height scan                       -> blind explicit-reference student
  student            proprioception + z_skill samples + height scan         (only with a latent table directory)
  student_ref_h, student_h   the same as student_ref / student plus the runway heading (IMU yaw zeroed along the runway)
  meta               (clip index, frame) bookkeeping

Height scan: terrain height on a grid in the robot's yaw-aligned frame, relative to the pelvis.  Computed from the
course boxes (mat, cuboid obstacle) -- a stand-in for the elevation map built from the depth camera.
"""
from __future__ import annotations

import os

import numpy as np
import torch

from mjlab.envs import mdp as env_mdp
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise

from . import gapvault as gv
from .distill import obs_clip_frame, obs_z_skill

# grid of the height scan, HNU_SCAN = "x_min,x_max,dx,y_half,dy" [m].  Default: 2.6 m ahead (0.9 s at the fastest
# run-up), +-0.45 m to the sides (the pelvis yaw swings by 10-15 deg when running)
_SC = [float(v) for v in (os.environ.get("HNU_SCAN") or "-0.2,2.6,0.1,0.45,0.15").split(",")]
SCAN_X = np.round(np.arange(_SC[0], _SC[1] + 1e-4, _SC[2]), 3)
SCAN_Y = np.round(np.arange(-_SC[3], _SC[3] + 1e-4, _SC[4]), 3)
SCAN_DIM = len(SCAN_X) * len(SCAN_Y)
# error model of the course map behind the scan, HNU_SCAN_ERR = "ex,ez" [m]: per episode the pit (all mat parts) and the
# obstacle are each shifted along the runway by U(-ex, ex) and the obstacle top is off by U(-ez, ez) -- measurement /
# localisation error of the map (one-shot LiDAR measurement + odometry, or the elevation map of the depth camera)
_ERR = [float(v) for v in (os.environ.get("HNU_SCAN_ERR") or "0,0").split(",")]
_ERR = [_ERR[0], _ERR[0], _ERR[1]] if len(_ERR) == 2 else _ERR      # or "ex_pit,ex_obstacle,ez": separate ranges
# safety margin of the map, HNU_SCAN_INFL = m [m]: the scan shows the pit longer by m at each end (the course map of
# the robot is made with this margin; simulated on a scene set whose real mat is shorter, make_margin.py)
_INFL = float(os.environ.get("HNU_SCAN_INFL") or 0)
# lag of the pose behind the scan, HNU_SCAN_LAG = "t_max" or "t_min,t_max" [s]: per episode a lag U(t_min, t_max); the
# scan grid is placed where the robot was that long ago (position - velocity x lag) -- odometry / map rendering latency
_LAG = [float(v) for v in (os.environ.get("HNU_SCAN_LAG") or "0,0").split(",")]
_LAG = [0.0, _LAG[0]] if len(_LAG) == 1 else _LAG
# odometry drift of the pose behind the scan (sim2sim: the real pose comes from odometry), HNU_SCAN_DRIFT =
# "ox,oy,oz,scale,yaw_deg": per episode a constant offset U(+-ox), U(+-oy), U(+-oz) [m], a scale error U(+-scale) of the
# distance travelled along x since the episode start, a yaw offset U(+-yaw_deg) of the scan grid
_DRIFT = [float(v) for v in (os.environ.get("HNU_SCAN_DRIFT") or "0,0,0,0,0").split(",")]


def _scan_setup(env, cmd):
    st = getattr(env, "_gv_scan", None)
    if st is None:
        from .bridge import _metas, _parts
        metas = _metas(os.path.join(gv.SCENE_ROOT, gv.TASK))
        names = cmd.bridge_parts
        for m in metas:
            for p in names:
                assert abs(_parts(m)[p]["yaw"]) < 1e-6 and abs(_parts(m)[p]["pitch"]) < 1e-6, "height_scan: axis-aligned boxes only"
        half = np.median([[_parts(m)[p]["half"] for p in names] for m in metas], axis=0)  # as bridge_entity_cfgs
        gx, gy = np.meshgrid(SCAN_X, SCAN_Y, indexing="ij")
        st = env._gv_scan = dict(half=torch.tensor(half, dtype=torch.float32, device=env.device),
                                 gx=torch.tensor(gx.reshape(-1), dtype=torch.float32, device=env.device),
                                 gy=torch.tensor(gy.reshape(-1), dtype=torch.float32, device=env.device),
                                 is_mat=torch.tensor([n.startswith("mat_") for n in names], device=env.device),
                                 err=torch.zeros(env.num_envs, 4, device=env.device), stamp=-1,
                                 drift=torch.zeros(env.num_envs, 5, device=env.device),
                                 p0=torch.zeros(env.num_envs, 2, device=env.device))
        if _INFL:
            st["half"][:, 0] += _INFL * st["is_mat"].float()
    return st


def height_scan(env, command_name: str = "motion") -> torch.Tensor:
    """[B, SCAN_DIM] terrain height at the grid points minus the pelvis height (x-major order)."""
    cmd = env.command_manager.get_term(command_name)
    st = _scan_setup(env, cmd)
    d = env.scene["robot"].data
    p, q = d.root_link_pos_w, d.root_link_quat_w
    yaw = torch.atan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2))
    c, s = torch.cos(yaw)[:, None], torch.sin(yaw)[:, None]
    noisy = max(_ERR) > 0 or _LAG[1] > 0 or max(_DRIFT) > 0
    if noisy:
        stamp = int(getattr(env, "common_step_counter", 0))
        if stamp != st["stamp"]:                                      # once per step, new error per episode
            new = env.episode_length_buf == 0
            if new.any() or st["stamp"] < 0:
                new = new if st["stamp"] >= 0 else torch.ones_like(new)
                u = torch.rand(int(new.sum()), 4, device=env.device)
                st["err"][new, :3] = (u[:, :3] * 2 - 1) * torch.tensor(_ERR[:3], device=env.device)
                st["err"][new, 3] = _LAG[0] + u[:, 3] * (_LAG[1] - _LAG[0])
                if max(_DRIFT) > 0:
                    w = torch.rand(int(new.sum()), 5, device=env.device) * 2 - 1
                    st["drift"][new] = w * torch.tensor(_DRIFT, device=env.device)
                    st["drift"][new, 4] *= np.pi / 180
                    st["p0"][new] = p[new, :2]
            st["stamp"] = stamp
    pxy = p[:, :2] - d.root_link_lin_vel_w[:, :2] * st["err"][:, 3:4] if _LAG[1] > 0 else p[:, :2]
    pz = p[:, 2:3]
    if max(_DRIFT) > 0:
        dr_ = st["drift"]
        pxy = pxy + torch.stack([dr_[:, 0] + dr_[:, 3] * (p[:, 0] - st["p0"][:, 0]), dr_[:, 1]], -1)
        pz = pz + dr_[:, 2:3]
        yaw = yaw + dr_[:, 4]
        c, s = torch.cos(yaw)[:, None], torch.sin(yaw)[:, None]
    wx = pxy[:, :1] + c * st["gx"][None] - s * st["gy"][None]         # [B, N]
    wy = pxy[:, 1:2] + s * st["gx"][None] + c * st["gy"][None]
    org = env.scene.env_origins
    box = cmd.bridge_table[cmd.clip_id][..., :3] + org[:, None]       # [B, P, 3] centres
    half = st["half"][None]                                           # [1, P, 3]
    dz = 0.0
    if max(_ERR) > 0:
        e = st["err"]
        box = box.clone()
        box[..., 0] += torch.where(st["is_mat"][None], e[:, :1], e[:, 1:2])
        dz = (~st["is_mat"])[None] * e[:, 2:3]
    inside = ((wx[:, :, None] - box[:, None, :, 0]).abs() <= half[..., 0][:, None]) & \
             ((wy[:, :, None] - box[:, None, :, 1]).abs() <= half[..., 1][:, None]) & \
             (box[:, None, :, 2] - org[:, None, None, 2] > -5.0)       # hidden parts do not count
    top = (box[..., 2] + half[..., 2] + dz)[:, None, :].expand_as(inside)
    floor = org[:, 2:3, None].expand_as(top)
    h = torch.where(inside, top, floor).max(-1).values                # [B, N]
    return (h - pz).clamp(-1.5, 1.0)


def heading(env, bias_deg: float = 2.0) -> torch.Tensor:
    """[B, 2] sin / cos of the pelvis yaw relative to the runway axis (+x): the IMU yaw, zeroed along the runway
    before the run.  The zeroing error is a constant per episode (uniform +-bias_deg)."""
    q = env.scene["robot"].data.root_link_quat_w
    yaw = torch.atan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2))
    st = getattr(env, "_gv_yaw", None)
    if st is None:
        st = env._gv_yaw = dict(bias=torch.zeros(env.num_envs, device=env.device), stamp=-1)
    stamp = int(getattr(env, "common_step_counter", 0))
    if bias_deg > 0 and stamp != st["stamp"]:       # once per step, whatever the number of groups using the term
        new = env.episode_length_buf == 0
        if new.any():
            st["bias"][new] = (torch.rand(int(new.sum()), device=env.device) * 2 - 1) * float(np.radians(bias_deg))
        st["stamp"] = stamp
    y = yaw - st["bias"]
    return torch.stack([torch.sin(y), torch.cos(y)], -1)


def add_student_groups(cfg, play: bool = False, hist: int = 5, latent_dir: str = "", z_offsets=(0, 10, 25, 40)):
    teacher_terms = {k: ObservationTermCfg(func=v.func, params=dict(v.params))
                     for k, v in cfg.observations["actor"].terms.items()}
    prop = {
        "base_ang_vel": ObservationTermCfg(func=env_mdp.builtin_sensor, params={"sensor_name": "robot/imu_ang_vel"},
                                           noise=Unoise(n_min=-0.2, n_max=0.2), history_length=hist),
        "projected_gravity": ObservationTermCfg(func=env_mdp.projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05),
                                                history_length=hist),
        "joint_pos": ObservationTermCfg(func=env_mdp.joint_pos_rel, noise=Unoise(n_min=-0.01, n_max=0.01),
                                        history_length=hist),
        "joint_vel": ObservationTermCfg(func=env_mdp.joint_vel_rel, noise=Unoise(n_min=-0.5, n_max=0.5),
                                        history_length=hist),
        "actions": ObservationTermCfg(func=env_mdp.last_action, history_length=hist),
    }
    ref = {"ref_command": ObservationTermCfg(func=env_mdp.generated_commands, params={"command_name": "motion"})}
    scan = {"height_scan": ObservationTermCfg(func=height_scan, params={"command_name": "motion"},
                                              noise=Unoise(n_min=-0.02, n_max=0.02))}
    head = {"heading": ObservationTermCfg(func=heading, params={"bias_deg": 0.0 if play else 2.0})}
    # HNU_PROP_LAG="min,max" control steps (20 ms each): sensing latency of the student's proprioceptive
    # terms (IMU, joints, heading), ONE lag per env shared by all of them (synced delay buffers), piecewise constant
    # (resampled every HNU_DR_LAG_PERIOD steps, default 25).  Last action, z_skill and the height scan (own pose lag
    # HNU_SCAN_LAG) are not delayed, nor is the teacher.  As sim2sim_gv --latency (z28u: 0 ms 100 %, 20 ms 47 %).
    pl = os.environ.get("HNU_PROP_LAG")
    if pl:
        from . import _sync_delay_buffers
        lo, hi = (int(x) for x in pl.split(","))
        _sync_delay_buffers()
        for n, t in list(prop.items()) + list(head.items()):
            if n != "actions":
                t.delay_min_lag, t.delay_max_lag = lo, hi
                t.delay_update_period = int(os.environ.get("HNU_DR_LAG_PERIOD", "25"))
                t.delay_per_env_phase = True
    group = lambda terms, noisy: ObservationGroupCfg(terms=terms, concatenate_terms=True, enable_corruption=noisy)  # noqa: E731
    cfg.observations = dict(cfg.observations)
    cfg.observations["teacher"] = group(teacher_terms, False)
    cfg.observations["student_ref"] = group(prop | ref | scan, not play)
    cfg.observations["student_ref_blind"] = group(prop | ref, not play)
    cfg.observations["student_ref_h"] = group(prop | head | ref | scan, not play)   # + runway heading
    cfg.observations["student_h_noz"] = group(prop | head | scan, not play)   # ablation: no latent, no reference (vision only)
    cfg.observations["meta"] = group({"clip": ObservationTermCfg(func=obs_clip_frame, params={"command_name": "motion"})}, False)
    if latent_dir:
        cfg.commands["motion"].latent_dir = latent_dir
        zt = {f"z_{o}": ObservationTermCfg(func=obs_z_skill, params={"command_name": "motion", "offset": int(o)})
              for o in z_offsets}
        cfg.observations["student"] = group(prop | zt | scan, not play)
        cfg.observations["student_h"] = group(prop | head | zt | scan, not play)
        cfg.observations["student_h_blind"] = group(prop | head | zt, not play)   # ablation: no height scan
    return cfg


def hnu_gapvault_distill_env_cfg(play: bool = False, hist: int = 5, latent_dir: str = "", z_offsets=(0, 10, 25, 40)):
    return add_student_groups(gv.hnu_gapvault_env_cfg(play=play), play=play, hist=hist, latent_dir=latent_dir,
                              z_offsets=z_offsets)
