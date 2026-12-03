"""Gap jump + vault (GapJumpVault-Large / -Small, old name TiaoKengFanQiang) tracking on the per-clip course.
Built on the bridge-part mechanism (bridge.py): <clip>_bridge.json next to <clip>_motion.npz.  Two scene kinds:
  v2 (tkfq/make_scene.py)   two decks with the pit in between, block or hurdle bar + base on the second deck
  v3 (tkfq/make_course.py)  flat floor, the pit is a mat ("no-step zone": touching it ends the episode), cuboid
                            obstacle; references start from standing still (user: as on the real robot)
The parts are read from the scene directory: mat_* = no-step zone, deck_* = floor, everything else = obstacle.

Torque (user the joint torques must not reach their limits): HNU_TAU_W < 0 adds a penalty on every
joint torque above HNU_TAU_SOFT (default 0.9) x its actuator limit.

Not imported by hnu_tasks/__init__.py: train_gapvault.py imports this module to register the task.
"""
from __future__ import annotations

import os

import torch

from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.tracking.rl import MotionTrackingOnPolicyRunner

from . import add_robustness_terms, bad_physics_state, blind_actor, hnu_env_cfg, hnu_rl_cfg

SCENE_ROOT = os.environ.get("HNU_GAPVAULT_ROOT", "/root/gpufree-data/hnu_v2/data/tkfq/ref_scene")
TASK = "GapJumpVault"
HAND_BODIES = r"^right_wrist_(roll|pitch|yaw)_link$"
WEIGHT_N = 327.0  # G1 body weight


def scene_parts() -> tuple[list[str], list[str]]:
    """(obstacle parts, mat parts) of the scene directory"""
    from .bridge import part_names
    names = part_names(os.path.join(SCENE_ROOT, TASK))
    return [p for p in names if not p.startswith(("deck", "mat"))], [p for p in names if p.startswith("mat")]


def _sensor(name: str, part: str, who: str) -> ContactSensorCfg:
    primary = {"hand": ContactMatch(mode="body", pattern=HAND_BODIES, entity="robot"),
               "body": ContactMatch(mode="body", pattern=r".*", entity="robot", exclude=(HAND_BODIES,)),
               "any": ContactMatch(mode="body", pattern=r".*", entity="robot")}[who]
    return ContactSensorCfg(
        name=name, primary=primary,
        secondary=ContactMatch(mode="body", pattern=r"^bridge_part$", entity=f"bridge_{part}"),
        fields=("found", "force"), reduce="netforce", num_slots=1)


def obstacle_sensors() -> tuple:
    obst, mats = scene_parts()
    out = [_sensor(f"gv_body_{p}", p, "body") for p in obst]
    out += [_sensor(f"gv_hand_{p}", p, "hand") for p in obst if not p.startswith("bar")]
    out += [_sensor(f"gv_mat_{p}", p, "any") for p in mats]
    return tuple(out)


def _force(env, prefix: str) -> tuple[torch.Tensor, torch.Tensor]:
    """(touch [B] bool, force [B] N) summed over the sensors whose name starts with `prefix`."""
    touch = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    f = torch.zeros(env.num_envs, device=env.device)
    for k in list(env.scene.sensors.keys()):
        if not k.startswith(prefix):
            continue
        data = getattr(env.scene.sensors[k], "data", None)
        if not hasattr(data, "found"):
            if not getattr(env, "_gv_dbg", False):
                env._gv_dbg = True
                print(f"[gapvault] sensor {k}: data type {type(data)} (skipped); sensors: {list(env.scene.sensors.keys())}", flush=True)
            continue
        touch |= (data.found.reshape(env.num_envs, -1) > 0).any(-1)
        f = f + data.force.reshape(env.num_envs, -1, 3).norm(dim=-1).sum(-1)
    return touch, f


def obstacle_hit(env) -> torch.Tensor:
    """Graded penalty for touching the vault obstacle with anything but the right hand: 0.2 for a graze,
    rising to 1.0 at one body weight (as bridge_contact_force)."""
    touch, f = _force(env, "gv_body_")
    return touch.float() * (0.2 + 0.8 * (f / WEIGHT_N).clamp(max=1.0))


def hand_overload(env, limit_bw: float = 0.5) -> torch.Tensor:
    """Palm force on the block above what the arm can carry (the G1 arm is not a weight-bearing limb)."""
    _, f = _force(env, "gv_hand_")
    return (f / WEIGHT_N - limit_bw).clamp(min=0.0)


def hand_too_hard(env, limit_bw: float = 1.0) -> torch.Tensor:
    """right-hand force on the obstacle above limit_bw x body weight (HNU_GV_HAND_TERM: ends the episode)"""
    return _force(env, "gv_hand_")[1] / WEIGHT_N > limit_bw


def mat_touch(env) -> torch.Tensor:
    """any body on the no-step zone (the mat that stands in for the pit)"""
    return _force(env, "gv_mat_")[0]


def effort_limits(env) -> torch.Tensor:
    """[num_joints] nominal actuator torque limits in the robot joint order"""
    lim = getattr(env, "_gv_effort", None)
    if lim is None:
        import re
        from mjlab.asset_zoo.robots.unitree_g1 import g1_constants as gc
        acts = gc.get_g1_robot_cfg().articulation.actuators
        lim = torch.tensor([next(float(a.effort_limit) for a in acts if any(re.fullmatch(p, j) for p in a.target_names_expr))
                            for j in env.scene["robot"].joint_names], device=env.device)
        env._gv_effort = lim
    return lim


def torque_ratio(env) -> torch.Tensor:
    """[B, num_joints] |joint torque| / actuator limit (1 = saturated)"""
    return env.scene["robot"].data.qfrc_actuator.abs() / effort_limits(env)


def torque_demand(env) -> torch.Tensor:
    """[B, num_joints] torque the position controllers ask for, kp (target - q) - kd qd, before the actuator clamp.
    The applied torque is this value clipped to the limit, so the applied torque says nothing about how far beyond
    the limit the policy pushes; the demand does."""
    g = getattr(env, "_gv_gains", None)
    if g is None:
        import re
        from mjlab.asset_zoo.robots.unitree_g1 import g1_constants as gc
        acts = gc.get_g1_robot_cfg().articulation.actuators
        pick = lambda j, f: next(float(getattr(a, f)) for a in acts if any(re.fullmatch(p, j) for p in a.target_names_expr))
        names = env.scene["robot"].joint_names
        g = (torch.tensor([pick(j, "stiffness") for j in names], device=env.device),
             torch.tensor([pick(j, "damping") for j in names], device=env.device))
        env._gv_gains = g
    d = env.scene["robot"].data
    return g[0] * (d.joint_pos_target - d.joint_pos) - g[1] * d.joint_vel


def torque_over(env, soft: float = 0.9, demand_cap: float = 0.0) -> torch.Tensor:
    """sum over the joints of the torque above soft x limit, 1 per joint at its limit.
    demand_cap > 1 (HNU_TAU_DEMAND): uses the demanded torque instead of the applied one, counted up to
    demand_cap x limit, so that asking for more than the motor has keeps costing more."""
    if demand_cap > 1:
        r = (torque_demand(env).abs() / effort_limits(env)).clamp(max=demand_cap)
    else:
        r = torque_ratio(env)
    return ((r - soft).clamp(min=0.0) / (1.0 - soft)).sum(-1)


PROFILE_X = [round(-0.2 + 0.1 * i, 3) for i in range(29)]   # forward [m], robot yaw frame
PROFILE_Y = [round(-0.45 + 0.15 * j, 3) for j in range(7)]  # left [m]


def scan_grid(env, cmd, key: str, xs, ys):
    """Cached grid (robot yaw frame, x-major) and box half sizes of the course parts for terrain_height()."""
    cache = env.__dict__.setdefault("_gv_grids", {})
    st = cache.get(key)
    if st is None:
        import numpy as np
        from .bridge import _metas, _parts
        metas = _metas(os.path.join(SCENE_ROOT, TASK))
        names = cmd.bridge_parts
        for m in metas:
            for p in names:
                assert abs(_parts(m)[p]["yaw"]) < 1e-6 and abs(_parts(m)[p]["pitch"]) < 1e-6, "terrain_height: axis-aligned boxes only"
        half = np.median([[_parts(m)[p]["half"] for p in names] for m in metas], axis=0)  # as bridge_entity_cfgs
        gx, gy = np.meshgrid(np.asarray(xs, dtype=float), np.asarray(ys, dtype=float), indexing="ij")
        st = cache[key] = dict(half=torch.tensor(half, dtype=torch.float32, device=env.device),
                               gx=torch.tensor(gx.reshape(-1), dtype=torch.float32, device=env.device),
                               gy=torch.tensor(gy.reshape(-1), dtype=torch.float32, device=env.device))
    return st


def terrain_height(env, cmd, st):
    """Height of the course surface (floor, mat, cuboid obstacle) above the floor at the grid points of st [B, N],
    and the pelvis height above the floor [B, 1]."""
    d = env.scene["robot"].data
    p, q = d.root_link_pos_w, d.root_link_quat_w
    yaw = torch.atan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2))
    c, s = torch.cos(yaw)[:, None], torch.sin(yaw)[:, None]
    wx = p[:, :1] + c * st["gx"][None] - s * st["gy"][None]          # [B, N]
    wy = p[:, 1:2] + s * st["gx"][None] + c * st["gy"][None]
    org = env.scene.env_origins
    box = cmd.bridge_table[cmd.clip_id][..., :3] + org[:, None]       # [B, P, 3] centres
    half = st["half"][None]                                           # [1, P, 3]
    inside = ((wx[:, :, None] - box[:, None, :, 0]).abs() <= half[..., 0][:, None]) & \
             ((wy[:, :, None] - box[:, None, :, 1]).abs() <= half[..., 1][:, None]) & \
             (box[:, None, :, 2] - org[:, None, None, 2] > -5.0)       # hidden parts do not count
    top = (box[..., 2] + half[..., 2])[:, None, :].expand_as(inside)
    floor = org[:, 2:3, None].expand_as(top)
    h = torch.where(inside, top, floor).max(-1).values                # [B, N]
    return h - org[:, 2:3], p[:, 2:3] - org[:, 2:3]


def height_profile(env, command_name: str = "motion") -> torch.Tensor:
    """[B, 29] course height above the floor ahead of the robot (-0.2 ... 2.6 m, highest point within +-0.45 m to the
    sides): the geometry the teacher needs before the take-off (HNU_GV_GEOM=1)."""
    cmd = env.command_manager.get_term(command_name)
    h, _ = terrain_height(env, cmd, scan_grid(env, cmd, "profile", PROFILE_X, PROFILE_Y))
    return h.view(h.shape[0], len(PROFILE_X), len(PROFILE_Y)).max(-1).values


def hnu_gapvault_env_cfg(play: bool = False):
    from mjlab.managers.reward_manager import RewardTermCfg
    from mjlab.managers.termination_manager import TerminationTermCfg
    from .bridge import bridge_entity_cfgs
    from .stakes import anchor_xy_too_far
    cfg = hnu_env_cfg(TASK, play=play)
    d = os.path.join(SCENE_ROOT, TASK)
    cfg.commands["motion"].motion_file = d
    cfg.commands["motion"].use_bridge = True
    cfg.scene.entities = dict(cfg.scene.entities) | bridge_entity_cfgs(d)
    # the feet stand on the decks (mocap entities), not on the terrain plane: the foot contact sensor of
    # hnu_env_cfg (feet vs "terrain") would read zero, so it is replaced by feet vs anything
    feet = ContactSensorCfg(
        name="feet_ground_contact",
        primary=ContactMatch(mode="subtree", pattern=r"^(left_ankle_roll_link|right_ankle_roll_link)$", entity="robot"),
        secondary=None, fields=("found", "force"), reduce="netforce", num_slots=1, track_air_time=True)
    cfg.scene.sensors = tuple(x for x in cfg.scene.sensors if x.name != "feet_ground_contact") + (feet,) + obstacle_sensors()
    cfg.terminations["bad_state"] = TerminationTermCfg(func=bad_physics_state)
    cfg.rewards["obstacle_hit"] = RewardTermCfg(func=obstacle_hit, weight=float(os.environ.get("HNU_GV_HIT_W", "-1.0")))
    cfg.rewards["hand_overload"] = RewardTermCfg(func=hand_overload, weight=float(os.environ.get("HNU_GV_HAND_W", "-0.5")))
    if scene_parts()[1]:
        cfg.terminations["mat_touch"] = TerminationTermCfg(func=mat_touch)
    ht = float(os.environ.get("HNU_GV_HAND_TERM", "0"))
    if ht > 0:
        cfg.terminations["hand_force"] = TerminationTermCfg(func=hand_too_hard, params={"limit_bw": ht})
    # derated actuators: the simulated torque clamp is HNU_EFFORT_SCALE x the nominal limit (training with less
    # torque than the real motors have). torque_ratio() stays relative to the nominal limit; action scale unchanged.
    es = float(os.environ.get("HNU_EFFORT_SCALE", "1"))
    if es != 1:
        import dataclasses
        robot = cfg.scene.entities["robot"]
        robot.articulation = dataclasses.replace(robot.articulation, actuators=tuple(
            dataclasses.replace(a, effort_limit=a.effort_limit * es) for a in robot.articulation.actuators))
    # sim2sim diagnosis: the vault fails when the hand-box friction drops to 0.6 (hands condim 1 /
    # priority 0, so the contact always took the box's 1.0 in training).  HNU_HAND_FRIC="lo,hi": hand geoms
    # condim 3 + priority 1 (their own friction decides, like the feet) and friction U(lo, hi) per env (startup).
    hf = os.environ.get("HNU_HAND_FRIC")
    if hf:
        import dataclasses
        from mjlab.envs.mdp import dr
        from mjlab.managers.event_manager import EventTermCfg
        from mjlab.managers.scene_entity_config import SceneEntityCfg
        hand = r"^(left|right)_hand_collision$"
        robot = cfg.scene.entities["robot"]
        pre = lambda v, x: {hand: x} | (v if isinstance(v, dict) else {".*": v})  # noqa: E731
        robot.collisions = tuple(dataclasses.replace(c, condim=pre(c.condim, 3), priority=pre(c.priority, 1),
                                                     friction=pre(c.friction or {}, (1.0,)) if c.friction is not None
                                                     else {hand: (1.0,)})
                                 for c in robot.collisions)
        lo, hi = (float(x) for x in hf.split(","))
        cfg.events = dict(cfg.events)
        cfg.events["hand_friction"] = EventTermCfg(mode="startup", func=dr.geom_friction, params={
            "asset_cfg": SceneEntityCfg("robot", geom_names=hand), "operation": "abs", "ranges": (lo, hi),
            "shared_random": True})
    tau_w = float(os.environ.get("HNU_TAU_W", "0"))
    if tau_w != 0:
        cfg.rewards["torque_over"] = RewardTermCfg(func=torque_over, weight=tau_w,
                                                   params={"soft": float(os.environ.get("HNU_TAU_SOFT", "0.9")),
                                                           "demand_cap": float(os.environ.get("HNU_TAU_DEMAND", "0"))})
    add_robustness_terms(cfg)
    # the course is fixed in the reference frame: track the global path (as for the stakes and the bridge)
    cfg.rewards["motion_global_root_pos"].weight = 2.0
    cfg.rewards["motion_global_root_pos"].params["std"] = float(os.environ.get("HNU_GROOT_STD", "0.2"))
    cfg.terminations["anchor_xy"] = TerminationTermCfg(
        func=anchor_xy_too_far, params={"command_name": "motion", "threshold": float(os.environ.get("HNU_ANCHOR_XY_GV", "0.5"))})
    if os.environ.get("HNU_GV_GEOM", "0") == "1":
        # geometry-aware teacher: course height profile ahead, appended last to the actor and critic observations
        # (a checkpoint without it is extended by tkfq/extend_ckpt.py)
        from mjlab.managers.observation_manager import ObservationTermCfg
        for g in ("actor", "critic"):
            cfg.observations[g].terms["height_profile"] = ObservationTermCfg(func=height_profile, params={"command_name": "motion"})
    return blind_actor(cfg)


if os.path.isdir(os.path.join(SCENE_ROOT, TASK)):
    register_mjlab_task(
        task_id="HNU-Track-GapJumpVault-Scene",
        env_cfg=hnu_gapvault_env_cfg(),
        play_env_cfg=hnu_gapvault_env_cfg(play=True),
        rl_cfg=hnu_rl_cfg("GapJumpVault_scene"),
        runner_cls=MotionTrackingOnPolicyRunner,
    )
