"""Use RoboJuDo's actual official Unitree policy; return targets in GV joint order."""
from types import SimpleNamespace

import numpy as np


class OfficialLoco:
    def __init__(self, joint_names, variant="wo_gait", gv_kp=None, gv_kd=None):
        import torch
        from robojudo.config.g1.env.g1_env_cfg import G1_29DoF
        from robojudo.config.g1.policy.g1_unitree_policy_cfg import (
            G1UnitreePolicyCfg, G1UnitreeWoGaitPolicyCfg,
        )
        from robojudo.policy.unitree_policy import UnitreePolicy, UnitreeWoGaitPolicy
        from robojudo.tools.dof import merge_dof_cfgs

        torch.set_num_threads(1)
        cfg = G1UnitreeWoGaitPolicyCfg() if variant == "wo_gait" else G1UnitreePolicyCfg()
        cls = UnitreeWoGaitPolicy if variant == "wo_gait" else UnitreePolicy
        self.policy = cls(cfg, "cpu")
        self.policy.model.eval()
        merged = merge_dof_cfgs(G1_29DoF(), cfg.action_dof)
        if len(set(joint_names)) != 29 or set(joint_names) != set(merged.joint_names):
            raise ValueError("GV and loco must describe the same 29 G1 joints")
        order = [merged.joint_names.index(n) for n in joint_names]
        for key, attr in (("default_pos", "q0"), ("stiffness", "kp"),
                          ("damping", "kd"), ("torque_limits", "eff")):
            setattr(self, attr, np.asarray(getattr(merged, key), float)[order])
        self.obs_idx = [joint_names.index(n) for n in cfg.obs_dof.joint_names]
        self.act_idx = [joint_names.index(n) for n in cfg.action_dof.joint_names]
        self.dt = self.policy.dt
        self.model_path = cfg.policy_file
        # RoboJuDo's wo_gait upper-body kd=10 assumes its position-PD backend.
        # Use the GV model's validated upper-body gains for this explicit torque backend.
        if gv_kp is not None and gv_kd is not None:
            upper = [i for i, n in enumerate(joint_names) if "shoulder" in n or "elbow" in n or "wrist" in n]
            self.kp[upper] = np.asarray(gv_kp)[upper]
            self.kd[upper] = np.asarray(gv_kd)[upper]

    def reset(self):
        self.policy.reset()
        # Upstream reset() does not clear action smoothing state.
        self.policy.last_action.fill(0)

    def target(self, state, velocity):
        p = self.policy
        env = SimpleNamespace(dof_pos=state.q[self.obs_idx], dof_vel=state.dq[self.obs_idx],
                              base_quat=state.quat[[1, 2, 3, 0]], base_ang_vel=state.gyro)
        # Unitree remaps axes before applying max_cmd. Input here is m/s, m/s, rad/s.
        u = np.asarray(velocity, float) / np.asarray(p.max_cmd)
        ctrl = {"JoystickCtrl": {"axes": dict(LeftY=u[0], LeftX=-u[1], RightX=-u[2], RightY=0)}}
        obs, _ = p.get_observation(env, ctrl)
        q = self.q0.copy()
        q[self.act_idx] = p.get_action(obs) + p.default_pos
        p.post_step_callback()
        return q
