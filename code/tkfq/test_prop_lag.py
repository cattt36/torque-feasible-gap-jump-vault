"""check HNU_PROP_LAG in the GapJumpVault distillation env: which terms are delayed, are the lags of all
delayed terms identical per env, the teacher group undelayed, and is the delayed joint_pos really the old one.
  HNU_PROP_LAG=0,1 HNU_GAPVAULT_ROOT=... python test_prop_lag.py <latent dir>"""
import sys

import torch

import hnu_tasks  # noqa: F401
from hnu_tasks.gapvault_distill import hnu_gapvault_distill_env_cfg
from mjlab.envs import ManagerBasedRlEnv

cfg = hnu_gapvault_distill_env_cfg(hist=10, latent_dir=sys.argv[1])
cfg.scene.num_envs = 64
env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
env.reset()
om = env.observation_manager
print("delayed terms:", {g: sorted(d) for g, d in om._group_obs_term_delay_buffer.items() if d})
act = torch.zeros(env.num_envs, env.action_manager.total_action_dim, device="cuda:0")
robot = env.scene["robot"]
prev = None
for t in range(120):
    jp = (robot.data.joint_pos - robot.data.default_joint_pos).clone()
    obs, *_ = env.step(act + 0.3 * torch.randn_like(act))
    if t % 30 == 29:
        lags = {f"{g}/{n}": b.current_lags.clone() for g, d in om._group_obs_term_delay_buffer.items() for n, b in d.items()}
        ref = next(iter(lags.values()))
        same = all(torch.equal(v, ref) for v in lags.values())
        # student_h joint_pos (last history frame) vs the state before / after this step (noise +-0.01)
        tm = om._group_obs_term_history_buffer["student_h"]["joint_pos"].buffer[:, -1]
        now = (robot.data.joint_pos - robot.data.default_joint_pos)
        e_now, e_prev = (tm - now).abs().amax(-1), (tm - jp).abs().amax(-1)
        l0, l1 = ref == 0, ref == 1
        print(f"step {t + 1}: {len(lags)} delayed terms, all identical {same}, frac lag0 {l0.float().mean():.2f} | "
              f"lag0 envs max err vs now {e_now[l0].max() if l0.any() else float('nan'):.3f} | "
              f"lag1 envs max err vs prev {e_prev[l1].max() if l1.any() else float('nan'):.3f} "
              f"vs now {e_now[l1].min() if l1.any() else float('nan'):.3f}", flush=True)
print("teacher delayed:", bool(om._group_obs_term_delay_buffer.get("teacher")))
