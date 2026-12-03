"""check of HNU_HAND_FRIC (hnu_tasks/gapvault.py): hand geoms condim 3 / priority 1 and friction per env;
feet unchanged (condim 3, priority 1, friction from the foot_friction event); other robot geoms condim 1 / priority 0.
  HNU_HAND_FRIC=0.4,1.0 python test_handfric.py"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import mujoco  # noqa: E402
import torch  # noqa: E402

import hnu_tasks  # noqa: F401,E402
import hnu_tasks.gapvault  # noqa: F401,E402
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.tasks.registry import load_env_cfg  # noqa: E402

cfg = load_env_cfg("HNU-Track-GapJumpVault-Scene", play=False)
cfg.scene.num_envs = 6
env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
m = env.sim.mj_model
names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i) or "" for i in range(m.ngeom)]
torch.set_printoptions(precision=3, linewidth=200)
fr = env.sim.model.geom_friction
for key in ("hand_collision", "foot1_collision", "knee_link_collision", "pelvis_collision"):
    ids = [i for i, n in enumerate(names) if key in n]
    for i in ids[:2]:
        print(f"{names[i]:40s} condim {m.geom_condim[i]} priority {m.geom_priority[i]} friction per env {fr[:, i, 0].cpu() if fr.ndim == 3 else fr[i, 0]}")
print("events:", [k for k in env.cfg.events if "fric" in k])
