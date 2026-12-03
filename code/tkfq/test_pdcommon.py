"""check of hnu_tasks.pd_gains_common: build the GapJumpVault scene env with a few envs and print the
kp / kd ratios to the defaults (env x joint).  Expect a common factor per env and a small per-joint spread.
  HNU_DR=1 HNU_DR_PARTS=pd HNU_DR_PD=0.95,1.05 HNU_DR_PD_COMMON=0.85,1.15,0.8,1.2 python test_pdcommon.py"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch  # noqa: E402

import hnu_tasks  # noqa: F401,E402
import hnu_tasks.gapvault  # noqa: F401,E402
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.tasks.registry import load_env_cfg  # noqa: E402

cfg = load_env_cfg("HNU-Track-GapJumpVault-Scene", play=False)
cfg.scene.num_envs = 6
env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
robot = env.scene["robot"]
ids = torch.cat([a.global_ctrl_ids.long() for a in robot.actuators])
print("actuators:", sorted({type(a).__name__ for a in robot.actuators}), "events:", [k for k in env.cfg.events if "pd" in k])
g0, b0 = env.sim.get_default_field("actuator_gainprm"), env.sim.get_default_field("actuator_biasprm")
kp = env.sim.model.actuator_gainprm[:, ids, 0] / g0[ids, 0]
kp2 = env.sim.model.actuator_biasprm[:, ids, 1] / b0[ids, 1]
kd = env.sim.model.actuator_biasprm[:, ids, 2] / b0[ids, 2]
torch.set_printoptions(precision=3, linewidth=200)
for n, t in (("kp", kp), ("kd", kd)):
    print(n, "per env mean", t.mean(1).cpu(), "per env spread (max/min)", (t.max(1).values / t.min(1).values).cpu())
print("kp gainprm == biasprm:", bool(torch.allclose(kp, kp2)))
