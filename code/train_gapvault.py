"""mjlab train entry point with the gap-jump + vault task registered (HNU-Track-GapJumpVault-Scene).

Example:
  python train_gapvault.py HNU-Track-GapJumpVault-Scene --env.scene.num-envs 4096 --agent.max-iterations 10000
"""
import sys

import hnu_tasks  # noqa: F401
import hnu_tasks.gapvault  # noqa: F401  (registers the task)
from mjlab.scripts.train import main

if __name__ == "__main__":
    sys.exit(main())
