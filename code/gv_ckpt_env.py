"""Set HNU_GV_GEOM from a GapJumpVault teacher checkpoint before hnu_tasks.gapvault is imported (the task is
registered at import): actor input 160 = tracking teacher without course geometry, 189 = + height profile ahead."""
import os
import sys


def apply(flag: str = "--ckpt") -> None:
    if flag not in sys.argv:
        return
    import torch
    sd = torch.load(sys.argv[sys.argv.index(flag) + 1], map_location="cpu", weights_only=False)["actor_state_dict"]
    os.environ["HNU_GV_GEOM"] = "1" if sd["mlp.0.weight"].shape[1] == 189 else "0"
