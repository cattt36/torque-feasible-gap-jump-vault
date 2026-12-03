"""Inputs of the latent chain (stage4_latent/motion_latent_z.py) for GapJumpVault-Large / -Small.

  python latent_prep.py <ref_v1 dir (L/, S/)> <annot dir (LLM_annotation/...)> <scene dir with the base clips> <out dir>

Writes
  <out>/latent_npz_v1/GapJumpVault-{Large,Small}/<trial>_Dynamics.npz   latent-ready NPZ (as stage4_annotations/
                                                                        make_latent_npz.py), annotated trials only
  <out>/ctrl_aux_v1/                                                    robot-future targets (make_ctrl_aux.py; no
                                                                        human contact / GRF targets yet)
  <out>/latent_split_v1.json                                            provisional trial-level split: of the base
                                                                        clips of each size (sorted), every 7th from
                                                                        the 4th -> val, every 7th from the 7th -> test
"""
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from _s1 import s1  # noqa: E402,F401  (stubs quadprog, puts stage1_reference on the path)

SIZES = {"L": "GapJumpVault-Large", "S": "GapJumpVault-Small"}


def main():
    ref, annot, scene, out = sys.argv[1:5]
    split = dict(train=[], val=[], test=[])
    for s, task in SIZES.items():
        dst = os.path.join(out, "latent_npz_v1", task)
        os.makedirs(dst, exist_ok=True)
        n = 0
        for f in sorted(glob.glob(os.path.join(ref, s, "*_Dynamics.npz"))):
            trial = os.path.basename(f).replace("_Dynamics.npz", "")
            if not os.path.exists(os.path.join(annot, "LLM_annotation", task, f"{trial}.json")):
                continue
            d = dict(np.load(f))
            contact = d["foot_contact"]
            d["floor_contact_count"] = contact.sum(1).astype(np.int64)
            d["self_collision_count"] = np.zeros(len(contact), np.int64)
            d["max_floor_penetration_m"] = np.maximum(-d["sole_min_height_m"].min(1), 0.0)
            d["max_self_penetration_m"] = np.zeros(len(contact))
            d["scaled_robot_grf"] = d["foot_force_world"].sum(1)
            d["joint_limit_types"] = np.array(["hinge"] * d["joint_limit_excess"].shape[1])
            d["joint_limit_tolerance"] = np.array(1e-3)
            np.savez_compressed(os.path.join(dst, os.path.basename(f)), **d)
            n += 1
        base = sorted(os.path.basename(f).replace("_motion.npz", "")
                      for f in glob.glob(os.path.join(scene, f"{task}_???_motion.npz")))
        for i, t in enumerate(base):
            split["val" if i % 7 == 3 else "test" if i % 7 == 6 else "train"].append(t)
        print(task, "latent npz", n, "base clips", len(base))
    json.dump(split, open(os.path.join(out, "latent_split_v1.json"), "w"), indent=1)
    print({k: len(v) for k, v in split.items()})

    sys.path.insert(0, os.path.join(HERE, "..", "stage4_latent"))
    import make_ctrl_aux
    sys.argv = ["make_ctrl_aux.py", "--ref", ref, "--phase", os.path.join(out, "_no_phase"), "--forceplate",
                os.path.join(out, "_no_forceplate"), "--annot", os.path.join(annot, "LLM_annotation"),
                "--out", os.path.join(out, "ctrl_aux_v1")]
    make_ctrl_aux.main()


if __name__ == "__main__":
    main()
