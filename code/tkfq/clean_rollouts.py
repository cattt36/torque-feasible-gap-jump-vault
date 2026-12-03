"""Free disk space in runs/expert_eval: remove the per-run rollout files (rollout_*.npz) of GapJumpVault
evaluations that are superseded or were only needed for a success rate.  Nothing else is touched: the summary json
(eval_GapJumpVault*.json), the router cache (e2e_runs.npz) and the folders themselves stay, so every reported success
rate remains reproducible from the summaries; a rollout set can be regenerated with eval_phys.sh in about 5 minutes.

  python clean_rollouts.py            dry run: what would be removed / kept
  python clean_rollouts.py --delete   remove

KEPT with rollouts (torque analysis, failure analysis, video rendering of the final models):
  final teacher g4ukmix                      GapJumpVault_g4ukmix_{cleanP,deployP}
  main student z7u and its seeds             GapJumpVault_st_z7u_lay_hL_big_sf1[_s1|_s2]_{cleanP,deployP}
  explicit-reference baseline and its seeds  GapJumpVault_st_s11u_lay_hL_big_sf1[_s1|_s2]_{cleanP,deployP}
  everything of the lag-trained students     GapJumpVault_st_z19u_* / _st_s12u_*
  site tests of the recommended layouts      *_siteK*
A folder without a summary json is never touched (an evaluation may be running or have crashed).
"""
import glob
import os
import re
import sys

ROOT = "/root/gpufree-data/hnu_v2/runs/expert_eval"
KEEP = [
    r"^GapJumpVault_g4ukmix_(cleanP|deployP)$",
    r"^GapJumpVault_st_z7u_lay_hL_big_sf1(_s1|_s2)?_(cleanP|deployP)$",
    r"^GapJumpVault_st_s11u_lay_hL_big_sf1(_s1|_s2)?_(cleanP|deployP)$",
    r"^GapJumpVault_st_(z19u|s12u)_",
    r"_siteK[0-9A-Za-z]*[SL]_(cleanP|deployP)$",
]


def main():
    delete = "--delete" in sys.argv[1:]
    freed = kept = n_dirs = 0
    for d in sorted(glob.glob(os.path.join(ROOT, "GapJumpVault_*"))):
        name = os.path.basename(d)
        files = glob.glob(os.path.join(d, "rollout_*.npz"))
        if not files:
            continue
        size = sum(os.path.getsize(f) for f in files)
        if any(re.search(k, name) for k in KEEP):
            kept += size
            print(f"keep   {size / 2**30:6.2f} G  {name}")
            continue
        if not glob.glob(os.path.join(d, "eval_GapJumpVault*.json")):
            kept += size
            print(f"skip   {size / 2**30:6.2f} G  {name}   (no summary json)")
            continue
        if delete:
            for f in files:
                os.remove(f)
        freed += size
        n_dirs += 1
    print(f"{'removed' if delete else 'would remove'} the rollouts of {n_dirs} folders: {freed / 2**30:.1f} G; kept {kept / 2**30:.1f} G")


if __name__ == "__main__":
    main()
