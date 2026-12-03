#!/bin/bash
# router sets e2er3a/b/c, third student (its first attempt hit the full disk).  After the
# evaluations the per-run results needed by router3.py are cached (router_v2.runs -> e2e_runs.npz) and, only if the
# cache was written, the rollouts of the set are dropped (2.5 GB per evaluation).
# copy for g5ukmix_fr students. usage: q_r3s2g5_T.sh <gpu> <set name> [student ...]   -> logs/r3s2_<set>.txt (R3S2G5_DONE)
G=$1; SET=$2; shift; shift
L=/root/gpufree-data/hnu_v2/runs/logs; D=/root/gpufree-data/hnu_v2/data/tkfq; E=/root/gpufree-data/hnu_v2/runs/expert_eval
PY=/root/gpufree-data/venvs/mjlab/bin/python
cd /root/gpufree-data/hnu_v2/code/tkfq
OUT=$L/r3s2g5_${SET}_$1.txt; : > $OUT
[ $# -gt 0 ] || set -- z7u_lay_hL_big_sf1_s2
for N in "$@"; do
  for z in S L; do
    s=$SET$z
    HNU_GV_LATENT_DIR=$D/z_gv1/Z3_$s OTAG=_$s bash eval_phys.sh $N ref_${s}_kall g5ukmix_fr $G > $L/phys_${N}_$s.txt 2>&1
    grep -a "overall" $L/phys_${N}_$s.txt | sed "s#$E/GapJumpVault_st_##" | cut -c1-120 >> $OUT
  done
done
$PY - $E $SET >> $OUT 2>&1 <<'PYEOF'
import glob, os, sys
import router_v2
E, st = sys.argv[1], sys.argv[2]
for d in sorted(glob.glob(f"{E}/GapJumpVault_st_*_{st}[SL]_*P")):
    c = os.path.join(d, "e2e_runs.npz")
    if os.path.exists(c) and os.path.getsize(c) == 0:
        os.remove(c)
    n = len(glob.glob(os.path.join(d, "rollout_*.npz")))
    r = router_v2.runs(d)
    if os.path.getsize(c) > 0 and len(r) >= max(n, 1):
        for f in glob.glob(os.path.join(d, "rollout_*.npz")):
            os.remove(f)
    print(os.path.basename(d), "cached", len(r), "clips; rollouts found", n)
PYEOF
echo R3S2G5_DONE >> $OUT
