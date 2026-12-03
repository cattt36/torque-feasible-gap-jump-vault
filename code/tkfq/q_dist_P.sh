#!/bin/bash
# how far may the real distances (start -> pit, pit -> obstacle) be from the stored course?
# Family E2E courses with pit and obstacle moved by +-0.5 m (instead of 0.2) and the router tolerance opened to 1.2 m;
# main student, physical criterion.  usage: q_dist_P.sh <gpu> [student]  -> logs/dist_P.txt (DIST_DONE)
G=$1; N=${2:-z7u_lay_hL_big_sf1}; s=e2ej5
L=/root/gpufree-data/hnu_v2/runs/logs; D=/root/gpufree-data/hnu_v2/data/tkfq; E=/root/gpufree-data/hnu_v2/runs/expert_eval
PY=/root/gpufree-data/venvs/mjlab/bin/python
cd /root/gpufree-data/hnu_v2/code/tkfq
: > $L/dist_P.txt
$PY make_e2e.py $D/ref_aug4ku_kall/GapJumpVault $D/z_gv1/Z3 $D/ref_${s}_kall/GapJumpVault $D/z_gv1/Z3_$s --n 1000 --mode family --seed 5 --jitter 0.5 --tol 1.2 >> $L/dist_P.txt 2>&1
HNU_GV_LATENT_DIR=$D/z_gv1/Z3_$s OTAG=_$s bash eval_phys.sh $N ref_${s}_kall g4ukmix $G > $L/phys_${N}_$s.txt 2>&1
for t in cleanP deployP; do
  $PY e2e_table.py $E/GapJumpVault_st_${N}_${s}_$t $D/ref_${s}_kall/GapJumpVault >> $L/dist_P.txt 2>&1
done
echo DIST_DONE >> $L/dist_P.txt
