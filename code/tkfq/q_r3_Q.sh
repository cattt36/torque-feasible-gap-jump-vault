#!/bin/bash
# data for the final router r3 (router3.py): random courses with independent distances
# (make_e2e.py --mode grid2 --select r3), every course once with the best jump trial (S) and once with the best
# vault trial (L), main student and its two seeds, physical criterion (clean + deploy, rollouts saved).
# usage: q_r3_Q.sh <gpu> <set name, e.g. e2er3a> <seed> [n=1000]   -> logs/r3_<set>.txt (R3SET_DONE)
#   sets ref_<set>{S,L}_kall, latents z_gv1/Z3_<set>{S,L}, evals GapJumpVault_st_<student>_<set>{S,L}_{cleanP,deployP}
G=$1; SET=$2; SEED=$3; NC=${4:-1000}
L=/root/gpufree-data/hnu_v2/runs/logs; D=/root/gpufree-data/hnu_v2/data/tkfq; E=/root/gpufree-data/hnu_v2/runs/expert_eval
PY=/root/gpufree-data/venvs/mjlab/bin/python
cd /root/gpufree-data/hnu_v2/code/tkfq
OUT=$L/r3_$SET.txt; : > $OUT
for z in S L; do
  s=$SET$z
  $PY make_e2e.py $D/ref_aug4ku_kall/GapJumpVault $D/z_gv1/Z3 $D/ref_${s}_kall/GapJumpVault $D/z_gv1/Z3_$s --n $NC --mode grid2 --force $z \
      --seed $SEED --select r3 --jitter 0.4 2>&1 | cut -c1-260 >> $OUT
done
for N in z7u_lay_hL_big_sf1 z7u_lay_hL_big_sf1_s1 z7u_lay_hL_big_sf1_s2; do
  for z in S L; do
    s=$SET$z
    HNU_GV_LATENT_DIR=$D/z_gv1/Z3_$s OTAG=_$s bash eval_phys.sh $N ref_${s}_kall g4ukmix $G > $L/phys_${N}_$s.txt 2>&1
    grep -a "overall" $L/phys_${N}_$s.txt | sed "s#$E/GapJumpVault_st_##" | cut -c1-120 >> $OUT
  done
done
echo R3SET_DONE >> $OUT
