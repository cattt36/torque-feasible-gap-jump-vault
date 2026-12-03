#!/bin/bash
# is the sim2sim DR gap the COMMON-factor PD gains?  sim2sim (gv_robust dr_kp / dr_kd) scales all
# joints with one factor per run; the training DR (dr.pd_gains) draws every joint independently.  Teacher g4ukmix and
# student z19u in the training simulator with all gains x0.9 / x1.1 (HNU_DR_PD=a,a -> same factor on every joint).
G=$1
H=/root/gpufree-data/hnu_v2; L=$H/runs/logs; E=$H/runs/expert_eval; OUT=$L/cfdiag_R.txt
cd $H/code/tkfq
ev() { local tag=$1 st=$2; shift 2
  env "$@" NOROLL=1 OTAG=_$tag bash eval_phys.sh $st ref_aug4ku_kall g4ukmix $G > $L/phys_cf_${st/-/g4ukmix}_$tag.txt 2>&1
  echo "## ${st/-/teacher g4ukmix} $tag ($*)" >> $OUT
  grep -a "overall\|termination_causes" $L/phys_cf_${st/-/g4ukmix}_$tag.txt | sed "s#$E/GapJumpVault_##" | cut -c1-200 >> $OUT; }
for a in 0.9 1.1; do for st in - z19u_lay_hL_big_sf1_lag04; do
  ev cf$a $st HNU_DR=1 HNU_DR_PARTS=pd HNU_DR_PD=$a,$a
done; done
echo CFDIAG_DONE >> $OUT
