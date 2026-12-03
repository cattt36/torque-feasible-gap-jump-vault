#!/bin/bash
# evaluations of z18u_lay_hL_big_sf1_se10lag again (the first attempt hit the full disk), no rollouts
# usage: q_z18_Q.sh <gpu>   -> logs/scanerr2_z18u_lay_hL_big_sf1_se10lag.txt (SCANERR2_DONE)
G=$1; N=z18u_lay_hL_big_sf1_se10lag
L=/root/gpufree-data/hnu_v2/runs/logs
cd /root/gpufree-data/hnu_v2/code/tkfq
OUT=$L/scanerr2_$N.txt; : > $OUT
one() {  # tag scene env-assignments...
  local tag=$1 sc=$2; shift; shift
  env "$@" NOROLL=1 OTAG=_$tag bash eval_phys.sh $N $sc g4ukmix $G > $L/phys_${N}_$tag.txt 2>&1
  echo "## $N $tag ($sc $*)" >> $OUT
  grep -a "overall\|termination_causes" $L/phys_${N}_$tag.txt | cut -c1-260 >> $OUT
}
one x0 ref_aug4ku_kall HNU_X=0
one se05 ref_aug4ku_kall HNU_SCAN_ERR=0.05,0.02
one se10 ref_aug4ku_kall HNU_SCAN_ERR=0.10,0.03
one se15 ref_aug4ku_kall HNU_SCAN_ERR=0.15,0.05
one lag04 ref_aug4ku_kall HNU_SCAN_LAG=0.04,0.04
one lag06 ref_aug4ku_kall HNU_SCAN_LAG=0.06,0.06
one lag10 ref_aug4ku_kall HNU_SCAN_LAG=0.10,0.10
one real ref_aug4kuM10_kall HNU_SCAN_INFL=0.10 HNU_SCAN_ERR=0.05,0.05,0.02 HNU_SCAN_LAG=0.02,0.04
echo SCANERR2_DONE >> $OUT
