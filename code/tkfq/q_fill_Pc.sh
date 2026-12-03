#!/bin/bash
# GPUs 0 / 2 / 3 after the explicit seeds and the no-latent ablation: students robust to errors of the
# course map behind the height scan (HNU_SCAN_ERR, HNU_SCAN_LAG in hnu_tasks/gapvault_distill.py).
#   GPU 0  z15u_lay_hL_big_sf1_se05     trained with map error +-5 cm / +-2 cm
#   GPU 2  z16u_lay_hL_big_sf1_se15     trained with map error +-15 cm / +-5 cm
#   GPU 3  z17u_lay_hL_big_sf1_se05lag  trained with map error +-5 cm / +-2 cm and a pose lag U(0, 60 ms)
# meanwhile: main student z7u at fixed pose lags (GPU 0) -> logs/scanlag_P.txt (LAG_DONE);
#            explicit-reference seeds on the family E2E set (GPU 2) -> logs/e2e_Pc.txt (E2E_DONE)
# afterwards each new student: exact scan, map errors, lags -> logs/scanerr2_<student>.txt (SCANERR2_DONE)
L=/root/gpufree-data/hnu_v2/runs/logs; D=/root/gpufree-data/hnu_v2/data/tkfq; E=/root/gpufree-data/hnu_v2/runs/expert_eval
PY=/root/gpufree-data/venvs/mjlab/bin/python
T=/root/gpufree-data/hnu_v2/runs/logs/rsl_rl/hnu_track_GapJumpVault_scene/run_g4ukmix/model_52992.pt
cd /root/gpufree-data/hnu_v2/code/tkfq
launch() {  # gpu name err lag
  ( export HNU_START_FRAC=1.0 CKPT=$T HNU_SCAN=-0.2,4.0,0.1,0.75,0.15 HNU_SCAN_ERR=$3
    [ -n "$4" ] && export HNU_SCAN_LAG=$4
    bash launch_distill.sh $1 ref_lay1u_kall g4ukmix $2 student_h 5000 --hidden 1024,512,256 --hist 10 --latent-dir $D/z_gv1/Z3 \
      | tee -a $L/q_fill_Pc.txt | grep -o "pid [0-9]*" | awk '{print $2}' )
}
one() {  # student gpu tag env-assignments...  -> appends to $OUT
  local n=$1 g=$2 tag=$3; shift; shift; shift
  env "$@" OTAG=_$tag bash eval_phys.sh $n ref_aug4ku_kall g4ukmix $g > $L/phys_${n}_$tag.txt 2>&1
  echo "## $n $tag ($*)" >> $OUT
  grep -a "overall\|termination_causes" $L/phys_${n}_$tag.txt | cut -c1-260 >> $OUT
}
after() {  # student gpu pid
  while kill -0 $3 2>/dev/null; do sleep 30; done
  sleep 5
  OUT=$L/scanerr2_$1.txt; : > $OUT
  one $1 $2 x0 HNU_X=0
  one $1 $2 se05 HNU_SCAN_ERR=0.05,0.02
  one $1 $2 se10 HNU_SCAN_ERR=0.10,0.03
  one $1 $2 se15 HNU_SCAN_ERR=0.15,0.05
  one $1 $2 lag04 HNU_SCAN_LAG=0.04,0.04
  one $1 $2 lag06 HNU_SCAN_LAG=0.06,0.06
  echo SCANERR2_DONE >> $OUT
}
: > $L/q_fill_Pc.txt
P0=$(launch 0 z15u_lay_hL_big_sf1_se05 0.05,0.02 "")
P2=$(launch 2 z16u_lay_hL_big_sf1_se15 0.15,0.05 "")
P3=$(launch 3 z17u_lay_hL_big_sf1_se05lag 0.05,0.02 0.06)
after z15u_lay_hL_big_sf1_se05 0 $P0 &
after z16u_lay_hL_big_sf1_se15 2 $P2 &
after z17u_lay_hL_big_sf1_se05lag 3 $P3 &
sleep 120
(
  OUT=$L/scanlag_P.txt; : > $OUT
  for t in 02 04 06 10; do one z7u_lay_hL_big_sf1 0 lag$t HNU_SCAN_LAG=0.$t,0.$t; done
  echo LAG_DONE >> $OUT
) &
(
  : > $L/e2e_Pc.txt
  for n in s11u_lay_hL_big_sf1_s1 s11u_lay_hL_big_sf1_s2; do
    HNU_GV_LATENT_DIR=$D/z_gv1/Z3_e2e1 OTAG=_e2e1 bash eval_phys.sh $n ref_e2e1_kall g4ukmix 2 > $L/phys_${n}_e2e1.txt 2>&1
    for t in cleanP deployP; do
      $PY e2e_table.py $E/GapJumpVault_st_${n}_e2e1_$t $D/ref_e2e1_kall/GapJumpVault >> $L/e2e_Pc.txt 2>&1
    done
  done
  echo E2E_DONE >> $L/e2e_Pc.txt
) &
wait
