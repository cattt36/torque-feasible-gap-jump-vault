#!/bin/bash
# , GPU 1 after q_scanerr_P.sh: student trained with map error +-10 cm / +-3 cm AND pose lag U(0, 80 ms)
# (z18u_lay_hL_big_sf1_se10lag), then evaluated exact / with map errors / with lags -> logs/scanerr2_<student>.txt
L=/root/gpufree-data/hnu_v2/runs/logs; D=/root/gpufree-data/hnu_v2/data/tkfq
T=/root/gpufree-data/hnu_v2/runs/logs/rsl_rl/hnu_track_GapJumpVault_scene/run_g4ukmix/model_52992.pt
N=z18u_lay_hL_big_sf1_se10lag; G=1
cd /root/gpufree-data/hnu_v2/code/tkfq
until grep -q SCANERR_DONE $L/scanerr_P.txt 2>/dev/null; do sleep 30; done
P=$( ( export HNU_START_FRAC=1.0 CKPT=$T HNU_SCAN=-0.2,4.0,0.1,0.75,0.15 HNU_SCAN_ERR=0.10,0.03 HNU_SCAN_LAG=0.08
       bash launch_distill.sh $G ref_lay1u_kall g4ukmix $N student_h 5000 --hidden 1024,512,256 --hist 10 --latent-dir $D/z_gv1/Z3 ) \
     | tee -a $L/q_gpu1_Pb.txt | grep -o "pid [0-9]*" | awk '{print $2}')
while kill -0 $P 2>/dev/null; do sleep 30; done
sleep 5
OUT=$L/scanerr2_$N.txt; : > $OUT
one() {  # tag env-assignments...
  local tag=$1; shift
  env "$@" OTAG=_$tag bash eval_phys.sh $N ref_aug4ku_kall g4ukmix $G > $L/phys_${N}_$tag.txt 2>&1
  echo "## $N $tag ($*)" >> $OUT
  grep -a "overall\|termination_causes" $L/phys_${N}_$tag.txt | cut -c1-260 >> $OUT
}
one x0 HNU_X=0
one se05 HNU_SCAN_ERR=0.05,0.02
one se10 HNU_SCAN_ERR=0.10,0.03
one se15 HNU_SCAN_ERR=0.15,0.05
one lag04 HNU_SCAN_LAG=0.04,0.04
one lag06 HNU_SCAN_LAG=0.06,0.06
one lag10 HNU_SCAN_LAG=0.10,0.10
echo SCANERR2_DONE >> $OUT
