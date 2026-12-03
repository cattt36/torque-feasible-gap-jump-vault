#!/bin/bash
# students trained with a pose lag of the course map only (no map error: training with map error
# bought no tolerance, training with lag did -- z17u). One job per call, so each GPU is independent.
# usage: q_lag_Qb.sh <gpu> <student name> <HNU_SCAN_LAG for training> <iters> [extra distill args, e.g. --hist 20]  (copy of q_lag_Q.sh)
#   -> logs/lag2_<student>.txt (LAG2_DONE): exact scan, fixed lags 20 / 40 / 60 ms, and the expected real condition
#      "real" = pit margin 10 cm (scene ref_aug4kuM10_kall + HNU_SCAN_INFL=0.10), map error 5 / 5 / 2 cm, lag U(20, 40 ms)
G=$1; N=$2; LAG=$3; I=${4:-5000}
L=/root/gpufree-data/hnu_v2/runs/logs; D=/root/gpufree-data/hnu_v2/data/tkfq
T=/root/gpufree-data/hnu_v2/runs/logs/rsl_rl/hnu_track_GapJumpVault_scene/run_g4ukmix/model_52992.pt
cd /root/gpufree-data/hnu_v2/code/tkfq
P=$( ( export HNU_START_FRAC=1.0 CKPT=$T HNU_SCAN=-0.2,4.0,0.1,0.75,0.15 HNU_SCAN_LAG=$LAG
       bash launch_distill.sh $G ref_lay1u_kall g4ukmix $N student_h $I --hidden 1024,512,256 --hist 10 --latent-dir $D/z_gv1/Z3 "${@:5}" ) \
     | tee -a $L/q_lag_Q.txt | grep -o "pid [0-9]*" | awk '{print $2}')
while kill -0 $P 2>/dev/null; do sleep 30; done
sleep 5
OUT=$L/lag2_$N.txt; : > $OUT
one() {  # tag scene env-assignments...
  local tag=$1 sc=$2; shift; shift
  env "$@" NOROLL=1 OTAG=_$tag bash eval_phys.sh $N $sc g4ukmix $G > $L/phys_${N}_$tag.txt 2>&1
  echo "## $N $tag ($sc $*)" >> $OUT
  grep -a "overall\|termination_causes" $L/phys_${N}_$tag.txt | cut -c1-260 >> $OUT
}
one x0 ref_aug4ku_kall HNU_X=0
one lag02 ref_aug4ku_kall HNU_SCAN_LAG=0.02,0.02
one lag04 ref_aug4ku_kall HNU_SCAN_LAG=0.04,0.04
one lag06 ref_aug4ku_kall HNU_SCAN_LAG=0.06,0.06
one real ref_aug4kuM10_kall HNU_SCAN_INFL=0.10 HNU_SCAN_ERR=0.05,0.05,0.02 HNU_SCAN_LAG=0.02,0.04
echo LAG2_DONE >> $OUT
