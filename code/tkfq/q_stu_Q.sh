#!/bin/bash
# one student of the main recipe with a pose lag of the course map in training, then its
# evaluations without rollouts (exact scan, lags 20 / 40 ms, expected real condition).
# usage: q_stu_Q.sh <gpu> <student name> <obs group: student_h (latent) | student_ref_h (explicit reference)> <HNU_SCAN_LAG> <seed>
#   -> logs/lag2_<student>.txt (LAG2_DONE)
G=$1; N=$2; OG=$3; LAG=$4; SEED=$5
L=/root/gpufree-data/hnu_v2/runs/logs; D=/root/gpufree-data/hnu_v2/data/tkfq
T=/root/gpufree-data/hnu_v2/runs/logs/rsl_rl/hnu_track_GapJumpVault_scene/run_g4ukmix/model_52992.pt
cd /root/gpufree-data/hnu_v2/code/tkfq
Z=""; [ "$OG" = "student_h" ] && Z="--latent-dir $D/z_gv1/Z3"
P=$( ( export HNU_START_FRAC=1.0 CKPT=$T HNU_SCAN=-0.2,4.0,0.1,0.75,0.15 HNU_SCAN_LAG=$LAG
       bash launch_distill.sh $G ref_lay1u_kall g4ukmix $N $OG 5000 --hidden 1024,512,256 --hist 10 --seed $SEED $Z ) \
     | tee -a $L/q_stu_Q.txt | grep -o "pid [0-9]*" | awk '{print $2}')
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
one real ref_aug4kuM10_kall HNU_SCAN_INFL=0.10 HNU_SCAN_ERR=0.05,0.05,0.02 HNU_SCAN_LAG=0.02,0.04
echo LAG2_DONE >> $OUT
