#!/bin/bash
# z28u failed sim2sim only through the proprioceptive sensing latency (truth 100, REAL 65, REAL without
# latency 100, fixed 20 ms 47; z19u 97 / 97).  It was never trained with it (HNU_DR_PARTS=dyn, and the add_robust_dr
# lag only touches the "actor" group).  New: HNU_PROP_LAG (hnu_tasks/gapvault_distill.py) = synced 0..N-step lag on
# the student's IMU / joint / heading terms.  Recipe = z28u (teacher g5ukmix_fr, hand friction + PD common + mass +
# effort DR, scan lag U(0,40 ms)) + HNU_PROP_LAG.
# usage: q_pl_T.sh <gpu> <name> <prop lag "0,1"> <iters> [init student .pt | ""] [seed=42]   -> logs/pl_T_<name>.txt (PL_DONE)
#   student -> evals x0 / real / realdr / real+20 ms (training sim) -> export -> sim2sim sweep (all conditions, 5 ms)
G=$1; N=$2; PL=$3; IT=$4; INIT=$5; SEED=${6:-42}
H=/root/gpufree-data/hnu_v2; D=$H/data/tkfq; L=$H/runs/logs; E=$H/runs/expert_eval
PY=/root/gpufree-data/venvs/mjlab/bin/python
RUNS=$L/rsl_rl/hnu_track_GapJumpVault_scene
OUT=$L/pl_T_$N.txt
SD=$H/runs/students_gv/$N
cd $H/code/tkfq
TCK=$(ls $RUNS/*_g5ukmix_fr/model_58991.pt | tail -n 1)
TRDR="HNU_HAND_FRIC=0.35,1.0 HNU_DR=1 HNU_DR_PD=0.95,1.05 HNU_DR_PD_COMMON=0.85,1.15,0.8,1.2 HNU_DR_MASS=0.9,1.1"
EVDR="HNU_DR=1 HNU_DR_PARTS=dyn HNU_DR_PD=1,1 HNU_DR_PD_COMMON=0.9,1.1,0.8,1.2 HNU_DR_MASS=0.9,1.1 HNU_DR_EFF=0.9,1.0 HNU_HAND_FRIC=0.5,1.0"
X=""; [ -n "$INIT" ] && X="--beta-iters 1 --init-from $INIT"
if [ -f $SD/student_$IT.pt ]; then   # rerun after a lost wrapper: training done, go on with the evals
  echo "$(date +%H:%M) student $N already trained -> evals" >> $OUT
else
: > $OUT
echo "$(date +%H:%M) student $N (prop lag $PL steps, $IT its${INIT:+, init $INIT})" >> $OUT
P=$( ( export HNU_START_FRAC=1.0 CKPT=$TCK HNU_SCAN=-0.2,4.0,0.1,0.75,0.15 HNU_SCAN_LAG=0.04 $TRDR HNU_DR_PARTS=dyn HNU_DR_EFF=0.9,1.0 \
         HNU_GV_GEOM=1 HNU_PROP_LAG=$PL
       bash launch_distill.sh $G ref_lay1u_kall g5ukmix_fr $N student_h $IT --hidden 1024,512,256 --hist 10 --seed $SEED \
            --latent-dir $D/z_gv1/Z3 $X ) | tee -a $OUT | grep -o "pid [0-9]*" | awk '{print $2}')
while kill -0 $P 2>/dev/null; do sleep 60; done; sleep 5
fi
[ -f $SD/student_$IT.pt ] || { echo "student FAILED" >> $OUT; tail -20 $L/distill_gv_$N.log >> $OUT; echo PL_DONE >> $OUT; exit 1; }
[ -f $SD/student_5000.pt ] || ln -sf $SD/student_$IT.pt $SD/student_5000.pt
echo "$(date +%H:%M) evals" >> $OUT
REAL="HNU_SCAN_INFL=0.10 HNU_SCAN_ERR=0.05,0.05,0.02 HNU_SCAN_LAG=0.02,0.04"
for t in x0 real realdr real20; do
  case $t in x0) A="HNU_X=0"; SC=ref_aug4ku_kall;; real) A="$REAL"; SC=ref_aug4kuM10_kall;;
             realdr) A="$REAL $EVDR"; SC=ref_aug4kuM10_kall;; real20) A="$REAL HNU_PROP_LAG=1,1"; SC=ref_aug4kuM10_kall;; esac
  env $A NOROLL=1 OTAG=_$t bash eval_phys.sh $N $SC g5ukmix_fr $G > $L/phys_pl_${N}_$t.txt 2>&1
  echo "## $N $t ($SC $A)" >> $OUT
  grep -a "overall\|termination_causes" $L/phys_pl_${N}_$t.txt | sed "s#$E/GapJumpVault_##" | cut -c1-200 >> $OUT
done
TAG=${N%%_*}$(echo $N | grep -o "_s[0-9]*$" | tr -d _)   # z29u / z29us1: seed runs must not share the export
EX=$H/deploy_exports/gv/${TAG}_K4S
( export HNU_GAPVAULT_ROOT=$D/ref_siteK4S_kall OMP_NUM_THREADS=4
  $PY export_gv.py --student $SD/student_5000.pt --latent-dir $D/z_gv1/Z3_siteK4S --out $EX ) 2>&1 | grep -a "^exported" | cut -c1-120 >> $OUT
echo "$(date +%H:%M) sim2sim sweep (CPU) dt 0.005 -> $EX" >> $OUT
HNU_GV_EXPORT=$EX HNU_ROBUST_OUT=$H/runs/sim2sim_gv/robust_T_${TAG} OMP_NUM_THREADS=1 \
  $PY gv_robust.py sweep --courses 10 --trials 5 --procs 32 2>&1 | grep -v -i warn | grep -a "^condition\|% /\|mean\*" >> $OUT
echo PL_DONE >> $OUT
