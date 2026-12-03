#!/bin/bash
# (user: "get it right"), replaces q_tdr_R.sh (aborted).  Diagnosis of the sim2sim DR gap of z19u
# (sim2sim dr 63 %, all 51 %):
#   - training simulator: teacher g4ukmix / z19u barely change under PD x0.9 / x1.1 on every joint (cfdiag_R.txt)
#   - sim2sim fixed factors (robust_Q/robust_diag.txt): hand-box friction x0.6 -> vault 0-20 % (training always had
#     1.0: hands condim 1 / priority 0 -> the box's friction); feet x0.6 (0.36) -> 80 %; kp x0.9 alone 100 %, with the
#     real perception errors 73 %; kp x1.1 / kd x0.8 break box61_vault mostly through the explicit 5 ms PD (1 ms: 70 / 90 %)
# Fix from the teacher side:
#   1. teacher g5ukmix_fr = g4ukmix recipe + hand friction U(0.35, 1.0) (wooden box: wood-plastic ~0.35-0.5, wood-rubber ~0.6-0.8) (HNU_HAND_FRIC, hands condim 3 / priority 1)
#      + PD common factor kp U(0.85, 1.15), kd U(0.8, 1.2) x per-joint U(0.95, 1.05) + link masses x0.9-1.1;
#      effort stays the derated clamp 0.9 of the teacher recipe; 6000 its from model_52992 on ref_aug4ku_kall
#   2. teacher evals: nominal / hand friction 0.6 / common PD + mass
#   3. student z28u_lay_hL_big_sf1_lag04_fr = z19u recipe with the new teacher and the same DR + effort x0.9-1.0
#   4. student evals x0 / real / real+DR, export, sim2sim sweep at 5 ms (as robust_Q) and at 1 ms physics
# usage: q_tdr2_R.sh <gpu>   -> logs/tdr2_R.txt (TDR2_DONE)
G=$1
H=/root/gpufree-data/hnu_v2; L=$H/runs/logs; D=$H/data/tkfq; PY=/root/gpufree-data/venvs/mjlab/bin/python
E=$H/runs/expert_eval; OUT=$L/tdr2_R.txt
RUNS=$L/rsl_rl/hnu_track_GapJumpVault_scene
TRDR="HNU_HAND_FRIC=0.35,1.0 HNU_DR=1 HNU_DR_PD=0.95,1.05 HNU_DR_PD_COMMON=0.85,1.15,0.8,1.2 HNU_DR_MASS=0.9,1.1"
EVDR="HNU_DR=1 HNU_DR_PARTS=dyn HNU_DR_PD=1,1 HNU_DR_PD_COMMON=0.9,1.1,0.8,1.2 HNU_DR_MASS=0.9,1.1 HNU_DR_EFF=0.9,1.0 HNU_HAND_FRIC=0.5,1.0"
cd $H/code/tkfq
ev() {  # tag student|- scene teacher env-assignments...
  local tag=$1 st=$2 sc=$3 tr=$4; shift 4
  env "$@" NOROLL=1 OTAG=_$tag bash eval_phys.sh $st $sc $tr $G > $L/phys_tdr2_${st/-/$tr}_$tag.txt 2>&1
  echo "## ${st/-/teacher $tr} $tag ($sc $*)" >> $OUT
  grep -a "overall\|termination_causes" $L/phys_tdr2_${st/-/$tr}_$tag.txt | sed "s#$E/GapJumpVault_##" | cut -c1-200 >> $OUT
}
echo "$(date +%H:%M) 1. teacher g5ukmix_fr" >> $OUT
P=$( ( set -a; . $L/GapJumpVault_g4ukmix.env; set +a
       export $TRDR HNU_DR_PARTS=pd,mass REF_TAG=aug4ku CKPT=model_52992.pt
       bash launch_v3.sh $G all g5ukmix_fr 6000 run_g4ukmix ) | tee -a $OUT | grep -o "pid [0-9]*" | awk '{print $2}')
while kill -0 $P 2>/dev/null; do sleep 60; done
TD=$(ls -d $RUNS/*_g5ukmix_fr | tail -n 1)
TCK=$(ls $TD/model_*.pt | sort -V | tail -n 1)
[ -n "$TCK" ] && grep -aq "Learning iteration 5898[0-9]/" $L/GapJumpVault_g5ukmix_fr.log || { echo "teacher FAILED" >> $OUT; tail -30 $L/GapJumpVault_g5ukmix_fr.log >> $OUT; echo TDR2_DONE >> $OUT; exit 1; }
echo "$(date +%H:%M) teacher done: $TCK" >> $OUT

echo "$(date +%H:%M) 2. teacher evals" >> $OUT
ev nom - ref_aug4ku_kall g5ukmix_fr
ev hf0.6 - ref_aug4ku_kall g5ukmix_fr HNU_HAND_FRIC=0.6,0.6
ev evdr - ref_aug4ku_kall g5ukmix_fr $EVDR

N=z28u_lay_hL_big_sf1_lag04_fr
echo "$(date +%H:%M) 3. student $N" >> $OUT
P=$( ( export HNU_START_FRAC=1.0 CKPT=$TCK HNU_SCAN=-0.2,4.0,0.1,0.75,0.15 HNU_SCAN_LAG=0.04 $TRDR HNU_DR_PARTS=dyn HNU_DR_EFF=0.9,1.0
       bash launch_distill.sh $G ref_lay1u_kall g5ukmix_fr $N student_h 5000 --hidden 1024,512,256 --hist 10 --seed 42 \
            --latent-dir $D/z_gv1/Z3 ) | tee -a $OUT | grep -o "pid [0-9]*" | awk '{print $2}')
while kill -0 $P 2>/dev/null; do sleep 60; done
sleep 5
[ -f $H/runs/students_gv/$N/student_5000.pt ] || { echo "student FAILED" >> $OUT; tail -20 $L/distill_gv_$N.log >> $OUT; echo TDR2_DONE >> $OUT; exit 1; }

echo "$(date +%H:%M) 4. student evals" >> $OUT
REAL="HNU_SCAN_INFL=0.10 HNU_SCAN_ERR=0.05,0.05,0.02 HNU_SCAN_LAG=0.02,0.04"
ev x0 $N ref_aug4ku_kall g5ukmix_fr HNU_X=0
ev real $N ref_aug4kuM10_kall g5ukmix_fr $REAL
ev realdr $N ref_aug4kuM10_kall g5ukmix_fr $REAL $EVDR
EX=$H/deploy_exports/gv/z28u_K4S
( export HNU_GAPVAULT_ROOT=$D/ref_siteK4S_kall OMP_NUM_THREADS=4
  $PY export_gv.py --student $H/runs/students_gv/$N/student_5000.pt --latent-dir $D/z_gv1/Z3_siteK4S --out $EX ) 2>&1 | grep -a "^exported" >> $OUT
for dt in "" 0.001; do
  echo "$(date +%H:%M) sim2sim sweep (CPU) dt ${dt:-0.005}" >> $OUT
  HNU_ROBUST_DT=$dt HNU_GV_EXPORT=$EX HNU_ROBUST_OUT=$H/runs/sim2sim_gv/robust_R_z28u${dt:+_dt1} OMP_NUM_THREADS=1 \
    $PY gv_robust.py sweep --courses 10 --trials 5 --procs 32 2>&1 | grep -v -i warn | tail -60 >> $OUT
done
echo TDR2_DONE >> $OUT
