#!/bin/bash
# (user: "get it right"): dynamics robustness from the TEACHER side.
# z25u (DR + drift) and z26u (drift only) students were worse than z19u; sim2sim DR stays ~55-63 % -> hypothesis: the
# teacher g4ukmix was never trained with PD / mass randomisation, so under DR its DAgger labels are wrong.
#   0. diagnosis: teacher g4ukmix and student z19u in the training simulator under DR (PD x0.9-1.1, mass x0.9-1.1,
#      effort x0.9-1.0), next to the nominal numbers
#   1. teacher g5ukmix_dr = g4ukmix recipe (same env as GapJumpVault_g4ukmix.env) + HNU_DR pd,mass (PD x0.85-1.15 per
#      joint for kp and kd, link masses x0.9-1.1; effort stays the derated clamp 0.9 of the teacher recipe),
#      6000 its fine-tuned from model_52992 on ref_aug4ku_kall
#   2. teacher evals nominal / DR
#   3. student z28u_lay_hL_big_sf1_lag04_tdr = z19u recipe (latent, big, long scan, lay set, scan lag U(0, 40 ms)) with
#      the DR teacher and the same DR in the student env (+ effort x0.9-1.0, never above the real limit), no drift
#   4. student evals x0 / real / real+DR, export, full sim2sim sweep (as robust_Q for z19u)
# usage: q_tdr_R.sh <gpu>   -> logs/tdr_R.txt (TDR_DONE)
G=$1
H=/root/gpufree-data/hnu_v2; L=$H/runs/logs; D=$H/data/tkfq; PY=/root/gpufree-data/venvs/mjlab/bin/python
E=$H/runs/expert_eval; OUT=$L/tdr_R.txt
RUNS=$L/rsl_rl/hnu_track_GapJumpVault_scene
DRENV="HNU_DR=1 HNU_DR_PARTS=dyn HNU_DR_PD=0.9,1.1 HNU_DR_MASS=0.9,1.1 HNU_DR_EFF=0.9,1.0"   # evaluation DR (= sim2sim kp / mass / eff)
cd $H/code/tkfq
ev() {  # tag student|- scene teacher env-assignments...
  local tag=$1 st=$2 sc=$3 tr=$4; shift 4
  env "$@" NOROLL=1 OTAG=_$tag bash eval_phys.sh $st $sc $tr $G > $L/phys_tdr_${st/-/$tr}_$tag.txt 2>&1
  echo "## ${st/-/teacher $tr} $tag ($sc $*)" >> $OUT
  grep -a "overall\|termination_causes" $L/phys_tdr_${st/-/$tr}_$tag.txt | sed "s#$E/GapJumpVault_##" | cut -c1-200 >> $OUT
}
echo "$(date +%H:%M) 0. diagnosis under DR" >> $OUT
ev drdyn - ref_aug4ku_kall g4ukmix $DRENV
ev drdyn z19u_lay_hL_big_sf1_lag04 ref_aug4ku_kall g4ukmix $DRENV

echo "$(date +%H:%M) 1. teacher g5ukmix_dr" >> $OUT
P=$( ( set -a; . $L/GapJumpVault_g4ukmix.env; set +a
       export HNU_DR=1 HNU_DR_PARTS=pd,mass HNU_DR_PD=0.85,1.15 HNU_DR_MASS=0.9,1.1 REF_TAG=aug4ku CKPT=model_52992.pt
       bash launch_v3.sh $G all g5ukmix_dr 6000 run_g4ukmix ) | tee -a $OUT | grep -o "pid [0-9]*" | awk '{print $2}')
while kill -0 $P 2>/dev/null; do sleep 60; done
TD=$(ls -d $RUNS/*_g5ukmix_dr | tail -n 1)
TCK=$(ls $TD/model_*.pt | sort -V | tail -n 1)
[ -n "$TCK" ] && grep -aq "Learning iteration 5898[0-9]/" $L/GapJumpVault_g5ukmix_dr.log || { echo "teacher FAILED" >> $OUT; tail -30 $L/GapJumpVault_g5ukmix_dr.log >> $OUT; echo TDR_DONE >> $OUT; exit 1; }
echo "$(date +%H:%M) teacher done: $TCK" >> $OUT

echo "$(date +%H:%M) 2. teacher evals" >> $OUT
ev nom - ref_aug4ku_kall g5ukmix_dr
ev drdyn - ref_aug4ku_kall g5ukmix_dr $DRENV

N=z28u_lay_hL_big_sf1_lag04_tdr
echo "$(date +%H:%M) 3. student $N" >> $OUT
P=$( ( export HNU_START_FRAC=1.0 CKPT=$TCK HNU_SCAN=-0.2,4.0,0.1,0.75,0.15 HNU_SCAN_LAG=0.04 \
              HNU_DR=1 HNU_DR_PARTS=dyn HNU_DR_PD=0.85,1.15 HNU_DR_MASS=0.9,1.1 HNU_DR_EFF=0.9,1.0
       bash launch_distill.sh $G ref_lay1u_kall g5ukmix_dr $N student_h 5000 --hidden 1024,512,256 --hist 10 --seed 42 \
            --latent-dir $D/z_gv1/Z3 ) | tee -a $OUT | grep -o "pid [0-9]*" | awk '{print $2}')
while kill -0 $P 2>/dev/null; do sleep 60; done
sleep 5
[ -f $H/runs/students_gv/$N/student_5000.pt ] || { echo "student FAILED" >> $OUT; tail -20 $L/distill_gv_$N.log >> $OUT; echo TDR_DONE >> $OUT; exit 1; }

echo "$(date +%H:%M) 4. student evals" >> $OUT
REAL="HNU_SCAN_INFL=0.10 HNU_SCAN_ERR=0.05,0.05,0.02 HNU_SCAN_LAG=0.02,0.04"
ev x0 $N ref_aug4ku_kall g5ukmix_dr HNU_X=0
ev real $N ref_aug4kuM10_kall g5ukmix_dr $REAL
ev realdr $N ref_aug4kuM10_kall g5ukmix_dr $REAL $DRENV
EX=$H/deploy_exports/gv/z28u_K4S
( export HNU_GAPVAULT_ROOT=$D/ref_siteK4S_kall OMP_NUM_THREADS=4
  $PY export_gv.py --student $H/runs/students_gv/$N/student_5000.pt --latent-dir $D/z_gv1/Z3_siteK4S --out $EX ) 2>&1 | grep -a "^exported" >> $OUT
echo "$(date +%H:%M) sim2sim sweep (CPU)" >> $OUT
HNU_GV_EXPORT=$EX HNU_ROBUST_OUT=$H/runs/sim2sim_gv/robust_R_z28u OMP_NUM_THREADS=1 \
  $PY gv_robust.py sweep --courses 10 --trials 5 --procs 24 2>&1 | grep -v -i warn | tail -45 >> $OUT
echo TDR_DONE >> $OUT
