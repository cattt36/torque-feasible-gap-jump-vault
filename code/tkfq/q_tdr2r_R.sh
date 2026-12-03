#!/bin/bash
# resume of q_tdr2_R.sh after the server restart (user: pause, restart the server, resume).
# Teacher g5ukmix_fr + teacher evals were done; student z28u was stopped at a checkpoint.
#   3r. continue z28u from its last checkpoint student_<K>.pt (--init-from, same HNU_* env as args.json, beta 0 at once:
#       the DAgger beta had already decayed to 0 at it 300), 5000-K its into ${N}_rK, final linked as $N/student_5000.pt
#       (Adam state restarts; noted in the log)
#   4.  identical to q_tdr2_R.sh step 4 (evals x0 / real / realdr, export, sim2sim sweeps 5 ms + 1 ms)
# usage: q_tdr2r_R.sh <gpu>   -> logs/tdr2_R.txt (TDR2_DONE)
G=$1
H=/root/gpufree-data/hnu_v2; L=$H/runs/logs; D=$H/data/tkfq; PY=/root/gpufree-data/venvs/mjlab/bin/python
E=$H/runs/expert_eval; OUT=$L/tdr2_R.txt
RUNS=$L/rsl_rl/hnu_track_GapJumpVault_scene
EVDR="HNU_DR=1 HNU_DR_PARTS=dyn HNU_DR_PD=1,1 HNU_DR_PD_COMMON=0.9,1.1,0.8,1.2 HNU_DR_MASS=0.9,1.1 HNU_DR_EFF=0.9,1.0 HNU_HAND_FRIC=0.5,1.0"
cd $H/code/tkfq
ev() {  # tag student|- scene teacher env-assignments...
  local tag=$1 st=$2 sc=$3 tr=$4; shift 4
  env "$@" NOROLL=1 OTAG=_$tag bash eval_phys.sh $st $sc $tr $G > $L/phys_tdr2_${st/-/$tr}_$tag.txt 2>&1
  echo "## ${st/-/teacher $tr} $tag ($sc $*)" >> $OUT
  grep -a "overall\|termination_causes" $L/phys_tdr2_${st/-/$tr}_$tag.txt | sed "s#$E/GapJumpVault_##" | cut -c1-200 >> $OUT
}
N=z28u_lay_hL_big_sf1_lag04_fr
SD=$H/runs/students_gv/$N
TCK=$(ls $RUNS/*_g5ukmix_fr/model_58991.pt | tail -n 1)
K=$(ls $SD/student_*.pt | sed 's/.*student_\([0-9]*\).pt/\1/' | sort -n | tail -n 1)
if [ "$K" -lt 5000 ]; then
  R=${N}_r$K
  echo "$(date +%H:%M) 3r. resume student $N from student_$K.pt -> $R ($((5000 - K)) its, Adam restarts)" >> $OUT
  ENVS=$($PY -c "import json; a = json.load(open('$SD/args.json')); print(' '.join(f'{k}={v}' for k, v in a.items() if k.startswith('HNU_')))")
  P=$( ( export $ENVS
         bash launch_distill.sh $G ref_lay1u_kall g5ukmix_fr $R student_h $((5000 - K)) --hidden 1024,512,256 --hist 10 \
              --seed 42 --latent-dir $D/z_gv1/Z3 --beta-iters 1 --init-from $SD/student_$K.pt ) \
       | tee -a $OUT | grep -o "pid [0-9]*" | awk '{print $2}')
  while kill -0 $P 2>/dev/null; do sleep 60; done
  sleep 5
  [ -f $H/runs/students_gv/$R/student_$((5000 - K)).pt ] || { echo "student resume FAILED" >> $OUT; tail -20 $L/distill_gv_$R.log >> $OUT; echo TDR2_DONE >> $OUT; exit 1; }
  ln -sf $H/runs/students_gv/$R/student_$((5000 - K)).pt $SD/student_5000.pt
fi

echo "$(date +%H:%M) 4. student evals" >> $OUT
REAL="HNU_SCAN_INFL=0.10 HNU_SCAN_ERR=0.05,0.05,0.02 HNU_SCAN_LAG=0.02,0.04"
ev x0 $N ref_aug4ku_kall g5ukmix_fr HNU_X=0
ev real $N ref_aug4kuM10_kall g5ukmix_fr $REAL
ev realdr $N ref_aug4kuM10_kall g5ukmix_fr $REAL $EVDR
EX=$H/deploy_exports/gv/z28u_K4S
( export HNU_GAPVAULT_ROOT=$D/ref_siteK4S_kall OMP_NUM_THREADS=4
  $PY export_gv.py --student $SD/student_5000.pt --latent-dir $D/z_gv1/Z3_siteK4S --out $EX ) 2>&1 | grep -a "^exported" >> $OUT
for dt in "" 0.001; do
  echo "$(date +%H:%M) sim2sim sweep (CPU) dt ${dt:-0.005}" >> $OUT
  HNU_ROBUST_DT=$dt HNU_GV_EXPORT=$EX HNU_ROBUST_OUT=$H/runs/sim2sim_gv/robust_R_z28u${dt:+_dt1} OMP_NUM_THREADS=1 \
    $PY gv_robust.py sweep --courses 10 --trials 5 --procs 32 2>&1 | grep -v -i warn | tail -60 >> $OUT
done
echo TDR2_DONE >> $OUT
