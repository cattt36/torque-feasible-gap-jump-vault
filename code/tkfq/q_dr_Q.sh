#!/bin/bash
# , deployment student (user OK): z19u recipe (latent, scan lag U(0, 40 ms)) + dynamics randomisation
# (PD gains x0.9-1.1, link masses x0.9-1.1, effort limits x0.9-1.0 -- never above the real limit) + odometry drift of the
# pose behind the scan (offset +-8 / +-5 / +-3 cm, scale error +-2 % of the distance travelled, yaw +-4 deg).
# Waits for the force-plate ablation (NOFP_DONE) on the same GPU (ours), then trains, evaluates in the training
# simulator (exact / expected real condition), exports for sim2sim and runs the CPU robustness sweep.
# usage: q_dr_Q.sh <gpu> [seed=42]   -> logs/dr_Q.txt (DR_DONE)
G=$1; SEED=${2:-42}
H=/root/gpufree-data/hnu_v2; L=$H/runs/logs; D=$H/data/tkfq; PY=/root/gpufree-data/venvs/mjlab/bin/python
T=$L/rsl_rl/hnu_track_GapJumpVault_scene/run_g4ukmix/model_52992.pt
N=z25u_lay_hL_big_sf1_lag04_dr; [ "$SEED" != 42 ] && N=${N}_s$SEED
OUT=$L/dr_Q.txt
cd $H/code/tkfq
while ! grep -q NOFP_DONE $L/nofp_Q.txt 2>/dev/null; do sleep 60; done
sleep 30
echo "$(date +%H:%M) train $N on gpu $G" >> $OUT
P=$( ( export HNU_START_FRAC=1.0 CKPT=$T HNU_SCAN=-0.2,4.0,0.1,0.75,0.15 HNU_SCAN_LAG=0.04 \
              HNU_DR=1 HNU_DR_PARTS=dyn HNU_DR_PD=0.9,1.1 HNU_DR_MASS=0.9,1.1 HNU_DR_EFF=0.9,1.0 \
              HNU_SCAN_DRIFT=0.08,0.05,0.03,0.02,4
       bash launch_distill.sh $G ref_lay1u_kall g4ukmix $N student_h 5000 --hidden 1024,512,256 --hist 10 --seed $SEED \
            --latent-dir $D/z_gv1/Z3 ) | tee -a $OUT | grep -o "pid [0-9]*" | awk '{print $2}')
while kill -0 $P 2>/dev/null; do sleep 30; done
sleep 5
[ -f $H/runs/students_gv/$N/student_5000.pt ] || { echo "training FAILED" >> $OUT; tail -20 $L/distill_gv_$N.log >> $OUT; echo DR_DONE >> $OUT; exit 1; }
one() {  # tag scene env-assignments...
  local tag=$1 sc=$2; shift; shift
  env "$@" NOROLL=1 OTAG=_$tag bash eval_phys.sh $N $sc g4ukmix $G > $L/phys_${N}_$tag.txt 2>&1
  echo "## $N $tag ($sc $*)" >> $OUT
  grep -a "overall\|termination_causes" $L/phys_${N}_$tag.txt | cut -c1-260 >> $OUT
}
echo "$(date +%H:%M) evaluations" >> $OUT
one x0 ref_aug4ku_kall HNU_X=0
one real ref_aug4kuM10_kall HNU_SCAN_INFL=0.10 HNU_SCAN_ERR=0.05,0.05,0.02 HNU_SCAN_LAG=0.02,0.04
echo "$(date +%H:%M) export + sim2sim sweep (CPU)" >> $OUT
EX=$H/deploy_exports/gv/z25u_K4S
( export HNU_GAPVAULT_ROOT=$D/ref_siteK4S_kall OMP_NUM_THREADS=4
  $PY export_gv.py --student $H/runs/students_gv/$N/student_5000.pt --latent-dir $D/z_gv1/Z3_siteK4S --out $EX ) >> $OUT 2>&1
HNU_GV_EXPORT=$EX HNU_ROBUST_OUT=$H/runs/sim2sim_gv/robust_Q_z25u OMP_NUM_THREADS=1 \
  $PY gv_robust.py sweep --courses 10 --trials 5 --procs 24 2>&1 | grep -v -i warn | tail -45 >> $OUT
echo DR_DONE >> $OUT
