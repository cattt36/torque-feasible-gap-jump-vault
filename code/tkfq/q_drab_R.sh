#!/bin/bash
# ablation of the DR student z25u (worse than z19u: training sim real 96.7/88.6 vs 99.1/92.4,
# sim2sim real 69 vs 98 %). Which half hurts? Same recipe as q_dr_Q.sh with only one of the two additions:
#   drift : scan-pose drift only (HNU_SCAN_DRIFT), no dynamics randomisation      -> z26u_lay_hL_big_sf1_lag04_drift
#   dyn   : dynamics randomisation only (PD / mass / effort), no scan-pose drift  -> z27u_lay_hL_big_sf1_lag04_dyn
# usage: q_drab_R.sh <gpu> <drift|dyn> [wait-marker-file wait-marker]   -> logs/drab_<variant>.txt (DRAB_DONE)
G=$1; V=$2; WF=$3; WM=$4
H=/root/gpufree-data/hnu_v2; L=$H/runs/logs; D=$H/data/tkfq; PY=/root/gpufree-data/venvs/mjlab/bin/python
T=$L/rsl_rl/hnu_track_GapJumpVault_scene/run_g4ukmix/model_52992.pt
if [ "$V" = drift ]; then N=z26u_lay_hL_big_sf1_lag04_drift; EXTRA="HNU_SCAN_DRIFT=0.08,0.05,0.03,0.02,4"
else N=z27u_lay_hL_big_sf1_lag04_dyn; EXTRA="HNU_DR=1 HNU_DR_PARTS=dyn HNU_DR_PD=0.9,1.1 HNU_DR_MASS=0.9,1.1 HNU_DR_EFF=0.9,1.0"; fi
OUT=$L/drab_$V.txt
cd $H/code/tkfq
if [ -n "$WF" ]; then while ! grep -q "$WM" $WF 2>/dev/null; do sleep 60; done; sleep 30; fi
echo "$(date +%H:%M) train $N on gpu $G ($EXTRA)" >> $OUT
P=$( ( export HNU_START_FRAC=1.0 CKPT=$T HNU_SCAN=-0.2,4.0,0.1,0.75,0.15 HNU_SCAN_LAG=0.04 $EXTRA
       bash launch_distill.sh $G ref_lay1u_kall g4ukmix $N student_h 5000 --hidden 1024,512,256 --hist 10 --seed 42 \
            --latent-dir $D/z_gv1/Z3 ) | tee -a $OUT | grep -o "pid [0-9]*" | awk '{print $2}')
while kill -0 $P 2>/dev/null; do sleep 30; done
sleep 5
[ -f $H/runs/students_gv/$N/student_5000.pt ] || { echo "training FAILED" >> $OUT; tail -20 $L/distill_gv_$N.log >> $OUT; echo DRAB_DONE >> $OUT; exit 1; }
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
EX=$H/deploy_exports/gv/${N%%_*}_K4S
( export HNU_GAPVAULT_ROOT=$D/ref_siteK4S_kall OMP_NUM_THREADS=4
  $PY export_gv.py --student $H/runs/students_gv/$N/student_5000.pt --latent-dir $D/z_gv1/Z3_siteK4S --out $EX ) 2>&1 | grep -a "^exported" >> $OUT
HNU_GV_EXPORT=$EX HNU_ROBUST_OUT=$H/runs/sim2sim_gv/robust_R_${N%%_*} OMP_NUM_THREADS=1 \
  $PY gv_robust.py sweep --conds truth,real,real_gvodom,real_gvn,dr,dr_fric,dr_kp,dr_eff,scale2,x_off10,z_off3,all,all_nodr \
      --courses 10 --trials 5 --procs 16 2>&1 | grep -v -i warn | tail -18 >> $OUT
echo DRAB_DONE >> $OUT
