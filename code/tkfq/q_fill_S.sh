#!/bin/bash
# (user: use the idle GPUs too).  Seeds on the 4 GPUs left idle after the server restart:
#   z28s <seed>  : z28u recipe (teacher g5ukmix_fr, hand friction + PD common + mass + effort DR, lag U(0,40)) with
#                  another seed -> 3-seed numbers of the new deployment candidate (evals x0 / real / realdr as z28u)
#   nofp <seed>  : force-plate ablation z24u_nofp with another seed (teacher g4ukmix, latent z_gv1nofp) -> 3 seeds vs
#                  z7u seeds 0/1/2: library + e2er3c S/L + router r3 (as q_nofp_Q.sh)
# usage: q_fill_S.sh <gpu> z28s|nofp <seed>   -> logs/fill_S_<job><seed>.txt (FILL_DONE)
G=$1; J=$2; S=$3
H=/root/gpufree-data/hnu_v2; D=$H/data/tkfq; L=$H/runs/logs; E=$H/runs/expert_eval
PY=/root/gpufree-data/venvs/mjlab/bin/python
RUNS=$L/rsl_rl/hnu_track_GapJumpVault_scene
OUT=$L/fill_S_$J$S.txt; : > $OUT
cd $H/code/tkfq
wait_student() {
  while kill -0 $1 2>/dev/null; do sleep 60; done; sleep 5
  [ -f $H/runs/students_gv/$2/student_5000.pt ] || { echo "student FAILED" >> $OUT; tail -20 $L/distill_gv_$2.log >> $OUT; echo FILL_DONE >> $OUT; exit 1; }
}
if [ "$J" = z28s ]; then
  TCK=$(ls $RUNS/*_g5ukmix_fr/model_58991.pt | tail -n 1)
  N=z28u_lay_hL_big_sf1_lag04_fr_s$S
  TRDR="HNU_HAND_FRIC=0.35,1.0 HNU_DR=1 HNU_DR_PD=0.95,1.05 HNU_DR_PD_COMMON=0.85,1.15,0.8,1.2 HNU_DR_MASS=0.9,1.1"
  EVDR="HNU_DR=1 HNU_DR_PARTS=dyn HNU_DR_PD=1,1 HNU_DR_PD_COMMON=0.9,1.1,0.8,1.2 HNU_DR_MASS=0.9,1.1 HNU_DR_EFF=0.9,1.0 HNU_HAND_FRIC=0.5,1.0"
  echo "$(date +%H:%M) student $N" >> $OUT
  P=$( ( export HNU_START_FRAC=1.0 CKPT=$TCK HNU_SCAN=-0.2,4.0,0.1,0.75,0.15 HNU_SCAN_LAG=0.04 $TRDR HNU_DR_PARTS=dyn HNU_DR_EFF=0.9,1.0 HNU_GV_GEOM=1
         bash launch_distill.sh $G ref_lay1u_kall g5ukmix_fr $N student_h 5000 --hidden 1024,512,256 --hist 10 --seed $S \
              --latent-dir $D/z_gv1/Z3 ) | tee -a $OUT | grep -o "pid [0-9]*" | awk '{print $2}')
  wait_student $P $N
  echo "$(date +%H:%M) evals" >> $OUT
  REAL="HNU_SCAN_INFL=0.10 HNU_SCAN_ERR=0.05,0.05,0.02 HNU_SCAN_LAG=0.02,0.04"
  for t in x0 real realdr; do
    case $t in x0) A="HNU_X=0"; SC=ref_aug4ku_kall;; real) A="$REAL"; SC=ref_aug4kuM10_kall;; realdr) A="$REAL $EVDR"; SC=ref_aug4kuM10_kall;; esac
    env $A NOROLL=1 OTAG=_$t bash eval_phys.sh $N $SC g5ukmix_fr $G > $L/phys_fill_${N}_$t.txt 2>&1
    echo "## $N $t ($SC $A)" >> $OUT
    grep -a "overall\|termination_causes" $L/phys_fill_${N}_$t.txt | sed "s#$E/GapJumpVault_##" | cut -c1-200 >> $OUT
  done
elif [ "$J" = nofp ]; then
  T=$RUNS/run_g4ukmix/model_52992.pt
  N=z24u_lay_hL_big_sf1_nofp_s$S; ZD=$D/z_gv1nofp/Z3
  echo "$(date +%H:%M) student $N" >> $OUT
  P=$( ( export HNU_HUMAN_DYNAMICS=0 HNU_HUMAN_TIMING=0 HNU_START_FRAC=1.0 CKPT=$T HNU_SCAN=-0.2,4.0,0.1,0.75,0.15
         bash launch_distill.sh $G ref_lay1u_kall g4ukmix $N student_h 5000 --hidden 1024,512,256 --hist 10 --seed $S \
              --latent-dir $ZD ) | tee -a $OUT | grep -o "pid [0-9]*" | awk '{print $2}')
  wait_student $P $N
  echo "$(date +%H:%M) evaluations" >> $OUT
  NOROLL=1 bash eval_phys.sh $N ref_aug4ku_kall g4ukmix $G > $L/phys_$N.txt 2>&1
  grep -a "overall\|termination_causes" $L/phys_$N.txt | sed "s#$E/GapJumpVault_st_##" | cut -c1-200 >> $OUT
  for z in S L; do
    HNU_GV_LATENT_DIR=${ZD}_e2er3c$z OTAG=_e2er3c$z bash eval_phys.sh $N ref_e2er3c${z}_kall g4ukmix $G > $L/phys_${N}_e2er3c$z.txt 2>&1
    grep -a "overall" $L/phys_${N}_e2er3c$z.txt | sed "s#$E/GapJumpVault_st_##" | cut -c1-120 >> $OUT
  done
  $PY - $E $N >> $OUT 2>&1 <<'PYEOF'
import glob, os, sys
import router_v2
E, n = sys.argv[1:3]
for d in sorted(glob.glob(f"{E}/GapJumpVault_st_{n}_e2er3c[SL]_*P")):
    r = router_v2.runs(d)
    if os.path.getsize(os.path.join(d, "e2e_runs.npz")) > 0 and len(r) >= 1000:
        for f in glob.glob(os.path.join(d, "rollout_*.npz")):
            os.remove(f)
PYEOF
  echo "== $N, e2er3c, router r3" >> $OUT
  $PY router3.py test --students $N --sets e2er3c --envelope $D/envelope_r3.json 2>&1 | grep -a "always\|oracle\|no instruction\|strict" >> $OUT
fi
echo FILL_DONE >> $OUT
