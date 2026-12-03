#!/bin/bash
# Evaluate a GapJumpVault teacher or student with the PHYSICAL criterion (eval_gapvault.py, HNU_GV_PHYS=1): no
# tracking terminations; failure = fall, mat touch or not standing past the obstacle when the clip ends.
#   clean   exact standing start, no disturbance          -> expert_eval/GapJumpVault_[st_]<name>_cleanP
#   deploy  start offset +-5 cm / +-5 deg, pushes, noise  -> expert_eval/GapJumpVault_[st_]<name>_deployP
#   NOROLL=1: do not save the per-run rollouts (1.5 GB per 1101-clip run; the disk ran full) -- for sweeps
#   that only need the success rate
# usage: [OTAG=_w14 (suffix of the output names)] [NOROLL=1] eval_phys.sh <student name | - (teacher itself)> <scene root name, e.g. ref_aug2k_kall> <teacher run name> [gpu=4]
N=$1; REF=$2; TR=$3; G=${4:-4}
H=/root/gpufree-data/hnu_v2; PY=/root/gpufree-data/venvs/mjlab/bin/python
D=$(ls -d $H/runs/logs/rsl_rl/hnu_track_GapJumpVault_scene/*_$TR | tail -n 1)
CK=$(ls $D/model_*.pt | sort -V | tail -n 1)
E=$H/runs/expert_eval
export HNU_GAPVAULT_ROOT=$H/data/tkfq/$REF HNU_EP_LEN=12 HNU_GV_PHYS=1
unset HNU_EFFORT_SCALE HNU_GV_HAND_TERM
SR=--save-rollouts; [ -n "$NOROLL" ] && SR=""
if [ "$N" = "-" ]; then
  O=$E/GapJumpVault_${TR}${OTAG}; ST=""; LN=$TR${OTAG}
else
  O=$E/GapJumpVault_st_${N}${OTAG}; ST="--student $(ls $H/runs/students_gv/$N/student_*.pt | sort -V | tail -n 1)"; LN=st_$N${OTAG}
fi
cd $H/runs
CUDA_VISIBLE_DEVICES=$G $PY $H/code/eval_gapvault.py --ckpt $CK $ST --per-clip 8 $SR --out ${O}_cleanP > logs/eval_${LN}_cleanP.log 2>&1
HNU_REST_FRAC=1 HNU_HOLD=0,0 HNU_REST_XY=0.05 HNU_REST_YAW=5 CUDA_VISIBLE_DEVICES=$G $PY $H/code/eval_gapvault.py --ckpt $CK $ST --per-clip 8 --push --noise $SR --out ${O}_deployP > logs/eval_${LN}_deployP.log 2>&1
cd $H/code/tkfq
echo "#### physical criterion: $LN ($(basename $CK) $ST, scene $REF)"
for t in cleanP deployP; do
  $PY aug_table.py ${O}_$t $HNU_GAPVAULT_ROOT/GapJumpVault
  grep -a -o "\"termination_causes\": {[^}]*}\|\"end_condition_failures\": {[^}]*}\|\"survived_rate\": [0-9.]*" $H/runs/logs/eval_${LN}_$t.log
done
echo PHYS_DONE
