#!/bin/bash
# Evaluate a GapJumpVault v3 teacher on its own course (make_course.py scene):
#   clean   exact standing start, no disturbance
#   deploy  start offset +-5 cm / +-5 deg, pushes, sensor noise
# then failure zones, obstacle contact and torque saturation (fail_where.py).
# usage: [REF_TAG=v5] eval_v3.sh <run_name> <k> [gpu=4] [ckpt=model_<last>.pt]
R=$1; K=$2; G=${3:-4}
H=/root/gpufree-data/hnu_v2; PY=/root/gpufree-data/venvs/mjlab/bin/python
D=$(ls -d $H/runs/logs/rsl_rl/hnu_track_GapJumpVault_scene/*_$R | tail -n 1)
CK=${4:-$(ls $D/model_*.pt | sort -t_ -k2 -n | tail -n 1 | xargs basename)}
E=$H/runs/expert_eval
export HNU_GAPVAULT_ROOT=$H/data/tkfq/ref_${REF_TAG:-v3}_k$K HNU_EP_LEN=12
unset HNU_EFFORT_SCALE HNU_GV_HAND_TERM  # evaluation always with the nominal torque clamp and without the hand-force termination, whatever the caller exported
cd $H/runs
CUDA_VISIBLE_DEVICES=$G $PY $H/code/eval_gapvault.py --ckpt $D/$CK --per-clip 8 --save-rollouts --out $E/GapJumpVault_${R}_clean > logs/eval_${R}_clean.log 2>&1
HNU_REST_FRAC=1 HNU_HOLD=0,0 HNU_REST_XY=0.05 HNU_REST_YAW=5 CUDA_VISIBLE_DEVICES=$G $PY $H/code/eval_gapvault.py --ckpt $D/$CK --per-clip 8 --push --noise --save-rollouts --out $E/GapJumpVault_${R}_deploy > logs/eval_${R}_deploy.log 2>&1
cd $H/code/tkfq
echo "#### $R (k $K, $CK)"
for t in clean deploy; do
  $PY fail_where.py $E/GapJumpVault_${R}_$t $HNU_GAPVAULT_ROOT/GapJumpVault 2>&1 | grep -v "^   \(between\|after\|worst\|pit length\|runup\|pit \|landing\|obstacle\)"
  grep -a -o "\"termination_causes\": {[^}]*}" $H/runs/logs/eval_${R}_$t.log
done
