#!/bin/bash
# Evaluate a GapJumpVault student (distill_gapvault.py) like the teachers (eval_v3.sh): clean = exact standing start;
# deploy = start offset, pushes, sensor noise.
# usage: eval_student.sh <student name> <scene root name, e.g. ref_v5_k0.85> <teacher run name> [gpu=4] [student ckpt file]
N=$1; REF=$2; TR=$3; G=${4:-4}
H=/root/gpufree-data/hnu_v2; PY=/root/gpufree-data/venvs/mjlab/bin/python
D=$(ls -d $H/runs/logs/rsl_rl/hnu_track_GapJumpVault_scene/*_$TR | tail -n 1)
CK=$(ls $D/model_*.pt | sort -t_ -k2 -n | tail -n 1)
S=$H/runs/students_gv/$N
ST=${5:-$(ls $S/student_*.pt | sort -V | tail -n 1)}
E=$H/runs/expert_eval
export HNU_GAPVAULT_ROOT=$H/data/tkfq/$REF HNU_EP_LEN=12
cd $H/runs
CUDA_VISIBLE_DEVICES=$G $PY $H/code/eval_gapvault.py --ckpt $CK --student $ST --per-clip 8 --save-rollouts --out $E/GapJumpVault_st_${N}_clean > logs/eval_st_${N}_clean.log 2>&1
HNU_REST_FRAC=1 HNU_HOLD=0,0 HNU_REST_XY=0.05 HNU_REST_YAW=5 CUDA_VISIBLE_DEVICES=$G $PY $H/code/eval_gapvault.py --ckpt $CK --student $ST --per-clip 8 --push --noise --save-rollouts --out $E/GapJumpVault_st_${N}_deploy > logs/eval_st_${N}_deploy.log 2>&1
cd $H/code/tkfq
echo "#### student $N ($(basename $ST), teacher $TR, scene $REF)"
for t in clean deploy; do
  $PY fail_where.py $E/GapJumpVault_st_${N}_$t $HNU_GAPVAULT_ROOT/GapJumpVault 2>&1 | grep -v "^   \(between\|after\|worst\|pit length\|runup\|pit \|landing\|obstacle\)"
  grep -a -o "\"termination_causes\": {[^}]*}" $H/runs/logs/eval_st_${N}_$t.log
done
