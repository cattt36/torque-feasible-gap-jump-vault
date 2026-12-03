#!/bin/bash
# DAgger distillation of a GapJumpVault teacher into a student (distill_gapvault.py), same start conditions as the
# teacher training (standing start, start offset, hold).
# usage: launch_distill.sh <gpu> <scene root name, e.g. ref_v5_k0.85> <teacher run name> <student name> <obs group> [iters=3000] [extra args]
G=$1; REF=$2; TR=$3; N=$4; OG=$5; I=${6:-3000}
shift; shift; shift; shift; shift; shift
H=/root/gpufree-data/hnu_v2; PY=/root/gpufree-data/venvs/mjlab/bin/python
D=$(ls -d $H/runs/logs/rsl_rl/hnu_track_GapJumpVault_scene/*_$TR | tail -n 1)
CK=${CKPT:-$(ls $D/model_*.pt | sort -t_ -k2 -n | tail -n 1)}
export HNU_GAPVAULT_ROOT=$H/data/tkfq/$REF
export HNU_START_FRAC=${HNU_START_FRAC:-0.25} HNU_REST_FRAC=1 HNU_HOLD=${HNU_HOLD:-0.2,2.0} HNU_REST_XY=0.05 HNU_REST_YAW=5 HNU_EP_LEN=12
export HNU_GV_HAND_TERM=${HNU_GV_HAND_TERM:-1.0}
[ -d $HNU_GAPVAULT_ROOT/GapJumpVault ] || { echo "no scene $HNU_GAPVAULT_ROOT"; exit 1; }
mkdir -p $H/runs/students_gv $H/runs/logs
cd $H/runs
CUDA_VISIBLE_DEVICES=$G nohup $PY $H/code/distill_gapvault.py --ckpt $CK --obs-group $OG --iters $I \
  --out $H/runs/students_gv/$N "$@" > $H/runs/logs/distill_gv_$N.log 2>&1 &
echo "launched student $N ($OG, teacher $TR $(basename $CK), scene $REF) on gpu $G pid $!"
