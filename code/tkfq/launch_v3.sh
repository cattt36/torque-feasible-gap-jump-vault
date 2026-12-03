#!/bin/bash
# GapJumpVault teacher v3: standing start, slowed / shortened course (make_course.py), mat instead of
# the pit, torque-limit penalty, heavier hand-overload penalty.  Fine-tunes teacher v2 unless SRC=none.
# usage: launch_v3.sh <gpu> <k: 1.0|0.85|0.70|...> <run_name> [iters=6000] [src_run=run_v2|none] [extra args]
# environment: REF_TAG (reference set ref_<tag>_k<k>: v3 = captured ending, v5 = stand still after the vault),
#   CKPT (checkpoint of src_run, default model_9999.pt), HNU_TAU_W / HNU_TAU_SOFT (torque penalty),
#   HNU_EFFORT_SCALE (derated torque clamp), HNU_GV_HAND_W / HNU_GV_HAND_TERM (hand load on the block)
G=$1; K=$2; R=$3; I=${4:-6000}; SRC=${5:-run_v2}
shift; shift; shift; shift; shift
PY=/root/gpufree-data/venvs/mjlab/bin/python
H=/root/gpufree-data/hnu_v2
export HNU_GAPVAULT_ROOT=$H/data/tkfq/ref_${REF_TAG:-v3}_k$K
export HNU_START_FRAC=${HNU_START_FRAC:-0.25} HNU_REST_FRAC=1 HNU_HOLD=${HNU_HOLD:-0.2,2.0} HNU_REST_XY=0.05 HNU_REST_YAW=5 HNU_EP_LEN=12
export HNU_TAU_W=${HNU_TAU_W:--2.0} HNU_TAU_SOFT=${HNU_TAU_SOFT:-0.9} HNU_GV_HAND_W=${HNU_GV_HAND_W:--5.0}
[ -d $HNU_GAPVAULT_ROOT/GapJumpVault ] || { echo "no scene $HNU_GAPVAULT_ROOT"; exit 1; }
RES=""
[ "$SRC" != none ] && RES="--agent.resume True --agent.load-run $SRC --agent.load-checkpoint ${CKPT:-model_9999.pt}"
mkdir -p $H/runs/logs
cd $H/runs
env | grep "^HNU_" | sort > $H/runs/logs/GapJumpVault_${R}.env
CUDA_VISIBLE_DEVICES=$G nohup $PY $H/code/train_gapvault.py HNU-Track-GapJumpVault-Scene \
  --env.scene.num-envs ${NUM_ENVS:-4096} --agent.max-iterations $I --agent.run-name $R $RES "$@" > $H/runs/logs/GapJumpVault_${R}.log 2>&1 &
echo "launched GapJumpVault $R (k $K, src $SRC) on gpu $G pid $!"
