#!/bin/bash
# usage: launch_gapvault.sh <gpu> [num_envs] [iters] [run_name] [extra args...]
G=$1; N=${2:-4096}; I=${3:-10000}; R=${4:-v1}; shift 4
PY=/root/gpufree-data/venvs/mjlab/bin/python
H=/root/gpufree-data/hnu_v2
mkdir -p $H/runs/logs
cd $H/runs
CUDA_VISIBLE_DEVICES=$G nohup $PY $H/code/train_gapvault.py HNU-Track-GapJumpVault-Scene \
  --env.scene.num-envs $N --agent.max-iterations $I --agent.run-name $R "$@" > $H/runs/logs/GapJumpVault_${R}.log 2>&1 &
echo "launched GapJumpVault $R on gpu $G pid $!"
