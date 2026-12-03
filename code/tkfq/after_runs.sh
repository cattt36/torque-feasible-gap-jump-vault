#!/bin/bash
# After teacher fine-tunes finish: evaluate each on its own card as soon as it is done, then the per-joint torque
# table (and a video of VIDEO_RUN, if set).  Runs detached on the server:
#   TAG=v6 [REF_TAG=v5] [VIDEO_RUN=<run>:<k>] nohup bash after_runs.sh <run>:<k>:<gpu>:<pid> ... &
# report: runs/logs/after_<TAG>.txt, last line AFTER_DONE
H=/root/gpufree-data/hnu_v2; PY=/root/gpufree-data/venvs/mjlab/bin/python; O=$H/runs/logs/after_${TAG:-x}.txt
: > $O
export REF_TAG=${REF_TAG:-v5}
cd $H/code/tkfq
for a in "$@"; do
  IFS=: read r k g p <<< "$a"
  ( while kill -0 $p 2>/dev/null; do sleep 60; done
    bash eval_v3.sh $r $k $g > $H/runs/logs/ev_$r.txt 2>&1 ) &
done
wait
date "+%F %T" >> $O
for a in "$@"; do
  IFS=: read r k g p <<< "$a"
  grep -v "Warning\|ret = \|print(f" $H/runs/logs/ev_$r.txt >> $O
  echo "#### $r clean, per joint" >> $O
  $PY diag_tau.py $H/runs/expert_eval/GapJumpVault_${r}_clean $H/data/tkfq/ref_${REF_TAG}_k$k/GapJumpVault 2>&1 | grep "^==\|no saturated\|ankle\|wrist\|elbow\|knee \|hip\|waist_" | grep -v range >> $O
done
if [ -n "$VIDEO_RUN" ]; then
  IFS=: read r k <<< "$VIDEO_RUN"
  MUJOCO_GL=egl $PY render_rollout.py $H/runs/expert_eval/GapJumpVault_${r}_clean $H/data/tkfq/ref_${REF_TAG}_k$k/GapJumpVault \
    $H/runs/videos/teacher_${r}_$(date +%m%d).mp4 --clips ${VIDEO_CLIPS:-Large_001,Large_007,Small_004,Small_003} \
    --label "GapJumpVault teacher $r (k $k), $(date +%F)" 2>&1 | grep -v "arn" >> $O
fi
date "+%F %T" >> $O
echo AFTER_DONE >> $O
