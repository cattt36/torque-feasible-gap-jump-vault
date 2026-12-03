#!/bin/bash
# After the two k 0.85 teacher-v5 fine-tunes (stand-still ending) finish: evaluate both, per-joint torque
# table, and a video of the plain variant.  Runs detached on the server: nohup bash after_v5.sh <pid1> <pid2> &
H=/root/gpufree-data/hnu_v2; PY=/root/gpufree-data/venvs/mjlab/bin/python; O=$H/runs/logs/after_v5.txt
: > $O
while kill -0 $1 2>/dev/null || kill -0 $2 2>/dev/null; do sleep 60; done
date "+%F %T" >> $O
export REF_TAG=v5
cd $H/code/tkfq
bash eval_v3.sh v5k085 0.85 2 > $H/runs/logs/ev_v5k085.txt 2>&1 &
bash eval_v3.sh v5k085d 0.85 4 > $H/runs/logs/ev_v5k085d.txt 2>&1
wait
for r in v5k085 v5k085d; do
  grep -v "Warning\|ret = \|print(f" $H/runs/logs/ev_$r.txt >> $O
  echo "#### $r clean, per joint" >> $O
  $PY diag_tau.py $H/runs/expert_eval/GapJumpVault_${r}_clean $H/data/tkfq/ref_v5_k0.85/GapJumpVault 2>&1 | grep "^==\|no saturated\|ankle\|wrist\|elbow\|knee \|hip\|waist_" | grep -v range >> $O
done
MUJOCO_GL=egl $PY render_rollout.py $H/runs/expert_eval/GapJumpVault_v5k085_clean $H/data/tkfq/ref_v5_k0.85/GapJumpVault \
  $H/runs/videos/teacher_v5k085_N.mp4 --clips Large_001,Large_007,Small_004,Small_003 \
  --label "GapJumpVault teacher v5 (k 0.85), " 2>&1 | grep -v "arn" >> $O
date "+%F %T" >> $O
echo AFTER_V5_DONE >> $O
