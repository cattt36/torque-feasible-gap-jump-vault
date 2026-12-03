#!/bin/bash
# After the other three teacher-v5 fine-tunes finish: evaluate each on its own card as soon as it is done, then the
# per-joint torque table.  Runs detached on the server:
#   nohup bash after_v5b.sh <run>:<k>:<gpu>:<pid> ... &
H=/root/gpufree-data/hnu_v2; PY=/root/gpufree-data/venvs/mjlab/bin/python; O=$H/runs/logs/after_v5b.txt
: > $O
export REF_TAG=v5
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
  $PY diag_tau.py $H/runs/expert_eval/GapJumpVault_${r}_clean $H/data/tkfq/ref_v5_k$k/GapJumpVault 2>&1 | grep "^==\|no saturated\|ankle\|wrist\|elbow\|knee \|hip\|waist_" | grep -v range >> $O
done
date "+%F %T" >> $O
echo AFTER_V5B_DONE >> $O
