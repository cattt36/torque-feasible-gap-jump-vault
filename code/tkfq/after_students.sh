#!/bin/bash
# After student distillations finish: evaluate each on its card.  nohup bash after_students.sh <TAG> <name>:<scene root>:<teacher run>:<gpu>:<pid> ... &
# report: runs/logs/after_<TAG>.txt, last line AFTER_DONE
T=$1; shift
H=/root/gpufree-data/hnu_v2; O=$H/runs/logs/after_$T.txt
: > $O
cd $H/code/tkfq
for a in "$@"; do
  IFS=: read n ref tr g p <<< "$a"
  ( while kill -0 $p 2>/dev/null; do sleep 60; done
    bash eval_student.sh $n $ref $tr $g > $H/runs/logs/ev_st_$n.txt 2>&1 ) &
done
wait
date "+%F %T" >> $O
for a in "$@"; do
  IFS=: read n ref tr g p <<< "$a"
  grep -v "Warning\|ret = \|print(f" $H/runs/logs/ev_st_$n.txt >> $O
done
echo AFTER_DONE >> $O
