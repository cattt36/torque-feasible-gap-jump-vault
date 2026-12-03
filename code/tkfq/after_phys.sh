#!/bin/bash
# Wait for trainings to end, then evaluate each with the physical criterion (eval_phys.sh).
# usage: after_phys.sh <tag> <student name | - (teacher)>:<scene root name>:<teacher run name>:<gpu>:<pid to wait for | 0> [...]
#   -> logs/phys_<student name | teacher run name>.txt per job, logs/afterp_<tag>.txt ends with AFTER_DONE
TAG=$1; shift
L=/root/gpufree-data/hnu_v2/runs/logs
cd /root/gpufree-data/hnu_v2/code/tkfq
: > $L/afterp_$TAG.txt
for j in "$@"; do
  IFS=: read N REF TR G P <<< "$j"
  (
    while [ "$P" != "0" ] && kill -0 $P 2>/dev/null; do sleep 30; done
    sleep 5
    if [ "$N" = "-" ]; then O=$L/phys_$TR.txt; else O=$L/phys_$N.txt; fi
    bash eval_phys.sh $N $REF $TR $G > $O 2>&1
    grep -a "####\|overall\|termination_causes\|end_condition_failures\|survived_rate" $O | cut -c1-300 >> $L/afterp_$TAG.txt
  ) &
done
wait
echo AFTER_DONE >> $L/afterp_$TAG.txt
