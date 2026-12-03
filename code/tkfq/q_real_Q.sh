#!/bin/bash
# existing students under the expected real condition
#   "real" = pit margin 10 cm (scene ref_aug4kuM10_kall + HNU_SCAN_INFL=0.10), map error 5 / 5 / 2 cm, lag U(20, 40 ms)
#   "realb" = the same with lag U(0, 20 ms)
# usage: q_real_Q.sh <gpu> <student> [...]   -> logs/real_Q.txt (REAL_DONE)
G=$1; shift
L=/root/gpufree-data/hnu_v2/runs/logs
cd /root/gpufree-data/hnu_v2/code/tkfq
OUT=$L/real_Q.txt; : > $OUT
for N in "$@"; do
  for c in real:0.02,0.04 realb:0.0,0.02; do
    tag=${c%%:*}; lag=${c##*:}
    env HNU_SCAN_INFL=0.10 HNU_SCAN_ERR=0.05,0.05,0.02 HNU_SCAN_LAG=$lag OTAG=_$tag bash eval_phys.sh $N ref_aug4kuM10_kall g4ukmix $G > $L/phys_${N}_$tag.txt 2>&1
    echo "## $N $tag (lag $lag)" >> $OUT
    grep -a "overall\|termination_causes" $L/phys_${N}_$tag.txt | cut -c1-260 >> $OUT
  done
done
echo REAL_DONE >> $OUT
