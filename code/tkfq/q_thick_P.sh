#!/bin/bash
# sensitivity to the obstacle thickness (length along the runway; trained with 0.306 m): copies of
# ref_aug4ku_kall with another thickness (make_wide.py --length, centre unchanged), main student, physical criterion.
# usage: q_thick_P.sh <gpu> <tag> <student> <thickness cm> [<thickness cm> ...]   -> logs/thick_<tag>.txt (THICK_DONE)
G=$1; TAG=$2; N=$3; shift; shift; shift
L=/root/gpufree-data/hnu_v2/runs/logs; D=/root/gpufree-data/hnu_v2/data/tkfq
PY=/root/gpufree-data/venvs/mjlab/bin/python
cd /root/gpufree-data/hnu_v2/code/tkfq
: > $L/thick_$TAG.txt
for c in "$@"; do
  s=ref_aug4kuT${c}_kall
  [ -d $D/$s/GapJumpVault ] || $PY make_wide.py $D/ref_aug4ku_kall/GapJumpVault $D/$s/GapJumpVault --width 1.4 --length 0.$c >> $L/thick_$TAG.txt 2>&1
  OTAG=_T$c bash eval_phys.sh $N $s g4ukmix $G > $L/phys_${N}_T$c.txt 2>&1
  echo "## $N obstacle thickness 0.$c m" >> $L/thick_$TAG.txt
  grep -a "overall\|termination_causes\|end_condition_failures" $L/phys_${N}_T$c.txt | cut -c1-260 >> $L/thick_$TAG.txt
done
echo THICK_DONE >> $L/thick_$TAG.txt
