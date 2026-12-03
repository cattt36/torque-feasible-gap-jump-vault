#!/bin/bash
# which map error hurts, and does a map safety margin remove it?  Main student, physical criterion.
# usage: q_margin_P.sh <gpu> <part: dec | mar> [student]
#   dec: error on the pit only / the obstacle position only / the obstacle height only  -> logs/scandec_P.txt (DEC_DONE)
#   mar: real mat shorter by m at each end than the map says (make_margin.py + HNU_SCAN_INFL), with and without map
#        errors                                                                         -> logs/scanmar_P.txt (MAR_DONE)
G=$1; PART=$2; N=${3:-z7u_lay_hL_big_sf1}
L=/root/gpufree-data/hnu_v2/runs/logs; D=/root/gpufree-data/hnu_v2/data/tkfq
PY=/root/gpufree-data/venvs/mjlab/bin/python
cd /root/gpufree-data/hnu_v2/code/tkfq
one() {  # scene tag env-assignments...
  local s=$1 tag=$2; shift; shift
  env "$@" OTAG=_$tag bash eval_phys.sh $N $s g4ukmix $G > $L/phys_${N}_$tag.txt 2>&1
  echo "## $N $tag ($*)" >> $OUT
  grep -a "overall\|termination_causes" $L/phys_${N}_$tag.txt | cut -c1-260 >> $OUT
}
if [ "$PART" = dec ]; then
  OUT=$L/scandec_P.txt; : > $OUT
  one ref_aug4ku_kall pit10 HNU_SCAN_ERR=0.10,0,0
  one ref_aug4ku_kall obs10 HNU_SCAN_ERR=0,0.10,0
  one ref_aug4ku_kall obz05 HNU_SCAN_ERR=0,0,0.05
  one ref_aug4ku_kall pit15 HNU_SCAN_ERR=0.15,0,0
  one ref_aug4ku_kall obs15 HNU_SCAN_ERR=0,0.15,0
  one ref_aug4ku_kall obz10 HNU_SCAN_ERR=0,0,0.10
  echo DEC_DONE >> $OUT
else
  OUT=$L/scanmar_P.txt; : > $OUT
  for c in 05 10; do
    s=ref_aug4kuM${c}_kall
    [ -d $D/$s/GapJumpVault ] || $PY make_margin.py $D/ref_aug4ku_kall/GapJumpVault $D/$s/GapJumpVault --margin 0.$c >> $OUT 2>&1
  done
  one ref_aug4kuM05_kall M05 HNU_SCAN_INFL=0.05
  one ref_aug4kuM05_kall M05pit05 HNU_SCAN_INFL=0.05 HNU_SCAN_ERR=0.05,0,0
  one ref_aug4kuM10_kall M10 HNU_SCAN_INFL=0.10
  one ref_aug4kuM10_kall M10pit10 HNU_SCAN_INFL=0.10 HNU_SCAN_ERR=0.10,0,0
  one ref_aug4kuM05_kall M05se05 HNU_SCAN_INFL=0.05 HNU_SCAN_ERR=0.05,0.05,0.02
  one ref_aug4kuM10_kall M10se10 HNU_SCAN_INFL=0.10 HNU_SCAN_ERR=0.10,0.10,0.03
  echo MAR_DONE >> $OUT
fi
