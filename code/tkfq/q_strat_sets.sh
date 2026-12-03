#!/bin/bash
# Forced-strategy grid test on given course sets (make_e2e.py --mode grid --force S / L), see q_strat_P.sh.
# usage: q_strat_sets.sh <gpu> <tag> "<set> <set> ..." <student> [<student> ...]   -> logs/strat_<tag>.txt (STRAT_DONE)
G=$1; TAG=$2; SETS=$3; shift; shift; shift
L=/root/gpufree-data/hnu_v2/runs/logs; D=/root/gpufree-data/hnu_v2/data/tkfq; E=/root/gpufree-data/hnu_v2/runs/expert_eval
PY=/root/gpufree-data/venvs/mjlab/bin/python
cd /root/gpufree-data/hnu_v2/code/tkfq
: > $L/strat_$TAG.txt
for n in "$@"; do
  for s in $SETS; do
    HNU_GV_LATENT_DIR=$D/z_gv1/Z3_$s OTAG=_$s bash eval_phys.sh $n ref_${s}_kall g4ukmix $G > $L/phys_${n}_$s.txt 2>&1
    for t in cleanP deployP; do
      $PY e2e_table.py $E/GapJumpVault_st_${n}_${s}_$t $D/ref_${s}_kall/GapJumpVault >> $L/strat_$TAG.txt 2>&1
    done
  done
done
echo STRAT_DONE >> $L/strat_$TAG.txt
