#!/bin/bash
# forced-strategy grid test (make_e2e.py --mode grid --force S / L): success and torque maps of the jump
# and of the vault over pit length x obstacle height, for the strategy choice of the router.
# usage: q_strat_P.sh <gpu> <student> [<student> ...]   -> logs/strat_P_<student>.txt (STRAT_DONE)
G=$1; shift
L=/root/gpufree-data/hnu_v2/runs/logs; D=/root/gpufree-data/hnu_v2/data/tkfq; E=/root/gpufree-data/hnu_v2/runs/expert_eval
PY=/root/gpufree-data/venvs/mjlab/bin/python
cd /root/gpufree-data/hnu_v2/code/tkfq
for n in "$@"; do
  : > $L/strat_P_$n.txt
  for s in e2egS1 e2egL1; do
    HNU_GV_LATENT_DIR=$D/z_gv1/Z3_$s OTAG=_$s bash eval_phys.sh $n ref_${s}_kall g4ukmix $G > $L/phys_${n}_$s.txt 2>&1
    for t in cleanP deployP; do
      $PY e2e_table.py $E/GapJumpVault_st_${n}_${s}_$t $D/ref_${s}_kall/GapJumpVault >> $L/strat_P_$n.txt 2>&1
      $PY e2e_tau.py $E/GapJumpVault_st_${n}_${s}_$t $D/ref_${s}_kall/GapJumpVault >> $L/strat_P_$n.txt 2>&1
    done
  done
  echo STRAT_DONE >> $L/strat_P_$n.txt
done
