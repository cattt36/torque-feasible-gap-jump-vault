#!/bin/bash
# end-to-end router test (make_e2e.py sets e2e1 = family, e2eg1 = grid) for the latent and the explicit student
# usage: q_e2e_P.sh <gpu>
G=$1; L=/root/gpufree-data/hnu_v2/runs/logs; D=/root/gpufree-data/hnu_v2/data/tkfq; E=/root/gpufree-data/hnu_v2/runs/expert_eval
PY=/root/gpufree-data/venvs/mjlab/bin/python
cd /root/gpufree-data/hnu_v2/code/tkfq
: > $L/e2e_P.txt
for s in e2e1 e2eg1; do
  for n in z7u_lay_hL_big_sf1 s11u_lay_hL_big_sf1 z5u_hL_big_sf1; do
    HNU_GV_LATENT_DIR=$D/z_gv1/Z3_$s OTAG=_$s bash eval_phys.sh $n ref_${s}_kall g4ukmix $G > $L/phys_${n}_$s.txt 2>&1
    for t in cleanP deployP; do
      $PY e2e_table.py $E/GapJumpVault_st_${n}_${s}_$t $D/ref_${s}_kall/GapJumpVault >> $L/e2e_P.txt 2>&1
    done
  done
done
echo E2E_DONE >> $L/e2e_P.txt
