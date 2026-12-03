#!/bin/bash
# selection rule v3 of the router (make_e2e.py --select v3) on the courses of set e2ej5 (family,
# pit and obstacle moved by +-0.5 m; same seed = same courses), then real-site layouts with v3.
# usage: q_sel3_Q.sh <gpu>  -> logs/sel3_Q.txt (SEL3_DONE), logs/site_v3.txt (SITE_DONE)
G=$1; N=z7u_lay_hL_big_sf1; s=e2ej5v3
L=/root/gpufree-data/hnu_v2/runs/logs; D=/root/gpufree-data/hnu_v2/data/tkfq; E=/root/gpufree-data/hnu_v2/runs/expert_eval
PY=/root/gpufree-data/venvs/mjlab/bin/python
cd /root/gpufree-data/hnu_v2/code/tkfq
: > $L/sel3_Q.txt
$PY make_e2e.py $D/ref_aug4ku_kall/GapJumpVault $D/z_gv1/Z3 $D/ref_${s}_kall/GapJumpVault $D/z_gv1/Z3_$s --n 1000 --mode family --seed 5 --jitter 0.5 --select v3 >> $L/sel3_Q.txt 2>&1
HNU_GV_LATENT_DIR=$D/z_gv1/Z3_$s OTAG=_$s bash eval_phys.sh $N ref_${s}_kall g4ukmix $G > $L/phys_${N}_$s.txt 2>&1
for t in cleanP deployP; do
  $PY e2e_table.py $E/GapJumpVault_st_${N}_${s}_$t $D/ref_${s}_kall/GapJumpVault 2>&1 | head -8 >> $L/sel3_Q.txt
  $PY e2e_tau.py $E/GapJumpVault_st_${N}_${s}_$t $D/ref_${s}_kall/GapJumpVault 2>&1 | sed -n 2p | cut -c1-230 >> $L/sel3_Q.txt
done
echo SEL3_DONE >> $L/sel3_Q.txt
bash q_site_Q.sh $G v3 A3=0.90,0.70,2.09,7.803 B3=0.90,0.60,2.09,7.803 F3=1.15,0.61,2.165,8.418 E3=1.15,0.81,2.165,8.418
