#!/bin/bash
# Table III "Sim." column for the deployment student z29f on the real course, perception condition of the
# paper (REAL scan errors as in q_pl_T.sh: no-step zone +10 cm, mat/box shift 5/5 cm, box top 2 cm, scan lag
# 20-40 ms, plus the deployP disturbances).  Uses the existing site scenes of q_site_r3b.sh (K4R = 0.61 m box,
# K6R = 0.81 m box; S = forced jump, L = forced vault; 150 courses with +-5 cm placement jitter), teacher env g5ukmix_fr.
# The z19u numbers of logs/site_r3k4real.txt (89.2 / 91.2 / 80.8 / 90.5) are the old candidate.
# usage: q_site_z29f_U.sh <gpu> <student name>   -> logs/site_z29f_U_<student>.txt (SITE_DONE)
G=$1; N=$2
H=/root/gpufree-data/hnu_v2; L=$H/runs/logs; D=$H/data/tkfq; E=$H/runs/expert_eval
PY=/root/gpufree-data/venvs/mjlab/bin/python
cd $H/code/tkfq
OUT=$L/site_z29f_U_$N.txt; : > $OUT
export HNU_SCAN_INFL=0.10 HNU_SCAN_ERR=0.05,0.05,0.02 HNU_SCAN_LAG=0.02,0.04
for s in siteK4RS siteK4RL siteK6RS siteK6RL; do
  echo "## $N $s (perception condition) $(date +%H:%M)" >> $OUT
  HNU_GV_LATENT_DIR=$D/z_gv1/Z3_$s OTAG=_${s}_pc bash eval_phys.sh $N ref_${s}_kall g5ukmix_fr $G > $L/phys_${N}_${s}_pc.txt 2>&1
  grep -a "overall" $L/phys_${N}_${s}_pc.txt | sed "s#$E/GapJumpVault_st_##" | cut -c1-120 >> $OUT
  $PY e2e_tau.py $E/GapJumpVault_st_${N}_${s}_pc_deployP $D/ref_${s}_kall/GapJumpVault 2>&1 | sed -n 2p | cut -c1-230 >> $OUT
done
echo SITE_DONE >> $OUT
