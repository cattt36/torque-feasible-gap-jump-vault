#!/bin/bash
# after s11u (GPU 1) - layout-variant / nearest-motion evaluations, then the small-network ablation student
L=/root/gpufree-data/hnu_v2/runs/logs; D=/root/gpufree-data/hnu_v2/data/tkfq
T=/root/gpufree-data/hnu_v2/runs/logs/rsl_rl/hnu_track_GapJumpVault_scene/run_g4ukmix/model_52992.pt
cd /root/gpufree-data/hnu_v2/code/tkfq
until grep -q AFTER_DONE $L/afterp_s11u.txt 2>/dev/null; do sleep 30; done
OTAG=_lay1 bash eval_phys.sh z7u_lay_hL_big_sf1 ref_lay1u_kall g4ukmix 1 > $L/phys_z7u_lay_hL_big_sf1_lay1.txt 2>&1
OTAG=_lay1 bash eval_phys.sh s11u_lay_hL_big_sf1 ref_lay1u_kall g4ukmix 1 > $L/phys_s11u_lay_hL_big_sf1_lay1.txt 2>&1
OTAG=_xn bash eval_phys.sh s11u_lay_hL_big_sf1 ref_aug4kuxn_kall g4ukmix 1 > $L/phys_s11u_lay_hL_big_sf1_xn.txt 2>&1
echo DONE_E >> $L/afterp_ev5.txt
export HNU_START_FRAC=1.0 CKPT=$T HNU_SCAN=-0.2,4.0,0.1,0.75,0.15
bash launch_distill.sh 1 ref_lay1u_kall g4ukmix z11u_lay_hL_small_sf1 student_h 5000 --latent-dir $D/z_gv1/Z3
sleep 90
P=$(ps -eo pid,args | grep distill_gapvault.py | grep z11u_lay | grep -v grep | awk '{print $1}' | head -1)
unset HNU_START_FRAC CKPT HNU_SCAN
bash after_phys.sh z11u z11u_lay_hL_small_sf1:ref_aug4ku_kall:g4ukmix:1:$P
