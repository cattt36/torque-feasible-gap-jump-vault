cd /root/gpufree-data/hnu_v2/code/tkfq
HNU_GV_LATENT_DIR=/root/gpufree-data/hnu_v2/data/tkfq/z_gv1nofp/Z3_e2er3cS OTAG=_e2er3cS bash eval_phys.sh z24u_lay_hL_big_sf1_nofp ref_e2er3cS_kall g4ukmix 3 > /root/gpufree-data/hnu_v2/runs/logs/phys_z24u_lay_hL_big_sf1_nofp_e2er3cS.txt 2>&1
echo "$(date +%H:%M) redo e2er3cS (first deployP run was cut off by the GPU 3 fault after ~210 of 1000 clips)" >> /root/gpufree-data/hnu_v2/runs/logs/nofp_Q.txt
grep -a overall /root/gpufree-data/hnu_v2/runs/logs/phys_z24u_lay_hL_big_sf1_nofp_e2er3cS.txt | sed "s#/root/gpufree-data/hnu_v2/runs/expert_eval/GapJumpVault_st_##" | cut -c1-120 >> /root/gpufree-data/hnu_v2/runs/logs/nofp_Q.txt
for s in z24u_lay_hL_big_sf1_nofp z7u_lay_hL_big_sf1; do echo "== $s, e2er3c, router r3" >> /root/gpufree-data/hnu_v2/runs/logs/nofp_Q.txt; /root/gpufree-data/venvs/mjlab/bin/python router3.py test --students $s --sets e2er3c --envelope /root/gpufree-data/hnu_v2/data/tkfq/envelope_r3.json 2>&1 | grep -a "always\|oracle\|no instruction\|strict\|better strategy\|Error" >> /root/gpufree-data/hnu_v2/runs/logs/nofp_Q.txt; done
echo NOFP_REDO3_DONE >> /root/gpufree-data/hnu_v2/runs/logs/nofp_Q.txt
