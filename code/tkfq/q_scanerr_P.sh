#!/bin/bash
# tolerance of the student to errors of the course map behind the height scan (HNU_SCAN_ERR = "ex,ez":
# pit and obstacle each shifted along the runway by U(+-ex), obstacle top off by U(+-ez), per episode).
#   1. launch z14u_lay_hL_big_sf1_se10 = main recipe trained with HNU_SCAN_ERR=0.10,0.03
#   2. meanwhile evaluate the main student z7u (trained with an exact scan) at 4 error levels
#   3. when z14u is done: evaluate it without error and at the same 4 levels
# usage: q_scanerr_P.sh <gpu>   -> logs/scanerr_P.txt (SCANERR_Z7U_DONE, SCANERR_DONE)
G=$1
L=/root/gpufree-data/hnu_v2/runs/logs; D=/root/gpufree-data/hnu_v2/data/tkfq
T=/root/gpufree-data/hnu_v2/runs/logs/rsl_rl/hnu_track_GapJumpVault_scene/run_g4ukmix/model_52992.pt
cd /root/gpufree-data/hnu_v2/code/tkfq
: > $L/scanerr_P.txt
P=$( ( export HNU_START_FRAC=1.0 CKPT=$T HNU_SCAN=-0.2,4.0,0.1,0.75,0.15 HNU_SCAN_ERR=0.10,0.03
       bash launch_distill.sh $G ref_lay1u_kall g4ukmix z14u_lay_hL_big_sf1_se10 student_h 5000 --hidden 1024,512,256 --hist 10 \
         --latent-dir $D/z_gv1/Z3 ) | tee -a $L/scanerr_P.txt | grep -o "pid [0-9]*" | awk '{print $2}')
levels() {  # student
  for e in 0.05,0.02:se05 0.10,0.03:se10 0.15,0.05:se15 0.20,0.05:se20; do
    HNU_SCAN_ERR=${e%%:*} OTAG=_${e##*:} bash eval_phys.sh $1 ref_aug4ku_kall g4ukmix $G > $L/phys_$1_${e##*:}.txt 2>&1
    echo "## $1 scan error ${e%%:*}" >> $L/scanerr_P.txt
    grep -a "overall\|termination_causes" $L/phys_$1_${e##*:}.txt | cut -c1-260 >> $L/scanerr_P.txt
  done
}
sleep 120
levels z7u_lay_hL_big_sf1
echo SCANERR_Z7U_DONE >> $L/scanerr_P.txt
while kill -0 $P 2>/dev/null; do sleep 30; done
sleep 5
bash eval_phys.sh z14u_lay_hL_big_sf1_se10 ref_aug4ku_kall g4ukmix $G > $L/phys_z14u_lay_hL_big_sf1_se10.txt 2>&1
echo "## z14u_lay_hL_big_sf1_se10 exact scan" >> $L/scanerr_P.txt
grep -a "overall\|termination_causes" $L/phys_z14u_lay_hL_big_sf1_se10.txt | cut -c1-260 >> $L/scanerr_P.txt
levels z14u_lay_hL_big_sf1_se10
echo SCANERR_DONE >> $L/scanerr_P.txt
