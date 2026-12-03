#!/bin/bash
# evening: fill GPUs 0 / 2 / 3 / 4 after the seed repeats and the scan ablations.
#   GPU 0, 2  explicit-reference student (s11u recipe), seeds 1 and 2            -> logs/afterp_s11s.txt
#   GPU 3     ablation: no latent and no reference, vision only (student_h_noz) -> logs/afterp_z12u.txt
#   GPU 4     end-to-end router test (e2e1 family, e2eg1 grid) of the teacher, the seed repeats and the short-scan
#             student -> logs/e2e_Pb.txt (E2E_DONE); then the main recipe with 10000 iterations -> logs/afterp_z13u.txt
L=/root/gpufree-data/hnu_v2/runs/logs; D=/root/gpufree-data/hnu_v2/data/tkfq; E=/root/gpufree-data/hnu_v2/runs/expert_eval
PY=/root/gpufree-data/venvs/mjlab/bin/python
T=/root/gpufree-data/hnu_v2/runs/logs/rsl_rl/hnu_track_GapJumpVault_scene/run_g4ukmix/model_52992.pt
BIG="--hidden 1024,512,256 --hist 10"
cd /root/gpufree-data/hnu_v2/code/tkfq
pid() { grep -o "pid [0-9]*" | awk '{print $2}'; }
launch() {  # gpu name group iters extra...
  ( export HNU_START_FRAC=1.0 CKPT=$T HNU_SCAN=-0.2,4.0,0.1,0.75,0.15
    g=$1; n=$2; og=$3; it=$4; shift; shift; shift; shift
    bash launch_distill.sh $g ref_lay1u_kall g4ukmix $n $og $it "$@" | tee -a $L/q_fill_Pb.txt | pid )
}
: > $L/q_fill_Pb.txt
P0=$(launch 0 s11u_lay_hL_big_sf1_s1 student_ref_h 5000 $BIG --seed 1)
P2=$(launch 2 s11u_lay_hL_big_sf1_s2 student_ref_h 5000 $BIG --seed 2)
P3=$(launch 3 z12u_lay_noz_big_sf1 student_h_noz 5000 $BIG)
nohup bash after_phys.sh s11s s11u_lay_hL_big_sf1_s1:ref_aug4ku_kall:g4ukmix:0:$P0 s11u_lay_hL_big_sf1_s2:ref_aug4ku_kall:g4ukmix:2:$P2 > /dev/null 2>&1 &
nohup bash after_phys.sh z12u z12u_lay_noz_big_sf1:ref_aug4ku_kall:g4ukmix:3:$P3 > /dev/null 2>&1 &

: > $L/e2e_Pb.txt
for s in e2e1 e2eg1; do
  OTAG=_$s bash eval_phys.sh - ref_${s}_kall g4ukmix 4 > $L/phys_g4ukmix_$s.txt 2>&1
  for t in cleanP deployP; do
    $PY e2e_table.py $E/GapJumpVault_g4ukmix_${s}_$t $D/ref_${s}_kall/GapJumpVault >> $L/e2e_Pb.txt 2>&1
  done
  for n in z7u_lay_hL_big_sf1_s1 z7u_lay_hL_big_sf1_s2 z10u_lay_hS_big_sf1; do
    HNU_GV_LATENT_DIR=$D/z_gv1/Z3_$s OTAG=_$s bash eval_phys.sh $n ref_${s}_kall g4ukmix 4 > $L/phys_${n}_$s.txt 2>&1
    for t in cleanP deployP; do
      $PY e2e_table.py $E/GapJumpVault_st_${n}_${s}_$t $D/ref_${s}_kall/GapJumpVault >> $L/e2e_Pb.txt 2>&1
    done
  done
done
echo E2E_DONE >> $L/e2e_Pb.txt
P4=$(launch 4 z13u_lay_hL_big_sf1_10k student_h 10000 $BIG --latent-dir $D/z_gv1/Z3)
bash after_phys.sh z13u z13u_lay_hL_big_sf1_10k:ref_aug4ku_kall:g4ukmix:4:$P4
