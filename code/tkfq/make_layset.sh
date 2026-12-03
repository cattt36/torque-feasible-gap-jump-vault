#!/bin/bash
# Layout-augmented GapJumpVault training set: besides the 1101 clips of ref_aug4ku_kall (trial x
# k 0.70 / 0.85 / 1.0 x obstacle height), every trial x k also appears with the run-up 12 % shorter / longer and with
# the pit-to-obstacle stretch 10 % shorter / longer (make_course.py --run-mult / --gap-mult; timing unchanged, so the
# z table of the trial stays valid).  The layout variants take a thinned height list.  Unified obstacle
# (0.306 m long, 1.4 m wide).  -> data/tkfq/ref_lay1u_kall, z tables added to z_gv1/Z3.
# usage: make_layset.sh            (CPU only, about 10 min)
D=/root/gpufree-data/hnu_v2/data/tkfq; PY=/root/gpufree-data/venvs/mjlab/bin/python
cd /root/gpufree-data/hnu_v2/code/tkfq
for k in 0.70 0.85 1.0; do
  $PY make_course.py --ref $D/ref_v1 --out $D/ref_v5r088_k$k --k $k --run-mult 0.88 > $D/ref_v5r088_k$k.log 2>&1 &
  $PY make_course.py --ref $D/ref_v1 --out $D/ref_v5r112_k$k --k $k --run-mult 1.12 > $D/ref_v5r112_k$k.log 2>&1 &
  $PY make_course.py --ref $D/ref_v1 --out $D/ref_v5g090_k$k --k $k --gap-mult 0.90 > $D/ref_v5g090_k$k.log 2>&1 &
  $PY make_course.py --ref $D/ref_v1 --out $D/ref_v5g110_k$k --k $k --gap-mult 1.10 > $D/ref_v5g110_k$k.log 2>&1 &
done
wait
tail -n 3 $D/ref_v5[rg]???_k*.log
rm -rf $D/ref_lay1k_kall $D/ref_lay1v_kall $D/ref_lay1a_kall $D/ref_lay1u_kall
$PY make_kset.py $D v5 $D/ref_lay1k_kall/GapJumpVault 0.70 0.85 1.0 | tail -n 1
for lt in r088 r112 g090 g110; do $PY make_kset.py $D v5+$lt $D/ref_lay1v_kall/GapJumpVault 0.70 0.85 1.0 | tail -n 1; done
$PY make_augset.py $D/ref_lay1k_kall/GapJumpVault $D/ref_lay1a_kall/GapJumpVault --large=-0.15,-0.10,-0.05,0,0.05,0.10 --small=0,0.05,0.10,0.15,0.20,0.25,0.30 | tail -n 1
$PY make_augset.py $D/ref_lay1v_kall/GapJumpVault $D/ref_lay1a_kall/GapJumpVault --large=-0.15,0,0.10 --small=0,0.10,0.20,0.30 | tail -n 1
$PY make_wide.py $D/ref_lay1a_kall/GapJumpVault $D/ref_lay1u_kall/GapJumpVault --width 1.4 --length 0.306
$PY link_z.py $D/z_gv1/Z3 $D/ref_lay1u_kall/GapJumpVault
echo LAYSET_DONE
