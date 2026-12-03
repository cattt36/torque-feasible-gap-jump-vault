#!/bin/bash
# redo of the last step of q_nofp_Q.sh. The e2er3cL evaluation of z24u failed (Warp CUDA OOM after a
# GPU 3 fault, Xid 109/120/154), so the router table of z24u was empty. Waits until the DR student pipeline has left
# the GPU (its CPU sweep has started), then reruns the e2er3cL evaluation and both router tables.
# usage: q_nofp_redo_R.sh <gpu>   -> logs/nofp_Q.txt (NOFP_REDO_DONE)
G=$1
H=/root/gpufree-data/hnu_v2; L=$H/runs/logs; D=$H/data/tkfq; PY=/root/gpufree-data/venvs/mjlab/bin/python
E=$H/runs/expert_eval; N=z24u_lay_hL_big_sf1_nofp; ZD=$D/z_gv1nofp/Z3
OUT=$L/nofp_Q.txt
cd $H/code/tkfq
while ! grep -q "sim2sim sweep\|DR_DONE" $L/dr_Q.txt 2>/dev/null; do sleep 60; done
sleep 30
echo "$(date +%H:%M) redo e2er3cL (first try failed with CUDA OOM after a GPU fault)" >> $OUT
z=L
HNU_GV_LATENT_DIR=${ZD}_e2er3c$z OTAG=_e2er3c$z bash eval_phys.sh $N ref_e2er3c${z}_kall g4ukmix $G > $L/phys_${N}_e2er3c$z.txt 2>&1
grep -a "overall" $L/phys_${N}_e2er3c$z.txt | sed "s#$E/GapJumpVault_st_##" | cut -c1-120 >> $OUT
$PY - $E $N >> $OUT 2>&1 <<'PYEOF'
import glob, os, sys
import router_v2
E, n = sys.argv[1:3]
for d in sorted(glob.glob(f"{E}/GapJumpVault_st_{n}_e2er3c[SL]_*P")):
    r = router_v2.runs(d)
    if os.path.getsize(os.path.join(d, "e2e_runs.npz")) > 0 and len(r) >= 1000:
        for f in glob.glob(os.path.join(d, "rollout_*.npz")):
            os.remove(f)
PYEOF
for s in $N z7u_lay_hL_big_sf1; do
  echo "== $s, e2er3c, router r3" >> $OUT
  $PY router3.py test --students $s --sets e2er3c --envelope $D/envelope_r3.json 2>&1 | grep -a "always\|oracle\|no instruction\|strict" >> $OUT
done
echo NOFP_REDO_DONE >> $OUT
