#!/bin/bash
# , ONE GPU: does this task need the force-plate information?  Latent model of the main recipe (profile
# Z3) trained WITHOUT every force-plate-derived signal (HNU_HUMAN_DYNAMICS=0: joint moments / GRF targets;
# HNU_HUMAN_TIMING=0: contact / touchdown / lift-off timing, segment duration -- the "L3-rom" ablation of project 1),
# its z tables, a student with the main recipe (as z7u_lay_hL_big_sf1, no lag), then the same evaluations as z7u:
# 1101 library clips and the held-out E2E set e2er3c with router r3.
# usage: q_nofp_Q.sh <gpu>   -> logs/nofp_Q.txt (NOFP_DONE)
G=$1
H=/root/gpufree-data/hnu_v2; D=$H/data/tkfq; L=$H/runs/logs; E=$H/runs/expert_eval
PY=/root/gpufree-data/venvs/mjlab/bin/python
T=$L/rsl_rl/hnu_track_GapJumpVault_scene/run_g4ukmix/model_52992.pt
N=z24u_lay_hL_big_sf1_nofp; ZD=$D/z_gv1nofp/Z3
OUT=$L/nofp_Q.txt; : > $OUT
export HNU_HUMAN_DYNAMICS=0 HNU_HUMAN_TIMING=0
cd $H/code/tkfq
echo "$(date +%H:%M) latent" >> $OUT
bash latent_train.sh Z3 $G 200 gv1nofp 42 >> $OUT 2>&1
grep -a "HNU_HUMAN\|Supervision coverage" -A3 $H/runs/latent_gv1nofp/seed42/train_Z3.log | head -8 >> $OUT
[ -f $H/runs/latent_gv1nofp/seed42/Z3/best_motion_latent.pt ] || { echo "latent FAILED" >> $OUT; echo NOFP_DONE >> $OUT; exit 1; }
echo "$(date +%H:%M) export" >> $OUT
( export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4 PYTHONPATH=$H/data/data_code:/root/gpufree-data/robot_sim_check/pylibs_tf \
         HNU_CTRL_AUX_DIR=$D/ctrl_aux_v1 HNU_LATENT_SPLIT_JSON=$D/latent_split_v1.json CUDA_VISIBLE_DEVICES=$G
  $PY export_z_gv.py --latent-root $H/runs/latent_gv1nofp/seed42 --profile Z3 --out $ZD $D/ref_aug4ku_kall/GapJumpVault ) >> $OUT 2>&1
$PY link_z.py $ZD $D/ref_lay1u_kall/GapJumpVault >> $OUT 2>&1
$PY - $ZD $D >> $OUT 2>&1 <<'PYEOF'
# z tables of the E2E courses: the table of the template clip the router picked (as make_e2e.py writes them)
import glob, json, os, sys
import numpy as np
zd, D = sys.argv[1:3]
for z in "SL":
    out = f"{zd}_e2er3c{z}"
    os.makedirs(out, exist_ok=True)
    n = 0
    for f in glob.glob(f"{D}/ref_e2er3c{z}_kall/GapJumpVault/*_layout.json"):
        lay = json.load(open(f))
        np.save(os.path.join(out, lay["trial"] + "_z.npy"), np.load(os.path.join(zd, lay["e2e"]["template"] + "_z.npy")))
        n += 1
    print(out, n, "tables")
print("library tables", len(glob.glob(zd + "/*_z.npy")))
PYEOF
echo "$(date +%H:%M) student" >> $OUT
P=$( ( export HNU_START_FRAC=1.0 CKPT=$T HNU_SCAN=-0.2,4.0,0.1,0.75,0.15
       bash launch_distill.sh $G ref_lay1u_kall g4ukmix $N student_h 5000 --hidden 1024,512,256 --hist 10 --latent-dir $ZD ) \
     | tee -a $OUT | grep -o "pid [0-9]*" | awk '{print $2}')
while kill -0 $P 2>/dev/null; do sleep 30; done
sleep 5
echo "$(date +%H:%M) evaluations" >> $OUT
NOROLL=1 bash eval_phys.sh $N ref_aug4ku_kall g4ukmix $G > $L/phys_$N.txt 2>&1
grep -a "overall\|termination_causes" $L/phys_$N.txt | sed "s#$E/GapJumpVault_st_##" | cut -c1-200 >> $OUT
for z in S L; do
  HNU_GV_LATENT_DIR=${ZD}_e2er3c$z OTAG=_e2er3c$z bash eval_phys.sh $N ref_e2er3c${z}_kall g4ukmix $G > $L/phys_${N}_e2er3c$z.txt 2>&1
  grep -a "overall" $L/phys_${N}_e2er3c$z.txt | sed "s#$E/GapJumpVault_st_##" | cut -c1-120 >> $OUT
done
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
echo NOFP_DONE >> $OUT
