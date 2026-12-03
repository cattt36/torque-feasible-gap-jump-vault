#!/bin/bash
# candidate REAL layouts, each strategy forced (jump = S library, vault = L library), main student,
# physical criterion + torque saturation.  A course = pit,h,near,obs (near = start pelvis -> mat near edge,
# obs = start -> obstacle centre; obstacle 0.306 m thick), 150 runs with +-5 cm placement jitter.
# (copy of q_site_Q.sh with the trial selection of router r3: make_e2e.py --select r3)
# usage: [STU=<student>] [HNU_SCAN_...] q_site_r3b.sh <gpu> <out tag> <name=pit,h,near,obs> ...   -> logs/site_<tag>.txt (SITE_DONE)
G=$1; TAG=$2; shift; shift
N=${STU:-z7u_lay_hL_big_sf1}   # student; scan conditions (HNU_SCAN_INFL / _ERR / _LAG) come from the caller environment
L=/root/gpufree-data/hnu_v2/runs/logs; D=/root/gpufree-data/hnu_v2/data/tkfq; E=/root/gpufree-data/hnu_v2/runs/expert_eval
PY=/root/gpufree-data/venvs/mjlab/bin/python
cd /root/gpufree-data/hnu_v2/code/tkfq
OUT=$L/site_$TAG.txt; : > $OUT
for spec in "$@"; do
  name=${spec%%=*}; course=${spec#*=}
  for z in S L; do
    s=site${name}$z
    echo "## site $name ($course) forced $z" >> $OUT
    $PY make_e2e.py $D/ref_aug4ku_kall/GapJumpVault $D/z_gv1/Z3 $D/ref_${s}_kall/GapJumpVault $D/z_gv1/Z3_$s --n 150 --mode grid --force $z \
        --course $course --jitter 0.05 --seed 1 --select r3 2>&1 | grep -v "^library" | cut -c1-220 >> $OUT
    $PY - $D/ref_${s}_kall/GapJumpVault >> $OUT <<'PYEOF'
import json, sys, collections
idx = json.load(open(sys.argv[1] + "/e2e_index.json"))
c = collections.Counter((r["selected"]["trial"][-9:], round(r["selected"]["violation"], 2)) for r in idx)
print("   selected:", ", ".join(f"{t} x{n} (violation {v})" for (t, v), n in c.most_common(4)))
PYEOF
    HNU_GV_LATENT_DIR=$D/z_gv1/Z3_$s OTAG=_$s bash eval_phys.sh $N ref_${s}_kall g4ukmix $G > $L/phys_${N}_$s.txt 2>&1
    grep -a "overall" $L/phys_${N}_$s.txt | sed "s#$E/GapJumpVault_st_##" | cut -c1-120 >> $OUT
    $PY e2e_tau.py $E/GapJumpVault_st_${N}_${s}_deployP $D/ref_${s}_kall/GapJumpVault 2>&1 | sed -n 2p | cut -c1-230 >> $OUT
  done
done
echo SITE_DONE >> $OUT
