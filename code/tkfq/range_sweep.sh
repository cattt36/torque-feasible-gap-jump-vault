#!/bin/bash
# Passable range of a teacher without retraining: the same policy and references on courses whose obstacle top is
# moved by dh and whose mat is lengthened by dl (make_variants.py).  Exact standing start, no disturbance.
# ADAPT=1: the references are moved up / down with the obstacle top (make_variants.py --adapt), results in range_<run>_adapt
# usage: [REF_TAG=v5] [PER_CLIP=4] [ADAPT=1] range_sweep.sh <run_name> <k> <gpu> <dh>:<dl> [<dh>:<dl> ...]      (metres, robot scale)
# results: runs/expert_eval/range_<run>/dh<dh>_dl<dl>/eval_GapJumpVault.json ; table: range_table.py
R=$1; K=$2; G=$3; shift; shift; shift
H=/root/gpufree-data/hnu_v2; PY=/root/gpufree-data/venvs/mjlab/bin/python
D=$(ls -d $H/runs/logs/rsl_rl/hnu_track_GapJumpVault_scene/*_$R | tail -n 1)
CK=$(ls $D/model_*.pt | sort -t_ -k2 -n | tail -n 1)
SRC=$H/data/tkfq/ref_${REF_TAG:-v5}_k$K/GapJumpVault
AD=""; SFX=""; [ "$ADAPT" = 1 ] && { AD="--adapt"; SFX="_adapt"; }
E=$H/runs/expert_eval/range_$R$SFX
mkdir -p $E $H/runs/logs
cd $H/runs
for v in "$@"; do
  IFS=: read dh dl <<< "$v"
  T=dh${dh}_dl${dl}
  [ -f $E/$T/eval_GapJumpVault.json ] && continue
  V=$H/data/tkfq/variants/ref_${REF_TAG:-v5}_k${K}_$T$SFX
  $PY $H/code/tkfq/make_variants.py $SRC $V/GapJumpVault --dh=$dh --dl=$dl $AD
  HNU_GAPVAULT_ROOT=$V HNU_EP_LEN=12 CUDA_VISIBLE_DEVICES=$G $PY $H/code/eval_gapvault.py --ckpt $CK --per-clip ${PER_CLIP:-4} \
    --out $E/$T > $H/runs/logs/range_${R}${SFX}_$T.log 2>&1
  echo "$(date +%T) $T done"
done
echo RANGE_DONE
