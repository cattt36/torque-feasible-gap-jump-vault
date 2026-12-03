#!/bin/bash
# Stage 1 for both sizes of the gap-jump + vault task (CPU only, one process per chunk).
PY=/root/gpufree-data/venvs/mjlab/bin/python
H=/root/gpufree-data/hnu_v2
OUT=${1:-$H/data/tkfq/ref_v1}
cd $H/code/tkfq
mkdir -p $OUT
export CUDA_VISIBLE_DEVICES=
for S in L S; do
  $PY build_ref_tkfq.py --out $OUT --sizes $S > $OUT/build_$S.log 2>&1 &
done
wait
echo done
