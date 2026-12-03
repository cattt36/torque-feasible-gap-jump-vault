#!/bin/bash
# Latent model (stage4_latent/motion_latent_z.py) on GapJumpVault-Large / -Small, same hyper-parameters as latent_v5t
# except: no human contact / GRF targets (lambda-human-ctrl 0, not built for this task yet).
# usage: latent_train.sh <profile Z0..Z3> <gpu> [epochs=200] [tag=gv1] [seed=42]     (inputs: tkfq/latent_prep.py)
P=$1; G=$2; E=${3:-200}; TAG=${4:-gv1}; S=${5:-42}
PY=/root/gpufree-data/venvs/mjlab/bin/python
H=/root/gpufree-data/hnu_v2; D=$H/data/tkfq
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONPATH=$H/data/data_code:/root/gpufree-data/robot_sim_check/pylibs_tf
export HNU_CTRL_AUX_DIR=$D/ctrl_aux_v1 HNU_LATENT_SPLIT_JSON=$D/latent_split_v1.json
O=$H/runs/latent_$TAG/seed$S
mkdir -p $O
cd $H/code/stage4_latent
CUDA_VISIBLE_DEVICES=$G $PY motion_latent_z.py --mode train --datasets GapJumpVault-Large GapJumpVault-Small --allow-mixed-datasets \
  --json-root $D/annot_v1/LLM_annotation --npz-root $D/latent_npz_v1 --retargeted-json-root $D/annot_v1/Retargeted/Dynamics \
  --ablation-profile $P --output-dir $O/$P --seed $S --epochs $E \
  --lambda-skill-metric 0.10 --lambda-skill-atoms 0.08 --lambda-human-skill-atoms 0.0 --lambda-human-sem-atoms 0.10 \
  --text-encoder minilm --text-dim 384 --query-augmentation 0.5 --lambda-query-task 0.2 --query-task-stopgrad 1 \
  --latent-dim 32 --lambda-future 0.3 --lambda-human-ctrl 0.0 --split-mode file > $O/train_$P.log 2>&1
echo "latent $P seed $S: $([ -f $O/$P/train_latents.npz ] && echo ok || echo FAILED)  ($O/train_$P.log)"
