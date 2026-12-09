#!/bin/bash
#SBATCH -J train_arm
#SBATCH -p p_nlp
#SBATCH --constraint=48GBgpu
#SBATCH --exclude=nlpgpu04
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 20:00:00
#SBATCH --array=0-2
#SBATCH -o @ESCRL_ROOT@/logs/train_arm_%A_%a.out
# Matched second stages from the merged SFT model, same example ids, 1 epoch each:
#   0 SFT-continuation (lr 5e-6 = DPO lr)  1 DPO (all negatives)  2 DPO (real negatives only)
set -eo pipefail
umask 077
source @ESCRL_ROOT@/bcp.env
export HF_HUB_OFFLINE=1
SH=$P/runs/shared_v1; D=$SH/train_data_v1; C=$P/ckpt/v1
ARGS="--data $D --keep-ids $D/keep_ids.json --epochs 1 --init $C/sft/merged --save-merged"
PY="$P/venv_train/bin/python -I $P/code/bl1/train/train_lora.py"
case $SLURM_ARRAY_TASK_ID in
  0) $PY --mode sft --stem sft_cont --lr 5e-6 --out $C/sft_cont $ARGS ;;
  1) $PY --mode dpo --stem dpo --out $C/dpo $ARGS ;;
  2) $PY --mode dpo --stem dpo_real --out $C/dpo_real $ARGS ;;
esac
