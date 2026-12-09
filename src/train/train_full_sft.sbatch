#!/bin/bash
#SBATCH -J train_sft
#SBATCH -p p_nlp
#SBATCH --constraint=48GBgpu
#SBATCH --exclude=nlpgpu04
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 16:00:00
#SBATCH -o @ESCRL_ROOT@/logs/train_sft_%j.out
# Full SFT arm (1 epoch) on shared_train, merged for evaluation and as the start/reference of the other arms.
# AMIT's decision 2026-12-06: trained on unaudited construction labels (automatic gold-support screen only).
set -eo pipefail
umask 077
source @ESCRL_ROOT@/bcp.env
export HF_HUB_OFFLINE=1
SH=$P/runs/shared_v1; D=$SH/train_data_v1; C=$P/ckpt/v1; mkdir -p $C
$P/venv_train/bin/python -I $P/code/bl1/train/train_lora.py --mode sft --stem sft --data $D --keep-ids $D/keep_ids.json --epochs 1 --out $C/sft --save-merged
