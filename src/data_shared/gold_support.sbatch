#!/bin/bash
#SBATCH -J gold_support
#SBATCH -p p_nlp
#SBATCH --constraint=48GBgpu
#SBATCH --exclude=nlpgpu04
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 04:00:00
#SBATCH -o @ESCRL_ROOT@/logs/gold_support_%j.out
# Automatic label screen: judge whether the reference is supported by every context of one shared dataset (DIR).
set -eo pipefail
umask 077
source @ESCRL_ROOT@/bcp.env
export HF_HUB_OFFLINE=1
cd "$P/code/bl1/data_shared"
python -I gold_support.py "$DIR"
