#!/bin/bash
#SBATCH -J train_smoke
#SBATCH -p p_nlp
#SBATCH --constraint=48GBgpu
#SBATCH --exclude=nlpgpu04
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 04:00:00
#SBATCH -o @ESCRL_ROOT@/logs/train_smoke_%j.out
# Matched-arm plumbing + memory/throughput smoke (10 optimizer steps per arm). Full training is NOT launched here:
# it waits for the blinded audit and label corrections (CHATGPT-20261206-BL1-REVIEW, AMIT's decision).
set -eo pipefail
umask 077
source @ESCRL_ROOT@/bcp.env
export HF_HUB_OFFLINE=1
SH=$P/runs/shared_v1; B=$P/code/bl1; PY=$P/venv_train/bin/python; D=$SH/train_data_v1; C=$P/ckpt/smoke
python -I $B/train/make_train_data.py "$SH" "$D"
$PY -I $B/train/train_lora.py --mode lengths --data "$D" --out "$D"
mkdir -p "$C"
S="--data $D --keep-ids $D/keep_ids.json --max-steps 10 --grad-accum 4 --limit 400"
$PY -I $B/train/train_lora.py --mode sft --stem sft --out $C/sft --save-merged $S
$PY -I $B/train/train_lora.py --mode sft --stem sft_cont --init $C/sft/merged --lr 5e-6 --out $C/sft_cont $S
$PY -I $B/train/train_lora.py --mode dpo --stem dpo --init $C/sft/merged --out $C/dpo $S
$PY -I $B/train/train_lora.py --mode dpo --stem dpo_real --init $C/sft/merged --out $C/dpo_real $S
echo TRAIN_SMOKE_DONE
