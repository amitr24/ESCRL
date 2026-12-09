#!/bin/bash
#SBATCH -J train_eval
#SBATCH -p p_nlp
#SBATCH --constraint=48GBgpu
#SBATCH --exclude=nlpgpu04
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 06:00:00
#SBATCH --array=0-4
#SBATCH -o @ESCRL_ROOT@/logs/train_eval_%A_%a.out
# Evaluate each trained arm and the untrained backbone with the trained prompt (ib_flat) on shared_val, both datasets.
set -eo pipefail
umask 077
source @ESCRL_ROOT@/bcp.env
export HF_HUB_OFFLINE=1
SH=$P/runs/shared_v1; C=$P/ckpt/v1; E=$P/runs/train_eval_v1
ARMS=(sft sft_cont dpo dpo_real untrained)
A=${ARMS[$SLURM_ARRAY_TASK_ID]}
cd $P/code/bl1/baselines
for d in bcp musique; do
  if [ "$A" = untrained ]; then M="--model qwen_instruct"; else
    [ -f $C/$A/merged/config.json ] || { echo "no merged checkpoint for $A"; exit 1; }
    M="--model arm_$A --model-path $C/$A/merged"; fi
  python -I bl_run.py $SH/$d $E/$d $M --methods ib_flat --manifest $SH/$d/manifest.jsonl --split shared_val
done
