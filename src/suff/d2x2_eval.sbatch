#!/bin/bash
#SBATCH -J d2x2_eval
#SBATCH -p p_nlp
#SBATCH --constraint=48GBgpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 06:00:00
#SBATCH -o @ESCRL_ROOT@/logs/d2x2_eval_%A_%a.out
# Track D 2x2 pre-RL checkpoints (greedy shared_val, frozen support audit): 0 base_init (no adapter),
# 1 reader_sft_init (BL-1 reader SFT adapter, audit only: not agent-compatible), 2 sft_init (agent SFT adapter).
# --export: ROOT, ELIMIT.
set -eo pipefail
umask 077
source @ESCRL_ROOT@/bcp.env
export HF_HUB_OFFLINE=1
cd "$P/code/suff1_2x2/suff"
PRE=(base_init reader_sft_init sft_init)
TAG=${PRE[$SLURM_ARRAY_TASK_ID]}; AD=()
case $TAG in
  sft_init) AD=(--adapter "$ROOT/agent_sft/adapter") ;;
  reader_sft_init)
    RS=$P/ckpt/v1/sft/adapter
    [ -f "$RS/adapter_model.safetensors" ] || { echo "no BL-1 reader SFT adapter; skipped"; exit 0; }
    AD=(--adapter "$RS") ;;
esac
python -I track_d.py eval init "$ROOT/pre_$TAG" "$ROOT" --limit "${ELIMIT:-0}" --tag "$TAG" --judge "${AD[@]}"
echo D2X2_EVAL_DONE
