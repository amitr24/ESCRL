#!/bin/bash
#SBATCH -J suff_d
#SBATCH -p p_nlp
#SBATCH --constraint=48GBgpu
#SBATCH --exclude=nlpgpu04
#SBATCH --gres=gpu:2
#SBATCH -c 16
#SBATCH --mem=128G
#SBATCH -t 36:00:00
#SBATCH -o @ESCRL_ROOT@/logs/suff_d_%A_%a.out
# Track D RL pilot: one reward arm per task (0 term, 1 ll, 2 cov, 3 phi), or ARM=init (evaluation of the untrained
# policy only). GPU 0: vLLM rollouts + frozen evaluator; GPU 1: LoRA trainer (venv_train). Then greedy evaluation on
# shared_val. ROOT, ITERS, BB, GG, LIMIT (train questions per dataset), ELIMIT (eval questions) come from --export.
set -eo pipefail
umask 077
source @ESCRL_ROOT@/bcp.env
export HF_HUB_OFFLINE=1
ARMS=(term ll cov phi)
ARM=${ARM:-${ARMS[$SLURM_ARRAY_TASK_ID]}}
W=$ROOT/train_$ARM
echo "track D arm $ARM work $W node $(hostname) gpus $CUDA_VISIBLE_DEVICES"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cd "$P/code/suff1/suff"
if [ "$ARM" != init ]; then
  python -I track_d.py train "$ARM" "$W" --iters "${ITERS:-48}" --B "${BB:-8}" --G "${GG:-4}" \
    --trainer-py "$P/venv_train/bin/python" --limit "${LIMIT:-0}" --reward "${REWARD:-v1}"
  tail -3 "$W/trainer_stdout.log" || true
fi
python -I track_d.py eval "$ARM" "$W" "$ROOT" --limit "${ELIMIT:-0}"
echo SUFF_D_DONE
