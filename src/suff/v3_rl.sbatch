#!/bin/bash
#SBATCH -J d_v3_rl
#SBATCH -p p_nlp
#SBATCH --constraint=48GBgpu
#SBATCH --gres=gpu:2
#SBATCH -c 16
#SBATCH --mem=128G
#SBATCH -t 36:00:00
#SBATCH -o @ESCRL_ROOT@/logs/d_v3_rl_%A_%a.out
# Track D v3 reward follow-up cell <reward>_<arm>_s<replicate>: base init (zero LoRA), term arm, 48 iterations, B 8,
# G 4, same tool / limits / optimizer / question pool as v2 and the 2x2; --seed-offset shifts rollout sampling seeds.
# Cells: 0 v3_term_s0, 1 v3_term_s1, 2 v3_term_s2, 3 v2_term_s1 (third v2 replicate; v2 term and 2x2 base_term are
# the other two). GPU 0: vLLM rollouts + frozen evaluator; GPU 1: LoRA trainer. Then greedy shared_val evaluation
# with the frozen support audit. --export: ROOT, ITERS, BB, GG, LIMIT, ELIMIT [, CODE, CELL_LIST (colon-separated)].
set -eo pipefail
umask 077
source @ESCRL_ROOT@/bcp.env
export HF_HUB_OFFLINE=1
cd "${CODE:-$P/code/suff1_v3}/suff"
IFS=: read -ra CELLS <<< "${CELL_LIST:-v3_term_s0:v3_term_s1:v3_term_s2:v2_term_s1}"
CELL=${CELL:-${CELLS[$SLURM_ARRAY_TASK_ID]}}
REW=${CELL%%_*}; REST=${CELL#*_}; ARM=${REST%%_s*}; SO=${CELL##*_s}; W=$ROOT/train_$CELL
echo "v3 cell $CELL (reward $REW, arm $ARM, seed offset $SO) work $W node $(hostname) gpus $CUDA_VISIBLE_DEVICES"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -I track_d.py train "$ARM" "$W" --iters "${ITERS:-48}" --B "${BB:-8}" --G "${GG:-4}" --reward "$REW" \
  --seed-offset "$SO" --trainer-py "$P/venv_train/bin/python" --limit "${LIMIT:-0}"
tail -3 "$W/trainer_stdout.log" || true
python -I track_d.py eval "$ARM" "$W" "$ROOT" --limit "${ELIMIT:-0}" --tag "$CELL" --judge
echo D_V3_RL_DONE
