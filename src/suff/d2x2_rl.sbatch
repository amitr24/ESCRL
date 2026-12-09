#!/bin/bash
#SBATCH -J d2x2_rl
#SBATCH -p p_nlp
#SBATCH --constraint=48GBgpu
#SBATCH --gres=gpu:2
#SBATCH -c 16
#SBATCH --mem=128G
#SBATCH -t 36:00:00
#SBATCH -o @ESCRL_ROOT@/logs/d2x2_rl_%A_%a.out
# Track D 2x2 RL cell: <init>_<arm>, init in {base, sft}, arm in {term, j} (+ optional ll, phi with SFT init).
# Unchanged v2 terminal reward; identical tool, seeds, limits, optimizer, B/G/iterations across cells. GPU 0: vLLM
# rollouts + frozen evaluator; GPU 1: LoRA trainer. Then greedy shared_val evaluation with the frozen support audit.
# --export: ROOT, ITERS, BB, GG, LIMIT, ELIMIT.
set -eo pipefail
umask 077
source @ESCRL_ROOT@/bcp.env
export HF_HUB_OFFLINE=1
cd "$P/code/suff1_2x2/suff"
CELLS=(base_term base_j sft_term sft_j sft_ll sft_phi)
CELL=${CELL:-${CELLS[$SLURM_ARRAY_TASK_ID]}}
INIT=${CELL%%_*}; ARM=${CELL#*_}; W=$ROOT/train_$CELL; IA=()
if [ "$INIT" = sft ]; then
  test -f "$ROOT/agent_sft/adapter/adapter_model.safetensors"
  IA=(--init-adapter "$ROOT/agent_sft/adapter")
fi
echo "2x2 cell $CELL (init $INIT, arm $ARM) work $W node $(hostname) gpus $CUDA_VISIBLE_DEVICES"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -I track_d.py train "$ARM" "$W" --iters "${ITERS:-48}" --B "${BB:-8}" --G "${GG:-4}" --reward v2   --trainer-py "$P/venv_train/bin/python" --limit "${LIMIT:-0}" "${IA[@]}"
tail -3 "$W/trainer_stdout.log" || true
python -I track_d.py eval "$ARM" "$W" "$ROOT" --limit "${ELIMIT:-0}" --tag "$CELL" --judge
echo D2X2_RL_DONE
