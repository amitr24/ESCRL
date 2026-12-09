#!/bin/bash
#SBATCH -J bl_run
#SBATCH -p p_nlp
#SBATCH --constraint=48GBgpu
#SBATCH --exclude=nlpgpu04
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH --array=0-7%3
#SBATCH -o @ESCRL_ROOT@/logs/bl_run_%A_%a.out
# One released checkpoint or matched control per array task, all of its methods, one GPU.
# CTX, OUT, LIMIT (0 = all), optional GATE (smoke dir whose SMOKE_PASS_MODELS must list this model),
# MANIFEST + SPLIT (restrict to one split), METHODS and TAG come from --export.
set -eo pipefail
umask 077
source @ESCRL_ROOT@/bcp.env
export HF_HUB_OFFLINE=1
MODELS=(qwen_instruct trustalign_qwen arena_qwen searchr1 qwen_base awa_rl trustalign_llama llama3_instruct)
M=${MODELS[$SLURM_ARRAY_TASK_ID]}
if [ -n "$ONLY" ] && ! echo " $ONLY " | grep -q " $M "; then echo "skip $M (not in ONLY)"; exit 0; fi
if [ -n "$GATE" ] && ! grep -qx "$M" "$GATE/SMOKE_PASS_MODELS" 2>/dev/null; then echo "smoke gate: $M did not pass"; exit 0; fi
echo "model $M ctx $CTX out $OUT limit ${LIMIT:-0} node $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
sleep $(( (SLURM_ARRAY_TASK_ID % 3) * 30 ))
cd "$P/code/bl1/baselines"
python -I bl_run.py "$CTX" "$OUT" --model "$M" --limit "${LIMIT:-0}" ${MANIFEST:+--manifest $MANIFEST --split $SPLIT} ${METHODS:+--methods $METHODS} ${TAG:+--tag $TAG}
