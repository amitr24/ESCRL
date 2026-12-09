#!/bin/bash
#SBATCH -J suff
#SBATCH -p p_nlp
#SBATCH --constraint=48GBgpu
#SBATCH --exclude=nlpgpu04
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -o @ESCRL_ROOT@/logs/suff_%A_%a.out
# SUFF-1 (exploratory, development-only). Task -> (mode, dataset, split); MODE/DS/SPLIT from --export override.
# ROOT (output root), LIMIT (0 = all), SMOKE=1 (also run credit after c) come from --export.
set -eo pipefail
umask 077
source @ESCRL_ROOT@/bcp.env
export HF_HUB_OFFLINE=1
T=$SLURM_ARRAY_TASK_ID
MODES=(a a b b c c a a); DSS=(bcp musique bcp musique bcp musique bcp musique)
SPLITS=(shared_val shared_val shared_val shared_val shared_val shared_val shared_train shared_train)
M=${MODE:-${MODES[$T]}}; D=${DS:-${DSS[$T]}}; S=${SPLIT:-${SPLITS[$T]}}
OUT=$ROOT/$D; [ "$S" = shared_train ] && OUT=$ROOT/${D}_train
CTX=$P/runs/shared_v1/$D
echo "suff mode $M ds $D split $S out $OUT limit ${LIMIT:-0} node $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cd "$P/code/suff1/suff"
python -I suff_run.py "$M" "$CTX" "$OUT" --split "$S" --limit "${LIMIT:-0}"
if [ "$M" = c ] && [ -n "$SMOKE" ]; then python -I suff_run.py credit "$CTX" "$OUT" --split "$S" --limit "${LIMIT:-0}"; fi
echo SUFF_TASK_DONE
