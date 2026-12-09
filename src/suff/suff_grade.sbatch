#!/bin/bash
#SBATCH -J suff_grade
#SBATCH -p p_nlp
#SBATCH --constraint=48GBgpu
#SBATCH --exclude=nlpgpu04
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 06:00:00
#SBATCH -o @ESCRL_ROOT@/logs/suff_grade_%j.out
# gpt-oss adjudication of Track B/C outputs (if any), probe support screen (if Track A ran), then SUFF-1 tables.
set -eo pipefail
umask 077
source @ESCRL_ROOT@/bcp.env
export HF_HUB_OFFLINE=1
CTX=$P/runs/shared_v1/$DS
cd "$P/code/suff1/suff"
if ls "$OUT"/outputs.private.*.jsonl >/dev/null 2>&1; then
  python -I ../baselines/bl_grade.py "$CTX" "$OUT"
  python -I ../baselines/bl_summarize.py "$OUT" > /dev/null
fi
if [ -f "$OUT/trackA_scores.jsonl" ]; then python -I suff_label.py "$CTX" "$OUT"; fi
python -I suff_analyze.py "$CTX" "$OUT" --name "$DS $(basename $OUT)" ${RLDIR:+--rl-dir $RLDIR}
echo SUFF_GRADE_DONE
