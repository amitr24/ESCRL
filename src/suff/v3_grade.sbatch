#!/bin/bash
#SBATCH -J d_v3_grade
#SBATCH -p p_nlp
#SBATCH --constraint=48GBgpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 06:00:00
#SBATCH -o @ESCRL_ROOT@/logs/d_v3_grade_%j.out
# Track D v3: gpt-oss adjudication of this root's outputs, then tables with the 2x2 and v2 runs (replicate pools,
# run-order test) and, for bcp only, the off-policy re-scoring of every logged rollout. --export: ROOT, DS, X2, V2
# [, V3 (v3 root, for v4), CODE, RV].
set -eo pipefail
umask 077
source @ESCRL_ROOT@/bcp.env
export HF_HUB_OFFLINE=1
cd "${CODE:-$P/code/suff1_v3}/suff"
CTX=$P/runs/shared_v1/$DS; OUT=$ROOT/$DS
python -I ../baselines/bl_grade.py "$CTX" "$OUT"
RUNS=("$OUT"); RLD=("$ROOT")
for R in "$X2" "$V2" "$V3"; do
  if [ -n "$R" ] && [ -f "$R/$DS/grades.jsonl" ]; then RUNS+=("$R/$DS"); RLD+=("$R"); fi
done
python -I d2x2_analyze.py table "$CTX" "$OUT" --runs "${RUNS[@]}" --rl-dirs "${RLD[@]}" --name "$DS" \
  --title "Track D ${RV:-v3} reward follow-up"
if [ "$DS" = bcp ]; then python -I v3_rescore.py "$ROOT" ${V3:+"$V3"} ${X2:+"$X2"} --out "$ROOT/v3_rescore.json" > "$ROOT/v3_rescore.md"; fi
touch "$ROOT/D_V3_DONE_$DS"
echo D_V3_GRADE_DONE
