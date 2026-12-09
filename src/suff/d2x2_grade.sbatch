#!/bin/bash
#SBATCH -J d2x2_grade
#SBATCH -p p_nlp
#SBATCH --constraint=48GBgpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 06:00:00
#SBATCH -o @ESCRL_ROOT@/logs/d2x2_grade_%j.out
# Track D 2x2: gpt-oss adjudication of this root's outputs, then the 2x2 tables (with the matched v2 runs if graded).
# --export: ROOT, DS, V2 (v2 root, optional).
set -eo pipefail
umask 077
source @ESCRL_ROOT@/bcp.env
export HF_HUB_OFFLINE=1
cd "$P/code/suff1_2x2/suff"
CTX=$P/runs/shared_v1/$DS; OUT=$ROOT/$DS
python -I ../baselines/bl_grade.py "$CTX" "$OUT"
RUNS=("$OUT"); RLD=("$ROOT")
if [ -n "$V2" ] && [ -f "$V2/$DS/grades.jsonl" ]; then RUNS+=("$V2/$DS"); RLD+=("$V2"); fi
python -I d2x2_analyze.py table "$CTX" "$OUT" --runs "${RUNS[@]}" --rl-dirs "${RLD[@]}" --name "$DS"
touch "$ROOT/D2X2_DONE_$DS"
echo D2X2_GRADE_DONE
