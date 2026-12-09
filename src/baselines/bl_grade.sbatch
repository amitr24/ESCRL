#!/bin/bash
#SBATCH -J bl_grade
#SBATCH -p p_nlp
#SBATCH --constraint=48GBgpu
#SBATCH --exclude=nlpgpu04
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -o @ESCRL_ROOT@/logs/bl_grade_%j.out
# Common semantic adjudication (gpt-oss-20b) then metrics; NQ set => also run the smoke gate.
set -eo pipefail
umask 077
source @ESCRL_ROOT@/bcp.env
export HF_HUB_OFFLINE=1
cd "$P/code/bl1/baselines"
python -I bl_grade.py "$CTX" "$OUT"
python -I bl_summarize.py "$OUT"
python -I bl_summarize.py "$OUT" --correct matcher > /dev/null
if [ -n "$NQ" ]; then python -I bl_check.py "$OUT" "$NQ" || true; fi
