#!/bin/bash
#SBATCH -J cf1_build
#SBATCH -p p_nlp
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 01:00:00
#SBATCH -o @ESCRL_ROOT@/logs/cf2_build_%j.out
# CF-1 stage A (CPU): fixed replay contexts for the design/audit questions. OUT and LIMIT come from --export.
set -eo pipefail
source @ESCRL_ROOT@/bcp.env
export HF_HUB_OFFLINE=1
cd "$P/code/cf2"
python -I build_cf_contexts.py "$OUT" ${LIMIT:+--limit $LIMIT} ${ALLOC:+--alloc $ALLOC --key $KEY}
