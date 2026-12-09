#!/bin/bash
#SBATCH -J bcp_index_cpu
#SBATCH -p p_nlp
#SBATCH -c 32
#SBATCH --mem=160G
#SBATCH -t 12:00:00
#SBATCH -o @ESCRL_ROOT@/logs/index_cpu_%j.out
# Chunking, BM25, unit tests, then gate (a) on the non-dense paths. No GPU.
set -eo pipefail
source @ESCRL_ROOT@/bcp.env
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
cd "$P/code/retrieval"
hostname; date
python -I test_unit.py | tail -3
python -I chunk_corpus.py --workers 32
python -I build_bm25.py --workers 32
python -I test_blocking.py "$P/runs/blocking_bm25_${SLURM_JOB_ID}" --no-dense || echo "GATE_A_NODENSE_FAIL"
date
