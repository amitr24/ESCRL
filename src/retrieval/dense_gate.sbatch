#!/bin/bash
#SBATCH -J bcp_gate_dense
#SBATCH -p p_nlp
#SBATCH --constraint=48GBgpu
#SBATCH --exclude=nlpgpu04
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=128G
#SBATCH -t 04:00:00
#SBATCH -o @ESCRL_ROOT@/logs/gate_dense_%j.out
# Verify the dense index (structure, norms, spot re-embedding), then gate (a) on bm25, dense and hybrid search.
set -eo pipefail
source @ESCRL_ROOT@/bcp.env
export HF_HUB_OFFLINE=1
cd "$P/code/retrieval"
python -I verify_emb.py --nshards 8 --respot 64
python -I test_blocking.py "$P/runs/blocking_all_${SLURM_JOB_ID}" --modes bm25,dense,hybrid
