#!/bin/bash
#SBATCH -J bcp_embed_probe
#SBATCH -p p_nlp
#SBATCH --constraint=48GBgpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 02:00:00
#SBATCH -o @ESCRL_ROOT@/logs/embed_probe_%j.out
# Embedding throughput probe: 8000 random chunks; writes index/chunks_v1/embed_probe.json.
set -eo pipefail
source @ESCRL_ROOT@/bcp.env
export HF_HUB_OFFLINE=1
cd "$P/code/retrieval"
hostname; nvidia-smi --query-gpu=name,memory.total --format=csv
python -I embed_chunks.py --probe 8000
