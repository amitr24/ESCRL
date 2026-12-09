#!/bin/bash
#SBATCH -J bcp_embed
#SBATCH -p p_nlp
#SBATCH --constraint=48GBgpu
#SBATCH --exclude=nlpgpu04
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 08:00:00
#SBATCH --array=0-7
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH -o @ESCRL_ROOT@/logs/embed_%A_%a.out
# Chunk embedding, 8 contiguous shards, resumable per 16k-passage block. A finished shard exits at once.
# Retries in-job after a crash (job 183286 had two mid-run segfaults); nlpgpu04 excluded after its NODE_FAIL.
set -o pipefail
source @ESCRL_ROOT@/bcp.env
export HF_HUB_OFFLINE=1
cd "$P/code/retrieval"
sleep $((SLURM_ARRAY_TASK_ID * 45))   # stagger model loads off NFS
echo "=== $(date -Is) attempt on $(hostname): $(nvidia-smi --query-gpu=name --format=csv,noheader)"
for try in 1 2 3 4 5; do
  python -I embed_chunks.py --shard "$SLURM_ARRAY_TASK_ID" --nshards 8 && exit 0
  echo "=== $(date -Is) embed_chunks exited with $?, retry $try of 5"
  sleep 30
done
exit 1
