#!/bin/bash
#SBATCH -J ds_build
#SBATCH -p p_nlp
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 03:00:00
#SBATCH -o @ESCRL_ROOT@/logs/ds_build_%j.out
# Shared dataset v1 (CPU): MuSiQue-Full TRAIN pairs + overlap audit, BCP h1_train_reserved families, audit packets.
set -eo pipefail
umask 077
source @ESCRL_ROOT@/bcp.env
export HF_HUB_OFFLINE=1
SH=$P/runs/shared_v1
mkdir "$SH"   # refuses to run over an existing build
REV=a7d9f9adf6191604fc67cde318ee1a86fcf7babc
hf_path() { python -I -c "from huggingface_hub import hf_hub_download as h; print(h('voidful/MuSiQue','$1',repo_type='dataset',revision='$REV',local_files_only=True))"; }
MQ=$(hf_path musique_full_v1.0_train.jsonl); MD=$(hf_path musique_full_v1.0_dev.jsonl)
B=$P/code/bl1
python -I $B/data_shared/build_musique_shared.py "$MQ" "$MD" $B/manifests/musique_fresh_v2.jsonl "$SH/musique" --n 700
cd "$P/code/cf2"
python -I build_cf_contexts.py "$SH/bcp" --alloc $B/data_shared/shared_bcp_v1.json --key questions > "$SH/bcp_build.log"
tail -2 "$SH/bcp_build.log"
python -I $B/data_shared/bcp_manifest.py $B/data_shared/shared_bcp_v1.json "$SH/bcp"
python -I $B/data_shared/audit_packet.py "$SH/audit" "$SH/bcp=bcp" "$SH/musique=musique" --per 15 --dup 30
echo DS_DONE
