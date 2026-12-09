#!/bin/bash
# Runs on the login node under nohup: pinned downloads, training venv, then the Slurm chain.
# Log: $P/logs/bl1_launch.log ; job IDs: $P/runs/bl1_jobs.txt
set -eo pipefail
umask 077
source @ESCRL_ROOT@/bcp.env
B=$P/code/bl1
dl() { echo "download $1 @$2"; hf download "$1" --revision "$2" > /dev/null; }
echo "download voidful/MuSiQue (2 files)"; hf download voidful/MuSiQue musique_full_v1.0_train.jsonl musique_full_v1.0_dev.jsonl --repo-type dataset --revision a7d9f9adf6191604fc67cde318ee1a86fcf7babc > /dev/null
DS=$(sbatch --parsable $B/data_shared/ds_build.sbatch); echo "ds_build $DS"
dl Qwen/Qwen2.5-7B-Instruct a09a35458c702b33eeacc393d103063234e8bc28
dl declare-lab/trustalign_qwen2.5_7b 46f3a92abb10894f769ee4ce6b50b49118c6a5fa
dl ren258/ARENA-Qwen-7B 39e14783e6339c0f62167a425fbd55f7681bf64b
dl PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-7b-em-ppo 713cbe32f48a45a855da9cd09a0d980c2e3166e6
dl Qwen/Qwen2.5-7B d149729398750b98c0af14eb82c78cfe92750796
dl zfj1998/AWA-RL 1c6f6e52706a024ad522667760855d0c7b40675d
dl declare-lab/trustalign_llama3_8b 44cdf0daafc255499efa337b7fb16d1662a8b243
dl meta-llama/Meta-Llama-3-8B-Instruct 8afb486c1db24fe5011ec46dfbe5b5dccdb575c2 || echo "LLAMA3_GATED_NOT_DOWNLOADED (accept the license on HF and log in on the cluster; the llama tasks will fail the gate)"
echo "downloads done"; df -h "$P" | tail -1
CTX=$P/runs/cf1_ext; SMK=$P/runs/bl_smoke1; PIL=$P/runs/bl_pilot1; SH=$P/runs/shared_v1
A=$B/baselines/bl_array.sbatch; G=$B/baselines/bl_grade.sbatch
SA=$(sbatch --parsable -t 01:30:00 --export=ALL,CTX=$CTX,OUT=$SMK,LIMIT=8 $A); echo "smoke array $SA"
SG=$(sbatch --parsable -t 01:30:00 --dependency=afterany:$SA --export=ALL,CTX=$CTX,OUT=$SMK,NQ=8 $G); echo "smoke grade+gate $SG"
PA=$(sbatch --parsable -t 08:00:00 --dependency=afterok:$SG --export=ALL,CTX=$CTX,OUT=$PIL,LIMIT=0,GATE=$SMK $A); echo "pilot array $PA"
PG=$(sbatch --parsable -t 08:00:00 --dependency=afterany:$PA --export=ALL,CTX=$CTX,OUT=$PIL $G); echo "pilot grade $PG"
VJ=""
for d in bcp musique; do
  V=$(sbatch --parsable -t 08:00:00 --dependency=afterok:$DS:$SG --export=ALL,CTX=$SH/$d,OUT=$P/runs/bl_val_$d,LIMIT=0,GATE=$SMK,MANIFEST=$SH/$d/manifest.jsonl,SPLIT=shared_val $A); echo "val $d array $V"
  VG=$(sbatch --parsable -t 08:00:00 --dependency=afterany:$V --export=ALL,CTX=$SH/$d,OUT=$P/runs/bl_val_$d $G); echo "val $d grade $VG"
  H=$(sbatch --parsable --array=0 -t 06:00:00 --dependency=afterok:$DS --export=ALL,CTX=$SH/$d,OUT=$SH/harvest_$d,LIMIT=0,METHODS=ib_flat,TAG=_harvest $A); echo "harvest $d $H"
  HG=$(sbatch --parsable -t 08:00:00 --dependency=afterok:$H --export=ALL,CTX=$SH/$d,OUT=$SH/harvest_$d $G); echo "harvest $d grade $HG"
  GS=$(sbatch --parsable --dependency=afterok:$DS --export=ALL,DIR=$SH/$d $B/data_shared/gold_support.sbatch); echo "gold support $d $GS"
  VJ="$VJ $V $VG $H $HG $GS"; HGS="${HGS:+$HGS:}$HG:$GS"
done
echo "training venv"; TV=$(python -c "import torch;print(torch.__version__.split('+')[0])"); PV=$(python -c "import sys;print('%d.%d'%sys.version_info[:2])")
[ -x $P/venv_train/bin/python ] || uv venv -q --python "$PV" $P/venv_train
uv pip install -q --python $P/venv_train/bin/python "torch==$TV" transformers==5.20.2 trl==1.14.2 peft==0.21.3 accelerate==1.15.0 datasets
$P/venv_train/bin/python -c "import torch,transformers,trl,peft;print('train venv',torch.__version__,transformers.__version__,trl.__version__,peft.__version__)"
TS=$(sbatch --parsable --dependency=afterok:$HGS $B/train/train_smoke.sbatch); echo "train smoke $TS"
# AMIT 2026-12-06: full training without the human audit (labels: construction + automatic gold-support screen)
TF=$(sbatch --parsable --dependency=afterok:$TS $B/train/train_full_sft.sbatch); echo "train full SFT $TF"
TA=$(sbatch --parsable --dependency=afterok:$TF $B/train/train_full_arm.sbatch); echo "train arms (cont/dpo/dpo_real) $TA"
TE=$(sbatch --parsable --dependency=afterany:$TA $B/train/train_eval.sbatch); echo "train eval $TE"
TG=""
for d in bcp musique; do
  X=$(sbatch --parsable -t 06:00:00 --dependency=afterany:$TE --export=ALL,CTX=$SH/$d,OUT=$P/runs/train_eval_v1/$d $G); TG="$TG $X"; echo "train eval grade $d $X"
done
echo "$DS | smoke $SA $SG | pilot $PA $PG | val/harvest/gold$VJ | train_smoke $TS | train $TF $TA | eval $TE$TG" > $P/runs/bl1_jobs.txt
cat $P/runs/bl1_jobs.txt
echo LAUNCH_DONE
