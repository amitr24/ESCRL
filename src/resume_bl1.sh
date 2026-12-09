#!/bin/bash
# Resume BL-1 after the 2026-12-06 smoke: downloads and ds_build (183755) are done. New smoke/pilot dirs keep the
# first attempt (bl_smoke1, bl_pilot1) untouched. Dependencies only on jobs submitted here (no purged-job errors).
# Log: $P/logs/bl1_resume.log ; job IDs: $P/runs/bl1_jobs_resume.txt
set -eo pipefail
umask 077
source @ESCRL_ROOT@/bcp.env
B=$P/code/bl1
for r in shared_v1/bcp shared_v1/musique; do echo "== $r"; cat $P/runs/$r/report.json | python -c "import json,sys;d=json.load(sys.stdin);print({k:v for k,v in d.items() if not isinstance(v,(dict,list)) or k in ('split','split_eligible_all_four','exclusions','overlap_audit_eval_vs_train')})"; done
echo "training venv"; TV=$(python -c "import torch;print(torch.__version__.split('+')[0])"); PV=$(python -c "import sys;print('%d.%d'%sys.version_info[:2])")
[ -x $P/venv_train/bin/python ] || uv venv -q --python "$PV" $P/venv_train
uv pip install -q --python $P/venv_train/bin/python "torch==$TV" transformers==5.20.2 trl==1.14.2 peft==0.21.3 accelerate==1.15.0 datasets
$P/venv_train/bin/python -c "import torch,transformers,trl,peft;print('train venv',torch.__version__,transformers.__version__,trl.__version__,peft.__version__)"
CTX=$P/runs/cf1_ext; SMK=$P/runs/bl_smoke2; PIL=$P/runs/bl_pilot2; SH=$P/runs/shared_v1
A=$B/baselines/bl_array.sbatch; G=$B/baselines/bl_grade.sbatch
SA=$(sbatch --parsable -t 01:30:00 --export=ALL,CTX=$CTX,OUT=$SMK,LIMIT=8 $A); echo "smoke array $SA"
SG=$(sbatch --parsable -t 01:30:00 --dependency=afterany:$SA --export=ALL,CTX=$CTX,OUT=$SMK,NQ=8 $G); echo "smoke grade+gate $SG"
PA=$(sbatch --parsable -t 08:00:00 --dependency=afterok:$SG --export=ALL,CTX=$CTX,OUT=$PIL,LIMIT=0,GATE=$SMK $A); echo "pilot array $PA"
PG=$(sbatch --parsable -t 08:00:00 --dependency=afterany:$PA --export=ALL,CTX=$CTX,OUT=$PIL $G); echo "pilot grade $PG"
VJ=""; HGS=""
for d in bcp musique; do
  V=$(sbatch --parsable -t 08:00:00 --dependency=afterok:$SG --export=ALL,CTX=$SH/$d,OUT=$P/runs/bl_val_$d,LIMIT=0,GATE=$SMK,MANIFEST=$SH/$d/manifest.jsonl,SPLIT=shared_val $A); echo "val $d array $V"
  VG=$(sbatch --parsable -t 08:00:00 --dependency=afterany:$V --export=ALL,CTX=$SH/$d,OUT=$P/runs/bl_val_$d $G); echo "val $d grade $VG"
  H=$(sbatch --parsable --array=0 -t 06:00:00 --export=ALL,CTX=$SH/$d,OUT=$SH/harvest_$d,LIMIT=0,METHODS=ib_flat,TAG=_harvest $A); echo "harvest $d $H"
  HG=$(sbatch --parsable -t 08:00:00 --dependency=afterok:$H --export=ALL,CTX=$SH/$d,OUT=$SH/harvest_$d $G); echo "harvest $d grade $HG"
  GS=$(sbatch --parsable --export=ALL,DIR=$SH/$d $B/data_shared/gold_support.sbatch); echo "gold support $d $GS"
  VJ="$VJ $V $VG $H $HG $GS"; HGS="${HGS:+$HGS:}$HG:$GS"
done
TS=$(sbatch --parsable --dependency=afterok:$HGS $B/train/train_smoke.sbatch); echo "train smoke $TS"
# AMIT 2026-12-06: full training without the human audit (labels: construction + automatic gold-support screen)
TF=$(sbatch --parsable --dependency=afterok:$TS $B/train/train_full_sft.sbatch); echo "train full SFT $TF"
TA=$(sbatch --parsable --dependency=afterok:$TF $B/train/train_full_arm.sbatch); echo "train arms (cont/dpo/dpo_real) $TA"
TE=$(sbatch --parsable --dependency=afterany:$TA $B/train/train_eval.sbatch); echo "train eval $TE"
TG=""
for d in bcp musique; do
  X=$(sbatch --parsable -t 06:00:00 --dependency=afterany:$TE --export=ALL,CTX=$SH/$d,OUT=$P/runs/train_eval_v1/$d $G); TG="$TG $X"; echo "train eval grade $d $X"
done
echo "smoke $SA $SG | pilot $PA $PG | val/harvest/gold$VJ | train_smoke $TS | train $TF $TA | eval $TE$TG" > $P/runs/bl1_jobs_resume.txt
cat $P/runs/bl1_jobs_resume.txt
echo RESUME_SUBMITTED
