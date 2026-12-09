#!/bin/bash
# SUFF-1 launcher (login node, under nohup). Smoke (2 questions per track/dataset, incl. credit), then the full
# development runs, credit analysis and grading; then the Track D RL pilot (smoke, 4 reward arms,
# untrained-policy evaluation, grading). Never touches BL-1 code, runs or checkpoints.
# Log: $P/logs/suff1_launch.log ; job IDs: $P/runs/suff1_jobs.txt
set -eo pipefail
umask 077
source @ESCRL_ROOT@/bcp.env
B=$P/code/suff1/suff
echo "== cluster"; sinfo -p p_nlp -o "%P %a %D %t %G" | head -20; squeue -u $USER | head -20
echo "== cached checkpoints"; ls $HF_HOME/hub 2>/dev/null | grep -i qwen2.5-7b-instruct || true
cd $B && python -I test_suff.py | tail -1
A=$B/suff_array.sbatch; G=$B/suff_grade.sbatch; R=$P/runs/suff1; SR=$P/runs/suff1_smoke
test ! -e $R || { echo "refusing: $R exists"; exit 1; }
SM=$(sbatch --parsable --array=0-5 -t 01:30:00 --export=ALL,ROOT=$SR,LIMIT=2,SMOKE=1 $A); echo "smoke array $SM"
AR=$(sbatch --parsable --array=0-7%4 -t 10:00:00 --dependency=afterok:$SM --export=ALL,ROOT=$R,LIMIT=0 $A); echo "main array $AR (0 A-bcp,1 A-mus,2 B-bcp,3 B-mus,4 C-bcp,5 C-mus,6 A-bcp-train,7 A-mus-train)"
J="smoke $SM | main $AR"
for k in 0 1; do
  D=$([ $k = 0 ] && echo bcp || echo musique)
  CR=$(sbatch --parsable --array=0 -t 06:00:00 --dependency=afterok:${AR}_$((4+k)) --export=ALL,ROOT=$R,MODE=credit,DS=$D,SPLIT=shared_val,LIMIT=0 $A); echo "credit $D $CR"
  GR=$(sbatch --parsable --dependency=afterany:${AR}_$k:${AR}_$((2+k)):${AR}_$((4+k)):$CR --export=ALL,DS=$D,OUT=$R/$D $G); echo "grade $D $GR"
  GT=$(sbatch --parsable -t 03:00:00 --dependency=afterany:${AR}_$((6+k)) --export=ALL,DS=$D,OUT=$R/${D}_train $G); echo "grade $D train $GT"
  J="$J | $D credit $CR grade $GR train-grade $GT"
done
# ---- Track D: RL pilot (2 GPUs per arm). Smoke: arms ll and phi, 2 iterations, 2 items x 2 rollouts, 2 eval questions.
DD=$B/suff_d.sbatch; RL=$P/runs/suff1_rl; RS=$P/runs/suff1_rl_smoke
test ! -e $RL || { echo "refusing: $RL exists"; exit 1; }
DS_=$(sbatch --parsable --array=1,3 -t 02:00:00 --export=ALL,ROOT=$RS,ITERS=2,BB=2,GG=2,LIMIT=2,ELIMIT=2 $DD); echo "D smoke $DS_"
DA=$(sbatch --parsable --array=0-3%2 --dependency=afterok:$DS_ --export=ALL,ROOT=$RL,ITERS=48,BB=8,GG=4,LIMIT=0,ELIMIT=0 $DD); echo "D arms $DA (0 term,1 ll,2 cov,3 phi)"
DI=$(sbatch --parsable --gres=gpu:1 -c 8 --mem=64G -t 06:00:00 --dependency=afterok:$DS_ --export=ALL,ROOT=$RL,ARM=init,ELIMIT=0 $DD); echo "D init eval $DI"
J="$J | D smoke $DS_ arms $DA init $DI"
for D in bcp musique; do
  DG=$(sbatch --parsable --dependency=afterany:$DA:$DI --export=ALL,DS=$D,OUT=$RL/$D,RLDIR=$RL $G); echo "D grade $D $DG"
  J="$J D-grade-$D $DG"
done
echo "$J" > $P/runs/suff1_jobs.txt; cat $P/runs/suff1_jobs.txt
echo SUFF1_SUBMITTED
