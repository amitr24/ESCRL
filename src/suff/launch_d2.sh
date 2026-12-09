#!/bin/bash
# Track D v2 (POST HOC reward, fixed after the v1 always-abstain collapse; see track_d.terminal_reward). Same arms,
# shaping, hyperparameters, seeds and data as v1; only the terminal reward differs. v1 outputs are kept untouched.
# Log: $P/logs/suff1_d2_launch.log ; job IDs: $P/runs/suff1_rl_v2_jobs.txt
set -eo pipefail
umask 077
source @ESCRL_ROOT@/bcp.env
B=$P/code/suff1/suff
cd $B && python -I test_suff.py | tail -1
DD=$B/suff_d.sbatch; G=$B/suff_grade.sbatch; RL=$P/runs/suff1_rl_v2; RS=$P/runs/suff1_rl_v2_smoke
test ! -e $RL || { echo "refusing: $RL exists"; exit 1; }
echo "== cluster"; sinfo -p p_nlp -o "%P %a %D %t %G" | head; squeue -u $USER | head
SM=$(sbatch --parsable --array=3 -t 01:00:00 --export=ALL,ROOT=$RS,REWARD=v2,ITERS=2,BB=2,GG=2,LIMIT=2,ELIMIT=2 $DD); echo "D2 smoke $SM"
DA=$(sbatch --parsable --array=0-3%4 --dependency=afterok:$SM --export=ALL,ROOT=$RL,REWARD=v2,ITERS=48,BB=8,GG=4,LIMIT=0,ELIMIT=0 $DD); echo "D2 arms $DA (0 term,1 ll,2 cov,3 phi)"
DI=$(sbatch --parsable --gres=gpu:1 -c 8 --mem=64G -t 06:00:00 --dependency=afterok:$SM --export=ALL,ROOT=$RL,ARM=init,ELIMIT=0 $DD); echo "D2 init eval $DI"
J="D2 smoke $SM arms $DA init $DI"
for D in bcp musique; do
  DG=$(sbatch --parsable --dependency=afterany:$DA:$DI --export=ALL,DS=$D,OUT=$RL/$D,RLDIR=$RL $G); echo "D2 grade $D $DG"
  J="$J grade-$D $DG"
done
echo "$J" > $P/runs/suff1_rl_v2_jobs.txt; cat $P/runs/suff1_rl_v2_jobs.txt
echo SUFF1_D2_SUBMITTED
