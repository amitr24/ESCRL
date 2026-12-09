#!/bin/bash
# Track D 2x2 follow-up launcher (PREPARED; run only after AMIT's review). Usage: bash launch_2x2.sh smoke|full
#   smoke: 12 train questions/dataset for SFT data, 4 SFT steps, cells base_j + sft_j with 2 iterations (B=G=2),
#          pre-RL evals and grading on 2 val questions/dataset. Root runs/suff1_2x2_smoke.
#   full : refuses unless the smoke finished for both datasets. Four cells (base/sft x term/j), 48 iterations, B=8,
#          G=4, full shared_val; EXTRA=1 adds sft_ll and sft_phi. Root runs/suff1_2x2.
# Never overwrites a root; v2 outputs are read only (matched comparisons). Job IDs: <root>/jobs.txt.
set -eo pipefail
umask 077
source @ESCRL_ROOT@/bcp.env
MODE=${1:-smoke}
B=$P/code/suff1_2x2/suff; V2=$P/runs/suff1_rl_v2
cd "$B" && python -I test_suff.py | tail -1
if [ "$MODE" = smoke ]; then
  ROOT=$P/runs/suff1_2x2_smoke
  SFTX="DLIMIT=12,SFT_STEPS=4,SFT_LIMIT=32"; RLX="ITERS=2,BB=2,GG=2,LIMIT=2,ELIMIT=2"; EX="ELIMIT=2"
  CB=1; CS=3
elif [ "$MODE" = full ]; then
  ROOT=$P/runs/suff1_2x2
  for d in bcp musique; do
    test -f "$P/runs/suff1_2x2_smoke/D2X2_DONE_$d" || { echo "refusing: smoke not finished for $d"; exit 1; }
  done
  SFTX="DLIMIT=0,SFT_STEPS=-1,SFT_LIMIT=0"; RLX="ITERS=48,BB=8,GG=4,LIMIT=0,ELIMIT=0"; EX="ELIMIT=0"
  CB=0-1; CS=2-3; [ -n "$EXTRA" ] && CS=2-5
else
  echo "usage: launch_2x2.sh smoke|full"; exit 2
fi
test ! -e "$ROOT" || { echo "refusing: $ROOT exists"; exit 1; }
mkdir -p "$ROOT"
echo "== cluster"; sinfo -p p_nlp -o "%P %a %D %t %G" | head; squeue -u "$USER" | head
SFT=$(sbatch --parsable --export=ALL,ROOT=$ROOT,$SFTX "$B/d2x2_sft.sbatch"); echo "2x2 sft $SFT"
RB=$(sbatch --parsable --array=$CB --export=ALL,ROOT=$ROOT,$RLX "$B/d2x2_rl.sbatch"); echo "2x2 base cells $RB ($CB)"
RS=$(sbatch --parsable --array=$CS --dependency=afterok:$SFT --export=ALL,ROOT=$ROOT,$RLX "$B/d2x2_rl.sbatch")
echo "2x2 sft cells $RS ($CS)"
EB=$(sbatch --parsable --array=0-1 --export=ALL,ROOT=$ROOT,$EX "$B/d2x2_eval.sbatch"); echo "2x2 pre-RL base/reader $EB"
ES=$(sbatch --parsable --array=2 --dependency=afterok:$SFT --export=ALL,ROOT=$ROOT,$EX "$B/d2x2_eval.sbatch")
echo "2x2 pre-RL sft $ES"
J="mode $MODE sft $SFT base-cells $RB sft-cells $RS pre-base $EB pre-sft $ES"
for D in bcp musique; do
  GR=$(sbatch --parsable --dependency=afterany:$RB:$RS:$EB:$ES --export=ALL,ROOT=$ROOT,DS=$D,V2=$V2 "$B/d2x2_grade.sbatch")
  echo "2x2 grade $D $GR"; J="$J grade-$D $GR"
done
echo "$J" > "$ROOT/jobs.txt"; cat "$ROOT/jobs.txt"
echo D2X2_SUBMITTED
