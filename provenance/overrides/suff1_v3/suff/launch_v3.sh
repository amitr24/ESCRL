#!/bin/bash
# Track D v3 reward follow-up launcher (PREPARED; run only after AMIT's review). Usage: bash launch_v3.sh smoke|full
#   smoke: cells v3_term_s0 + v2_term_s1 with 2 iterations (B=G=2, 2 train questions), evaluation and grading on 2 val
#          questions/dataset. Root runs/suff1_v3_smoke.
#          AUTO=1 also submits a CPU gate job that runs 'launch_v3.sh full' once both smoke grading jobs end.
#   full : refuses unless every smoke job COMPLETED, both smoke cells wrote outputs and grading finished for both
#          datasets. Cells v3_term_s0..s2 and v2_term_s1, 48 iterations,
#          B=8, G=4, full shared_val. Root runs/suff1_v3.
# Never overwrites a root; the 2x2 and v2 roots are read only (matched comparisons). Job IDs: <root>/jobs.txt.
set -eo pipefail
umask 077
source @ESCRL_ROOT@/bcp.env
MODE=${1:-smoke}
B=$P/code/suff1_v3/suff; X2=$P/runs/suff1_2x2; V2=$P/runs/suff1_rl_v2
cd "$B" && python -I test_suff.py | tail -1
if [ "$MODE" = smoke ]; then
  ROOT=$P/runs/suff1_v3_smoke; RLX="ITERS=2,BB=2,GG=2,LIMIT=2,ELIMIT=2"; CS=0,3
elif [ "$MODE" = full ]; then
  ROOT=$P/runs/suff1_v3
  SM=$P/runs/suff1_v3_smoke
  for d in bcp musique; do
    test -f "$SM/D_V3_DONE_$d" || { echo "refusing: smoke not finished for $d"; exit 1; }
    for c in v3_term_s0 v2_term_s1; do
      test -s "$SM/$d/outputs.private.qwen7b_D_$c.jsonl" || { echo "refusing: no smoke outputs $d $c"; exit 1; }
    done
  done
  SJ=$(grep -oE '(cells|grade-[a-z]+) [0-9]+' "$SM/jobs.txt" | awk '{print $2}' | paste -sd,)
  NB=$(sacct -j "$SJ" -X -n -o State | grep -vc COMPLETED || true)
  [ "$NB" = 0 ] || { echo "refusing: $NB smoke jobs not COMPLETED"; sacct -j "$SJ" -X -o JobID%14,State,ExitCode; exit 1; }
  RLX="ITERS=48,BB=8,GG=4,LIMIT=0,ELIMIT=0"; CS=0-3
else
  echo "usage: launch_v3.sh smoke|full"; exit 2
fi
test ! -e "$ROOT" || { echo "refusing: $ROOT exists"; exit 1; }
mkdir -p "$ROOT"
echo "== cluster"; sinfo -p p_nlp -o "%P %a %D %t %G" | head; squeue -u "$USER" | head
RC=$(sbatch --parsable --array=$CS --export=ALL,ROOT=$ROOT,$RLX "$B/v3_rl.sbatch"); echo "v3 cells $RC ($CS)"
J="mode $MODE cells $RC"
for D in bcp musique; do
  GR=$(sbatch --parsable --dependency=afterany:$RC --export=ALL,ROOT=$ROOT,DS=$D,X2=$X2,V2=$V2 "$B/v3_grade.sbatch")
  echo "v3 grade $D $GR"; J="$J grade-$D $GR"
done
echo "$J" > "$ROOT/jobs.txt"
if [ "$MODE" = smoke ] && [ -n "$AUTO" ]; then
  GJ=$(grep -oE 'grade-(bcp|musique) [0-9]+' "$ROOT/jobs.txt" | awk '{print $2}' | paste -sd:)
  GT=$(sbatch --parsable -J d_v3_gate -p p_nlp -c 2 --mem=8G -t 01:00:00 --dependency=afterany:$GJ        -o "$P/logs/d_v3_gate_%j.out" --wrap "bash $B/launch_v3.sh full")
  echo "gate (launch full after smoke checks) $GT"; echo "gate $GT" >> "$ROOT/jobs.txt"
fi
cat "$ROOT/jobs.txt"
echo D_V3_SUBMITTED
