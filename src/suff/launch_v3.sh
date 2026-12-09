#!/bin/bash
# Track D reward follow-up launcher, v3 or v4 (RV=v3 default | RV=v4). Usage: [RV=v4] [AUTO=1] bash launch_v3.sh smoke|full
#   v3 cells: v3_term_s0..s2 + v2_term_s1 (third v2 replicate)  root runs/suff1_v3[_smoke], code code/suff1_v3
#   v4 cells: v4_term_s0..s2 (compared with the v3 and v2 pools) root runs/suff1_v4[_smoke], code code/suff1_v4
#   smoke: the first (and for v3 the last) cell with 2 iterations (B=G=2, 2 train questions), evaluation and grading
#          on 2 val questions/dataset. AUTO=1 also submits a CPU gate job that runs 'launch_v3.sh full' (same RV)
#          once both smoke grading jobs end.
#   full : refuses unless every smoke job COMPLETED, every smoke cell wrote outputs and grading finished for both
#          datasets; 48 iterations, B=8, G=4, full shared_val.
# Never overwrites a root; earlier roots are read only (matched comparisons). Job IDs: <root>/jobs.txt.
set -eo pipefail
umask 077
source @ESCRL_ROOT@/bcp.env
MODE=${1:-smoke}
RV=${RV:-v3}
case "$RV" in
  v3) CL="v3_term_s0:v3_term_s1:v3_term_s2:v2_term_s1"; SC="0,3"; SCELLS="v3_term_s0 v2_term_s1"; FC=0-3; V3R="" ;;
  v4) CL="v4_term_s0:v4_term_s1:v4_term_s2"; SC="0"; SCELLS="v4_term_s0"; FC=0-2; V3R=$P/runs/suff1_v3 ;;
  *) echo "unknown RV $RV"; exit 2 ;;
esac
CODE=$P/code/suff1_$RV; B=$CODE/suff; X2=$P/runs/suff1_2x2; V2=$P/runs/suff1_rl_v2
cd "$B" && python -I test_suff.py | tail -1
SM=$P/runs/suff1_${RV}_smoke
if [ "$MODE" = smoke ]; then
  ROOT=$SM; RLX="ITERS=2,BB=2,GG=2,LIMIT=2,ELIMIT=2"; CS=$SC
elif [ "$MODE" = full ]; then
  ROOT=$P/runs/suff1_$RV
  for d in bcp musique; do
    test -f "$SM/D_V3_DONE_$d" || { echo "refusing: smoke not finished for $d"; exit 1; }
    for c in $SCELLS; do
      test -s "$SM/$d/outputs.private.qwen7b_D_$c.jsonl" || { echo "refusing: no smoke outputs $d $c"; exit 1; }
    done
  done
  SJ=$(grep -oE '(cells|grade-[a-z]+) [0-9]+' "$SM/jobs.txt" | awk '{print $2}' | paste -sd,)
  NB=$(sacct -j "$SJ" -X -n -o State | grep -vc COMPLETED || true)
  [ "$NB" = 0 ] || { echo "refusing: $NB smoke jobs not COMPLETED"; sacct -j "$SJ" -X -o JobID%14,State,ExitCode; exit 1; }
  RLX="ITERS=48,BB=8,GG=4,LIMIT=0,ELIMIT=0"; CS=$FC
else
  echo "usage: launch_v3.sh smoke|full"; exit 2
fi
test ! -e "$ROOT" || { echo "refusing: $ROOT exists"; exit 1; }
mkdir -p "$ROOT"
echo "== cluster ($RV $MODE)"; sinfo -p p_nlp -o "%P %a %D %t %G" | head; squeue -u "$USER" | head
RC=$(sbatch --parsable --array=$CS --export=ALL,ROOT=$ROOT,CODE=$CODE,CELL_LIST=$CL,$RLX "$B/v3_rl.sbatch")
echo "$RV cells $RC ($CS of: $CL)"
J="mode $MODE reward $RV cells $RC"
for D in bcp musique; do
  GR=$(sbatch --parsable --dependency=afterany:$RC \
       --export=ALL,ROOT=$ROOT,DS=$D,X2=$X2,V2=$V2,V3=$V3R,CODE=$CODE,RV=$RV "$B/v3_grade.sbatch")
  echo "$RV grade $D $GR"; J="$J grade-$D $GR"
done
echo "$J" > "$ROOT/jobs.txt"
if [ "$MODE" = smoke ] && [ -n "$AUTO" ]; then
  GJ=$(grep -oE 'grade-(bcp|musique) [0-9]+' "$ROOT/jobs.txt" | awk '{print $2}' | paste -sd:)
  GT=$(sbatch --parsable -J d_${RV}_gate -p p_nlp -c 2 --mem=8G -t 01:00:00 --dependency=afterany:$GJ \
       -o "$P/logs/d_${RV}_gate_%j.out" --wrap "RV=$RV bash $B/launch_v3.sh full")
  echo "gate (launch full after smoke checks) $GT"; echo "gate $GT" >> "$ROOT/jobs.txt"
fi
cat "$ROOT/jobs.txt"
echo D_V3_SUBMITTED
