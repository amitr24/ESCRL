#!/bin/bash
# Read-only status + diagnostics (login node, CPU; ids and numbers only): Track D v2 jobs and training curves, v2
# evaluation tables once graded, the BL-1 reader-SFT audit facts, and any 2x2 root. Submits nothing.
source @ESCRL_ROOT@/bcp.env
cd "$P/code/suff1_2x2/suff" || exit 1
V2=$P/runs/suff1_rl_v2
echo "== queue"; squeue -u "$USER"
IDS=$(grep -oE '[0-9]{5,}' "$P/runs/suff1_rl_v2_jobs.txt" | paste -sd,)
echo "== v2 jobs"; sacct -j "$IDS" -X --format=JobID%16,State,Elapsed,ExitCode,AllocTRES%40,NodeList%10
echo "== v2 training diagnostics"; python -I d2x2_analyze.py diag "$V2" --out-file "$V2/diag_v2.json"
for D in bcp musique; do
  f=$V2/$D/suff_results.md
  if [ -f "$f" ]; then
    echo "== v2 eval $D"; grep -E '^\| (Method|ag_rl_)' "$f" | head -12
    grep -E '^Diagnostics' "$f" | tail -1 | tr ';' '\n' | grep ag_rl | cut -c1-400
    grep -E '^\| ag_rl_[a-z]+ - ' "$f"
    echo "== v2 2x2-style metrics $D (new files in $V2/$D/d2x2/)"
    python -I d2x2_analyze.py table "$P/runs/shared_v1/$D" "$V2/$D/d2x2" --runs "$V2/$D" --name "v2 $D" |       grep -vE '^(Unnecessary refusal|Per-trajectory)' | head -60
  else
    echo "== v2 eval $D: not graded yet"
  fi
done
echo "== BL-1 reader SFT audit (numbers only)"
python -I - <<'PYEOF'
import json, os
P = os.environ["P"]
D = os.path.join(P, "runs/shared_v1/train_data_v1")
C = os.path.join(P, "ckpt/v1/sft")
def show(path, keys):
    if not os.path.exists(path):
        print("missing", os.path.relpath(path, P)); return
    d = json.load(open(path)); print(os.path.relpath(path, P), json.dumps({k: d.get(k) for k in keys}))
show(os.path.join(D, "data_report.json"), ["counts", "labels", "excluded", "shortcut_checks", "balance"])
show(os.path.join(D, "keep_ids.json"), ["max_length", "counts_before_after"])
show(os.path.join(C, "train_meta.json"), ["mode", "stem", "lr", "epochs", "global_steps", "data", "lora", "max_length",
                                          "seed", "eval"])
show(os.path.join(C, "adapter", "adapter_config.json"), ["r", "lora_alpha", "lora_dropout", "target_modules",
                                                          "base_model_name_or_path"])
PYEOF
for R in "$P/runs/suff1_2x2_smoke" "$P/runs/suff1_2x2"; do
  if [ -f "$R/jobs.txt" ]; then echo "== $R"; cat "$R/jobs.txt"; ls "$R"; fi
done
echo D2X2_STATUS_DONE
