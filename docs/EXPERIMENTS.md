# Experiment → code → configuration → results

Every experiment ran from a per-experiment code directory on the cluster, `$ESCRL_ROOT/code/<snapshot>`. Each snapshot
is recorded file-by-file in `provenance/snapshots/<snapshot>.sha256` and can be rebuilt byte-exactly with
`tools/rebuild_snapshot.py` (see [PROVENANCE.md](PROVENANCE.md)). Job IDs are Slurm IDs; their accounting
records (state, elapsed time, GPUs, node) are in `provenance/slurm_jobs.tsv`. "Results" paths are relative to the
repository root; `cluster_runs/` = `experiments/cluster_runs/`.

**Category** — ESCRL: uses evidence-state scores or evidence-state shaping. Baseline: comparison methods.
Terminal-only: changes only the terminal reward of the `term` arm; contains no ESCRL component.

## Data and infrastructure

| ID | Category | Snapshot | Entry point | Jobs | Outputs (cluster, private) | In this repo |
|---|---|---|---|---|---|---|
| Stage-1 splits | data | local scripts | `src/scripts/reconcile_splits.py`, `families_and_allocation.py`, `select_musique.py` | — (CPU, local) | `manifests/*` | `src/manifests/` (IDs and counts only) |
| Retrieval index `chunks_v1` + blocking gate | infra | `retrieval` | `retrieval/build_cpu.sbatch`, `embed_array.sbatch`, `dense_gate.sbatch` | 183187 (BM25), 183286 / 183430 (embedding), 183499 (gate) | `chunks_v1/` | `results/RESULTS_stage1.md` |
| Shared dataset v1 | data | `bl1` + `cf2` (`build_cf_contexts.py`) + `retrieval` | `data_shared/ds_build.sbatch` | 183755 | `runs/shared_v1/{bcp,musique}` | `provenance/shared_v1_sha256.txt` (file checksums) |
| Gold-support label screen | data | `bl1` | `data_shared/gold_support.sbatch` | 183856, 183864 | `runs/shared_v1/*/gold_support.jsonl` | — |

## Baselines (BL-1)

| ID | Snapshot | Entry point | Jobs | Results |
|---|---|---|---|---|
| Inference-time readers + released checkpoints on `shared_val` | `bl1` | `launch_bl1.sh` → `baselines/bl_array.sbatch`, `bl_grade.sbatch` (resumed with `resume_bl1.sh`) | chain 183756–183870 | `cluster_runs/bl_val_{bcp,musique}/bl_results*.md` |
| SFT / SFT-cont / DPO / DPO-real reader controls | `bl1` | `train/train_smoke.sbatch`, `train_full_sft.sbatch`, `train_full_arm.sbatch`, `train_eval.sbatch` | 183865, 183866, 183867, 183868; grading 183869, 183870 | `cluster_runs/train_eval_v1/*/bl_results*.md` |

## ESCRL (primary)

| ID | Snapshot | Launcher | Key configuration | Jobs | Results |
|---|---|---|---|---|---|
| SUFF-1 Track A (score discrimination), B (structured readers), C (structured agents), offline credit | `suff1` (Tracks A–C code is identical in `suff/` and `suff_v1_backup/`) | `suff/launch_suff1.sh` → `suff_array.sbatch`, `suff_grade.sbatch` | backbone temperature 0; agents ≤ 4 searches / ≤ 7 steps / BM25 top 3; thresholds C = 1, J ≥ 0.5 fixed before any run | smoke 183963; main array 183964 (0 A-bcp, 1 A-mus, 2 B-bcp, 3 B-mus, 4 C-bcp, 5 C-mus, 6 A-bcp-train, 7 A-mus-train); credit 183965, 183968; grading 183966, 183967, 183969, 183970 | `cluster_runs/suff1/*/suff_results.md`; `results/RESULTS_suff1.md` §Track A–C, credit |
| Track D v1: `term`, `ll`, `cov`, `phi` | `suff1` **files under `suff_v1_backup/`** (`track_d.py`, `d_trainer.py`, `suff_d.sbatch`) | `suff/launch_suff1.sh` (Track D part) | reward v1; 48 it × B 8 × G 4; lr 3e-5; λ 0.5; seed 20261207 | smoke 183971; arms 183972_0–3; init eval 183973; grading 183974, 183975 | `cluster_runs/suff1_rl/` (configs `train_*/config_*.json`, `train_log.jsonl`, `trainer_log.jsonl`, `*/suff_results.md`) |
| Track D v2: `term`, `ll`, `cov`, `phi` | `suff1` (`suff/`) | `suff/launch_d2.sh` → `suff_d.sbatch` with `REWARD=v2` | reward v2; otherwise as v1 | smoke 184116; arms 184117_0–3; init 184118; grading 184119, 184120 | `cluster_runs/suff1_rl_v2/` (incl. `*/d2x2_results.md`) |
| Track D 2x2: {base, agent-SFT} init × {`term`, `j`} | `suff1_2x2` | `suff/launch_2x2.sh smoke`, then `full` → `d2x2_sft.sbatch`, `d2x2_rl.sbatch`, `d2x2_eval.sbatch`, `d2x2_grade.sbatch` | reward v2; `--init-adapter` for SFT cells; agent SFT: 1 epoch, lr 1e-4 | SFT 184225; base cells 184226_0/1; SFT cells 184227_3 (`sft_j`), 184227_2 failed (segfault) → rerun 184254_2 (`sft_term`); pre-RL evals 184228, 184229; grading 184255, 184256 | `cluster_runs/suff1_2x2/` (incl. `agent_sft_data/agent_sft_report.json`) |

The v1 and v2 arms differ only in the terminal reward; the 2x2 `base_term` cell repeats the v2 `term` configuration
(run-to-run replicate).

## Terminal-only reward redesign (not ESCRL)

| ID | Snapshot | Launcher | Key configuration | Jobs | Results |
|---|---|---|---|---|---|
| Track D v3: `term` × 3 replicates (+ one extra v2 `term` replicate) | `suff1_v3` | `RV=v3 AUTO=1 bash suff/launch_v3.sh smoke` (a CPU gate job then runs `launch_v3.sh full`) → `v3_rl.sbatch`, `v3_grade.sbatch` | reward v3; `--seed-offset` 0, 1, 2 (v2 replicate: offset 1) | smoke 184271, 184272, 184273, gate 184274; full cells 184276_0–3; grading 184277, 184278 | `cluster_runs/suff1_v3/` (incl. `v3_rescore.md`) |
| Track D v4: `term` × 3 replicates | `suff1_v4` | `RV=v4 AUTO=1 bash suff/launch_v3.sh smoke` | reward v4; seed offsets 0, 1, 2 | smoke 184359, 184360, 184361, gate 184362; cells 184363_0/1, 184363_2 failed (segfault) → rerun 184400_2; final grading 184401, 184402 (2-run grading 184364/5 superseded) | `cluster_runs/suff1_v4/` |

## Configuration files

* `cluster_runs/<root>/train_<arm>/config_<arm>.json` — the arguments every Track D run recorded at start (arm,
  iterations, B, G, lr, λ, seed, pool size, temperature, reward version, seed offset, init adapter and its sha256
  prefix, search / step limits). Paths are written as `@ESCRL_ROOT@`.
* `train_log.jsonl` — one line per iteration: mean reward, outcome counts, searches, zero-variance groups, search-gain
  statistics, timing. `trainer_log.jsonl` — loss, gradient norm, mean action log-probability, memory.
* `*_results.{md,json}` — aggregate tables produced by `suff_analyze.py`, `d2x2_analyze.py`, `bl_summarize.py`;
  `grade_meta.json` — grader revision and parse-failure counts.

## Commands inside the Slurm scripts (from `src/suff/`; `CTX` = `$P/runs/shared_v1/<ds>`)

```bash
# Tracks A–C (suff_array.sbatch; M = a | b | c | credit, S = shared_val | shared_train)
python -I suff_run.py "$M" "$CTX" "$OUT" --split "$S" --limit 0
# Track D training and evaluation (suff_d.sbatch, d2x2_rl.sbatch, v3_rl.sbatch)
python -I track_d.py train "$ARM" "$W" --iters 48 --B 8 --G 4 --trainer-py "$P/venv_train/bin/python" --limit 0     --reward v1|v2|v3|v4 [--init-adapter <agent-SFT adapter>] [--seed-offset k]
python -I track_d.py eval "$ARM" "$W" "$ROOT" --limit 0 [--tag <cell>] [--judge] [--adapter <pre-RL adapter>]
# agent SFT (d2x2_sft.sbatch)
python -I agent_sft_data.py all "$SH" "$D" --limit 0
$P/venv_train/bin/python -I $P/code/bl1/train/train_lora.py --mode lengths --data "$D" --out "$D"
$P/venv_train/bin/python -I $P/code/bl1/train/train_lora.py --mode sft --stem sft --data "$D" --keep-ids "$D/keep_ids.json"     --epochs 1 --max-steps -1 --limit 0 --seed 20261207 --out "$ROOT/agent_sft"
# grading and analysis (suff_grade.sbatch, d2x2_grade.sbatch, v3_grade.sbatch)
python -I ../baselines/bl_grade.py "$CTX" "$OUT"
python -I ../baselines/bl_summarize.py "$OUT"
python -I suff_label.py "$CTX" "$OUT"                     # Track A probe screen
python -I suff_analyze.py "$CTX" "$OUT" --name "<ds> <root>" [--rl-dir <rl root>]
python -I d2x2_analyze.py table "$CTX" "$OUT" --runs <graded dirs…> --rl-dirs <rl roots…> --name <ds> [--title …]
python -I v3_rescore.py <rl roots…> --out rescore.json   # off-policy re-scoring of logged rollouts (CPU)
```

The exact argument lists, environment variables and job dependencies are in each snapshot's Slurm scripts and
launchers.
