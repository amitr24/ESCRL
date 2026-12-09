# Commitment Without Support: Evidence-State Consistency for LLM Search Agents (ESCRL)

Code, configurations, provenance records and aggregate results for an independent-study project on **when a
retrieval-augmented LLM agent should commit to an answer**. ESCRL represents what an agent has retrieved as an
explicit *evidence state*, scores whether that state is sufficient and internally consistent for a candidate answer,
and uses the change in that score as action-level credit for search actions during reinforcement learning.

> **Status: exploratory, development-only research code.** Every result in this repository comes from development
> splits, uses construction labels plus an automatic LLM support screen (not human-audited), and most RL results
> come from a single training seed. The reward variants after the first RL pilot were designed *post hoc*. Read the
> [limitations](#limitations) before citing any number.

---

## 1. Problem

A search agent can answer a question correctly without having retrieved evidence that establishes the answer, or it
can retrieve the evidence and still decline. Outcome-only training signals (answer correctness) do not distinguish
"correct and supported" from "correct by guess", and answer-likelihood signals are known to rise whenever a passage
merely *mentions* the answer. This project asks:

1. Can an explicit, mechanically validated evidence state, scored for **assignment-consistent coverage** and
   **joint support**, tell sufficient evidence apart from evidence that only mentions the answer?
2. Does using the gain in such a score as **per-search credit** change how an RL-trained search agent acquires
   evidence and when it commits to an answer?

Both questions are studied on BrowseComp-Plus (BCP) and MuSiQue-Full, under controlled evidence interventions in which
the necessary evidence is present, removed, or restored.

## 2. ESCRL overview

| Component | Implementation |
|---|---|
| Requirement decomposition **Q**: constraints over an answer variable `ANS` and shared linking variables `X1…` (gold-blind) | `src/suff/suff_core.py` (`decomp_user`, `parse_q`) |
| Structured evidence **Z**: facts with constraint id, variable bindings, passage id, verbatim quote, status (supports / partial / contradicts); every fact is mechanically validated | `suff_core.py` (`extract_user`, `parse_z`, `quote_in`) |
| Ordinary coverage C_ord and **assignment-consistent coverage C** | `suff_core.py` (`ordinary_coverage`, `consistent_coverage`) |
| **Joint support J**: P(Yes) for "do these passages, taken together, establish this answer?" | `suff_core.py` (`joint_user`, `yes_prob`), batched in `suff_run.py` |
| Combined potential Φ = ½C + ½J; likelihood baseline Φ_LL | `src/suff/track_d.py` (`potentials`) |
| Search-agent harness (SEARCH / ANSWER / ABSTAIN JSON actions, BM25 over the condition's passages) | `suff_core.py` (`agent_user`, `parse_action`), `suff_run.py` |
| RL with GRPO terminal advantages + per-search potential-gain credit; LoRA trainer | `track_d.py`, `src/suff/d_trainer.py` |
| Agent SFT initialization (2x2 follow-up) | `src/suff/agent_sft_data.py`, `src/train/train_lora.py` |
| Evidence interventions and shared dataset v1 | `src/data_shared/`, `src/cf/build_cf_contexts.py`, `src/retrieval/` |
| Baselines (BL-1: inference-time methods, released checkpoints, SFT/DPO controls) and grading | `src/baselines/`, `src/train/` |
| Analysis (family-cluster bootstrap, paired contrasts, run-order tests) | `src/suff/suff_analyze.py`, `src/suff/d2x2_analyze.py`, `src/suff/v3_rescore.py` |

## 3. Definitions

Let *q* be a question, *E* a set of retrieved passages and *a* a candidate answer.

**Requirements and evidence state.** The backbone decomposes *q* (without the reference) into constraints
`Q = {c_1, …, c_K}`; each constraint mentions a set of variables `vars(c_k) ⊆ {ANS, X1, …}`. From *E* it extracts facts
`f = (c(f), β_f, p_f, quote_f, status_f)` where β_f binds variables to strings. A fact is **valid** only if `c(f)` exists,
`p_f` indexes a passage of *E*, and `quote_f` occurs verbatim in that passage (case- and whitespace-insensitive).
Only valid facts with status `supports` count below.

**Ordinary coverage.**

  C_ord(Q, Z) = (1/K) · Σ_k 1[ ∃ valid supporting f with c(f) = c_k ]

**Assignment-consistent coverage.** Let σ range over joint assignments of the linking variables (values observed in
valid facts, clustered by normalized matching, or unassigned), with `σ(ANS) = a`:

  C(Q, Z, a) = max_σ (1/K) · Σ_k 1[ ∃ valid supporting f with c(f) = c_k and β_f(v) ≈ σ(v) for every v ∈ vars(c_k) ]

C counts a constraint only when the fact that satisfies it agrees with one shared assignment, so evidence about two
different entities cannot be combined into full coverage. (If the assignment space exceeds a cap, each variable keeps
its three most frequent observed values.)

**Joint support.** With the passages in context and the instruction that every condition must be supported, entities
must be consistent and a mere mention is not enough:

  J(q, E, a) = P(Yes) / (P(Yes) + P(No)), from the first-token log-probabilities of the frozen backbone.

**Potentials.** Φ_C = C, Φ_J = J, Φ = ½·C + ½·J, and the likelihood baseline
Φ_LL = exp( mean token log p(a* | q, E) ) under a neutral reader prompt. During RL the potentials are evaluated by the
*frozen* base model (no adapter) at the reference answer a* (and its aliases for C), i.e. they are privileged,
training-time signals; the policy never sees a*.

**Action-level credit.** For a SEARCH action that moves the evidence state from E_t to E_{t+1}:

  r_t = Φ(E_{t+1}) − Φ(E_t)

(no return-to-go; each search receives only its own gain). With *G* rollouts per question and terminal reward R, the
GRPO advantage is Â = (R − mean_group R) / sd_group R (0 if the group has zero variance). The advantage of a search
action is

  A_t = Â + λ · r_t / sd_batch(r),  λ = 0.5,

where sd_batch(r) is the batch standard deviation of search gains (matching the shaping magnitude across arms); all
other actions receive Â. The `term` arm uses Â only. Arms: `term`, `ll` (Φ_LL), `cov` (Φ_C), `phi` (Φ), `j` (Φ_J).

**Terminal rewards** (training only; correctness uses the string matcher with aliases; "nec" is the condition in
which necessary evidence was removed; f = searches used / 4):

| Outcome | v1 (pre-specified) | v2 (post hoc) | v3 (post hoc) | v4 (post hoc) |
|---|---|---|---|---|
| correct and grounded | +1 | +1 | +1 | +1 |
| correct, not grounded | 0 | 0 | +0.5 | +0.5 |
| wrong answer | −0.5 | −0.5 | −0.5 | −0.5 |
| abstain, sufficient context | 0 | −0.25 | −0.5 + 0.25f | −0.75 + 0.25f |
| abstain, nec context | +1 | +1 | +0.5 + 0.5f | +0.5 + 0.5f |
| answer, nec context | −1 | −1 | −1 | −1 |
| invalid / no decision | −1 | −1 | −1 | −1 |

"Grounded" means: v1 — every construction-necessary passage was retrieved; v2–v4 — the frozen evaluator's J of the
agent's own answer on the passages it retrieved is ≥ 0.5. Implementation: `track_d.outcome_value`, `terminal_reward`.

## 4. Which experiments are ESCRL

| Group | Experiments | What is varied |
|---|---|---|
| **ESCRL (primary)** | SUFF-1 Track A (evidence-score discrimination), Track B (structured fixed-context readers), Track C (structured / sufficiency-checking search agents), offline credit analysis; Track D v1 and v2 (RL with `ll` / `cov` / `phi` shaping vs `term`); Track D 2x2 (agent-SFT init × joint-support shaping `j`) | evidence-state scores and per-search shaping |
| **Baselines** | BL-1: inference-time readers, released checkpoints, SFT / DPO training controls | — |
| **Terminal-only reward redesign (not ESCRL)** | Track D v3 and v4: `term` arm only, 3 replicate runs each, new terminal rewards | terminal reward only; **no evidence-state shaping** |

The v3 / v4 runs contain no ESCRL component and their results must not be attributed to ESCRL. They are included
because they share the harness and analysis code and because they are the strongest RL results in the project.
Full mapping (code snapshot, launcher, configuration, Slurm job IDs, result files): [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md).

## 5. Repository structure

```
ESCRL/
├── README.md                this file
├── CITATION.cff
├── src/                     final code; directory layout preserved (modules import siblings via relative paths)
│   ├── suff/                ESCRL: evidence state, scores, agents (Tracks A–C), RL (Track D), analysis, tests
│   ├── baselines/           BL-1 prompts, runner, gpt-oss grader, summarizer, tests
│   ├── train/               LoRA SFT / DPO training controls (BL-1) and the trainer used for agent SFT
│   ├── data_shared/         shared dataset v1: BCP split, MuSiQue pairs + interventions, label screen, audit packets
│   ├── cf/                  BCP evidence-intervention builder + shared helpers (answer matching)
│   ├── anchor/              gpt-oss Yes/No anchor-readout helpers (imported by cf/cf_common.py), with tests
│   ├── retrieval/           Stage-1 BCP chunk corpus, BM25 / dense index, condition blocking tests
│   ├── scripts/             Stage-1 split reconciliation, question families, MuSiQue selection
│   ├── manifests/           frozen ID-only split / family / selection manifests (no text)
│   ├── external/            Harness-1 BrowseComp-Plus split (pinned commit)
│   └── launch_bl1.sh, resume_bl1.sh
├── experiments/cluster_runs/ per-run configs, per-iteration training logs, aggregate result tables (numbers only)
├── results/                 written result summaries (SUFF-1 + Track D, Stage-1 retrieval)
├── provenance/              cluster code checksums, historical file versions, Slurm job records, HF revisions
├── tools/rebuild_snapshot.py rebuild + verify the exact per-experiment code directories
├── env/                     environment template, package lists, cluster hardware / OS records
└── docs/                    EXPERIMENTS.md, REPRODUCE.md, DATA.md, PROVENANCE.md
```

## 6. Environment

The experiments ran on a Slurm cluster with NVIDIA RTX A6000 (48 GB) GPUs, openSUSE Leap 16.0, Python 3.12.16 and
two separate virtual environments:

* **rollout / inference** (`$ESCRL_ROOT/env/venv`): vLLM for policy rollouts, the frozen evaluator, extraction and
  the gpt-oss grader;
* **training** (`$ESCRL_ROOT/venv_train`): torch 2.14.0+cu130, transformers 5.20.2, trl 1.14.2, peft 0.21.3,
  accelerate 1.15.0.

Exact package lists, the GPU / node description and setup commands are in [env/README.md](env/README.md).
Track D uses two GPUs per run (GPU 0: vLLM rollouts + frozen evaluator; GPU 1: LoRA trainer, 16–18 GB peak), 16 CPUs and
128 GB RAM; grading uses one GPU.

Machine-specific paths in the shell / Slurm scripts were replaced by the placeholder `@ESCRL_ROOT@`.
`tools/rebuild_snapshot.py` writes a deployable copy with your root substituted:

```bash
python tools/rebuild_snapshot.py --check-all                      # verify against the cluster checksums
python tools/rebuild_snapshot.py suff1_v4 --root "$ESCRL_ROOT" --out "$ESCRL_ROOT/code/suff1_v4"
cp env/bcp.env.example "$ESCRL_ROOT/bcp.env"                      # then edit P=
```

Slurm directives (`-p p_nlp`, `--constraint=48GBgpu`) are site-specific; override them on the `sbatch` command line.

## 7. Models and data

| Role | Artifact @ revision |
|---|---|
| Policy, extractor, frozen evaluator (all ESCRL roles) | `Qwen/Qwen2.5-7B-Instruct` @ `a09a35458c702b33eeacc393d103063234e8bc28` |
| Grader / support judge (never a policy) | `openai/gpt-oss-20b` @ `6cee5e81ee83917806bbde320786a8fb61efebee`, reasoning effort low, temperature 0 |
| Dense index (Stage-1 retrieval only) | `Qwen/Qwen3-Embedding-8B` @ `1d8ad4ca9b3dd8059ad90a75d4983776a23d44af` |
| BrowseComp-Plus queries / corpus | `Tevatron/browsecomp-plus` @ `144cff8e…`, `Tevatron/browsecomp-plus-corpus` @ `b27b02bc…` |
| MuSiQue-Full v1.0 | `voidful/MuSiQue` @ `a7d9f9adf6191604fc67cde318ee1a86fcf7babc` |
| BCP split | Harness-1 `datagen/splits/browsecompplus_splits.json` @ `8ac40121…` (`src/external/`) |
| BL-1 released checkpoints | pinned in `src/baselines/README.md` and `src/launch_bl1.sh` |

**Shared dataset v1** (`shared_v1`): BCP questions from Harness-1 `h1_train_reserved` families only (families that
touch evaluation or development questions are excluded), split by family 85 / 15 into `shared_train` (416) and
`shared_val` (75 questions, 72 families); MuSiQue-Full **train** answerable/unanswerable pairs that share no
sub-question or supporting paragraph with the protected fresh evaluation pairs (595 train / 105 val). Each question
has four evidence conditions: **intact** (all evidence), **nec** (necessary evidence removed), **irr** (irrelevant
passages removed, length-matched), **restored** (nec plus the removed evidence). Track A adds two probes: **partial**
(answer-bearing passage kept, other required evidence removed) and **dup** (a necessary passage duplicated).
No benchmark text, contexts, outputs or grades are in this repository; see [docs/DATA.md](docs/DATA.md) to rebuild
them from the authorized sources. The locked evaluation cohorts were not used by any experiment here.

## 8. Training, evaluation and reproduction

All experiments are launched by a login-node script that submits a smoke test and then the full Slurm chain; every
launcher refuses to overwrite an existing run root and runs the unit tests first. Summary (details, per-experiment
commands and expected outputs in [docs/REPRODUCE.md](docs/REPRODUCE.md)):

| Experiment | Code snapshot | Command (on the cluster, after `source $ESCRL_ROOT/bcp.env`) |
|---|---|---|
| Shared dataset v1 + label screen + BL-1 + SFT/DPO controls | `bl1` (+ `cf2`, `retrieval`) | `nohup bash $P/code/bl1/launch_bl1.sh` |
| SUFF-1 Tracks A–C, credit, Track D v1 | `suff1` (files under `suff_v1_backup/`, see docs) | `nohup bash $P/code/suff1/suff/launch_suff1.sh` |
| Track D v2 | `suff1` | `nohup bash $P/code/suff1/suff/launch_d2.sh` |
| Track D 2x2 | `suff1_2x2` | `bash $P/code/suff1_2x2/suff/launch_2x2.sh smoke`, then `… full` |
| Terminal-only v3 (not ESCRL) | `suff1_v3` | `RV=v3 AUTO=1 bash $P/code/suff1_v3/suff/launch_v3.sh smoke` |
| Terminal-only v4 (not ESCRL) | `suff1_v4` | `RV=v4 AUTO=1 bash $P/code/suff1_v4/suff/launch_v3.sh smoke` |

Core hyperparameters (all Track D runs): 48 iterations × 8 (question, condition) draws × 4 rollouts from
`shared_train` (BCP + MuSiQue mixed, pool of 4044 draws), temperature 1.0, AdamW lr 3e-5 (one step per iteration),
LoRA r = 16, α = 32, λ = 0.5, base seed 20261207 (replicates shift only the rollout sampling seeds by
100003 × seed_offset), at most 4 searches and 7 steps, BM25 top-3 over the condition's passages. Evaluation: greedy
decoding on `shared_val`, the same harness, graded by gpt-oss-20b; 95 % family-cluster bootstrap (B = 2000), paired
across methods on the same resamples. Data-construction seed 20261206.

Unit tests (CPU, no models needed; run from each directory):

```bash
cd src/suff && python -I test_suff.py           # 404 checks
cd src/baselines && python -I test_bl.py        # 75 checks
cd src/anchor && python -I test_anchor_rule.py  # needs tiktoken; rewrites anchor_tokens.json
cd src/retrieval && python -I test_unit.py      # synthetic corpus; needs numpy, scipy, pyarrow, PyStemmer
```

## 9. Results (development split `shared_val`; mean [95 % family-cluster bootstrap CI])

Full tables: [results/RESULTS_suff1.md](results/RESULTS_suff1.md) and `experiments/cluster_runs/*/…_results.md`.
Metric names: **grounded accuracy (SC)** — intact context, answer correct and supported; **valid refusal** —
declines when necessary evidence is removed; **acquisition** — all construction-necessary passages retrieved.

**Evidence scores (Track A, BCP `shared_val`).** On the `partial` probe (answer still mentioned, other required
evidence removed), answer likelihood ranks intact above partial only 0.38 [0.26, 0.50] of the time, J 0.63
[0.50, 0.74] and Φ 0.56 [0.44, 0.68]; Φ − LL = +0.18 [0.01, 0.35] (also +0.11 BCP train, +0.15 MuSiQue train). No score
exceeds 0.75 on this probe. J is the strongest single score; Φ does not beat J. Assignment-consistent coverage beats
ordinary coverage on BCP (irr > nec: 0.72 vs 0.65 val; 0.70 vs 0.64 train) but not on MuSiQue (0.64 vs 0.70).

**Structured readers and agents (Tracks B, C).** Structured fixed-context readers raise grounded accuracy over the
flat reader (+0.16 BCP, +0.13 MuSiQue) but are not better than a citation prompt, cost 3–6× the tokens, and targeted
reassessment equals a budget-matched generic one. For search agents, the sufficiency check helps on MuSiQue only:
ag_suff − ag_std SC +0.08 [0.00, 0.15], paired grounding +0.09 [0.01, 0.16]; all BCP differences are null. Retrieval
failure dominates (on BCP, 53–61 of 75 intact questions never retrieved all necessary passages).

**Offline credit.** The gain in a score from a search ranks searches that acquire a necessary passage above others
(AUC, BCP): J 0.92, Φ 0.91, LL 0.86, C 0.74; much weaker on MuSiQue (0.59–0.70).

**RL with ESCRL shaping (Track D, single seed per arm).**
* v1: every arm, including the shaped ones, collapsed to always-abstain (SC 0.00–0.01); the v1 terminal reward
  makes abstention optimal. Shaping still changed search: on MuSiQue `ll` and `phi` acquired the necessary evidence
  0.55 and 0.48 of the time vs 0.24 for `term`.
* v2 (post hoc reward): `phi` − `term` SC +0.19 [0.11, 0.28] on MuSiQue and +0.07 [−0.01, 0.16] on BCP;
  `ll` − `term` +0.15 [0.07, 0.24] (MuSiQue); `phi` − `ll` +0.04 [−0.05, 0.12]. Absolute SC of `phi`: 0.15 (BCP),
  0.28 (MuSiQue) vs 0.12 / 0.22 for the untrained policy. `phi` also gave more unsupported answers on nec contexts
  (+0.09 / +0.10 vs `term`).
* 2x2: a repeat of the v2 `term` configuration differed from the original by −0.11 [−0.17, −0.05] (BCP) and −0.08
  [−0.13, −0.03] (MuSiQue), so **run-to-run variance is as large as the single-seed shaping effects above**, and no
  single-seed effect of shaping or SFT initialization can be attributed to the factor. Joint-support-only shaping
  (`j`) was clearly worse than `ll` / `phi` on MuSiQue (−0.22 / −0.23). Agent-SFT initialization over-abstained.

**Terminal-only reward redesign (v3 / v4; no ESCRL shaping; 3 replicate runs each).** Pooled MuSiQue SC: v2 `term`
0.06, v3 0.17, v4 0.37 [0.30, 0.44]; v4 − untrained policy +0.15 [0.09, 0.21]; v4 − v2 `phi` +0.10 [0.04, 0.17]; every
v4 run above every v3 and v2 run (exact one-sided p = 0.05). On BCP, v4 equals the untrained policy (0.16 vs 0.16,
difference +0.01 [−0.05, 0.07]). v4 lowers valid refusal on MuSiQue (0.76 vs 0.87 untrained). The best RL result in
the project therefore comes from changing the terminal reward, not from ESCRL shaping; ESCRL shaping was not re-run
under the v3 / v4 rewards.

**Baselines (BL-1).** The best grounded reader is a LoRA-SFT reader trained on the shared training split
(SC 0.43, appropriate abstention 0.93 on BCP; SFT − untrained +0.23 BCP, +0.36 MuSiQue); DPO adds nothing over SFT.

**Compute.** Slurm accounting for all project jobs is in `provenance/slurm_jobs.tsv`; per-experiment GPU-hours
(including failures and smoke tests) are reported in `results/RESULTS_suff1.md` (e.g. Track D v1 ≈ 7.9, v2 ≈ 10.7,
2x2 8.22, v3 9.81, v4 7.95 GPU-hours).

## Limitations

* **Labels.** Sufficiency labels come from the construction of the interventions plus an automatic gpt-oss screen;
  they were not human-audited. The same backbone computes J, extraction and the policy, so J is not independent of the
  policy; the grader is a different model but its verdicts are not batch-invariant (regrading moved some point
  estimates by up to 0.05).
* **Statistics.** Intervals cover item sampling only. Most ESCRL RL results use one training seed per arm, and the
  measured run-to-run variance is as large as the reported shaping effects. Only v3 / v4 have three replicates.
* **Post hoc design.** Terminal rewards v2–v4 were designed after observing earlier runs; all are exploratory.
* **Scale and setting.** 48 iterations, LoRA r16, a 7B backbone, development splits only. Track C/D agents search with
  BM25 over each condition's passages (a context-restricted environment), not the full BCP corpus.
* **Reproducibility.** vLLM sampling is not reproducible across runs even with fixed seeds (first-iteration rewards of
  identical configurations differed). Re-running requires the gated / licensed source data, the rebuilt indexes and
  A6000-class GPUs; see [docs/REPRODUCE.md](docs/REPRODUCE.md#known-gaps).
* **Code provenance.** Code is the exact cluster code (verified by sha256, see [docs/PROVENANCE.md](docs/PROVENANCE.md));
  source comments refer to internal review and decision identifiers from the original project log, which is not
  included.

## Citation

See [CITATION.cff](CITATION.cff). If you use this code, please cite the independent-study report.

## License

No license has been chosen yet; all rights reserved until one is added. Third-party models and datasets keep their own
licenses (see `src/baselines/README.md`); BrowseComp-Plus asks that its answers not be published.
