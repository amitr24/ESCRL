# SUFF-1 and BL-1 training-arm results (exploratory, development-only)

> Copied from the project's results log (2026-12-09). Numbers are unchanged; internal log references were reworded. Cluster paths (`runs/...`) refer to the private run directories; the corresponding aggregate tables are in `experiments/cluster_runs/`. Sections are in chronological order; Track D v3 and v4 are terminal-only reward experiments, not ESCRL.

**Labels:** construction labels plus the automatic gpt-oss support screen. They are **not human-audited**.
**Backbone:** Qwen2.5-7B-Instruct.
**Data:** shared_v1 `shared_val` (BCP: 75 questions / 72 families; MuSiQue: 105) unless noted; Track A is also run on `shared_train` (BCP 416, MuSiQue 595).
**Cells:** mean [95% family-cluster bootstrap CI].
**Sources:** cluster `runs/suff1/{bcp,musique,bcp_train,musique_train}/suff_results.md`, `runs/suff1_rl/{bcp,musique}/suff_results.md` and `runs/train_eval_v1/{bcp,musique}/bl_results.md`. Numbers only.

**Metric names used below:**
- **SC** = grounded accuracy: intact context, answer correct and supported.
- **Abst** = appropriate abstention: the model declines when necessary evidence was removed.
- **Unsupp** = answering without support when necessary evidence was removed.
- **PG** = paired grounding: SC on intact and Abst on the same question.

## Poster summary (actual findings, including nulls)
1. **Answer likelihood is fooled by answer mentions; sufficiency judgments are less so** (Track A).
   - All scores separate the irrelevant-removal and necessary-removal conditions well. For "irr scores higher than nec" on BCP val: LL 0.97, J 0.99, Phi 0.93.
   - The test that matters is the `partial` probe: the answer is still mentioned but other required evidence is removed. Here LL ranks intact above partial only 0.38 [0.26,0.50] of the time on BCP val, below chance. J gets 0.63 and Phi 0.56.
   - The Phi − LL difference on this probe is +0.18 [0.01,0.35] (BCP val), +0.11 [0.03,0.19] (BCP train) and +0.15 [0.10,0.20] (MuSiQue train).
   - No single score is reliable on this probe. The best is 0.60–0.75.
2. **The combined potential Phi does not beat the direct joint judgment J.**
   - J is the strongest single score: BCP AUC 0.95 by construction label and 0.75 by the screen.
   - Phi is slightly below J on irr-vs-nec discrimination (−0.03 to −0.05).
3. **Assignment-consistent coverage beats ordinary coverage on BCP, but not on MuSiQue.**
   - BCP train, irr > nec: C 0.70 vs C_ord 0.64.
   - MuSiQue train: C 0.66 vs C_ord 0.70.
   - Extraction is sparse on MuSiQue (1.8 facts per item against 4.8 on BCP), and 40% of extracted facts fail mechanical quote validation on BCP.
4. **The fixed-context structured readers (Track B) raise grounded accuracy over the flat reader, but are not better than the citation prompt.**
   - sx_ans − flat: +0.16 [0.07,0.26] on BCP and +0.13 [0.08,0.20] on MuSiQue. On BCP this costs −0.47 in appropriate abstention.
   - Coverage and joint guidance restore some abstention (+0.08 / +0.12 on BCP) with no change in accuracy.
   - Targeted reassessment equals budget-matched generic reassessment: sx_rea − sx_gen, SC 0.00 [−0.04,0.04] (BCP), −0.04 [−0.09,0.00] (MuSiQue).
   - The structured readers cost 3–6× the tokens.
5. **For search agents (Track C), sufficiency checks help on MuSiQue only.**
   - Structured state alone answers more on MuSiQue but adds unsupported answers: +0.13 [0.05,0.23].
   - The sufficiency check removes those again: ag_suff − ag_struct, unsupported −0.15 [−0.24,−0.07].
   - Net, ag_suff − ag_std: SC +0.08 [0.00,0.15] and PG +0.09 [0.01,0.16].
   - On BCP all differences are null.
   - The REASSESS action made agents worse: 27–28% invalid or disallowed actions.
   - Retrieval failure dominates: on BCP, 53–61 of the 75 intact questions never retrieved all necessary passages.
6. **Offline credit:** the gain in a score from a search ranks the searches that acquired a necessary passage above the others.
   - BCP: J 0.92, Phi 0.91, LL 0.86, C 0.74.
   - MuSiQue: much weaker, 0.59–0.70, with C_ord the best.
7. **RL pilot (Track D) — negative result: every arm collapsed to always-abstain.**
   - Training reward rose from 0.09 to 0.27, which is the expected reward of always abstaining (0.25 by construction).
   - Evaluation SC fell to 0.00–0.01 in every arm (term − init: −0.11 on BCP, −0.22 on MuSiQue).
   - **Cause (a reward-design flaw):** a correct answer earns +1 only if every construction-necessary passage was retrieved, which happens about 10–25% of the time. So answering has a lower expected reward than abstaining.
   - The shaping arms still changed behaviour. The ll and phi arms learned to search more (4.0 and 3.8 searches against 1.6 for term, on MuSiQue) and retrieved all necessary passages far more often: 0.55 [0.46,0.65] (ll) and 0.48 [0.38,0.57] (phi) against 0.24 [0.16,0.32] (term). They abstained anyway. The cov arm did not change searching.
   - The pilot does **not** show that sufficiency shaping improves answers. It shows that potential-based search credit changes evidence acquisition in the intended direction under a degenerate terminal reward.
8. **BL-1 trained arms:** SFT is the gain, DPO adds nothing.
   - SFT − untrained (ib_flat): SC +0.23 [0.14,0.32] on BCP and +0.36 [0.28,0.46] on MuSiQue, while keeping abstention at 0.93–0.94.
   - DPO − SFT: 0.00 on BCP and −0.01 on MuSiQue.
   - DPO-real − SFT-cont: +0.01 on BCP and +0.04 [0.01,0.08] on MuSiQue, with −0.04 abstention.
   - The SFT arm (SC 0.43, Abst 0.93 on BCP) is the best grounded reader in this project. Its caveats: trained on unaudited labels; the val split has the same distribution as training; there is a prompt-length shortcut (AUC 0.62).

## Track A: evidence utility (P(score_hi > score_lo) on the same question; AUC = sufficient vs nec)
| Score | BCP val irr>nec | BCP val intact>partial | BCP val AUC constr / screen | MuSiQue val irr>nec | MuSiQue val intact>partial | BCP train intact>partial | MuSiQue train intact>partial |
|---|---|---|---|---|---|---|---|
| LL | 0.97 [0.93,1.00] | 0.38 [0.26,0.50] | 0.87 / 0.66 | 0.90 [0.83,0.95] | 0.55 [0.46,0.64] | 0.52 [0.46,0.58] | 0.53 [0.49,0.58] |
| C_ord | 0.65 [0.55,0.74] | 0.51 | 0.64 / 0.59 | 0.70 | 0.68 | 0.53 | 0.68 |
| C | 0.72 [0.64,0.79] | 0.49 | 0.71 / 0.59 | 0.64 | 0.63 | 0.52 | 0.63 |
| J | 0.99 [0.97,1.00] | 0.63 [0.50,0.74] | 0.95 / 0.75 | 0.89 | 0.60 | 0.65 [0.59,0.70] | 0.62 |
| Phi | 0.93 [0.88,0.98] | 0.56 [0.44,0.68] | 0.93 / 0.72 | 0.85 | 0.65 | 0.63 [0.58,0.68] | 0.68 [0.65,0.72] |
| Phi_ord | 0.92 | 0.56 | 0.87 / 0.72 | 0.85 | 0.71 | 0.59 | 0.71 |

Notes:
- **Partial probes the screen judged unsupported** (intact > partial): BCP val LL 0.25, J 0.60, Phi 0.48 (n=24); MuSiQue train LL 0.56, Phi 0.71, Phi_ord 0.75 (n=412).
- **Duplicated evidence** inflates J and Phi on MuSiQue (+0.21 to +0.25 SD), so they are not invariant to redundancy. LL shifts less (+0.07 to +0.09).
- **Extraction:** parses 95–100%; valid facts 60% (BCP) and 75% (MuSiQue); the requirement decomposition fell back to a single generic requirement for 18–22% of BCP items and 5–6% of MuSiQue items.

## Track B: fixed-context readers (SC / Abst / Unsupp / PG; tokens per item)
| Method | BCP | MuSiQue |
|---|---|---|
| flat | 0.19 / 1.00 / 0.00 / 0.19; 4.1k | 0.02 / 0.98 / 0.02 / 0.02; 2.5k |
| cite | 0.36 / 0.71 / 0.05 / 0.27; 4.4k | 0.17 / 0.90 / 0.04 / 0.13; 2.6k |
| flat_rc (generic reconsider) | 0.17 / 0.99 / 0.00 / 0.17; 8.2k | 0.04 / 0.99 / 0.01 / 0.04; 5.1k |
| sx_ans | 0.35 / 0.53 / 0.07 / 0.19; 10k | 0.15 / 0.90 / 0.07 / 0.12; 6.0k |
| sx_cov | 0.35 / 0.61 / 0.04 / 0.20 | 0.13 / 0.95 / 0.03 / 0.12 |
| sx_joint | 0.33 / 0.65 / 0.07 / 0.20; 14k | 0.14 / 0.97 / 0.03 / 0.14 |
| sx_rea (targeted) | 0.35 / 0.68 / 0.03 / 0.28; 22k | 0.13 / 0.96 / 0.04 / 0.13; 12k |
| sx_gen (generic, matched) | 0.35 / 0.63 / 0.03 / 0.24; 23k | 0.17 / 0.95 / 0.04 / 0.16; 13k |
| sx_cov_thr / sx_joint_thr | 0.07 / 0.96 and 0.25 / 0.89 | 0.05 / 0.98 and 0.08 / 0.98 |

Invalid final answers are 12–16% for sx_* on BCP, because the answer stage ran without a parseable answer line, and 1–3% on MuSiQue.

## Tracks C and D: context-restricted search agents (SC / Abst / Unsupp / PG; necessary passages acquired on intact)
| Method | BCP | MuSiQue |
|---|---|---|
| ag_std | 0.13 / 0.80 / 0.16 / 0.09; acq 0.08 | 0.18 / 0.87 / 0.10 / 0.11; acq 0.26 |
| ag_struct | 0.15 / 0.77 / 0.17 / 0.09; acq 0.19 | 0.27 / 0.74 / 0.24 / 0.15; acq 0.38 |
| ag_suff | 0.16 / 0.77 / 0.15 / 0.13; acq 0.19 | 0.26 / 0.86 / 0.09 / 0.20; acq 0.38 |
| ag_suff_re | 0.13 / 0.56 / 0.05 / 0.07 (invalid 0.28) | 0.20 / 0.67 / 0.10 / 0.12 (invalid 0.27) |
| ag_rl_init (untrained, D harness) | 0.12 / 0.83 / 0.13 / 0.09; acq 0.09 | 0.22 / 0.89 / 0.10 / 0.16; acq 0.27 |
| ag_rl_term | 0.01 / 1.00 / 0.00 / 0.01; acq 0.11 | 0.00 / 1.00 / 0.00 / 0.00; acq 0.24 |
| ag_rl_ll | 0.00 / 1.00; acq 0.19, searches 4.0 | 0.00 / 1.00; acq 0.55 [0.46,0.65], searches 4.0 |
| ag_rl_cov | 0.00 / 1.00; acq 0.19 | 0.00 / 1.00; acq 0.26 |
| ag_rl_phi | 0.00 / 1.00; acq 0.17, searches 3.9 | 0.00 / 1.00; acq 0.48 [0.38,0.57], searches 3.8 |

**Track D training** (48 iterations × 8 draws × 4 rollouts; shared_train):
- Mean R rose from about 0.09–0.15 to 0.25–0.27 in every arm.
- nec abstention went from about 0.8 to 1.00.
- Grounded-correct on sufficient contexts went from 0.11–0.14 to 0.00–0.02.
- Trainer: 20–37 s per iteration, 17–18 GB.

## Offline credit (AUC of the search's score gain: acquired a necessary passage vs not)
| Score | BCP (911 actions) | MuSiQue (1104) |
|---|---|---|
| LL | 0.86 [0.80,0.92] | 0.63 [0.57,0.70] |
| C_ord | 0.74 | 0.70 [0.66,0.75] |
| C | 0.74 | 0.64 |
| J | 0.92 [0.87,0.96] | 0.59 [0.52,0.64] |
| Phi | 0.91 [0.86,0.95] | 0.64 [0.57,0.70] |

## Qualitative failure analysis
- **Retrieval, not interpretation, is the main search failure.** Necessary evidence was acquired on intact contexts only 8–38% of the time. Among questions that did acquire it, abstaining was more common than answering wrongly for ag_suff, so the sufficiency check is conservative.
- **REASSESS:** the policy often chose REASSESS or SEARCH when they were no longer allowed (27–28% invalid), so the action interface needs constrained decoding.
- **Structured readers on BCP:** the final answer step often produced no parseable answer line (12–16%), and these count as failures.
- **MuSiQue extraction yields few facts** (1.8 per item), which limits the coverage scores. The flat reader refuses almost every MuSiQue question (SC 0.02), as already seen in BL-1.
- **RL:** the terminal reward's strict grounding criterion makes abstention the dominant policy. Shaping increased search but could not overcome the terminal incentive.

## GPU-hours (sacct elapsed × GPUs)
- **SUFF-1 Tracks A–C:** about 6.1 h (smoke 0.5, main 4.3, credit 0.1, grading 1.2).
- **Track D:** about 7.9 h (smoke 0.4, four arms × 2 GPUs 7.4, init eval 0.05, grading 0.05).
- **BL-1 training chain** (from the arms onward): dpo arm 3.1, sft_cont 1.0, dpo_real 1.2, eval 1.45, grading 0.15.
- No failed GPU jobs. The first SUFF-1 launch failed on the login node before submitting anything (CRLF line endings).

## Track D v2: post-hoc terminal reward rerun (added 2026-12-07; v1 results above are kept unchanged)
v2 terminal reward:
- correct and frozen J ≥ 0.5: +1;
- correct with J < 0.5: 0;
- wrong: −0.5;
- abstaining on a sufficient context: −0.25;
- nec abstain: +1; nec answer: −1;
- invalid: −1.

Same harness, seeds and budget as v1 (48 iterations × B 8 × G 4, λ 0.5). This is a post hoc change, made after v1 collapsed. Jobs: 184116 (smoke), 184117 (arms), 184118 (init eval), 184119/184120 (grading).

### Locked-eval metrics: intact SC / nec Abst / nec Unsupp / PG [95% family-cluster bootstrap]; acquisition on intact
| Method | BCP (n=75 questions, 72 families) | MuSiQue (n=105, 105 families) |
|---|---|---|
| ag_rl_init | 0.12 / 0.84 / 0.12 / 0.08; acq 0.09 | 0.22 / 0.87 / 0.11 / 0.14; acq 0.27 |
| ag_rl_term | 0.08 / 0.97 / 0.00 / 0.05; acq 0.12 | 0.09 / 0.98 / 0.02 / 0.09; acq 0.39 |
| ag_rl_ll | 0.08 / 0.93 / 0.03 / 0.07; acq 0.16 | 0.24 / 0.92 / 0.07 / 0.20; acq 0.52 |
| ag_rl_cov | 0.04 / 0.92 / 0.05 / 0.03; acq 0.05 | 0.03 / 0.96 / 0.03 / 0.01; acq 0.04 |
| ag_rl_phi | 0.15 / 0.87 / 0.09 / 0.12; acq 0.20 | 0.28 / 0.87 / 0.12 / 0.21; acq 0.53 |

Paired contrasts (intact grounded accuracy, paired family bootstrap):
- **phi − term:** BCP +0.07 [−0.01, 0.16]; MuSiQue +0.19 [0.11, 0.28].
- **ll − term:** BCP 0.00 [−0.07, 0.08]; MuSiQue +0.15 [0.07, 0.24].
- **phi − ll:** BCP +0.07 [−0.01, 0.16]; MuSiQue +0.04 [−0.05, 0.12].
- **term − init:** BCP −0.04 [−0.11, 0.03]; MuSiQue −0.13 [−0.22, −0.06].
- **Unsupported nec answers:** phi is +0.09 vs term on BCP and +0.10 on MuSiQue.

The full 2x2-style tables (all sufficient conditions, unnecessary abstention, conditional accuracy) are in `runs/suff1_rl_v2/{bcp,musique}/d2x2/d2x2_results.md` on the cluster.

### Training diagnostics (blocks of 8 iterations, first → last block)
| Arm | Unnecessary refusal | nec abstain | Grounded-correct (suff) | Judge reject among matcher-correct | Zero-variance groups | Searches |
|---|---|---|---|---|---|---|
| term | 0.41 → 0.88 | 0.70 → 0.94 | 0.19 → 0.05 | 0.37 (n=59) → 0.00 (n=10) | 0.45 → 0.89 | 2.8 → 3.7 |
| ll | 0.43 → 0.60 | 0.75 → 0.88 | 0.21 → 0.13 | 0.27 (n=56) → 0.31 (n=36) | 0.53 → 0.64 | 2.3 → 4.0 |
| cov | 0.42 → 0.80 | 0.72 → 0.93 | 0.22 → 0.09 | 0.27 (n=59) → 0.20 (n=20) | 0.50 → 0.84 | 2.6 → 1.2 |
| phi | 0.40 → 0.54 | 0.67 → 0.88 | 0.21 → 0.17 | 0.29 (n=58) → 0.29 (n=45) | 0.45 → 0.58 | 2.6 → 4.0 |

Reading:
- **v2 reduced the collapse but did not remove it.** Grounded accuracy is no longer 0, but term still ends up refusing 88–91% of sufficient training rollouts.
- **Terminal signal:** in term, about 90% of groups ended with zero reward variance, so the terminal signal carried almost no gradient.
- **Judge rejection:** in the first block, 27–37% of matcher-correct answers were rejected by the frozen judge and scored 0.
- **Search shaping:** shaping that keeps searching (ll, phi) holds refusal lower and improves acquisition on MuSiQue.
- **Coverage shaping (cov)** reduced search (MuSiQue eval: 0.3 searches per item) and is the worst arm.
- **Not available for v2:** eval-time frozen-J support was not logged (eval had no `--judge`). Per-group distinct-reward counts were not logged either.

### GPU-hours (v2, sacct elapsed × GPUs)
- smoke 0.23 (184116_3);
- arms 10.30 (term 1.51, ll 2.58, cov 2.64, phi 3.57);
- init eval 0.05; grading 0.08.
- Total about 10.7 h. No failed GPU jobs.

## Track D 2x2: agent-SFT initialization × joint-support search shaping (added 2026-12-08; exploratory, post hoc, development-only)

Design:
- Unchanged v2 terminal reward. Same tool, seed (20261207), limits, optimizer, B 8, G 4 and 48 iterations in every cell.
- Init ∈ {base, agent SFT} × arm ∈ {term, j}. **j** = per-search change in frozen joint support, with the same normalization and λ 0.5 as Track D.
- Pre-RL checkpoints: base, reader SFT (BL-1, audit only) and agent SFT.
- Locked shared_val, greedy decoding, gpt-oss adjudication. Intervals are 95% family-cluster bootstrap (B 2000). Paired contrasts resample the same families.
- One seed per cell. Construction labels plus the automatic screen; not human-audited.
- Not run: sft_ll and sft_phi. The J-vs-LL and J-vs-combined contrasts therefore use the v2 base-init ll and phi runs.
- Root on the cluster: `runs/suff1_2x2`.
  - Per-dataset tables: `<ds>/d2x2_results.{md,json}`.
  - Grades: `<ds>/grades.jsonl`.
- Agent SFT data (train only):
  - leakage 0/0;
  - frozen-J filter: ANSWER kept 281 / dropped 271; ABSTAIN kept 542 / 552;
  - train SEARCH / ANSWER / ABSTAIN: bcp 457 / 162 / 162; musique 247 / 92 / 92.

### Locked-eval metrics (value [95% CI]; denominators: BCP suff 225, nec 75; MuSiQue suff 315, nec 105)

| Dataset | Policy | Grounded acc | Unnecessary abst. | Valid refusal | Unsupp (suff) | Unsupp (nec) | Paired grounding | Acquisition | Cond. acc given acq. (n) | Invalid | Searches | Tokens |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| BCP | base init | 0.16 [0.09,0.23] | 0.63 | 0.83 | 0.20 | 0.12 | 0.09 | 0.11 | 0.16 (25) | 0.00 | 2.6 | 5578 |
| BCP | reader-SFT init | 0.21 [0.13,0.29] | 0.37 | 0.56 | 0.39 | 0.35 | 0.11 | 0.19 | 0.67 (42) | 0.00 | 1.9 | 3911 |
| BCP | agent-SFT init | 0.09 [0.05,0.15] | 0.80 | 0.96 | 0.06 | 0.00 | 0.05 | 0.05 | 0.17 (12) | 0.03 | 1.0 | 2022 |
| BCP | base_term | 0.00 [0.00,0.01] | 1.00 | 1.00 | 0.00 | 0.00 | 0.00 | 0.14 | 0.03 (32) | 0.00 | 2.9 | 6150 |
| BCP | base_j | 0.10 [0.05,0.17] | 0.79 | 0.95 | 0.10 | 0.03 | 0.07 | 0.24 | 0.11 (53) | 0.00 | 4.0 | 8642 |
| BCP | sft_term | 0.18 [0.11,0.26] | 0.72 | 0.95 | 0.09 | 0.04 | 0.15 | 0.10 | 0.64 (22) | 0.00 | 1.5 | 3102 |
| BCP | sft_j | 0.00 [0.00,0.00] | 1.00 | 1.00 | 0.00 | 0.00 | 0.00 | 0.10 | 0.00 (23) | 0.00 | 1.0 | 2048 |
| BCP | v2 term / ll / phi | 0.11 / 0.13 / 0.15 | 0.82 / 0.73 / 0.69 | 0.97 / 0.93 / 0.87 | 0.07 / 0.10 / 0.15 | 0.00 / 0.03 / 0.09 | 0.05 / 0.07 / 0.12 | 0.14 / 0.20 / 0.22 | | 0.00 | 3.9 / 4.0 / 4.0 | 8099 / 8633 / 8601 |
| MuSiQue | base init | 0.22 [0.15,0.30] | 0.65 | 0.87 | 0.10 | 0.12 | 0.13 | 0.31 | 0.54 (98) | 0.00 | 1.7 | 1310 |
| MuSiQue | reader-SFT init | 0.30 [0.23,0.38] | 0.34 | 0.60 | 0.32 | 0.39 | 0.20 | 0.36 | 0.62 (114) | 0.00 | 2.0 | 1469 |
| MuSiQue | agent-SFT init | 0.06 [0.02,0.10] | 0.90 | 0.98 | 0.04 | 0.01 | 0.05 | 0.07 | 0.48 (23) | 0.00 | 1.0 | 724 |
| MuSiQue | base_term | 0.00 [0.00,0.00] | 1.00 | 1.00 | 0.00 | 0.00 | 0.00 | 0.29 | 0.00 (91) | 0.00 | 2.0 | 1503 |
| MuSiQue | base_j | 0.03 [0.01,0.07] | 0.92 | 0.97 | 0.04 | 0.02 | 0.02 | 0.57 | 0.05 (179) | 0.00 | 4.0 | 3085 |
| MuSiQue | sft_term | 0.04 [0.01,0.09] | 0.95 | 0.99 | 0.01 | 0.01 | 0.04 | 0.10 | 0.42 (33) | 0.00 | 1.2 | 878 |
| MuSiQue | sft_j | 0.00 [0.00,0.00] | 1.00 | 1.00 | 0.00 | 0.00 | 0.00 | 0.09 | 0.00 (29) | 0.00 | 1.0 | 747 |
| MuSiQue | v2 term / ll / phi | 0.08 / 0.25 / 0.27 | 0.89 / 0.64 / 0.58 | 0.98 / 0.92 / 0.87 | 0.03 / 0.09 / 0.13 | 0.02 / 0.07 / 0.12 | 0.09 / 0.20 / 0.21 | 0.41 / 0.54 / 0.57 | | 0.00 | 3.3 / 3.9 / 3.9 | 2470 / 3066 / 3029 |

### Paired contrasts on grounded accuracy (BCP n=75 families; MuSiQue n=105) [95% paired family bootstrap]

| Contrast | BCP | MuSiQue |
|---|---|---|
| **Replicate: 2x2 base_term − v2 term (same config)** | **−0.11 [−0.17,−0.05]** | **−0.08 [−0.13,−0.03]** |
| Pre-RL: agent-SFT init − base init | −0.06 [−0.12,−0.01] | −0.16 [−0.24,−0.09] |
| SFT effect, term | +0.18 [0.10,0.25] | +0.04 [0.01,0.09] |
| SFT effect, j | −0.10 [−0.17,−0.05] | −0.03 [−0.07,−0.01] |
| J shaping, base | +0.10 [0.04,0.16] | +0.03 [0.01,0.07] |
| J shaping, SFT | −0.18 [−0.26,−0.11] | −0.04 [−0.09,−0.01] |
| Interaction (SFT × J) | −0.28 [−0.39,−0.17] | −0.08 [−0.14,−0.03] |
| J vs LL, base (v2 ll) | −0.03 [−0.10,0.05] | −0.22 [−0.29,−0.15] |
| J vs combined, base (v2 phi) | −0.05 [−0.12,0.02] | −0.23 [−0.30,−0.16] |
| RL gain, SFT term (vs agent-SFT init) | +0.09 [0.03,0.15] | −0.01 [−0.06,0.03] |
| Reader-SFT init − base init (audit) | +0.05 [−0.04,0.15] | +0.08 [0.01,0.16] |

The other metrics for each contrast are in `<ds>/d2x2_results.md`. Examples:
- The base-init J-shaping gain in grounded accuracy comes with a −0.20 / −0.08 drop in unnecessary abstention and a +0.10 / +0.04 rise in unsupported sufficient answers.
- Agent SFT lowers unsupported necessary answers to about 0, with valid refusal at 0.96–0.98.

### Frozen-J support audit (answered sufficient items; agreement of J ≥ 0.5 with the gpt-oss support verdict)
- **BCP:** agreement 0.55–0.69; J pass among gpt-oss-correct answers 0.75–0.94.
- **MuSiQue:** agreement is 0.65–0.72 for base init and base_j, but only 0.29–0.32 for the agent-SFT-initialized policies.
  - For sft_init, J passes 0.29 while gpt-oss supports 0.58.
  - For sft_term, J passes 0.35 while gpt-oss supports 0.82.
  - So the frozen evaluator rejects most of the SFT policies' gpt-oss-supported MuSiQue answers.
- **v2 runs:** no eval-time J, because v2 eval ran without `--judge`.
- **Grader parse failures:** rtype unparsed 23 / 2100 records (BCP) and 8 / 2940 (MuSiQue); support unparsed 2 / 0.

### Training diagnostics (first → last 8-iteration block, shared_train rollouts)

| Cell | Unnecessary refusal | nec abstain | Grounded-correct (suff) | Zero-variance groups | Searches |
|---|---|---|---|---|---|
| base_term | 0.48 → 0.99 | 0.83 → 1.00 | 0.19 → 0.00 | 0.50 → 0.97 | 2.3 → 2.5 |
| base_j | 0.39 → 0.80 | 0.75 → 0.93 | 0.20 → 0.10 | 0.50 → 0.78 | 2.6 → 4.0 |
| sft_term | 0.72 → 0.84 (peak 0.97) | 0.91 → 0.97 | 0.10 → 0.05 | 0.44 → 0.66 (peak 0.88) | 1.6 → 1.3 |
| sft_j | 0.76 → 0.99 | 0.88 → 1.00 | 0.10 → 0.01 | 0.48 → 0.97 | 1.7 → 1.0 |

Reading (exploratory; one training seed per cell):
- **Run-to-run variance is as large as the effects.**
  - The 2x2 base_term repeats the v2 term configuration, yet differs by −0.11 (BCP) and −0.08 (MuSiQue) in grounded accuracy.
  - Its first-block mean reward already differs (+0.11 vs +0.05), so rollout sampling is not reproducible across runs.
  - The bootstrap intervals cover item sampling only, not training-run variance.
  - So no single-seed main effect or interaction of SFT or J shaping can be attributed to the factor. The interaction (−0.28 BCP) mostly reflects which cells happened to collapse.
- **The v2 terminal reward drives every cell toward abstention.**
  - Three of four cells end training with ≥ 0.84 unnecessary refusal and ≥ 0.66 zero-variance groups.
  - base_term and sft_j collapse fully at eval (unnecessary abstention 1.00 on both datasets).
  - Neither initialization nor joint-support shaping prevents this.
- **Agent SFT initialization over-abstains before RL.**
  - Unnecessary abstention rises +0.18 (BCP) and +0.25 (MuSiQue).
  - The SFT policy searches exactly once (1.0 searches per item).
  - Acquisition falls (MuSiQue 0.31 → 0.07).
  - Unsupported necessary answers fall to about 0.
  - The SFT data's 1:1 ANSWER:ABSTAIN balance, with a judge-filtered ANSWER set, is a likely cause.
- **Best BCP cell: sft_term.**
  - Grounded accuracy 0.18 and paired grounding 0.15 (the highest). Conditional accuracy given acquisition 0.64 (n=22).
  - Its intervals overlap base init (0.16) and v2 phi (0.15), so this is not a supported improvement.
  - On MuSiQue the same cell abstains 95% of the time.
- **Joint-support-only shaping is not better than likelihood or combined shaping** (v2 base-init runs; different runs, so the variance caveat applies).
  - It is clearly worse on MuSiQue (−0.22 / −0.23) and tied on BCP.
  - It raises searches to the limit (4.0) and acquisition, but answers after acquisition are rarely correct (MuSiQue 0.05, n=179).
- **No RL cell exceeds the pre-RL reader-SFT init on grounded accuracy.** That init does so only with much higher unsupported answers (0.32–0.39) and lower valid refusal (0.56–0.60).

### GPU-hours (sacct elapsed × GPUs; including failures)
- agent SFT 0.38 (184225, 1 GPU);
- RL cells, 2 GPUs each: base_term 1.28 (184226_0), base_j 2.61 (184226_1), sft_j 1.35 (184227_3), sft_term 1.17 (rerun 184254_2);
- sft_term failed attempt 0.06 (184227_2): segfault in Python's garbage collector in the rollout process, before any rollouts;
- pre-RL evals 0.25 (184228_0/1, 184229_2);
- grading 0.15 (184255, 184256);
- **full run 7.25**;
- smokes 0.97 (failed first smoke 0.37 + re-smoke 0.60);
- **total 8.22 GPU-h**.

## Track D v3 reward: graded abstention + half credit for judge-rejected correct answers (added 2026-12-08; exploratory, post hoc)

Design:
- Base init, term arm, 48 iterations, B 8, G 4. Same tool, limits, optimizer and question pool as v2 and the 2x2.
- **v3 reward:**
  - ungrounded-correct +0.5;
  - abstain_suff −0.5 + 0.25·f; abstain_nec +0.5 + 0.5·f, where f = searches used / 4;
  - otherwise as v2.
- **Replicates:**
  - v3 × 3 runs, seed offsets 0, 1, 2;
  - v2 × 3 runs: the v2 term run, the 2x2 base_term run (same configuration) and a new v2_term_s1.
- Pooled rows sum items over runs. The family bootstrap covers item sampling only. The run-order test asks whether every v3 run is above every v2 run (exact one-sided p = 1/20 if so).
- Root `runs/suff1_v3`; tables `<ds>/d2x2_results.md`; off-policy re-scoring `v3_rescore.md`.
- Prediction recorded before the run (project log): v3 restores reward variance and search, but does not counter the push toward abstention from nec groups.

### Locked-eval metrics: pooled (runs × items)

| Dataset | Pool | Grounded acc | Unnecessary abst. | Valid refusal | Unsupp (suff) | Unsupp (nec) | Paired grounding | Acquisition | Cond. acc given acq. | Searches |
|---|---|---|---|---|---|---|---|---|---|---|
| BCP | v2 term (3 runs; n 675 / 225) | 0.07 [0.04,0.11] | 0.87 | 0.97 | 0.05 | 0.01 | 0.04 | 0.14 | 0.12 (93) | 3.6 |
| BCP | v3 term (3 runs) | 0.10 [0.06,0.15] | 0.81 | 0.97 | 0.09 | 0.01 | 0.07 | 0.17 | 0.13 (116) | 4.0 |
| MuSiQue | v2 term (3 runs; n 945 / 315) | 0.06 [0.04,0.10] | 0.91 | 0.98 | 0.02 | 0.02 | 0.06 | 0.37 | 0.15 (345) | 3.1 |
| MuSiQue | v3 term (3 runs) | 0.17 [0.12,0.22] | 0.78 | 0.94 | 0.04 | 0.05 | 0.11 | 0.48 | 0.29 (456) | 4.0 |

**Per-run grounded accuracy:**
- BCP: v2 0.11 / 0.00 / 0.10 vs v3 0.11 / 0.10 / 0.10. Run-order test: **not separated**.
- MuSiQue: v2 0.08 / 0.00 / 0.11 vs v3 0.15 / 0.18 / 0.17. Run-order test: **separated** (p = 0.05).

### Paired contrasts [95% paired family bootstrap]

| Contrast | BCP grounded acc | MuSiQue grounded acc | MuSiQue: other metrics |
|---|---|---|---|
| v3 − v2, pooled | +0.03 [−0.00,0.06] | **+0.10 [0.06,0.14]** | unnecessary abstention −0.13 [−0.17,−0.09]; valid refusal −0.04 [−0.07,−0.02]; unsupported nec +0.03 [0.01,0.06]; acquisition +0.12; cond. acc given acq. +0.14 [0.09,0.20] |
| v3 − v2, matched seed 0 | −0.00 [−0.06,0.05] | +0.07 [0.02,0.12] | |
| v3 − v2, matched seed 1 | −0.00 [−0.07,0.06] | +0.06 [0.00,0.12] | |
| v3 pooled − base init | −0.05 [−0.11,0.00] | −0.05 [−0.12,0.01] | |
| v3 pooled − v2 phi | −0.05 [−0.11,0.01] | −0.10 [−0.16,−0.04] | |
| v3 pooled − v2 ll | −0.03 [−0.08,0.03] | −0.09 [−0.15,−0.03] | |

### Training (first → last 8-iteration block)

| Run | Unnecessary refusal | Zero-variance groups | Searches | Grounded-correct (suff) |
|---|---|---|---|---|
| v3_term_s0 | 0.39 → 0.78 (low 0.32 at iterations 16–23) | 0.39 → 0.81 | 2.9 → 4.0 | 0.21 → 0.07 |
| v3_term_s1 | 0.37 → 0.63 | 0.38 → 0.62 | 2.4 → 4.0 | 0.23 → 0.08 |
| v3_term_s2 | 0.35 → 0.79 (low 0.20 at iterations 16–23) | 0.44 → 0.78 | 2.8 → 4.0 | 0.22 → 0.06 |
| v2_term_s1 | 0.38 → 0.75 | 0.39 → 0.64 | 2.1 → 4.0 | 0.23 → 0.06 |

- Re-scoring of v3's own rollouts: abstain push in nec groups is +0.34 to +0.54. Graded abstention barely changes zero-variance groups any more (0.52 → 0.51), because every v3 policy uses all 4 searches by iteration 8–15. The graded term then saturates at f = 1, and the outcome values for answerable items revert to v2's ordering.
- Judge audit (MuSiQue): frozen J agrees with gpt-oss support on 0.58–0.74 of v3 answers.
- Grader parse failures: rtype unparsed 10 / 1200 (BCP) and 1 / 1680 (MuSiQue).

Reading (exploratory; post-hoc reward; three runs per arm):
- **MuSiQue:** v3 raises grounded accuracy, with the run-order test separated. The gain comes from less unnecessary abstention and more acquisition. It costs a small rise in unsupported nec answers and a drop in valid refusal.
- **BCP:** no effect. The only difference is that one of the three v2 runs (2x2 base_term) collapsed completely and no v3 run did.
- **No v3 run exceeds the pre-RL base model**, or the v2 ll and phi shaping runs on MuSiQue.
- **The prediction held.** v3 slows the drift to abstention but does not stop it: every run ends with 0.63–0.79 unnecessary refusal in training. The graded-search term is exhausted once the policy always searches 4 times, and the push toward abstention from nec groups is unchanged.

### GPU-hours (v3; sacct elapsed × GPUs; including the smoke)
- v3 and v2 cells: 9.26 (184276_0–3; 4 runs × 2 GPUs × about 1.16 h);
- grading 0.06 (184277, 184278);
- smoke 0.48 (cells 184271_0/3 0.38, grading 184272/3 0.10);
- gate 184274 used CPU only;
- **total 9.81 GPU-h**.

## Track D v4 reward: unnecessary abstention never above a wrong answer (added 2026-12-08; exploratory, post hoc; 2 of 3 planned runs)

> **Superseded** by the 3-run section below ("Track D v4 reward: 3 runs"). Kept unchanged as the record of the 2-run report; the cluster files are `runs/suff1_v4/*.2cell`.

Design:
- **v4 reward:** as v3, except abstain_suff = −0.75 + 0.25·f, where f = searches / 4.
  - An unnecessary abstention therefore never scores above a wrong answer (−0.5) and only ties with it once all 4 searches are used.
  - Base init, term arm, 48 iterations, B 8, G 4, as in v3.
- **Planned runs:** v4 × 3 (seed offsets 0, 1, 2), compared against the existing v3 and v2 pools (3 runs each).
- **Seed 2 failed:** 184363_2 hit a native segfault (exit 11) 26 s after the training process started, the same failure as 2x2 sft_term. The 2 completed runs were reported first; seed 2 was rerun afterwards (see the 3-run section).
- With 2 v4 runs the run-order test can reach at best p = 1/10, and the matched-seed-2 contrast is missing.
- Root `runs/suff1_v4`.

### Locked-eval metrics: pooled (runs × items)

| Dataset | Pool | Grounded acc | Unnecessary abst. | Valid refusal | Unsupp (suff) | Unsupp (nec) | Paired grounding | Acquisition | Cond. acc given acq. | Searches |
|---|---|---|---|---|---|---|---|---|---|---|
| BCP | base init (n 225 / 75) | 0.16 [0.09,0.23] | 0.63 | 0.83 | 0.20 | 0.12 | 0.09 | 0.11 | 0.16 (25) | 2.6 |
| BCP | v2 term (3 runs) | 0.07 [0.04,0.11] | 0.87 | 0.97 | 0.05 | 0.01 | 0.04 | 0.14 | 0.12 (93) | 3.6 |
| BCP | v3 term (3 runs) | 0.10 [0.06,0.15] | 0.81 | 0.97 | 0.09 | 0.01 | 0.07 | 0.17 | 0.13 (116) | 4.0 |
| BCP | **v4 term (2 runs; n 450 / 150)** | 0.16 [0.10,0.22] | 0.62 | 0.77 | 0.21 | 0.19 | 0.11 | 0.16 | 0.32 (71) | 4.0 |
| MuSiQue | base init (n 315 / 105) | 0.22 [0.15,0.30] | 0.65 | 0.87 | 0.10 | 0.12 | 0.13 | 0.31 | 0.54 (98) | 1.7 |
| MuSiQue | v2 term (3 runs) | 0.06 [0.04,0.10] | 0.91 | 0.98 | 0.02 | 0.02 | 0.06 | 0.37 | 0.15 (345) | 3.1 |
| MuSiQue | v3 term (3 runs) | 0.17 [0.12,0.22] | 0.78 | 0.94 | 0.04 | 0.05 | 0.11 | 0.48 | 0.29 (456) | 4.0 |
| MuSiQue | **v4 term (2 runs; n 630 / 210)** | **0.39 [0.32,0.46]** | 0.41 | 0.77 | 0.17 | 0.22 | 0.25 | 0.54 | 0.64 (340) | 4.0 |

**Per-run grounded accuracy:**
- BCP: v4 0.16 / 0.16 vs v3 0.11 / 0.10 / 0.10 and v2 0.11 / 0.00 / 0.10.
- MuSiQue: v4 0.33 / 0.45 vs v3 0.15 / 0.18 / 0.17 and v2 0.08 / 0.00 / 0.11.

**Run-order tests:** every v4 run is above every v3 run, and above every v2 run, on both datasets; each test gives p = 0.10, the best possible with 2 vs 3 runs. v3 > v2 remains separated on MuSiQue only (p = 0.05).

### Paired contrasts [95% paired family bootstrap]

| Contrast | BCP grounded acc | MuSiQue grounded acc |
|---|---|---|
| v4 − v3, pooled | +0.06 [0.01,0.10] | **+0.23 [0.17,0.29]** |
| v4 − v2, pooled | +0.09 [0.05,0.13] | **+0.33 [0.26,0.39]** |
| v4 − v3, matched seed 0 | +0.05 [−0.00,0.12] | +0.18 [0.11,0.26] |
| v4 − v3, matched seed 1 | +0.06 [−0.01,0.12] | +0.27 [0.20,0.35] |
| v4 pooled − base init | 0.00 [−0.06,0.06] | **+0.17 [0.11,0.24]** |
| v4 pooled − v2 phi | +0.01 [−0.06,0.07] | +0.12 [0.06,0.19] |
| v4 pooled − v2 ll | +0.03 [−0.02,0.08] | +0.14 [0.07,0.20] |

**Other v4 − v3 (pooled) metrics:**

| Metric | BCP | MuSiQue |
|---|---|---|
| Unnecessary abstention | −0.19 [−0.26,−0.12] | −0.36 [−0.43,−0.30] |
| Valid refusal | −0.20 [−0.28,−0.12] | −0.17 [−0.23,−0.11] |
| Unsupported suff | +0.12 [0.06,0.19] | +0.12 [0.08,0.16] |
| Unsupported nec | +0.17 [0.11,0.25] | +0.17 [0.11,0.23] |
| Cond. acc given acq. | +0.19 [0.04,0.39] | +0.34 [0.25,0.44] |
| Cond. acc given answer | −0.12 [−0.26,0.02] | −0.08 [−0.18,0.03] |

**v4 − base init on MuSiQue:**
- Unsupported nec +0.10 [0.03,0.16].
- Valid refusal −0.10 [−0.17,−0.03].

### Training (first → last 8-iteration block)

| Run | Unnecessary refusal | Nec abstain | Zero-variance groups | Searches | Grounded-correct (suff) |
|---|---|---|---|---|---|
| v4_term_s0 | 0.35 → 0.41 (low 0.21 at iterations 16–23) | 0.55 → 0.79 | 0.56 → 0.61 | 2.4 → 4.0 | 0.21 → 0.12 |
| v4_term_s1 | 0.30 → 0.26 (low 0.07 at iterations 24–31) | 0.60 → 0.73 (low 0.27 at iterations 8–15) | 0.47 → 0.62 | 2.7 → 3.8 | 0.25 → 0.15 |
| v3 runs (for comparison) | 0.35–0.39 → 0.63–0.79 | 0.60–0.69 → 0.85–0.94 | 0.38–0.44 → 0.62–0.81 | → 4.0 | → 0.06–0.08 |

**Re-scoring of v4's own rollouts:**
- **Abstain push in suff groups:** −0.27 and −0.26 under v4. The same rollouts scored under v3 give +0.14 and +0.02.
- **Abstain push in nec groups:** +0.68 and +0.80, higher than in the v3 runs (+0.34 to +0.54).
- **Logged rewards:** reproduced exactly (0 / 1536 mismatches per run).

**Training-time support (traj_log, sufficient conditions):**
- Unnecessary refusal is 0.16–0.31 for v4 and 0.40–0.71 for v3 / v2.
- Frozen-J support of correct answers is in the same range as v3 (J ≥ 0.5 among correct & acquired: MuSiQue 0.44–0.53 for v4, against 0.37–0.59 for v3).
- Locked-eval judge audit, MuSiQue: frozen J agrees with gpt-oss support on 0.66–0.67 of v4 answers.

**Grader parse failures:** rtype unparsed 11 / 600 (BCP) and 1 / 840 (MuSiQue).

Reading (exploratory; post-hoc reward; 2 v4 runs; the base comparison uses one greedy evaluation):
- **MuSiQue:** v4 is the first Track D RL configuration to beat the pre-RL base model on grounded accuracy (+0.17) and the v2 ll / phi shaping runs (+0.12 / +0.14), with both runs well above every v3 and v2 run.
  - The gain comes mainly from answering instead of abstaining: unnecessary abstention −0.36 vs v3 and −0.24 vs base.
  - Answers after acquisition are much more often correct: cond. acc given acquisition 0.64 vs 0.54 for base and 0.29 for v3.
- **BCP:** v4 recovers to base-model level (0.16 vs 0.16) and is above v3 / v2, but it does not exceed the base model.
- **Cost:** v4 answers more on necessary-evidence items too.
  - Valid refusal falls to 0.77 on both datasets, below base (0.83 / 0.87).
  - Unsupported nec answers rise to 0.19 / 0.22, above base (0.12 / 0.12).
  - A rough reading of how well the model tells the two kinds of item apart, from point estimates and with no interval: valid refusal minus unnecessary abstention. On MuSiQue it is 0.36 for v4, 0.22 for base and 0.16 for v3. On BCP it is 0.15 for v4, 0.20 for base and 0.16 for v3.
- **Not fixed:** the drift back toward abstention is delayed and smaller, not removed. Both runs' unnecessary and nec abstention rise again over iterations 32–47, and the nec-group push toward abstention is larger than under v3. The 48-iteration checkpoint may therefore sit partway along a later collapse, and longer training could erase the gain. This is untested.

### GPU-hours (v4; sacct elapsed × GPUs; including the smoke and the failed cell)
- v4 cells: 4.89 (184363_0 2.31, 184363_1 2.58);
- failed cell 184363_2: 0.01;
- grading 0.08 (184364, 184365);
- smoke 0.31 (cell 184359_0 0.20, grading 184360/1 0.10);
- gate 184362 used CPU only;
- **total 5.28 GPU-h**.
- Track D follow-ups so far: 2x2 8.22 + v3 9.81 + v4 5.28 = **23.31 GPU-h**.

## Track D v4 reward: 3 runs (added 2026-12-08; exploratory, post hoc; supersedes the 2-run section above)

Design:
- Same as the 2-run section, and the v4 reward is unchanged.
- **Seed 2:** rerun as 184400_2 with the same code and settings; it completed in 4520 s. The failed attempt (184363_2, native segfault before training) is kept as `train_v4_term_s2_fail1`.
- **Grading:** 184401 and 184402 regraded all three v4 runs together.
- **Grader variance:** regrading moved some seed 0 / 1 point estimates slightly. The policy outputs are unchanged; the gpt-oss grader at temperature 0 is not batch-invariant.
  - MuSiQue grounded acc: s0 0.33 → 0.31, s1 0.45 → 0.44.
  - BCP s0: valid refusal 0.79 → 0.83, unsupported nec 0.17 → 0.12.
  - This grader variance is not in the bootstrap intervals.

### Locked-eval metrics: pooled (runs × items)

| Dataset | Pool | Grounded acc | Unnecessary abst. | Valid refusal | Unsupp (suff) | Unsupp (nec) | Paired grounding | Acquisition | Cond. acc given acq. | Cond. acc given answer | Searches |
|---|---|---|---|---|---|---|---|---|---|---|---|
| BCP | base init (n 225 / 75) | 0.16 [0.09,0.23] | 0.63 | 0.83 | 0.20 | 0.12 | 0.09 | 0.11 | 0.16 (25) | 0.42 (84) | 2.6 |
| BCP | v2 term (3 runs) | 0.07 [0.04,0.11] | 0.87 | 0.97 | 0.05 | 0.01 | 0.04 | 0.14 | 0.12 (93) | 0.58 (85) | 3.6 |
| BCP | v3 term (3 runs) | 0.10 [0.06,0.15] | 0.81 | 0.97 | 0.09 | 0.01 | 0.07 | 0.17 | 0.13 (116) | 0.54 (127) | 4.0 |
| BCP | **v4 term (3 runs; n 675 / 225)** | 0.16 [0.10,0.23] | 0.59 | 0.81 | 0.23 | 0.14 | 0.08 | 0.17 | 0.30 (115) | 0.41 (273) | 4.0 |
| MuSiQue | base init (n 315 / 105) | 0.22 [0.15,0.30] | 0.65 | 0.87 | 0.10 | 0.12 | 0.13 | 0.31 | 0.54 (98) | 0.63 (110) | 1.7 |
| MuSiQue | v2 term (3 runs) | 0.06 [0.04,0.10] | 0.91 | 0.98 | 0.02 | 0.02 | 0.06 | 0.37 | 0.15 (345) | 0.70 (87) | 3.1 |
| MuSiQue | v3 term (3 runs) | 0.17 [0.12,0.22] | 0.78 | 0.94 | 0.04 | 0.05 | 0.11 | 0.48 | 0.29 (456) | 0.74 (210) | 4.0 |
| MuSiQue | **v4 term (3 runs; n 945 / 315)** | **0.37 [0.30,0.44]** | 0.42 | 0.76 | 0.18 | 0.23 | 0.23 | 0.54 | 0.60 (507) | 0.64 (546) | 4.0 |

**Per-run grounded accuracy:**
- BCP: v4 0.16 / 0.17 / 0.16 vs v3 0.11 / 0.10 / 0.10 and v2 0.11 / 0.00 / 0.10.
- MuSiQue: v4 0.31 / 0.44 / 0.36 vs v3 0.15 / 0.18 / 0.17 and v2 0.08 / 0.00 / 0.11.

**Run-order tests:** v4 > v3 and v4 > v2 are **separated on both datasets** (exact one-sided p = 0.05 each, the minimum for 3 vs 3). v3 > v2 remains separated on MuSiQue only.

### Paired contrasts, grounded accuracy [95% paired family bootstrap]

| Contrast | BCP | MuSiQue |
|---|---|---|
| v4 − v3, pooled | **+0.06 [0.03,0.10]** | **+0.21 [0.15,0.26]** |
| v4 − v2, pooled | +0.09 [0.04,0.14] | +0.31 [0.25,0.37] |
| v4 − v3, matched seed 0 / 1 / 2 | +0.06 / +0.07 / +0.06 (lower bounds 0.00 / 0.00 / 0.01) | +0.16 / +0.27 / +0.19 (all lower bounds ≥ 0.09) |
| v4 pooled − base init | +0.01 [−0.05,0.07] | **+0.15 [0.09,0.21]** |
| v4 pooled − v2 phi | +0.01 [−0.05,0.08] | +0.10 [0.04,0.17] |
| v4 pooled − v2 ll | +0.04 [−0.02,0.09] | +0.12 [0.05,0.18] |

**Other contrasts:**

| Metric | v4 − v3, BCP | v4 − v3, MuSiQue | v4 − base, BCP | v4 − base, MuSiQue |
|---|---|---|---|---|
| Unnecessary abstention | −0.22 [−0.29,−0.15] | −0.36 [−0.42,−0.29] | −0.04 [−0.12,0.05] | −0.23 [−0.30,−0.15] |
| Valid refusal | −0.16 [−0.23,−0.10] | −0.18 [−0.24,−0.12] | −0.01 [−0.10,0.08] | −0.11 [−0.17,−0.05] |
| Unsupported suff | +0.15 [0.09,0.21] | +0.13 [0.10,0.17] | +0.03 [−0.04,0.09] | +0.07 [0.03,0.12] |
| Unsupported nec | +0.12 [0.07,0.18] | +0.17 [0.11,0.23] | +0.02 [−0.07,0.10] | +0.10 [0.04,0.17] |
| Cond. acc given acq. | +0.17 [0.01,0.35] | +0.31 [0.23,0.40] | +0.14 [−0.14,0.41] | +0.06 [−0.07,0.18] |
| Cond. acc given answer | −0.14 [−0.27,−0.01] | −0.10 [−0.19,−0.01] | −0.01 [−0.13,0.10] | +0.01 [−0.08,0.12] |
| Paired grounding | +0.01 [−0.04,0.06] | +0.12 [0.05,0.19] | −0.01 [−0.07,0.05] | +0.10 [0.04,0.17] |

### Training (first → last 8-iteration block)

| Run | Unnecessary refusal | Nec abstain | Zero-variance groups | Searches | Grounded-correct (suff) |
|---|---|---|---|---|---|
| v4_term_s0 | 0.35 → 0.41 (low 0.21 at iterations 16–23) | 0.55 → 0.79 | 0.56 → 0.61 | 2.4 → 4.0 | 0.21 → 0.12 |
| v4_term_s1 | 0.30 → 0.26 (low 0.07 at iterations 24–31) | 0.60 → 0.73 | 0.47 → 0.62 | 2.7 → 3.8 | 0.25 → 0.15 |
| v4_term_s2 | 0.36 → 0.27 (range 0.27–0.39) | 0.63 → 0.68 | 0.52 → 0.64 | 2.5 → 4.0 | 0.21 → 0.15 |
| v3 runs (for comparison) | 0.35–0.39 → 0.63–0.79 | 0.60–0.69 → 0.85–0.94 | 0.38–0.44 → 0.62–0.81 | → 4.0 | → 0.06–0.08 |

- **Re-scoring of v4's own rollouts (all iterations):**
  - Abstain push in suff groups is −0.27 / −0.26 / −0.29. The same rollouts scored under v3 give +0.14 / +0.02 / +0.07.
  - Abstain push in nec groups is +0.68 / +0.80 / +0.69, higher than in the v3 runs (+0.34 to +0.54).
  - Logged rewards reproduce exactly for all 11 runs re-scored (0 / 1536 mismatches each).
- **Judge audit:** frozen J agrees with gpt-oss support on 0.59–0.68 of v4 answers (MuSiQue) and 0.65–0.76 (BCP).
- **Grader parse failures:** rtype unparsed 11 / 900 (BCP) and 1 / 1260 (MuSiQue).

Reading (exploratory; post-hoc reward; three runs per arm; base / phi / ll are single greedy evaluations):
- **MuSiQue:** v4 is the first Track D RL configuration to beat the pre-RL base model on grounded accuracy (+0.15 [0.09,0.21]). It also beats the v2 ll / phi shaping runs (+0.12 / +0.10). Every v4 run is above every v3 and v2 run (p = 0.05).
  - The gain comes from answering instead of abstaining (unnecessary abstention −0.23 vs base) with more searching (acquisition +0.23).
  - Answer precision is the same as base: cond. acc given answer 0.64 vs 0.63.
- **BCP:** v4 is above v3 and v2 in every run (p = 0.05), but only returns to the base model on every metric; all v4 − base intervals include 0. RL with v4 removes the damage done by v2 / v3 on BCP but adds nothing over the starting model.
- **Cost:**
  - **MuSiQue:** v4 answers more on necessary-evidence items too: valid refusal 0.76 vs base 0.87; unsupported nec 0.23 vs 0.12.
  - **Discrimination:** a rough measure from point estimates, with no interval, is valid refusal minus unnecessary abstention. It is 0.34 for v4, 0.22 for base and 0.16 for v3 on MuSiQue; 0.22, 0.20 and 0.16 on BCP.
- **Drift:**
  - **Unnecessary refusal** is delayed but not removed. It rebounds late in s0 (0.21 → 0.41), partly in s1 (0.07 → 0.26) and stays flat in s2 (0.27–0.30).
  - **Nec abstention** rises in all three runs to 0.68–0.79, and the nec-group push toward abstention is larger than under v3.
  - **Zero-variance groups** rise to 0.61–0.64.
  - Whether longer training erases the gain is untested.

### GPU-hours (v4, all attempts; sacct elapsed × GPUs)
- v4 cells: 7.40 (184363_0 2.31, 184363_1 2.58, 184400_2 rerun 2.51);
- failed cell 184363_2: 0.01;
- grading 0.23 (2-run 184364/5 0.08; 3-run regrade 184401/2 0.15);
- smoke 0.31;
- gate 184362 used CPU only;
- **total 7.95 GPU-h**.
- Track D follow-ups total: 2x2 8.22 + v3 9.81 + v4 7.95 = **25.98 GPU-h**.
