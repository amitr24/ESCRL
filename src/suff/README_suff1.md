# SUFF-1: sufficiency-aware evidence state and credit (exploratory, development-only)

**Requested by AMIT on 2026-12-07** ("Overnight experiment: Sufficiency-aware credit assignment for search agents").

- **Data:** development data only, from shared_v1 (BCP and MuSiQue-Full train). Tracks B and C, the main Track A run and the credit analysis use `shared_val`. Track A is also repeated on `shared_train`.
- **Labels:** construction labels plus the automatic gpt-oss support screen. They are not human-audited.
- **Backbone:** Qwen2.5-7B-Instruct @a09a3545, used for every role (extraction, assessment, policy, and the frozen evaluator). Temperature is 0.
- **Not touched:** locked manifests (bcp_eval, the fresh MuSiQue pairs) are never read, the preregistration is unchanged, and BL-1 code, runs and checkpoints are left alone. The code runs from `code/suff1`.

## What was implemented (`suff_core.py`, `suff_run.py`)
### State objects
Three objects are kept as plain JSON:
- **Q (requirements):** a gold-blind decomposition into constraints over `ANS` and the shared linking variables `X1…`.
- **E (raw evidence):** the passage list, where position is the source identity.
- **Z (structured evidence):** facts, each with the constraint it addresses, its variable bindings, its passage, an exact quote, and a status of supports, partial or contradicts.

Every fact is **mechanically validated**: the constraint ID must exist, the passage ID must be in range, and the quote must appear verbatim in that passage (case- and whitespace-insensitive; segments split on `...` are each checked). Only valid facts count. Semantic support is judged separately by gpt-oss.

### Scores
- **C_ord (ordinary coverage):** the fraction of constraints with at least one valid supporting fact.
- **C (assignment-consistent coverage):** the maximum, over joint assignments of the shared variables with `ANS = a`, of the fraction of constraints satisfied by a valid supporting fact whose bindings agree with that assignment. Values match after normalisation or by whole-word containment.
- **J (direct joint support):** P(Yes)/(P(Yes)+P(No)) from the backbone's first-token log-probabilities. The question asked is whether the passages taken together establish `a`, with the instruction to check entity consistency, ambiguity and contradiction, and that a bare mention is not enough.
- **Phi:** `0.5 C + 0.5 J`.
- **LL:** the teacher-forced mean log-probability of a\* under a neutral reader prompt (vLLM `prompt_logprobs`). It is not a verbalised confidence.

The extraction, J and LL prompts share the same `Passages:` prefix, so prefix caching is shared and the evidence is identical across arms. Candidates at inference come only from `ANS` bindings observed in valid facts; a\* is never shown.

### Tracks
- **Track A:** every score on the same contexts:
  - the four existing conditions: intact, nec, irr and restored;
  - two development-only probes. `partial` keeps the answer-bearing passage but removes other required evidence: BCP's existing `joint2` construction, and for MuSiQue the non-answer supporting paragraphs are removed. `dup` is intact plus a verbatim duplicate of a necessary passage.
  - The probes are screened by gpt-oss (`suff_label.py`).
- **Track B:** fixed-context readers, in the BL-1 record schema and graded by `bl_grade.py`:
  - `flat` is ib_flat and `cite` is ib_cite (BL-1).
  - `flat_rc` is flat followed by a generic "reconsider" turn: 2 calls.
  - `sx_ans`: Q → Z → answer from Z plus the passages.
  - `sx_cov`: as sx_ans, plus a consistent-coverage report of the gold-blind candidates.
  - `sx_joint`: as sx_ans, plus a joint-support report (J on the top 2 candidates).
  - `sx_cov_thr` and `sx_joint_thr` are mechanical decisions (C = 1, or J ≥ 0.5) with no extra calls.
  - `sx_rea` is targeted reassessment: the unresolved constraints and the failed joint check are fed back, then re-extraction, re-check and answer.
  - `sx_gen` is the **budget-matched generic** re-extraction: same trigger, same downstream calls, no targeted information.
  - Shared stages run once and are charged to every method that uses them.
- **Track C:** search agents with the same tool (BM25 over the condition's passages, top 3), at most 4 searches and at most 7 steps, all with the same backbone:
  - `ag_std` sees the raw passages;
  - `ag_struct` adds Q and Z, re-extracted whenever the evidence changes;
  - `ag_suff` adds a coverage report and a gold-blind J report;
  - `ag_suff_re` adds a REASSESS action (targeted).
  - Answer support is judged on the passages actually retrieved.
  - Acquisition is measured as whether all construction-necessary passages were retrieved. Failures are split into retrieval failure, acquired-but-abstained, and acquired-but-wrong or unsupported.
- **Track D (RL pilot):**
  - **Arms:** four arms (`term`, `ll`, `cov`, `phi`) that differ only in the per-search shaping reward. They share initialisation, questions, sampling seeds, rollout counts, optimizer and step limits, and use a frozen base-model evaluator.
  - **Policy and trainer:** the policy is Qwen2.5-7B-Instruct with a LoRA adapter (r16), rolled out with vLLM LoRA on GPU 0. The trainer runs on GPU 1 in venv_train and exchanges data with the rollout process through files. Adapters are saved every iteration (resumable).
  - **Evaluation:** each trained adapter, and the untrained policy (`ag_rl_init`), is evaluated greedily on `shared_val` with the Track C harness and graded identically.
- **Offline credit analysis** (complements Track D): for each search action in a Track C intact trajectory, `r_t = s(E_{t+1}, a*) − s(E_t, a*)` for every score, with the untrained backbone as the frozen evaluator. The test is whether r_t ranks searches that newly retrieve a necessary passage above those that do not.

## Deviations from the request
1. **Track D is a small RL pilot, not a full framework** (`track_d.py`, `d_trainer.py`). It uses REINFORCE with GRPO group-normalised terminal advantages and one on-policy optimizer step per iteration, with no PPO ratio clipping and no KL penalty. The policy's mean action log-probability is logged to monitor drift.
   - **Scale:** 48 iterations × 8 (question, condition) draws × 4 rollouts, mixing BCP and MuSiQue `shared_train`.
   - **Terminal reward and shaping:** defined in the `track_d.py` header. Shaping is applied per search action (not return-to-go) and scaled by the batch SD of the gains, so the shaping magnitude is matched across arms.
   - **Frozen evaluator:** the base model without the adapter.
   - **Correctness in the reward** comes from the string matcher, not the judge. Grounding is the mechanical "all construction-necessary passages retrieved".
2. **Track C uses BL-1's context-restricted search** over each condition's passages, not the full BCP corpus through `corpus_view.py`:
   - the shared_v1 interventions are defined on those passage sets;
   - MuSiQue has no corpus index;
   - wiring condition blocking into the corpus index was out of scope for one night.
3. **The 'incorrect entity join' probes were not constructed.** The consistent-vs-ordinary coverage contrast is still tested mechanically in unit tests, and through C vs C_ord on real data.
4. **J is a judgment by the same backbone**, so it is not independent of the policy. Track C and the credit analysis use it frozen.
5. **Matched budget:** sx_rea and sx_gen are matched exactly. The structured agents use more calls than ag_std (extraction and J), which is reported as calls and tokens per item. Budget-matching against ag_std is via equal search and step limits, not equal tokens.
6. The decision thresholds (C = 1, J ≥ 0.5) and all prompts were fixed before any GPU run; none were tuned.

## Track D 2x2 follow-up (prepared 2026-12-07; not run; development-only, post-hoc v2 terminal reward)
- **Design:** initialization {base LoRA, agent-SFT LoRA} × search shaping {terminal only (`term`), frozen joint-support gain (`j`, Phi_J = J(q, E, a*))}. Cells are `base_term`, `base_j`, `sft_term`, `sft_j`; `EXTRA=1` adds `sft_ll` and `sft_phi`.
  - Matched across cells: tool, BM25 top 3, ≤ 4 searches / ≤ 7 steps, sampling seeds, training pool and draws, B=8, G=4, 48 iterations, AdamW lr 3e-5 (fresh optimizer), LoRA r16/α32, temperature 1, the v2 terminal reward, λ = 0.5 with batch-SD normalization, and the frozen base evaluator.
  - The SFT cells differ only in `adapter_0`, which is the SFT adapter (`d_trainer.py --init-adapter`, verified load).
  - Pre-RL checkpoints are evaluated too: `base_init`, `sft_init`, and (audit only) `reader_sft_init`.
- **Matched comparisons that already exist:** the v2 runs (`ag_rl_term`, `ag_rl_ll`, `ag_rl_phi`; base init, same seeds, budget and reward, separate jobs). `base_term` (2x2) vs v2 `term` is a run-to-run replicate.
- **Audit of the BL-1 reader SFT (decided before reuse):**
  - Prompt: `ib_flat`, all passages, no tool. Target: `Exact Answer: <ref | INSUFFICIENT>`.
  - Not agent-compatible: wrong action format, no SEARCH, never sees partial evidence. Its adapter is therefore evaluated only as a diagnostic init, never used as the SFT cell.
  - Reused: the train-only split, the construction labels and the gpt-oss gold-support screen.
- **Agent SFT data (`agent_sft_data.py`):**
  - shared_train only. Each example is one step of the exact `std` agent prompt with a JSON action target.
  - SEARCH: greedy plan under the real tool. Query texts are only question text, question clauses, titles of documents already retrieved, or title + clause, and never contain the reference or an alias. Each search must newly retrieve a construction-necessary passage.
  - ANSWER (reference): a sufficient condition with all necessary passages retrieved, screen = supported, and frozen J(retrieved, q, a*) ≥ 0.5.
  - ABSTAIN: nec, screen = not supported, and J < 0.5. Failed sufficient plans are dropped, never relabelled.
  - One nec trajectory plus one seeded sufficient trajectory per question; pairs only. 10% of families are held out for SFT validation loss.
  - The report records leakage counts (asserted zero) and shortcut AUCs.
- **SFT:** the unchanged BL-1 `train_lora.py` (1 epoch, lr 1e-4, completion-only loss, max length 8192 with over-length examples excluded and counted).
- **Logging:** `traj_log.jsonl` per rollout (ids and numbers: outcome, R, A, searches, matcher-correct, frozen support J, construction acquisition, per-search gains), plus `groups_distinct_R` per iteration. Evaluation records `frozen_J` (gold-blind support of each answer on its retrieved passages) for the support-judge audit.
- **Analysis (`d2x2_analyze.py`):** per dataset, the metrics are:
  - grounded accuracy, unnecessary abstention, valid refusal, unsupported answers (sufficient and nec), paired grounding;
  - acquisition, conditional accuracy (given acquisition and given an answer), invalid rate;
  - searches, calls and tokens per item.
  - Denominators are reported, with a 95% family-cluster bootstrap, paired across methods on the same resamples and common questions. Contrasts are the SFT effect, the J effect, SFT × J interaction, RL gains, J vs LL and J vs combined where matched, and the replicate. `diag` mode reads any Track D run directory.
- **Launch:** `launch_2x2.sh smoke`, then `launch_2x2.sh full`. Full refuses until the smoke has finished for both datasets.
