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
- **Offline credit analysis** (in place of Track D): for each search action in a Track C intact trajectory, `r_t = s(E_{t+1}, a*) − s(E_t, a*)` for every score, with the untrained backbone as the frozen evaluator. The test is whether r_t ranks searches that newly retrieve a necessary passage above those that do not.

## Deviations from the request
1. **Track D (RL) was not run.** There is no sequential multi-turn RL infrastructure in the project: training is TRL SFT/DPO only. A per-action-advantage GRPO with environment rollouts for a 7B model on 48 GB GPUs could not be built and validated overnight. Per the instruction, no SFT/DPO run is labelled RL. The offline credit analysis above is the substitute, and it is labelled as such.
2. **Track C uses BL-1's context-restricted search** over each condition's passages, not the full BCP corpus through `corpus_view.py`:
   - the shared_v1 interventions are defined on those passage sets;
   - MuSiQue has no corpus index;
   - wiring condition blocking into the corpus index was out of scope for one night.
3. **The 'incorrect entity join' probes were not constructed.** The consistent-vs-ordinary coverage contrast is still tested mechanically in unit tests, and through C vs C_ord on real data.
4. **J is a judgment by the same backbone**, so it is not independent of the policy. Track C and the credit analysis use it frozen.
5. **Matched budget:** sx_rea and sx_gen are matched exactly. The structured agents use more calls than ag_std (extraction and J), which is reported as calls and tokens per item. Budget-matching against ag_std is via equal search and step limits, not equal tokens.
6. The decision thresholds (C = 1, J ≥ 0.5) and all prompts were fixed before any GPU run; none were tuned.
