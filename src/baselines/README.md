# Released-checkpoint and inference-time baselines (BL-1) and shared dataset v1

Exploratory, development-only. Inputs are h1_train_reserved BCP questions and MuSiQue-Full **train**. Nothing here
reads the bcp_eval cohort, the fixed 40/41/40 dev allocation, or the fresh MuSiQue evaluation pairs, except that
the shared-data builder reads the 150 fresh pair IDs in order to exclude anything that overlaps them. The PREREG is
unchanged.

## Checkpoints (pinned 2026-12-06 via the HF API)

| Key | Repo @ revision | Backbone | Training data (documented) | License |
|---|---|---|---|---|
| trustalign_qwen | declare-lab/trustalign_qwen2.5_7b @46f3a92a | Qwen2.5-7B-Instruct, SFT + DPO | Trust-Align 19k pairs from ASQA, QAMPARI, ELI5, ExpertQA (Trust-Data @0b89ac01) | cc-by-4.0 |
| arena_qwen | ren258/ARENA-Qwen-7B @39e14783 | Qwen2.5-7B-Instruct, GRPO | HotpotQA 10k, 2Wiki 10k, MuSiQue train 5k (unseeded sample; repo @e2bb43b5) | MIT |
| searchr1 | PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-7b-em-ppo @713cbe32 | Qwen2.5-7B base, PPO | NQ + HotpotQA train | none stated |
| qwen_instruct | Qwen/Qwen2.5-7B-Instruct @a09a3545 | matched control | n/a | apache-2.0 |
| qwen_base | Qwen/Qwen2.5-7B @d1497293 | matched control for Search-R1 | n/a | apache-2.0 |
| awa_rl | zfj1998/AWA-RL @1c6f6e52 (repo @902741ff) | Qwen2.5-7B-Instruct: cold-start SFT on 5k gpt-oss-120b trajectories, then GRPO | 2Wiki + MuSiQue **train** (5k sampled) | "other" (unspecified) |
| trustalign_llama | declare-lab/trustalign_llama3_8b @44cdf0da | Llama-3-8B-Instruct, SFT + DPO (8k window) | as TrustAlign-Qwen | cc-by-4.0 |
| llama3_instruct | meta-llama/Meta-Llama-3-8B-Instruct @8afb486c | matched control for TrustAlign-Llama (gated; 8k window) | n/a | llama3 |

**Not run, or conditional:**
- **GRACE**: no released weights. See `../train/GRACE_feasibility.md`: a matched GRPO variant would cost about 100–250 A6000-hours, so it needs AMIT's decision.
- **Llama pair**: runs only if the gated download succeeds, which needs both an approved license request on HF and a token logged in on the cluster. With an 8k window, long BCP contexts are recorded as `skipped_length`. The per-model smoke gate then excludes a model that is mostly skipped, without blocking the others.

## Training-data exposure (overlap audit)

| | BCP (h1_train_reserved pilot, bcp_eval) | Fresh MuSiQue eval (MuSiQue-Full dev pairs) |
|---|---|---|
| TrustAlign | None documented. The Qwen2.5 backbone (Sep 2024) predates BrowseComp (Apr 2025). Whether corpus web pages were in pretraining is unknown. | No MuSiQue in its fine-tuning data. Single-hop components may overlap through NQ-derived data (ASQA comes from AmbigNQ/NQ): unknown, cannot be audited by ID. |
| ARENA | None documented. | Trained on MuSiQue train: **in-distribution advantage**. Dev and train question IDs are disjoint by construction. Component-level overlap, counted against all MuSiQue train with the 5k sample as the worst case, is reported by `data_shared/build_musique_shared.py` → `report.json: overlap_audit_eval_vs_train`. |
| Search-R1 | None documented. | Single-hop components may overlap through NQ: unknown. |
| AWA-RL | None documented. | Trained on MuSiQue train (in-distribution). **Its released `musique-val-1k` (MuSiQue dev, possibly used for checkpoint selection) contains 44/100 of our primary and 26/50 of our reserve fresh pairs, by exact question text.** 87/100 primary pairs share at least one sub-question ID with it, and 53/100 share all of them (computed 2026-12-06 against the repo @902741ff). |
| ARENA (sample) | — | Its 5k MuSiQue-train sample was drawn unseeded, so the sample IDs are unknown; the documented native split is train. |
| Qwen2.5 / Llama-3 controls | Pretraining is undocumented. | Same. |

AWA-RL exposure lists (IDs only) are in `../manifests/exposure_awa_rl_val1k.json`. Results on the fresh MuSiQue cohort are reported (a) descriptively for the full locked cohort and (b) as a clean intersection excluding the 44 exact-text-exposed pairs, for every model. Component overlap is a sensitivity analysis only. Locked pairs are never replaced on the basis of outcomes. Unknown exposure stays labelled as unknown. Published numbers are cited from the papers and never put in our BCP tables as matched results.

## Methods and matched comparisons

Every method uses the same four fixed evidence conditions per question (intact, nec, irr, restored). Inference is gold-blind.

- **Inference-time** (Qwen2.5-7B-Instruct, ported from ChatGPT's `baseline1.txt` with the `.Replace` bug fixed): `ib_flat`, `ib_suff`, `ib_cite`, `ib_vote5` (5 samples at T=0.7, plurality of at least 3), `ib_gate2` (YES/NO sufficiency gate followed by the flat answer).
- **SuRe**: native prompts with Qwen2.5-7B-Instruct as the LLM. It runs candidate generation, conditional summaries, verification, then two-order ranking.
- **Native released checkpoints**: `ta_native` (Qwen and Llama), `arena_native`, `sr1_native`, `awa_native`. Search-R1 keeps its native `<search>` protocol, but its "search engine" is BM25 (top-3, at most 4 searches) over the passages of the condition only. That is a context-restricted environment, not an end-to-end search-agent result. AWA-RL likewise keeps its native `<tool_call>`/`<tool_response>` loop (JSON documents with `doc_id` "x-y"), with BM25 (top_n ≤ 5) over the condition's passages and at most 8 turns.
- **Matched controls**: the same native prompt on the untrained backbone (`ta_prompt`, `arena_prompt`, `sr1_prompt` on Instruct and on Base, `awa_prompt` on Instruct, `ta_prompt` on Llama-3-8B-Instruct). There is also a common-prompt arm (`ib_flat`) on TrustAlign and ARENA.
- **Paired differences**: see `bl_prompts.PAIRS`.
- **Deviations** (listed in `bl_prompts.DEVIATIONS`): greedy decoding throughout, chunk first lines used as titles, all passages of the condition given to SuRe, TrustAlign max tokens 512.

## Adjudication and metrics (revised per CHATGPT-20261206-BL1-REVIEW)
- **Judge:** gpt-oss-20b, which is not one of the baselines (`bl_grade.py`). It gives three separate verdicts:
  - answer vs. decline (gold-blind);
  - correctness against the reference (the CF-1 prompt);
  - support (gold-blind). Readers are judged on the condition's passages. Context-restricted agents are judged only on the union of passages they actually retrieved, and an agent that retrieved nothing cannot be supported.
- **Three-valued records:** each record is an answer, a decline, or invalid (unparsed or length-skipped). Correctness and support are True/False/unknown, and unknown is never counted as False. Missing verdicts are counted separately.
- **Two views for every rate:**
  - *all-assigned*: invalid counts as failure, and unknown verdicts give lower..upper bounds;
  - *complete-case*: invalid outputs and unknown verdicts are dropped, with n reported.
- **Transition:** an explicit valid refusal on nec, given supported-correct on intact. An invalid nec output is a failure, never a refusal. Irrelevant-passage stability and restoration also condition on supported-correct intact answers.
- **Uncertainty:** a family-cluster bootstrap, with families from `shared_bcp_v1.json` or a manifest. Pair tables report their denominators.
- **Layout:** readers and context-restricted agents are reported in separate tables. `--exclude-qids` produces clean-intersection tables, e.g. for AWA-RL exposure.
- **Tests:** synthetic invalid/unknown cases are unit-tested in `test_bl.py`.

## Shared dataset v1 (`data_shared/`)

- **BCP**: 529 families / 539 h1_train_reserved questions (457 shared_train, 82 shared_val, split 85/15 by family and stratified by gold count). Families that also contain an eval or dev-pool question are excluded (F106, F1228, F422, F472). Contexts come from the CF-1 builder. Labels come from a gold-document plus answer-string screen and are **pending audit**.
- **MuSiQue-Full train**: up to 700 answerable/unanswerable pairs. Excluded:
  - pairs that share a sub-question ID or supporting paragraph with any of the 150 fresh eval pairs;
  - pairs that fail the leak screen;
  - pairs that share components with an already-accepted pair.

  The conditions are:
  - nec: the dataset's unanswerable version;
  - irr: length-matched removal of distractors;
  - restored: nec plus the removed supporting paragraphs.

  Labels are dataset-native and **pending audit**.
- **Not constructed**: conflict examples. Credible, unresolved disagreement has to be curated; it cannot be synthesized.
- **Label layers:** native/construction label → automatic gold-support screen (`gold_support.py`: is the reference supported by each context's passages? A conflict or unknown excludes the context from training) → blinded human audit. Only the last of these is validation, and a sample audit estimates the construction rule's error rate; it does not certify every item.
- **Human audit** (`audit_packet.py`, two stages):
  - *Stage A*: question plus passages only. The reviewer judges sufficiency and the answer the passages establish.
  - *Stage B*: the reference is revealed. The reviewer judges answer-specific support and alternate answers.
  - Coverage: all four conditions per dataset, 15 items per stratum (120 unique items), plus 30 duplicate judgments.
  - Scoring (`audit_score.py`): per-stratum Wilson intervals, Cohen's kappa, and `disputed.private.jsonl`, whose items are corrected or excluded.
  - shared_val gets its own audit if it is ever used for model selection. Reviewer capacity is AMIT's decision.
- **QASPER/HotpotQA**: optional literature-comparable splits, not built yet.

## Matched training controls (`../train/`, revised per review item 3–4)
- **Data** (`make_train_data.py`):
  - Balanced: per question, the nec context plus one seeded-random sufficient context.
  - A context is used only if the gold-support screen agrees with its label.
  - DPO rejected outputs must be *definite* negatives, typed real / semi_real / synthetic. `dpo_real` is the real-only sensitivity set, and `sft_cont` holds exactly DPO's examples.
  - Length-shortcut AUCs are reported.
- **Arms** (`train_lora.py`):
  - SFT;
  - SFT → SFT continuation, with the same examples, steps and lr as the DPO stage;
  - SFT → DPO, whose reference is the merged SFT model (audited by weight checksum);
  - SFT → DPO on real negatives only.

  `--mode lengths` fixes one example-ID list that every arm uses, so exclusions are identical and nothing is truncated.
- **Status:** a smoke run (10 steps per arm), then full training (1 epoch per arm) **without the human audit, by AMIT's decision on 2026-12-06**. Every result must be labelled "trained on unaudited construction labels (automatic screen only)".
- **Evaluation** (`train_eval.sbatch`): each merged arm plus the untrained backbone, all with `ib_flat`, on shared_val (BCP and MuSiQue) only. The h1 pilot questions belong to shared_train. Paired arm contrasts are listed in `bl_prompts.PAIRS`.

## Run chain (`launch_bl1.sh`, login node, nohup)
1. Pinned downloads: about 140 GB of models (the gated Llama download may fail without blocking anything else), plus MuSiQue.
2. `ds_build` (CPU).
3. Smoke: 8 cf1_ext questions × 8 checkpoints, then grading and the per-model gate.
4. Pilot: every cf1_ext question, run on each model that passed the gate.
5. Baselines on shared_val (BCP and MuSiQue), gate-passed models only.
6. Harvest: Qwen2.5-7B-Instruct `ib_flat` on every shared context, graded, to supply real DPO negatives. Gold-support screen on every shared context.
7. Training venv (pinned trl 1.14.2, peft 0.21.3, transformers 5.20.2), then the 10-step smoke for every arm.
8. Full training, only if the smoke succeeds: SFT first, then SFT-continuation, DPO and DPO-real in parallel. Then evaluation on shared_val and grading.

Actual GPU-hours, including failed and requeued jobs, are reported from `sacct` and not from these estimates. Estimated cost: smoke about 1.5 A6000-hours, pilot about 8–12, val runs about 8–12, harvest plus grading about 4, training smoke about 1, full training about 12–20, and training evaluation plus grading about 4. **Total about 45–55 A6000-hours**, and about 75 GB of merged checkpoints under `$P/ckpt`. Job IDs are written to `$P/runs/bl1_jobs.txt`.
