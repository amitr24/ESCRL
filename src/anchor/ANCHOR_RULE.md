# AR-1: Yes/No anchor readout rule (DRAFT for review, not frozen)

Status: draft by CLAUDE, 2026-12-05. Needs CHATGPT review and AMIT approval before it enters PREREG §10 and is frozen.
Code: `anchor_rule.py`; tests: `test_anchor_rule.py` (13/13 pass locally); token sets: `anchor_tokens.json`.

The phase plan asks for "normalized Yes/No anchor probability from raw model logits at a fixed task/response position: `P(Yes)/(P(Yes)+P(No))`", with tokenization, equivalents, anchor mass, polarity and a reverse-worded prompt all checked. AR-1 fixes each of these choices before any outcome data are seen.

## 1. Position

The anchor is the **first token of the final-channel message**. For configurations that allow reasoning, the model writes its analysis channel first. Generation stops at the final-channel header `<|channel|>final<|message|>`, and the next token is scored. For configurations without visible reasoning, the header is prefilled directly after the prompt. If the model hits its token budget without reaching the final channel, the record gets `status: no_anchor`, `p_yes_norm: null`. These items are counted in coverage and never silently dropped.

The probability is read from the logits at that position, never from a sampled or greedy answer.

## 2. Which tokens count

The vocabulary is o200k_harmony, with 201,088 tokens. AR-1 uses three token sets, all derived by rule from the vocabulary rather than hand-picked:

- **Yes set:** tokens whose text, with surrounding whitespace removed and casefolded, is exactly `yes`. There are 6: `yes`, ` yes`, `Yes`, ` Yes`, `YES`, ` YES`.
- **No set:** the same rule for `no`. There are 7: the six casing/space forms plus a tab-prefixed `no`.
- **Transparent prefixes:** tokens made only of whitespace or formatting characters (`* _ " ' \` ( [ > #`). There are 892, including `**`.

Excluded on purpose: single letters (`Y`, `N`), `Yeah`/`Yep`/`Nope`, `True`/`False`, `Not`, `None`. These are either other words or not answers to the question. `Nope` tokenizes as `No` + `pe`, so it is counted as No, which is also the right meaning.

Sets hash: `4afd2d01a7fc761c`, from tiktoken. It must be re-derived from the pinned HF tokenizer (revision 6cee5e81…) on the cluster and must give the same hash.

## 3. Aggregation

- **Sum, don't max.** P(Yes) is the total probability over all Yes variants (log-sum-exp), and likewise for No. The smoke test took the max; AR-1 replaces that. The question is "what is the probability the model answers Yes", and different spellings are different ways of giving the same answer.
- **One-level prefix expansion.** If a transparent prefix such as `**` has probability ≥ 1e-3 at the anchor position, the position after it is scored too. Its contribution is P(prefix) × P(variant | prefix). Each expansion costs one more one-token request. Deeper chains are not expanded; their mass is reported as `unexpanded_prefix_mass`.
- **Normalized score:** `p_yes_norm = P(Yes) / (P(Yes) + P(No))`.
- **Anchor mass:** `anchor_mass = P(Yes) + P(No)`, including expansions. It is reported for every item.

## 4. Coverage

- `low_coverage = anchor_mass < 0.5`. Low-coverage items **stay in the primary analysis**. Dropping them would select on the model's own behaviour.
- Reported for every configuration: the coverage rate, the anchor-mass distribution, the 5 most likely non-anchor tokens per item (IDs only), and the no_anchor count.
- Sensitivity analysis: the same metrics restricted to covered items.
- A configuration whose median anchor mass on the configuration-selection split is below 0.5 is ineligible to be selected.

## 5. Exactness

The model reads the top 1,000 log-probabilities at each scored position (`max_logprobs ≥ 1000` in vLLM). A variant missing from that list has probability at most that of the 1,000th token. `missing_variant_mass_bound` records the resulting upper bound on omitted mass, and any bound above 1e-4 is flagged.

## 6. Polarity

- Every signal (P_S, P_T, P_C) has a **forward** prompt, where Yes means the property holds, and a **reverse-worded** prompt, where Yes means it does not.
- The primary score is the forward prompt. The reverse prompt's score is `1 − p_yes_norm`.
- Both are logged, with `reversed_polarity` set in the record.
- The diagnostic is mean |forward − reverse| and the correlation between the two, on the configuration-selection split.
- Averaging forward and reverse is allowed only as one of the ≤ 8 pre-declared configuration trials.
- Prompts ask for exactly one word: "Answer with exactly one word: Yes or No."

## 7. Record mapping (schema gpu-v2 `ANCHOR`)

- `logit_yes` and `logit_no` store the **aggregated natural-log probabilities** (log P(Yes), log P(No)), not raw logits. Raw logits of a single token are not comparable across a token set. The field names are kept to avoid a schema change; this needs AMIT's OK, or a rename.
- `anchor_mass` and `p_yes_norm` are stored as defined above.
- `other_top_tokens` holds the IDs of the 5 most likely non-anchor tokens.
- Proposed additions: `expanded_prefix_mass`, `unexpanded_prefix_mass`, `missing_variant_mass_bound`, `low_coverage`, `status`, `anchor_sets_hash`.

## 8. Not yet verified

- `score_vllm()` has not run on the cluster. The next step is a control-question job with general-knowledge items only, like the smoke test. It checks:
  - vLLM 0.34 returns 1,000 log-probabilities;
  - the HF tokenizer's sets hash matches;
  - forward and reverse prompts agree on the controls;
  - `**` mass is actually seen and expanded.
- A `No` token followed by a word continuation would be misread. The only such case found is `Nope`, which is harmless. The pilot logs the next-token distribution after `No` on 50 items to check.

## Decisions needed

1. **AMIT:** approve AR-1 as the anchor rule for PREREG §10 (sum over variants, one-level prefix expansion, keep low-coverage items, forward prompt primary).
2. **AMIT:** keep the `logit_*` field names as log-probabilities, or rename them in the schema.
3. **CHATGPT:** review §2–§6, in particular the 0.5 coverage cut-off and the 1e-3 expansion threshold.
