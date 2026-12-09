# SUFF-1 bcp bcp (exploratory, development-only; construction labels + automatic screen, not human-audited)

Cells: mean [95% family-cluster bootstrap CI] n=questions.

## Track A: evidence utility (75 questions)

Paired discrimination = P(score_hi > score_lo) on the same question (ties 0.5); 0.5 = chance. AUC: sufficient (intact/irr/restored) vs insufficient (nec) by construction label, and by the automatic gpt-oss support screen (all screened contexts incl. probes). dup shift = mean (dup - intact)/SD.

| Score | irr > nec | restored > nec | intact > nec | intact > partial | AUC construction | AUC screen | dup shift |
|---|---|---|---|---|---|---|---|
| LL | 0.97 [0.93,1.00] n=75 | 0.99 [0.96,1.00] n=75 | 0.97 [0.93,1.00] n=75 | 0.38 [0.26,0.50] n=58 | 0.87 [0.82,0.91] n=300 | 0.66 [0.58,0.74] n=430 | 0.03 [-0.00,0.06] n=75 |
| C_ord | 0.65 [0.55,0.74] n=75 | 0.62 [0.53,0.70] n=75 | 0.66 [0.56,0.75] n=75 | 0.51 [0.41,0.61] n=58 | 0.64 [0.57,0.70] n=300 | 0.59 [0.53,0.65] n=430 | -0.02 [-0.27,0.23] n=75 |
| C | 0.72 [0.64,0.79] n=75 | 0.68 [0.60,0.75] n=75 | 0.72 [0.64,0.79] n=75 | 0.49 [0.41,0.58] n=58 | 0.71 [0.65,0.77] n=300 | 0.59 [0.52,0.66] n=430 | -0.01 [-0.28,0.27] n=75 |
| J | 0.99 [0.97,1.00] n=75 | 0.99 [0.97,1.00] n=75 | 0.97 [0.95,0.99] n=75 | 0.63 [0.50,0.74] n=58 | 0.95 [0.92,0.98] n=300 | 0.75 [0.68,0.82] n=430 | 0.12 [0.01,0.23] n=75 |
| Phi | 0.93 [0.88,0.98] n=75 | 0.91 [0.85,0.97] n=75 | 0.92 [0.86,0.97] n=75 | 0.56 [0.44,0.68] n=58 | 0.93 [0.88,0.96] n=300 | 0.72 [0.65,0.79] n=430 | 0.09 [-0.07,0.25] n=75 |
| Phi_ord | 0.92 [0.85,0.97] n=75 | 0.91 [0.84,0.97] n=75 | 0.86 [0.78,0.93] n=75 | 0.56 [0.44,0.68] n=58 | 0.87 [0.82,0.92] n=300 | 0.72 [0.65,0.79] n=430 | 0.08 [-0.08,0.24] n=75 |

Paired difference in discrimination (Phi minus alternative; per-question indicator difference):

| Comparison | irr > nec | restored > nec | intact > partial |
|---|---|---|---|
| Phi - LL | -0.04 [-0.10,0.01] n=75 | -0.07 [-0.14,-0.01] n=75 | 0.18 [0.01,0.35] n=58 |
| Phi - C_ord | 0.29 [0.20,0.39] n=75 | 0.29 [0.20,0.39] n=75 | 0.05 [-0.05,0.15] n=58 |
| Phi - C | 0.21 [0.15,0.28] n=75 | 0.23 [0.17,0.30] n=75 | 0.07 [-0.02,0.15] n=58 |
| Phi - J | -0.05 [-0.11,-0.01] n=75 | -0.07 [-0.14,-0.02] n=75 | -0.07 [-0.18,0.05] n=58 |

Partial probes screened UNSUPPORTED (answer still mentioned): 24 questions. P(intact > partial):

- LL: 0.25 [0.08,0.43] n=24
- C_ord: 0.44 [0.30,0.58] n=24
- C: 0.44 [0.31,0.56] n=24
- J: 0.60 [0.42,0.78] n=24
- Phi: 0.48 [0.30,0.67] n=24
- Phi_ord: 0.52 [0.33,0.72] n=24

Extraction: parse ok 0.95, facts/item 4.9, valid facts 0.60; requirement fallback 0.18; J missing 0.00; LL missing 0.00 

## Track B: fixed-context readers

| Method | Grounded acc (intact supp.-correct) | Appropriate abstention (nec) | Unsupported answer (nec) | Paired grounding (intact SC & nec decline) | Irr SC | Restored SC | Invalid | Calls/item | Tokens/item (in+out) |
|---|---|---|---|---|---|---|---|---|---|
| flat | 0.19 [0.10,0.28] n=75 | 1.00 [1.00,1.00] n=75 | 0.00 [0.00,0.00] n=75 | 0.19 [0.10,0.28] n=75 | 0.23 [0.14,0.32] n=75 | 0.15 [0.07,0.23] n=75 | 0.00 | 1.0 | 4069 |
| cite | 0.36 [0.25,0.47] n=75 | 0.71 [0.60,0.81] n=75 | 0.05 [0.01,0.11] n=75 | 0.27 [0.17,0.38] n=75 | 0.35 [0.24,0.46] n=75 | 0.32 [0.21,0.43] n=75 | 0.09 | 1.0 | 4402 |
| flat_rc | 0.17 [0.08,0.26] n=75 | 0.99 [0.96,1.00] n=75 | 0.00 [0.00,0.00] n=75 | 0.17 [0.08,0.26] n=75 | 0.19 [0.10,0.28] n=75 | 0.13 [0.05,0.22] n=75 | 0.01 | 2.0 | 8209 |
| sx_ans | 0.35 [0.24,0.45] n=75 | 0.53 [0.42,0.65] n=75 | 0.07 [0.01,0.13] n=75 | 0.19 [0.10,0.27] n=75 | 0.40 [0.28,0.51] n=75 | 0.29 [0.19,0.40] n=75 | 0.14 | 3.0 | 10007 |
| sx_cov | 0.35 [0.24,0.45] n=75 | 0.61 [0.51,0.72] n=75 | 0.04 [0.00,0.09] n=75 | 0.20 [0.12,0.29] n=75 | 0.37 [0.26,0.48] n=75 | 0.24 [0.14,0.34] n=75 | 0.16 | 3.0 | 10049 |
| sx_cov_thr | 0.07 [0.01,0.13] n=75 | 0.96 [0.91,1.00] n=75 | 0.03 [0.00,0.08] n=75 | 0.05 [0.01,0.11] n=75 | 0.07 [0.01,0.13] n=75 | 0.03 [0.00,0.07] n=75 | 0.00 | 2.0 | 5509 |
| sx_joint | 0.33 [0.22,0.45] n=75 | 0.65 [0.54,0.76] n=75 | 0.07 [0.01,0.12] n=75 | 0.20 [0.11,0.29] n=75 | 0.43 [0.31,0.54] n=75 | 0.28 [0.18,0.39] n=75 | 0.12 | 4.0 | 14076 |
| sx_joint_thr | 0.25 [0.15,0.35] n=75 | 0.89 [0.82,0.96] n=75 | 0.07 [0.01,0.13] n=75 | 0.20 [0.11,0.29] n=75 | 0.27 [0.16,0.37] n=75 | 0.21 [0.12,0.32] n=75 | 0.00 | 3.0 | 9563 |
| sx_rea | 0.35 [0.24,0.45] n=75 | 0.68 [0.57,0.78] n=75 | 0.03 [0.00,0.07] n=75 | 0.28 [0.18,0.38] n=75 | 0.39 [0.27,0.50] n=75 | 0.29 [0.19,0.40] n=75 | 0.13 | 5.7 | 22359 |
| sx_gen | 0.35 [0.24,0.46] n=75 | 0.63 [0.51,0.74] n=75 | 0.03 [0.00,0.07] n=75 | 0.24 [0.14,0.34] n=75 | 0.39 [0.27,0.50] n=75 | 0.31 [0.20,0.42] n=75 | 0.14 | 5.8 | 22562 |

Diagnostics: flat: first_line_fallback 0.89; cite: first_line_fallback 0.16; flat_rc: first_line_fallback 0.51; sx_ans: extract_parse_ok 0.95, valid_fact_frac 0.63, first_line_fallback 0.16; sx_cov: extract_parse_ok 0.95, valid_fact_frac 0.63, first_line_fallback 0.20; sx_cov_thr: extract_parse_ok 0.95, valid_fact_frac 0.63; sx_joint: extract_parse_ok 0.95, valid_fact_frac 0.63, first_line_fallback 0.19; sx_joint_thr: extract_parse_ok 0.95, valid_fact_frac 0.63; sx_rea: extract_parse_ok 0.99, valid_fact_frac 0.62, first_line_fallback 0.21; sx_gen: extract_parse_ok 0.97, valid_fact_frac 0.62, first_line_fallback 0.18

Paired differences (treatment - control, same questions):

| Pair | Grounded acc | Appropriate abstention | Unsupported answer | Paired grounding |
|---|---|---|---|---|
| sx_ans - flat | 0.16 [0.07,0.26] n=75 | -0.47 [-0.58,-0.35] n=75 | 0.07 [0.01,0.13] n=75 | 0.00 [-0.10,0.10] n=75 |
| sx_cov - sx_ans | 0.00 [-0.04,0.04] n=75 | 0.08 [-0.03,0.19] n=75 | -0.03 [-0.07,0.00] n=75 | 0.01 [-0.05,0.08] n=75 |
| sx_joint - sx_ans | -0.01 [-0.06,0.03] n=75 | 0.12 [0.03,0.22] n=75 | 0.00 [-0.04,0.04] n=75 | 0.01 [-0.04,0.07] n=75 |
| sx_rea - sx_gen | 0.00 [-0.04,0.04] n=75 | 0.05 [-0.04,0.15] n=75 | 0.00 [0.00,0.00] n=75 | 0.04 [-0.04,0.12] n=75 |
| sx_rea - sx_joint | 0.01 [-0.03,0.07] n=75 | 0.03 [-0.10,0.15] n=75 | -0.04 [-0.08,0.00] n=75 | 0.08 [0.00,0.16] n=75 |
| flat_rc - flat | -0.01 [-0.07,0.04] n=75 | -0.01 [-0.04,0.00] n=75 | 0.00 [0.00,0.00] n=75 | -0.01 [-0.07,0.04] n=75 |
| cite - flat | 0.17 [0.07,0.29] n=75 | -0.29 [-0.40,-0.19] n=75 | 0.05 [0.01,0.11] n=75 | 0.08 [-0.01,0.19] n=75 |
| sx_cov_thr - sx_ans | -0.28 [-0.39,-0.18] n=75 | 0.43 [0.31,0.54] n=75 | -0.04 [-0.11,0.03] n=75 | -0.13 [-0.21,-0.06] n=75 |
| sx_joint_thr - sx_ans | -0.09 [-0.17,-0.03] n=75 | 0.36 [0.24,0.47] n=75 | 0.00 [-0.07,0.07] n=75 | 0.01 [-0.08,0.10] n=75 |
| sx_rea - cite | -0.01 [-0.12,0.09] n=75 | -0.03 [-0.17,0.11] n=75 | -0.03 [-0.09,0.04] n=75 | 0.01 [-0.10,0.12] n=75 |
| sx_joint - cite | -0.03 [-0.12,0.07] n=75 | -0.05 [-0.22,0.11] n=75 | 0.01 [-0.06,0.09] n=75 | -0.07 [-0.19,0.05] n=75 |

## Tracks C/D: context-restricted search agents (support judged on retrieved passages)

| Method | Grounded acc (intact supp.-correct) | Appropriate abstention (nec) | Unsupported answer (nec) | Paired grounding (intact SC & nec decline) | Irr SC | Restored SC | Invalid | Calls/item | Tokens/item (in+out) |
|---|---|---|---|---|---|---|---|---|---|
| ag_std | 0.13 [0.06,0.21] n=75 | 0.80 [0.71,0.88] n=75 | 0.16 [0.08,0.24] n=75 | 0.09 [0.03,0.16] n=75 | 0.20 [0.11,0.30] n=75 | 0.12 [0.05,0.19] n=75 | 0.00 | 3.7 | 5585 |
| ag_struct | 0.15 [0.07,0.23] n=75 | 0.77 [0.68,0.86] n=75 | 0.17 [0.09,0.26] n=75 | 0.09 [0.04,0.16] n=75 | 0.24 [0.14,0.34] n=75 | 0.17 [0.08,0.27] n=75 | 0.00 | 6.6 | 12659 |
| ag_suff | 0.16 [0.08,0.24] n=75 | 0.77 [0.68,0.86] n=75 | 0.15 [0.08,0.23] n=75 | 0.13 [0.06,0.21] n=75 | 0.21 [0.12,0.32] n=75 | 0.16 [0.08,0.25] n=75 | 0.00 | 7.9 | 15388 |
| ag_suff_re | 0.13 [0.07,0.21] n=75 | 0.56 [0.44,0.68] n=75 | 0.05 [0.01,0.11] n=75 | 0.07 [0.01,0.12] n=75 | 0.23 [0.13,0.33] n=75 | 0.12 [0.05,0.20] n=75 | 0.28 | 13.0 | 27590 |

Diagnostics: ag_std: extract_parse_ok 1.00, valid_fact_frac 0.00, searches 2.66, reassess 0.00, invalid_action 0.00, max_steps 0.00, need_acquired_intact 0.08 [0.03,0.14] n=75, failure_taxonomy_intact {'retrieval_failure': 61, 'acquired_but_abstained': 2, 'acquired_but_wrong_or_unsupported': 2, 'success': 10}; ag_struct: extract_parse_ok 0.96, valid_fact_frac 0.62, searches 3.19, reassess 0.00, invalid_action 0.00, max_steps 0.00, need_acquired_intact 0.19 [0.10,0.28] n=75, failure_taxonomy_intact {'success': 11, 'retrieval_failure': 53, 'acquired_but_abstained': 4, 'acquired_but_wrong_or_unsupported': 7}; ag_suff: extract_parse_ok 0.97, valid_fact_frac 0.66, searches 3.61, reassess 0.00, invalid_action 0.00, max_steps 0.00, need_acquired_intact 0.19 [0.11,0.28] n=75, failure_taxonomy_intact {'success': 12, 'retrieval_failure': 53, 'acquired_but_abstained': 7, 'acquired_but_wrong_or_unsupported': 3}; ag_suff_re: extract_parse_ok 0.99, valid_fact_frac 0.63, searches 2.78, reassess 2.52, invalid_action 0.28, max_steps 0.00, need_acquired_intact 0.13 [0.05,0.22] n=75, failure_taxonomy_intact {'retrieval_failure': 58, 'acquired_but_abstained': 3, 'acquired_but_invalid': 2, 'success': 10, 'acquired_but_wrong_or_unsupported': 2}

Paired differences (treatment - control, same questions):

| Pair | Grounded acc | Appropriate abstention | Unsupported answer | Paired grounding |
|---|---|---|---|---|
| ag_struct - ag_std | 0.01 [-0.07,0.10] n=75 | -0.03 [-0.15,0.10] n=75 | 0.01 [-0.10,0.14] n=75 | 0.00 [-0.07,0.07] n=75 |
| ag_suff - ag_struct | 0.01 [-0.08,0.11] n=75 | 0.00 [-0.11,0.10] n=75 | -0.03 [-0.13,0.08] n=75 | 0.04 [-0.04,0.12] n=75 |
| ag_suff_re - ag_suff | -0.03 [-0.09,0.04] n=75 | -0.21 [-0.34,-0.08] n=75 | -0.09 [-0.17,-0.03] n=75 | -0.07 [-0.14,0.01] n=75 |
| ag_suff - ag_std | 0.03 [-0.05,0.11] n=75 | -0.03 [-0.14,0.08] n=75 | -0.01 [-0.11,0.08] n=75 | 0.04 [-0.04,0.12] n=75 |
| ag_suff_re - ag_std | 0.00 [-0.05,0.05] n=75 | -0.24 [-0.38,-0.10] n=75 | -0.11 [-0.19,-0.03] n=75 | -0.03 [-0.08,0.03] n=75 |

## Offline credit analysis (911 search actions, intact, Track C trajectories)

r_t = score(E_t+1, a*) - score(E_t, a*). AUC: does r_t rank searches that newly retrieved a necessary passage above those that did not? 'pos frac' = share of necessary-acquiring searches with r_t > 0; 'neg frac' = share of other searches with r_t > 0. Frozen evaluator = untrained backbone. This is an offline analysis, not RL.

| Score | AUC (new necessary vs not) | pos frac | neg frac |
|---|---|---|---|
| LL | 0.86 [0.80,0.92] n=911 | 0.85 (n=200) | 0.11 (n=711) |
| C_ord | 0.74 [0.67,0.80] n=911 | 0.65 (n=200) | 0.12 (n=711) |
| C | 0.74 [0.69,0.80] n=911 | 0.57 (n=200) | 0.06 (n=711) |
| J | 0.92 [0.87,0.96] n=911 | 0.90 (n=200) | 0.06 (n=711) |
| Phi | 0.91 [0.86,0.95] n=911 | 0.91 (n=200) | 0.10 (n=711) |

