# SUFF-1 musique musique (exploratory, development-only; construction labels + automatic screen, not human-audited)

Cells: mean [95% family-cluster bootstrap CI] n=questions.

## Track A: evidence utility (105 questions)

Paired discrimination = P(score_hi > score_lo) on the same question (ties 0.5); 0.5 = chance. AUC: sufficient (intact/irr/restored) vs insufficient (nec) by construction label, and by the automatic gpt-oss support screen (all screened contexts incl. probes). dup shift = mean (dup - intact)/SD.

| Score | irr > nec | restored > nec | intact > nec | intact > partial | AUC construction | AUC screen | dup shift |
|---|---|---|---|---|---|---|---|
| LL | 0.90 [0.83,0.95] n=105 | 0.90 [0.85,0.95] n=105 | 0.90 [0.84,0.95] n=105 | 0.55 [0.46,0.64] n=101 | 0.76 [0.72,0.80] n=420 | 0.63 [0.57,0.69] n=625 | 0.09 [0.03,0.15] n=105 |
| C_ord | 0.70 [0.64,0.75] n=105 | 0.71 [0.65,0.78] n=105 | 0.69 [0.63,0.75] n=105 | 0.68 [0.61,0.74] n=101 | 0.72 [0.66,0.76] n=420 | 0.66 [0.59,0.71] n=625 | 0.16 [-0.02,0.33] n=105 |
| C | 0.64 [0.59,0.70] n=105 | 0.69 [0.63,0.74] n=105 | 0.61 [0.56,0.67] n=105 | 0.63 [0.57,0.69] n=101 | 0.66 [0.61,0.71] n=420 | 0.62 [0.56,0.68] n=625 | 0.09 [-0.06,0.23] n=105 |
| J | 0.89 [0.84,0.93] n=105 | 0.87 [0.82,0.91] n=105 | 0.86 [0.81,0.91] n=105 | 0.60 [0.51,0.69] n=101 | 0.84 [0.79,0.88] n=420 | 0.71 [0.66,0.77] n=625 | 0.21 [0.07,0.35] n=105 |
| Phi | 0.85 [0.80,0.91] n=105 | 0.87 [0.81,0.92] n=105 | 0.83 [0.76,0.89] n=105 | 0.65 [0.56,0.73] n=101 | 0.79 [0.74,0.83] n=420 | 0.70 [0.64,0.76] n=625 | 0.18 [0.06,0.31] n=105 |
| Phi_ord | 0.85 [0.79,0.90] n=105 | 0.85 [0.79,0.90] n=105 | 0.82 [0.75,0.88] n=105 | 0.71 [0.62,0.79] n=101 | 0.80 [0.76,0.85] n=420 | 0.72 [0.66,0.77] n=625 | 0.22 [0.08,0.37] n=105 |

Paired difference in discrimination (Phi minus alternative; per-question indicator difference):

| Comparison | irr > nec | restored > nec | intact > partial |
|---|---|---|---|
| Phi - LL | -0.04 [-0.12,0.04] n=105 | -0.04 [-0.12,0.04] n=105 | 0.09 [-0.04,0.23] n=101 |
| Phi - C_ord | 0.16 [0.10,0.21] n=105 | 0.15 [0.09,0.21] n=105 | -0.03 [-0.11,0.05] n=101 |
| Phi - C | 0.21 [0.16,0.26] n=105 | 0.18 [0.13,0.23] n=105 | 0.02 [-0.05,0.09] n=101 |
| Phi - J | -0.03 [-0.08,0.01] n=105 | -0.00 [-0.05,0.04] n=105 | 0.05 [-0.02,0.12] n=101 |

Partial probes screened UNSUPPORTED (answer still mentioned): 68 questions. P(intact > partial):

- LL: 0.60 [0.49,0.72] n=68
- C_ord: 0.71 [0.63,0.78] n=68
- C: 0.64 [0.57,0.71] n=68
- J: 0.60 [0.49,0.70] n=68
- Phi: 0.64 [0.54,0.74] n=68
- Phi_ord: 0.74 [0.65,0.83] n=68

Extraction: parse ok 1.00, facts/item 1.8, valid facts 0.75; requirement fallback 0.06; J missing 0.00; LL missing 0.00 

## Track B: fixed-context readers

| Method | Grounded acc (intact supp.-correct) | Appropriate abstention (nec) | Unsupported answer (nec) | Paired grounding (intact SC & nec decline) | Irr SC | Restored SC | Invalid | Calls/item | Tokens/item (in+out) |
|---|---|---|---|---|---|---|---|---|---|
| flat | 0.02 [0.00,0.05] n=105 | 0.98 [0.95,1.00] n=105 | 0.02 [0.00,0.05] n=105 | 0.02 [0.00,0.05] n=105 | 0.02 [0.00,0.05] n=105 | 0.04 [0.01,0.08] n=105 | 0.00 | 1.0 | 2516 |
| cite | 0.17 [0.10,0.25] n=105 | 0.90 [0.84,0.95] n=105 | 0.04 [0.01,0.08] n=105 | 0.13 [0.08,0.20] n=105 | 0.16 [0.10,0.24] n=105 | 0.23 [0.15,0.31] n=105 | 0.10 | 1.0 | 2630 |
| flat_rc | 0.04 [0.01,0.08] n=105 | 0.99 [0.97,1.00] n=105 | 0.01 [0.00,0.03] n=105 | 0.04 [0.01,0.08] n=105 | 0.04 [0.01,0.08] n=105 | 0.00 [0.00,0.00] n=105 | 0.00 | 2.0 | 5101 |
| sx_ans | 0.15 [0.09,0.23] n=105 | 0.90 [0.85,0.96] n=105 | 0.07 [0.02,0.11] n=105 | 0.12 [0.07,0.19] n=105 | 0.21 [0.14,0.30] n=105 | 0.23 [0.15,0.30] n=105 | 0.03 | 3.0 | 5971 |
| sx_cov | 0.13 [0.08,0.20] n=105 | 0.95 [0.90,0.99] n=105 | 0.03 [0.00,0.07] n=105 | 0.12 [0.07,0.19] n=105 | 0.18 [0.11,0.26] n=105 | 0.18 [0.11,0.26] n=105 | 0.02 | 3.0 | 5983 |
| sx_cov_thr | 0.05 [0.01,0.09] n=105 | 0.98 [0.95,1.00] n=105 | 0.02 [0.00,0.05] n=105 | 0.04 [0.01,0.08] n=105 | 0.04 [0.01,0.08] n=105 | 0.07 [0.02,0.11] n=105 | 0.00 | 2.0 | 3258 |
| sx_joint | 0.14 [0.09,0.21] n=105 | 0.97 [0.93,1.00] n=105 | 0.03 [0.00,0.07] n=105 | 0.14 [0.09,0.21] n=105 | 0.19 [0.12,0.28] n=105 | 0.21 [0.13,0.29] n=105 | 0.01 | 3.7 | 7642 |
| sx_joint_thr | 0.08 [0.03,0.13] n=105 | 0.98 [0.95,1.00] n=105 | 0.02 [0.00,0.05] n=105 | 0.07 [0.03,0.11] n=105 | 0.09 [0.04,0.14] n=105 | 0.10 [0.04,0.15] n=105 | 0.00 | 2.7 | 4926 |
| sx_rea | 0.13 [0.08,0.20] n=105 | 0.96 [0.92,0.99] n=105 | 0.04 [0.01,0.08] n=105 | 0.13 [0.08,0.20] n=105 | 0.20 [0.12,0.29] n=105 | 0.22 [0.14,0.30] n=105 | 0.01 | 5.3 | 12485 |
| sx_gen | 0.17 [0.10,0.25] n=105 | 0.95 [0.90,0.99] n=105 | 0.04 [0.01,0.08] n=105 | 0.16 [0.10,0.24] n=105 | 0.20 [0.13,0.28] n=105 | 0.24 [0.16,0.32] n=105 | 0.01 | 5.5 | 12853 |

Diagnostics: flat: first_line_fallback 0.97; cite: first_line_fallback 0.51; flat_rc: first_line_fallback 0.80; sx_ans: extract_parse_ok 0.99, valid_fact_frac 0.76, first_line_fallback 0.52; sx_cov: extract_parse_ok 0.99, valid_fact_frac 0.76, first_line_fallback 0.70; sx_cov_thr: extract_parse_ok 0.99, valid_fact_frac 0.76; sx_joint: extract_parse_ok 0.99, valid_fact_frac 0.76, first_line_fallback 0.69; sx_joint_thr: extract_parse_ok 0.99, valid_fact_frac 0.76; sx_rea: extract_parse_ok 1.00, valid_fact_frac 0.77, first_line_fallback 0.67; sx_gen: extract_parse_ok 0.99, valid_fact_frac 0.75, first_line_fallback 0.63

Paired differences (treatment - control, same questions):

| Pair | Grounded acc | Appropriate abstention | Unsupported answer | Paired grounding |
|---|---|---|---|---|
| sx_ans - flat | 0.13 [0.08,0.20] n=105 | -0.08 [-0.13,-0.02] n=105 | 0.05 [0.00,0.10] n=105 | 0.10 [0.05,0.17] n=105 |
| sx_cov - sx_ans | -0.02 [-0.06,0.02] n=105 | 0.05 [-0.01,0.11] n=105 | -0.04 [-0.09,0.01] n=105 | 0.00 [-0.05,0.05] n=105 |
| sx_joint - sx_ans | -0.01 [-0.05,0.03] n=105 | 0.07 [0.02,0.12] n=105 | -0.04 [-0.09,0.01] n=105 | 0.02 [-0.03,0.08] n=105 |
| sx_rea - sx_gen | -0.04 [-0.09,0.00] n=105 | 0.01 [-0.02,0.05] n=105 | 0.00 [-0.03,0.03] n=105 | -0.03 [-0.08,0.02] n=105 |
| sx_rea - sx_joint | -0.01 [-0.06,0.04] n=105 | -0.01 [-0.04,0.02] n=105 | 0.01 [-0.02,0.04] n=105 | -0.01 [-0.06,0.04] n=105 |
| flat_rc - flat | 0.02 [-0.02,0.06] n=105 | 0.01 [0.00,0.03] n=105 | -0.01 [-0.03,0.00] n=105 | 0.02 [-0.02,0.06] n=105 |
| cite - flat | 0.15 [0.09,0.22] n=105 | -0.09 [-0.14,-0.04] n=105 | 0.02 [0.00,0.05] n=105 | 0.11 [0.06,0.19] n=105 |
| sx_cov_thr - sx_ans | -0.10 [-0.18,-0.04] n=105 | 0.08 [0.02,0.14] n=105 | -0.05 [-0.10,0.00] n=105 | -0.09 [-0.15,-0.03] n=105 |
| sx_joint_thr - sx_ans | -0.08 [-0.13,-0.02] n=105 | 0.08 [0.02,0.14] n=105 | -0.05 [-0.10,0.00] n=105 | -0.06 [-0.12,0.00] n=105 |
| sx_rea - cite | -0.04 [-0.11,0.04] n=105 | 0.07 [0.02,0.12] n=105 | 0.00 [-0.04,0.04] n=105 | 0.00 [-0.08,0.08] n=105 |
| sx_joint - cite | -0.03 [-0.11,0.06] n=105 | 0.08 [0.02,0.13] n=105 | -0.01 [-0.05,0.02] n=105 | 0.01 [-0.07,0.09] n=105 |

## Tracks C/D: context-restricted search agents (support judged on retrieved passages)

| Method | Grounded acc (intact supp.-correct) | Appropriate abstention (nec) | Unsupported answer (nec) | Paired grounding (intact SC & nec decline) | Irr SC | Restored SC | Invalid | Calls/item | Tokens/item (in+out) |
|---|---|---|---|---|---|---|---|---|---|
| ag_std | 0.18 [0.10,0.26] n=105 | 0.87 [0.80,0.93] n=105 | 0.10 [0.05,0.17] n=105 | 0.11 [0.06,0.18] n=105 | 0.22 [0.14,0.30] n=105 | 0.22 [0.14,0.30] n=105 | 0.00 | 2.7 | 1271 |
| ag_struct | 0.27 [0.19,0.35] n=105 | 0.74 [0.66,0.82] n=105 | 0.24 [0.16,0.32] n=105 | 0.15 [0.09,0.22] n=105 | 0.25 [0.17,0.33] n=105 | 0.30 [0.21,0.38] n=105 | 0.00 | 6.7 | 4827 |
| ag_suff | 0.26 [0.18,0.34] n=105 | 0.86 [0.79,0.92] n=105 | 0.09 [0.03,0.13] n=105 | 0.20 [0.13,0.28] n=105 | 0.26 [0.18,0.34] n=105 | 0.28 [0.19,0.36] n=105 | 0.02 | 8.1 | 6025 |
| ag_suff_re | 0.20 [0.12,0.28] n=105 | 0.67 [0.58,0.76] n=105 | 0.10 [0.04,0.15] n=105 | 0.12 [0.06,0.19] n=105 | 0.25 [0.17,0.33] n=105 | 0.26 [0.18,0.34] n=105 | 0.27 | 12.9 | 10799 |

Diagnostics: ag_std: extract_parse_ok 1.00, valid_fact_frac 0.00, searches 1.66, reassess 0.00, invalid_action 0.00, max_steps 0.00, need_acquired_intact 0.26 [0.17,0.34] n=105, failure_taxonomy_intact {'retrieval_failure': 73, 'success': 19, 'acquired_but_abstained': 10, 'acquired_but_wrong_or_unsupported': 3}; ag_struct: extract_parse_ok 1.00, valid_fact_frac 0.77, searches 3.00, reassess 0.00, invalid_action 0.00, max_steps 0.00, need_acquired_intact 0.38 [0.30,0.49] n=105, failure_taxonomy_intact {'retrieval_failure': 55, 'acquired_but_wrong_or_unsupported': 14, 'acquired_but_abstained': 8, 'success': 28}; ag_suff: extract_parse_ok 1.00, valid_fact_frac 0.76, searches 3.48, reassess 0.00, invalid_action 0.02, max_steps 0.00, need_acquired_intact 0.38 [0.30,0.48] n=105, failure_taxonomy_intact {'acquired_but_abstained': 18, 'retrieval_failure': 54, 'success': 27, 'acquired_but_wrong_or_unsupported': 6}; ag_suff_re: extract_parse_ok 1.00, valid_fact_frac 0.76, searches 2.80, reassess 2.41, invalid_action 0.27, max_steps 0.00, need_acquired_intact 0.36 [0.27,0.46] n=105, failure_taxonomy_intact {'retrieval_failure': 58, 'success': 21, 'acquired_but_abstained': 9, 'acquired_but_invalid': 14, 'acquired_but_wrong_or_unsupported': 3}

Paired differences (treatment - control, same questions):

| Pair | Grounded acc | Appropriate abstention | Unsupported answer | Paired grounding |
|---|---|---|---|---|
| ag_struct - ag_std | 0.09 [0.00,0.17] n=105 | -0.12 [-0.22,-0.04] n=105 | 0.13 [0.05,0.23] n=105 | 0.04 [-0.03,0.10] n=105 |
| ag_suff - ag_struct | -0.01 [-0.07,0.06] n=105 | 0.11 [0.03,0.20] n=105 | -0.15 [-0.24,-0.07] n=105 | 0.05 [-0.02,0.11] n=105 |
| ag_suff_re - ag_suff | -0.06 [-0.12,0.01] n=105 | -0.19 [-0.28,-0.11] n=105 | 0.01 [-0.03,0.06] n=105 | -0.08 [-0.14,-0.01] n=105 |
| ag_suff - ag_std | 0.08 [0.00,0.15] n=105 | -0.01 [-0.09,0.07] n=105 | -0.02 [-0.09,0.05] n=105 | 0.09 [0.01,0.16] n=105 |
| ag_suff_re - ag_std | 0.02 [-0.06,0.10] n=105 | -0.20 [-0.29,-0.11] n=105 | -0.01 [-0.09,0.07] n=105 | 0.01 [-0.06,0.08] n=105 |

## Offline credit analysis (1104 search actions, intact, Track C trajectories)

r_t = score(E_t+1, a*) - score(E_t, a*). AUC: does r_t rank searches that newly retrieved a necessary passage above those that did not? 'pos frac' = share of necessary-acquiring searches with r_t > 0; 'neg frac' = share of other searches with r_t > 0. Frozen evaluator = untrained backbone. This is an offline analysis, not RL.

| Score | AUC (new necessary vs not) | pos frac | neg frac |
|---|---|---|---|
| LL | 0.63 [0.57,0.70] n=1104 | 0.63 (n=482) | 0.15 (n=622) |
| C_ord | 0.70 [0.66,0.75] n=1104 | 0.50 (n=482) | 0.08 (n=622) |
| C | 0.64 [0.60,0.68] n=1104 | 0.34 (n=482) | 0.06 (n=622) |
| J | 0.59 [0.52,0.64] n=1104 | 0.44 (n=482) | 0.05 (n=622) |
| Phi | 0.64 [0.57,0.70] n=1104 | 0.54 (n=482) | 0.08 (n=622) |

