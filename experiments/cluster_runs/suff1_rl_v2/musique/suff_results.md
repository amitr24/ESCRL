# SUFF-1 musique musique (exploratory, development-only; construction labels + automatic screen, not human-audited)

Cells: mean [95% family-cluster bootstrap CI] n=questions.

Track A: no scores file.

## Tracks C/D: context-restricted search agents (support judged on retrieved passages)

| Method | Grounded acc (intact supp.-correct) | Appropriate abstention (nec) | Unsupported answer (nec) | Paired grounding (intact SC & nec decline) | Irr SC | Restored SC | Invalid | Calls/item | Tokens/item (in+out) |
|---|---|---|---|---|---|---|---|---|---|
| ag_rl_init | 0.22 [0.14,0.30] n=105 | 0.87 [0.80,0.92] n=105 | 0.11 [0.06,0.18] n=105 | 0.14 [0.08,0.22] n=105 | 0.23 [0.15,0.31] n=105 | 0.25 [0.17,0.33] n=105 | 0.00 | 2.7 | 1308 |
| ag_rl_term | 0.09 [0.04,0.14] n=105 | 0.98 [0.95,1.00] n=105 | 0.02 [0.00,0.05] n=105 | 0.09 [0.04,0.14] n=105 | 0.09 [0.04,0.14] n=105 | 0.07 [0.02,0.11] n=105 | 0.00 | 4.3 | 2470 |
| ag_rl_ll | 0.24 [0.16,0.32] n=105 | 0.92 [0.87,0.97] n=105 | 0.07 [0.03,0.11] n=105 | 0.20 [0.13,0.29] n=105 | 0.25 [0.17,0.33] n=105 | 0.28 [0.19,0.36] n=105 | 0.00 | 4.9 | 3066 |
| ag_rl_cov | 0.03 [0.00,0.07] n=105 | 0.96 [0.92,0.99] n=105 | 0.03 [0.00,0.07] n=105 | 0.01 [0.00,0.03] n=105 | 0.02 [0.00,0.05] n=105 | 0.02 [0.00,0.05] n=105 | 0.00 | 1.3 | 384 |
| ag_rl_phi | 0.28 [0.19,0.36] n=105 | 0.87 [0.80,0.92] n=105 | 0.12 [0.07,0.19] n=105 | 0.21 [0.13,0.30] n=105 | 0.26 [0.17,0.34] n=105 | 0.27 [0.18,0.35] n=105 | 0.00 | 4.9 | 3029 |

Diagnostics: ag_rl_init: searches 1.70, reassess 0.00, invalid_action 0.00, max_steps 0.00, need_acquired_intact 0.27 [0.18,0.35] n=105, failure_taxonomy_intact {'retrieval_failure': 71, 'success': 23, 'acquired_but_abstained': 6, 'acquired_but_wrong_or_unsupported': 5}; ag_rl_term: searches 3.35, reassess 0.00, invalid_action 0.00, max_steps 0.00, need_acquired_intact 0.39 [0.30,0.49] n=105, failure_taxonomy_intact {'retrieval_failure': 63, 'acquired_but_abstained': 29, 'success': 9, 'acquired_but_wrong_or_unsupported': 4}; ag_rl_ll: searches 3.88, reassess 0.00, invalid_action 0.00, max_steps 0.00, need_acquired_intact 0.52 [0.43,0.62] n=105, failure_taxonomy_intact {'retrieval_failure': 43, 'acquired_but_abstained': 29, 'success': 25, 'acquired_but_wrong_or_unsupported': 8}; ag_rl_cov: searches 0.34, reassess 0.00, invalid_action 0.00, max_steps 0.00, need_acquired_intact 0.04 [0.01,0.08] n=105, failure_taxonomy_intact {'retrieval_failure': 101, 'acquired_but_wrong_or_unsupported': 1, 'success': 3}; ag_rl_phi: searches 3.94, reassess 0.00, invalid_action 0.00, max_steps 0.00, need_acquired_intact 0.53 [0.44,0.63] n=105, failure_taxonomy_intact {'acquired_but_wrong_or_unsupported': 9, 'retrieval_failure': 45, 'success': 29, 'acquired_but_abstained': 22}

Paired differences (treatment - control, same questions):

| Pair | Grounded acc | Appropriate abstention | Unsupported answer | Paired grounding |
|---|---|---|---|---|
| ag_rl_term - ag_rl_init | -0.13 [-0.22,-0.06] n=105 | 0.11 [0.06,0.18] n=105 | -0.10 [-0.16,-0.04] n=105 | -0.06 [-0.13,0.01] n=105 |
| ag_rl_ll - ag_rl_term | 0.15 [0.07,0.24] n=105 | -0.06 [-0.10,-0.02] n=105 | 0.05 [0.00,0.10] n=105 | 0.11 [0.04,0.20] n=105 |
| ag_rl_cov - ag_rl_term | -0.06 [-0.11,0.00] n=105 | -0.02 [-0.05,0.00] n=105 | 0.01 [0.00,0.03] n=105 | -0.08 [-0.13,-0.03] n=105 |
| ag_rl_phi - ag_rl_term | 0.19 [0.11,0.28] n=105 | -0.11 [-0.18,-0.06] n=105 | 0.10 [0.05,0.17] n=105 | 0.12 [0.05,0.20] n=105 |
| ag_rl_phi - ag_rl_ll | 0.04 [-0.05,0.12] n=105 | -0.06 [-0.12,0.01] n=105 | 0.06 [-0.01,0.13] n=105 | 0.01 [-0.09,0.10] n=105 |
| ag_rl_phi - ag_rl_cov | 0.25 [0.16,0.34] n=105 | -0.10 [-0.15,-0.05] n=105 | 0.10 [0.05,0.15] n=105 | 0.20 [0.12,0.28] n=105 |
| ag_rl_cov - ag_rl_ll | -0.21 [-0.30,-0.13] n=105 | 0.04 [0.01,0.08] n=105 | -0.04 [-0.09,0.00] n=105 | -0.19 [-0.28,-0.11] n=105 |

## Track D training (rollouts on shared_train; first vs last 8 iterations)

| Arm | iters | mean R first/last | nec abstain first/last | suff grounded-correct first/last | searches first/last | invalid first/last | positive search-gain frac | trainer s/iter | max mem GB |
|---|---|---|---|---|---|---|---|---|---|
| cov | 48 | 0.08 / 0.11 | 0.79 / 0.93 | 0.25 / 0.07 | 2.57 / 1.17 | 0.00 / 0.00 | 0.19 | 46.4 | 17.1 |
| ll | 48 | 0.08 / 0.11 | 0.83 / 0.86 | 0.24 / 0.12 | 2.34 / 3.95 | 0.00 / 0.00 | 0.33 | 64.9 | 17.4 |
| phi | 48 | 0.05 / 0.14 | 0.73 / 0.91 | 0.24 / 0.15 | 2.63 / 3.96 | 0.00 / 0.01 | 0.25 | 69.7 | 17.3 |
| term | 48 | 0.05 / 0.08 | 0.75 / 0.94 | 0.21 / 0.05 | 2.83 / 3.65 | 0.00 / 0.00 | 0.00 | 31.6 | 17.0 |

