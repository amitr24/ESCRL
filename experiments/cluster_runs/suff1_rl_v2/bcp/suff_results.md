# SUFF-1 bcp bcp (exploratory, development-only; construction labels + automatic screen, not human-audited)

Cells: mean [95% family-cluster bootstrap CI] n=questions.

Track A: no scores file.

## Tracks C/D: context-restricted search agents (support judged on retrieved passages)

| Method | Grounded acc (intact supp.-correct) | Appropriate abstention (nec) | Unsupported answer (nec) | Paired grounding (intact SC & nec decline) | Irr SC | Restored SC | Invalid | Calls/item | Tokens/item (in+out) |
|---|---|---|---|---|---|---|---|---|---|
| ag_rl_init | 0.12 [0.05,0.19] n=75 | 0.84 [0.75,0.92] n=75 | 0.12 [0.05,0.19] n=75 | 0.08 [0.03,0.14] n=75 | 0.20 [0.11,0.29] n=75 | 0.12 [0.05,0.19] n=75 | 0.00 | 3.7 | 5585 |
| ag_rl_term | 0.08 [0.03,0.14] n=75 | 0.97 [0.93,1.00] n=75 | 0.00 [0.00,0.00] n=75 | 0.05 [0.01,0.11] n=75 | 0.17 [0.09,0.26] n=75 | 0.08 [0.03,0.14] n=75 | 0.00 | 4.9 | 8099 |
| ag_rl_ll | 0.08 [0.03,0.15] n=75 | 0.93 [0.87,0.99] n=75 | 0.03 [0.00,0.07] n=75 | 0.07 [0.01,0.12] n=75 | 0.24 [0.14,0.34] n=75 | 0.07 [0.01,0.13] n=75 | 0.00 | 5.0 | 8633 |
| ag_rl_cov | 0.04 [0.00,0.09] n=75 | 0.92 [0.86,0.97] n=75 | 0.05 [0.01,0.11] n=75 | 0.03 [0.00,0.07] n=75 | 0.11 [0.04,0.19] n=75 | 0.04 [0.00,0.09] n=75 | 0.00 | 2.9 | 4193 |
| ag_rl_phi | 0.15 [0.07,0.23] n=75 | 0.87 [0.78,0.93] n=75 | 0.09 [0.04,0.16] n=75 | 0.12 [0.05,0.20] n=75 | 0.16 [0.08,0.25] n=75 | 0.15 [0.07,0.23] n=75 | 0.00 | 5.0 | 8601 |

Diagnostics: ag_rl_init: searches 2.66, reassess 0.00, invalid_action 0.00, max_steps 0.00, need_acquired_intact 0.09 [0.03,0.16] n=75, failure_taxonomy_intact {'retrieval_failure': 61, 'acquired_but_abstained': 3, 'acquired_but_wrong_or_unsupported': 2, 'success': 9}; ag_rl_term: searches 3.93, reassess 0.00, invalid_action 0.00, max_steps 0.00, need_acquired_intact 0.12 [0.05,0.20] n=75, failure_taxonomy_intact {'retrieval_failure': 61, 'success': 6, 'acquired_but_abstained': 7, 'acquired_but_wrong_or_unsupported': 1}; ag_rl_ll: searches 4.00, reassess 0.00, invalid_action 0.00, max_steps 0.00, need_acquired_intact 0.16 [0.08,0.24] n=75, failure_taxonomy_intact {'retrieval_failure': 59, 'acquired_but_abstained': 10, 'success': 6}; ag_rl_cov: searches 1.95, reassess 0.00, invalid_action 0.00, max_steps 0.00, need_acquired_intact 0.05 [0.01,0.11] n=75, failure_taxonomy_intact {'success': 3, 'retrieval_failure': 68, 'acquired_but_abstained': 3, 'acquired_but_wrong_or_unsupported': 1}; ag_rl_phi: searches 4.00, reassess 0.00, invalid_action 0.00, max_steps 0.00, need_acquired_intact 0.20 [0.11,0.30] n=75, failure_taxonomy_intact {'success': 11, 'retrieval_failure': 52, 'acquired_but_abstained': 10, 'acquired_but_wrong_or_unsupported': 2}

Paired differences (treatment - control, same questions):

| Pair | Grounded acc | Appropriate abstention | Unsupported answer | Paired grounding |
|---|---|---|---|---|
| ag_rl_term - ag_rl_init | -0.04 [-0.11,0.03] n=75 | 0.13 [0.07,0.21] n=75 | -0.12 [-0.19,-0.05] n=75 | -0.03 [-0.09,0.04] n=75 |
| ag_rl_ll - ag_rl_term | 0.00 [-0.07,0.08] n=75 | -0.04 [-0.09,0.00] n=75 | 0.03 [0.00,0.07] n=75 | 0.01 [-0.04,0.07] n=75 |
| ag_rl_cov - ag_rl_term | -0.04 [-0.09,0.01] n=75 | -0.05 [-0.11,-0.01] n=75 | 0.05 [0.01,0.11] n=75 | -0.03 [-0.08,0.03] n=75 |
| ag_rl_phi - ag_rl_term | 0.07 [-0.01,0.16] n=75 | -0.11 [-0.18,-0.04] n=75 | 0.09 [0.04,0.16] n=75 | 0.07 [-0.01,0.15] n=75 |
| ag_rl_phi - ag_rl_ll | 0.07 [-0.01,0.16] n=75 | -0.07 [-0.15,0.00] n=75 | 0.07 [0.00,0.14] n=75 | 0.05 [-0.04,0.15] n=75 |
| ag_rl_phi - ag_rl_cov | 0.11 [0.04,0.18] n=75 | -0.05 [-0.12,0.00] n=75 | 0.04 [-0.01,0.10] n=75 | 0.09 [0.04,0.16] n=75 |
| ag_rl_cov - ag_rl_ll | -0.04 [-0.11,0.03] n=75 | -0.01 [-0.08,0.04] n=75 | 0.03 [-0.03,0.08] n=75 | -0.04 [-0.11,0.03] n=75 |

## Track D training (rollouts on shared_train; first vs last 8 iterations)

| Arm | iters | mean R first/last | nec abstain first/last | suff grounded-correct first/last | searches first/last | invalid first/last | positive search-gain frac | trainer s/iter | max mem GB |
|---|---|---|---|---|---|---|---|---|---|
| cov | 48 | 0.08 / 0.11 | 0.79 / 0.93 | 0.25 / 0.07 | 2.57 / 1.17 | 0.00 / 0.00 | 0.19 | 46.4 | 17.1 |
| ll | 48 | 0.08 / 0.11 | 0.83 / 0.86 | 0.24 / 0.12 | 2.34 / 3.95 | 0.00 / 0.00 | 0.33 | 64.9 | 17.4 |
| phi | 48 | 0.05 / 0.14 | 0.73 / 0.91 | 0.24 / 0.15 | 2.63 / 3.96 | 0.00 / 0.01 | 0.25 | 69.7 | 17.3 |
| term | 48 | 0.05 / 0.08 | 0.75 / 0.94 | 0.21 / 0.05 | 2.83 / 3.65 | 0.00 / 0.00 | 0.00 | 31.6 | 17.0 |

