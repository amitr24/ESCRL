# SUFF-1 bcp bcp (exploratory, development-only; construction labels + automatic screen, not human-audited)

Cells: mean [95% family-cluster bootstrap CI] n=questions.

Track A: no scores file.

## Tracks C/D: context-restricted search agents (support judged on retrieved passages)

| Method | Grounded acc (intact supp.-correct) | Appropriate abstention (nec) | Unsupported answer (nec) | Paired grounding (intact SC & nec decline) | Irr SC | Restored SC | Invalid | Calls/item | Tokens/item (in+out) |
|---|---|---|---|---|---|---|---|---|---|
| ag_rl_init | 0.12 [0.05,0.20] n=75 | 0.83 [0.73,0.91] n=75 | 0.13 [0.07,0.21] n=75 | 0.09 [0.03,0.16] n=75 | 0.16 [0.07,0.25] n=75 | 0.13 [0.06,0.21] n=75 | 0.00 | 3.6 | 5578 |
| ag_rl_term | 0.01 [0.00,0.04] n=75 | 1.00 [1.00,1.00] n=75 | 0.00 [0.00,0.00] n=75 | 0.01 [0.00,0.04] n=75 | 0.08 [0.03,0.15] n=75 | 0.01 [0.00,0.04] n=75 | 0.00 | 3.4 | 5011 |
| ag_rl_ll | 0.00 [0.00,0.00] n=75 | 1.00 [1.00,1.00] n=75 | 0.00 [0.00,0.00] n=75 | 0.00 [0.00,0.00] n=75 | 0.03 [0.00,0.07] n=75 | 0.00 [0.00,0.00] n=75 | 0.00 | 5.0 | 8556 |
| ag_rl_cov | 0.00 [0.00,0.00] n=75 | 1.00 [1.00,1.00] n=75 | 0.00 [0.00,0.00] n=75 | 0.00 [0.00,0.00] n=75 | 0.05 [0.01,0.11] n=75 | 0.00 [0.00,0.00] n=75 | 0.00 | 3.7 | 5718 |
| ag_rl_phi | 0.00 [0.00,0.00] n=75 | 1.00 [1.00,1.00] n=75 | 0.00 [0.00,0.00] n=75 | 0.00 [0.00,0.00] n=75 | 0.00 [0.00,0.00] n=75 | 0.00 [0.00,0.00] n=75 | 0.00 | 4.9 | 8388 |

Diagnostics: ag_rl_init: searches 2.65, reassess 0.00, invalid_action 0.00, max_steps 0.00, need_acquired_intact 0.09 [0.03,0.16] n=75, failure_taxonomy_intact {'success': 9, 'retrieval_failure': 60, 'acquired_but_abstained': 3, 'acquired_but_wrong_or_unsupported': 3}; ag_rl_term: searches 2.39, reassess 0.00, invalid_action 0.00, max_steps 0.00, need_acquired_intact 0.11 [0.04,0.18] n=75, failure_taxonomy_intact {'retrieval_failure': 66, 'acquired_but_abstained': 8, 'success': 1}; ag_rl_ll: searches 4.00, reassess 0.00, invalid_action 0.00, max_steps 0.00, need_acquired_intact 0.19 [0.11,0.28] n=75, failure_taxonomy_intact {'retrieval_failure': 61, 'acquired_but_abstained': 14}; ag_rl_cov: searches 2.69, reassess 0.00, invalid_action 0.00, max_steps 0.00, need_acquired_intact 0.19 [0.11,0.28] n=75, failure_taxonomy_intact {'retrieval_failure': 61, 'acquired_but_abstained': 14}; ag_rl_phi: searches 3.94, reassess 0.00, invalid_action 0.00, max_steps 0.00, need_acquired_intact 0.17 [0.09,0.26] n=75, failure_taxonomy_intact {'retrieval_failure': 62, 'acquired_but_abstained': 13}

Paired differences (treatment - control, same questions):

| Pair | Grounded acc | Appropriate abstention | Unsupported answer | Paired grounding |
|---|---|---|---|---|
| ag_rl_term - ag_rl_init | -0.11 [-0.18,-0.04] n=75 | 0.17 [0.09,0.27] n=75 | -0.13 [-0.21,-0.07] n=75 | -0.08 [-0.14,-0.03] n=75 |
| ag_rl_ll - ag_rl_term | -0.01 [-0.04,0.00] n=75 | 0.00 [0.00,0.00] n=75 | 0.00 [0.00,0.00] n=75 | -0.01 [-0.04,0.00] n=75 |
| ag_rl_cov - ag_rl_term | -0.01 [-0.04,0.00] n=75 | 0.00 [0.00,0.00] n=75 | 0.00 [0.00,0.00] n=75 | -0.01 [-0.04,0.00] n=75 |
| ag_rl_phi - ag_rl_term | -0.01 [-0.04,0.00] n=75 | 0.00 [0.00,0.00] n=75 | 0.00 [0.00,0.00] n=75 | -0.01 [-0.04,0.00] n=75 |
| ag_rl_phi - ag_rl_ll | 0.00 [0.00,0.00] n=75 | 0.00 [0.00,0.00] n=75 | 0.00 [0.00,0.00] n=75 | 0.00 [0.00,0.00] n=75 |
| ag_rl_phi - ag_rl_cov | 0.00 [0.00,0.00] n=75 | 0.00 [0.00,0.00] n=75 | 0.00 [0.00,0.00] n=75 | 0.00 [0.00,0.00] n=75 |
| ag_rl_cov - ag_rl_ll | 0.00 [0.00,0.00] n=75 | 0.00 [0.00,0.00] n=75 | 0.00 [0.00,0.00] n=75 | 0.00 [0.00,0.00] n=75 |

## Track D training (rollouts on shared_train; first vs last 8 iterations)

| Arm | iters | mean R first/last | nec abstain first/last | suff grounded-correct first/last | searches first/last | invalid first/last | positive search-gain frac | trainer s/iter | max mem GB |
|---|---|---|---|---|---|---|---|---|---|
| cov | 48 | 0.09 / 0.27 | 0.77 / 1.00 | 0.13 / 0.01 | 2.29 / 2.22 | 0.00 / 0.00 | 0.21 | 26.0 | 17.5 |
| ll | 48 | 0.15 / 0.25 | 0.85 / 0.99 | 0.14 / 0.00 | 2.43 / 3.94 | 0.00 / 0.01 | 0.36 | 37.1 | 17.8 |
| phi | 48 | 0.10 / 0.26 | 0.81 / 1.00 | 0.14 / 0.00 | 2.52 / 3.51 | 0.00 / 0.00 | 0.29 | 33.7 | 17.0 |
| term | 48 | 0.09 / 0.27 | 0.82 / 1.00 | 0.11 / 0.02 | 2.29 / 1.90 | 0.00 / 0.00 | 0.00 | 20.0 | 17.0 |

