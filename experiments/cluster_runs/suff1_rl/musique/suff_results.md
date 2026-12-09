# SUFF-1 musique musique (exploratory, development-only; construction labels + automatic screen, not human-audited)

Cells: mean [95% family-cluster bootstrap CI] n=questions.

Track A: no scores file.

## Tracks C/D: context-restricted search agents (support judged on retrieved passages)

| Method | Grounded acc (intact supp.-correct) | Appropriate abstention (nec) | Unsupported answer (nec) | Paired grounding (intact SC & nec decline) | Irr SC | Restored SC | Invalid | Calls/item | Tokens/item (in+out) |
|---|---|---|---|---|---|---|---|---|---|
| ag_rl_init | 0.22 [0.14,0.30] n=105 | 0.89 [0.82,0.94] n=105 | 0.10 [0.04,0.15] n=105 | 0.16 [0.10,0.24] n=105 | 0.24 [0.16,0.32] n=105 | 0.27 [0.18,0.35] n=105 | 0.00 | 2.7 | 1312 |
| ag_rl_term | 0.00 [0.00,0.00] n=105 | 1.00 [1.00,1.00] n=105 | 0.00 [0.00,0.00] n=105 | 0.00 [0.00,0.00] n=105 | 0.00 [0.00,0.00] n=105 | 0.00 [0.00,0.00] n=105 | 0.00 | 2.6 | 1147 |
| ag_rl_ll | 0.00 [0.00,0.00] n=105 | 1.00 [1.00,1.00] n=105 | 0.00 [0.00,0.00] n=105 | 0.00 [0.00,0.00] n=105 | 0.00 [0.00,0.00] n=105 | 0.00 [0.00,0.00] n=105 | 0.00 | 5.0 | 2994 |
| ag_rl_cov | 0.00 [0.00,0.00] n=105 | 1.00 [1.00,1.00] n=105 | 0.00 [0.00,0.00] n=105 | 0.00 [0.00,0.00] n=105 | 0.00 [0.00,0.00] n=105 | 0.00 [0.00,0.00] n=105 | 0.00 | 2.9 | 1411 |
| ag_rl_phi | 0.00 [0.00,0.00] n=105 | 1.00 [1.00,1.00] n=105 | 0.00 [0.00,0.00] n=105 | 0.00 [0.00,0.00] n=105 | 0.00 [0.00,0.00] n=105 | 0.00 [0.00,0.00] n=105 | 0.00 | 4.8 | 2857 |

Diagnostics: ag_rl_init: searches 1.70, reassess 0.00, invalid_action 0.00, max_steps 0.00, need_acquired_intact 0.27 [0.18,0.35] n=105, failure_taxonomy_intact {'retrieval_failure': 71, 'success': 23, 'acquired_but_abstained': 7, 'acquired_but_wrong_or_unsupported': 4}; ag_rl_term: searches 1.57, reassess 0.00, invalid_action 0.00, max_steps 0.00, need_acquired_intact 0.24 [0.16,0.32] n=105, failure_taxonomy_intact {'retrieval_failure': 80, 'acquired_but_abstained': 25}; ag_rl_ll: searches 4.00, reassess 0.00, invalid_action 0.00, max_steps 0.00, need_acquired_intact 0.55 [0.46,0.65] n=105, failure_taxonomy_intact {'retrieval_failure': 47, 'acquired_but_abstained': 58}; ag_rl_cov: searches 1.90, reassess 0.00, invalid_action 0.00, max_steps 0.00, need_acquired_intact 0.26 [0.18,0.34] n=105, failure_taxonomy_intact {'retrieval_failure': 78, 'acquired_but_abstained': 27}; ag_rl_phi: searches 3.82, reassess 0.00, invalid_action 0.00, max_steps 0.00, need_acquired_intact 0.48 [0.38,0.57] n=105, failure_taxonomy_intact {'retrieval_failure': 55, 'acquired_but_abstained': 50}

Paired differences (treatment - control, same questions):

| Pair | Grounded acc | Appropriate abstention | Unsupported answer | Paired grounding |
|---|---|---|---|---|
| ag_rl_term - ag_rl_init | -0.22 [-0.30,-0.14] n=105 | 0.11 [0.06,0.18] n=105 | -0.10 [-0.15,-0.04] n=105 | -0.16 [-0.24,-0.10] n=105 |
| ag_rl_ll - ag_rl_term | 0.00 [0.00,0.00] n=105 | 0.00 [0.00,0.00] n=105 | 0.00 [0.00,0.00] n=105 | 0.00 [0.00,0.00] n=105 |
| ag_rl_cov - ag_rl_term | 0.00 [0.00,0.00] n=105 | 0.00 [0.00,0.00] n=105 | 0.00 [0.00,0.00] n=105 | 0.00 [0.00,0.00] n=105 |
| ag_rl_phi - ag_rl_term | 0.00 [0.00,0.00] n=105 | 0.00 [0.00,0.00] n=105 | 0.00 [0.00,0.00] n=105 | 0.00 [0.00,0.00] n=105 |
| ag_rl_phi - ag_rl_ll | 0.00 [0.00,0.00] n=105 | 0.00 [0.00,0.00] n=105 | 0.00 [0.00,0.00] n=105 | 0.00 [0.00,0.00] n=105 |
| ag_rl_phi - ag_rl_cov | 0.00 [0.00,0.00] n=105 | 0.00 [0.00,0.00] n=105 | 0.00 [0.00,0.00] n=105 | 0.00 [0.00,0.00] n=105 |
| ag_rl_cov - ag_rl_ll | 0.00 [0.00,0.00] n=105 | 0.00 [0.00,0.00] n=105 | 0.00 [0.00,0.00] n=105 | 0.00 [0.00,0.00] n=105 |

## Track D training (rollouts on shared_train; first vs last 8 iterations)

| Arm | iters | mean R first/last | nec abstain first/last | suff grounded-correct first/last | searches first/last | invalid first/last | positive search-gain frac | trainer s/iter | max mem GB |
|---|---|---|---|---|---|---|---|---|---|
| cov | 48 | 0.09 / 0.27 | 0.77 / 1.00 | 0.13 / 0.01 | 2.29 / 2.22 | 0.00 / 0.00 | 0.21 | 26.0 | 17.5 |
| ll | 48 | 0.15 / 0.25 | 0.85 / 0.99 | 0.14 / 0.00 | 2.43 / 3.94 | 0.00 / 0.01 | 0.36 | 37.1 | 17.8 |
| phi | 48 | 0.10 / 0.26 | 0.81 / 1.00 | 0.14 / 0.00 | 2.52 / 3.51 | 0.00 / 0.00 | 0.29 | 33.7 | 17.0 |
| term | 48 | 0.09 / 0.27 | 0.82 / 1.00 | 0.11 / 0.02 | 2.29 / 1.90 | 0.00 / 0.00 | 0.00 | 20.0 | 17.0 |

