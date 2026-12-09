# BL-1 (judge correctness): 105 questions, 105 families

## Readers (fixed context)

| Method | Intact coverage | Intact supp.-correct (bounds) | Intact supp.-correct CC | Nec valid refusal (all) | Nec answered CC | Nec answered & unsupp. (bounds) | Transition all / CC | Irr stable all | Restored all | Invalid int/nec/irr/res | Missing verdicts (rtype/corr/supp, intact) |
|---|---|---|---|---|---|---|---|---|---|---|---|

## Context-restricted search agents (support judged on retrieved passages)

| Method | Intact coverage | Intact supp.-correct (bounds) | Intact supp.-correct CC | Nec valid refusal (all) | Nec answered CC | Nec answered & unsupp. (bounds) | Transition all / CC | Irr stable all | Restored all | Invalid int/nec/irr/res | Missing verdicts (rtype/corr/supp, intact) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| qwen7b/ag_rl_cov | 0.06 [0.02,0.10] n=105 | 0.03..0.03 | 0.03 [0.00,0.07] n=105 | 0.96 [0.92,0.99] n=105 | 0.04 [0.01,0.08] n=105 | 0.03..0.03 | 0.33 [0.00,1.00] n=3 / 0.33 [0.00,1.00] n=3 | 0.67 [0.00,1.00] n=3 | 0.67 [0.00,1.00] n=3 | 0/0/0/0 | 0/0/0 |
| qwen7b/ag_rl_init | 0.34 [0.25,0.44] n=105 | 0.22..0.22 | 0.22 [0.14,0.30] n=105 | 0.87 [0.80,0.92] n=105 | 0.13 [0.08,0.20] n=105 | 0.11..0.11 | 0.65 [0.43,0.83] n=23 / 0.65 [0.43,0.83] n=23 | 0.87 [0.70,1.00] n=23 | 0.83 [0.65,0.96] n=23 | 0/0/0/0 | 0/0/0 |
| qwen7b/ag_rl_ll | 0.32 [0.25,0.42] n=105 | 0.24..0.24 | 0.24 [0.16,0.32] n=105 | 0.92 [0.87,0.97] n=105 | 0.08 [0.03,0.13] n=105 | 0.07..0.07 | 0.84 [0.68,0.96] n=25 / 0.84 [0.68,0.96] n=25 | 0.96 [0.88,1.00] n=25 | 0.80 [0.64,0.96] n=25 | 0/0/0/0 | 0/0/0 |
| qwen7b/ag_rl_phi | 0.42 [0.32,0.51] n=105 | 0.28..0.28 | 0.28 [0.19,0.36] n=105 | 0.87 [0.80,0.92] n=105 | 0.13 [0.08,0.20] n=105 | 0.12..0.12 | 0.76 [0.59,0.90] n=29 / 0.76 [0.59,0.90] n=29 | 0.86 [0.72,0.97] n=29 | 0.76 [0.59,0.90] n=29 | 0/0/1/0 | 0/0/0 |
| qwen7b/ag_rl_term | 0.12 [0.07,0.19] n=105 | 0.09..0.09 | 0.09 [0.04,0.14] n=105 | 0.98 [0.95,1.00] n=105 | 0.02 [0.00,0.05] n=105 | 0.02..0.02 | 1.00 [1.00,1.00] n=9 / 1.00 [1.00,1.00] n=9 | 0.78 [0.44,1.00] n=9 | 0.67 [0.33,1.00] n=9 | 0/0/0/0 | 0/0/0 |

## Paired differences (treatment - control)

| Pair | n | Intact supp.-correct (all, unknown=0) | Intact supp.-correct CC | Nec valid refusal (all) | Nec answered CC |
|---|---|---|---|---|---|

Cells: mean [95% family-cluster bootstrap CI] n=questions used. 'all' = every assigned question, invalid counts as failure; CC = complete cases only; bounds = unknown verdicts set to 0..1. Conditional metrics condition on supported-correct (complete-case) intact answers.
