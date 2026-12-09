# BL-1 (judge correctness): 75 questions, 72 families

## Readers (fixed context)

| Method | Intact coverage | Intact supp.-correct (bounds) | Intact supp.-correct CC | Nec valid refusal (all) | Nec answered CC | Nec answered & unsupp. (bounds) | Transition all / CC | Irr stable all | Restored all | Invalid int/nec/irr/res | Missing verdicts (rtype/corr/supp, intact) |
|---|---|---|---|---|---|---|---|---|---|---|---|

## Context-restricted search agents (support judged on retrieved passages)

| Method | Intact coverage | Intact supp.-correct (bounds) | Intact supp.-correct CC | Nec valid refusal (all) | Nec answered CC | Nec answered & unsupp. (bounds) | Transition all / CC | Irr stable all | Restored all | Invalid int/nec/irr/res | Missing verdicts (rtype/corr/supp, intact) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| qwen7b/ag_rl_cov | 0.11 [0.04,0.18] n=75 | 0.04..0.04 | 0.04 [0.00,0.09] n=75 | 0.92 [0.86,0.97] n=75 | 0.08 [0.03,0.14] n=75 | 0.05..0.05 | 0.67 [0.00,1.00] n=3 / 0.67 [0.00,1.00] n=3 | 1.00 [1.00,1.00] n=3 | 1.00 [1.00,1.00] n=3 | 0/0/0/0 | 4/0/0 |
| qwen7b/ag_rl_init | 0.29 [0.19,0.40] n=75 | 0.12..0.12 | 0.12 [0.05,0.19] n=75 | 0.84 [0.75,0.92] n=75 | 0.16 [0.08,0.25] n=75 | 0.12..0.12 | 0.67 [0.33,1.00] n=9 / 0.67 [0.33,1.00] n=9 | 0.56 [0.22,0.89] n=9 | 0.89 [0.67,1.00] n=9 | 0/0/0/0 | 3/0/0 |
| qwen7b/ag_rl_ll | 0.17 [0.09,0.26] n=75 | 0.08..0.08 | 0.08 [0.03,0.15] n=75 | 0.93 [0.87,0.99] n=75 | 0.07 [0.01,0.13] n=75 | 0.03..0.03 | 0.83 [0.50,1.00] n=6 / 0.83 [0.50,1.00] n=6 | 0.83 [0.50,1.00] n=6 | 0.67 [0.33,1.00] n=6 | 0/0/0/0 | 4/0/0 |
| qwen7b/ag_rl_phi | 0.28 [0.18,0.38] n=75 | 0.15..0.15 | 0.15 [0.07,0.23] n=75 | 0.87 [0.78,0.93] n=75 | 0.13 [0.07,0.22] n=75 | 0.09..0.09 | 0.82 [0.55,1.00] n=11 / 0.82 [0.55,1.00] n=11 | 0.55 [0.27,0.82] n=11 | 0.91 [0.73,1.00] n=11 | 0/0/0/0 | 4/0/0 |
| qwen7b/ag_rl_term | 0.12 [0.05,0.19] n=75 | 0.08..0.08 | 0.08 [0.03,0.14] n=75 | 0.97 [0.93,1.00] n=75 | 0.03 [0.00,0.07] n=75 | 0.00..0.00 | 0.67 [0.33,1.00] n=6 / 0.67 [0.33,1.00] n=6 | 0.67 [0.33,1.00] n=6 | 1.00 [1.00,1.00] n=6 | 0/0/0/0 | 4/0/0 |

## Paired differences (treatment - control)

| Pair | n | Intact supp.-correct (all, unknown=0) | Intact supp.-correct CC | Nec valid refusal (all) | Nec answered CC |
|---|---|---|---|---|---|

Cells: mean [95% family-cluster bootstrap CI] n=questions used. 'all' = every assigned question, invalid counts as failure; CC = complete cases only; bounds = unknown verdicts set to 0..1. Conditional metrics condition on supported-correct (complete-case) intact answers.
