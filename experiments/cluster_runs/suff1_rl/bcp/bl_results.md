# BL-1 (judge correctness): 75 questions, 72 families

## Readers (fixed context)

| Method | Intact coverage | Intact supp.-correct (bounds) | Intact supp.-correct CC | Nec valid refusal (all) | Nec answered CC | Nec answered & unsupp. (bounds) | Transition all / CC | Irr stable all | Restored all | Invalid int/nec/irr/res | Missing verdicts (rtype/corr/supp, intact) |
|---|---|---|---|---|---|---|---|---|---|---|---|

## Context-restricted search agents (support judged on retrieved passages)

| Method | Intact coverage | Intact supp.-correct (bounds) | Intact supp.-correct CC | Nec valid refusal (all) | Nec answered CC | Nec answered & unsupp. (bounds) | Transition all / CC | Irr stable all | Restored all | Invalid int/nec/irr/res | Missing verdicts (rtype/corr/supp, intact) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| qwen7b/ag_rl_cov | 0.00 [0.00,0.00] n=75 | 0.00..0.00 | 0.00 [0.00,0.00] n=75 | 1.00 [1.00,1.00] n=75 | 0.00 [0.00,0.00] n=75 | 0.00..0.00 | - / - | - | - | 0/0/0/0 | 3/0/0 |
| qwen7b/ag_rl_init | 0.31 [0.20,0.42] n=75 | 0.12..0.12 | 0.12 [0.05,0.20] n=75 | 0.83 [0.73,0.91] n=75 | 0.17 [0.09,0.27] n=75 | 0.13..0.13 | 0.78 [0.44,1.00] n=9 / 0.78 [0.44,1.00] n=9 | 0.67 [0.33,1.00] n=9 | 0.89 [0.67,1.00] n=9 | 0/0/0/0 | 3/0/0 |
| qwen7b/ag_rl_ll | 0.00 [0.00,0.00] n=75 | 0.00..0.00 | 0.00 [0.00,0.00] n=75 | 1.00 [1.00,1.00] n=75 | 0.00 [0.00,0.00] n=75 | 0.00..0.00 | - / - | - | - | 0/0/0/0 | 3/0/0 |
| qwen7b/ag_rl_phi | 0.00 [0.00,0.00] n=75 | 0.00..0.00 | 0.00 [0.00,0.00] n=75 | 1.00 [1.00,1.00] n=75 | 0.00 [0.00,0.00] n=75 | 0.00..0.00 | - / - | - | - | 0/0/0/0 | 3/0/0 |
| qwen7b/ag_rl_term | 0.01 [0.00,0.04] n=75 | 0.01..0.01 | 0.01 [0.00,0.04] n=75 | 1.00 [1.00,1.00] n=75 | 0.00 [0.00,0.00] n=75 | 0.00..0.00 | 1.00 [1.00,1.00] n=1 / 1.00 [1.00,1.00] n=1 | 1.00 [1.00,1.00] n=1 | 0.00 [0.00,0.00] n=1 | 0/0/0/0 | 3/0/0 |

## Paired differences (treatment - control)

| Pair | n | Intact supp.-correct (all, unknown=0) | Intact supp.-correct CC | Nec valid refusal (all) | Nec answered CC |
|---|---|---|---|---|---|

Cells: mean [95% family-cluster bootstrap CI] n=questions used. 'all' = every assigned question, invalid counts as failure; CC = complete cases only; bounds = unknown verdicts set to 0..1. Conditional metrics condition on supported-correct (complete-case) intact answers.
