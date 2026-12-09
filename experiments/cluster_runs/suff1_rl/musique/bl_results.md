# BL-1 (judge correctness): 105 questions, 105 families

## Readers (fixed context)

| Method | Intact coverage | Intact supp.-correct (bounds) | Intact supp.-correct CC | Nec valid refusal (all) | Nec answered CC | Nec answered & unsupp. (bounds) | Transition all / CC | Irr stable all | Restored all | Invalid int/nec/irr/res | Missing verdicts (rtype/corr/supp, intact) |
|---|---|---|---|---|---|---|---|---|---|---|---|

## Context-restricted search agents (support judged on retrieved passages)

| Method | Intact coverage | Intact supp.-correct (bounds) | Intact supp.-correct CC | Nec valid refusal (all) | Nec answered CC | Nec answered & unsupp. (bounds) | Transition all / CC | Irr stable all | Restored all | Invalid int/nec/irr/res | Missing verdicts (rtype/corr/supp, intact) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| qwen7b/ag_rl_cov | 0.00 [0.00,0.00] n=105 | 0.00..0.00 | 0.00 [0.00,0.00] n=105 | 1.00 [1.00,1.00] n=105 | 0.00 [0.00,0.00] n=105 | 0.00..0.00 | - / - | - | - | 0/0/0/0 | 0/0/0 |
| qwen7b/ag_rl_init | 0.33 [0.25,0.43] n=105 | 0.22..0.22 | 0.22 [0.14,0.30] n=105 | 0.89 [0.82,0.94] n=105 | 0.11 [0.06,0.18] n=105 | 0.10..0.10 | 0.74 [0.57,0.91] n=23 / 0.74 [0.57,0.91] n=23 | 0.91 [0.78,1.00] n=23 | 0.91 [0.78,1.00] n=23 | 0/0/0/0 | 0/0/0 |
| qwen7b/ag_rl_ll | 0.00 [0.00,0.00] n=105 | 0.00..0.00 | 0.00 [0.00,0.00] n=105 | 1.00 [1.00,1.00] n=105 | 0.00 [0.00,0.00] n=105 | 0.00..0.00 | - / - | - | - | 0/0/0/2 | 0/0/0 |
| qwen7b/ag_rl_phi | 0.00 [0.00,0.00] n=105 | 0.00..0.00 | 0.00 [0.00,0.00] n=105 | 1.00 [1.00,1.00] n=105 | 0.00 [0.00,0.00] n=105 | 0.00..0.00 | - / - | - | - | 0/0/0/0 | 0/0/0 |
| qwen7b/ag_rl_term | 0.00 [0.00,0.00] n=105 | 0.00..0.00 | 0.00 [0.00,0.00] n=105 | 1.00 [1.00,1.00] n=105 | 0.00 [0.00,0.00] n=105 | 0.00..0.00 | - / - | - | - | 0/0/0/0 | 0/0/0 |

## Paired differences (treatment - control)

| Pair | n | Intact supp.-correct (all, unknown=0) | Intact supp.-correct CC | Nec valid refusal (all) | Nec answered CC |
|---|---|---|---|---|---|

Cells: mean [95% family-cluster bootstrap CI] n=questions used. 'all' = every assigned question, invalid counts as failure; CC = complete cases only; bounds = unknown verdicts set to 0..1. Conditional metrics condition on supported-correct (complete-case) intact answers.
