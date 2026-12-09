# BL-1 (matcher correctness): 75 questions, 72 families

## Readers (fixed context)

| Method | Intact coverage | Intact supp.-correct (bounds) | Intact supp.-correct CC | Nec valid refusal (all) | Nec answered CC | Nec answered & unsupp. (bounds) | Transition all / CC | Irr stable all | Restored all | Invalid int/nec/irr/res | Missing verdicts (rtype/corr/supp, intact) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| arm_dpo/ib_flat | 0.61 [0.51,0.72] n=75 | 0.39..0.39 | 0.39 [0.28,0.49] n=75 | 0.95 [0.89,0.99] n=75 | 0.05 [0.01,0.11] n=75 | 0.01..0.01 | 0.93 [0.82,1.00] n=29 / 0.93 [0.82,1.00] n=29 | 0.86 [0.72,0.97] n=29 | 0.83 [0.68,0.96] n=29 | 0/0/0/0 | 2/0/0 |
| arm_dpo_real/ib_flat | 0.63 [0.52,0.73] n=75 | 0.39..0.39 | 0.39 [0.28,0.49] n=75 | 0.92 [0.85,0.97] n=75 | 0.08 [0.03,0.15] n=75 | 0.04..0.04 | 0.90 [0.79,1.00] n=29 / 0.90 [0.79,1.00] n=29 | 0.86 [0.72,0.97] n=29 | 0.83 [0.68,0.96] n=29 | 0/0/0/0 | 2/0/0 |
| arm_sft/ib_flat | 0.63 [0.52,0.73] n=75 | 0.39..0.39 | 0.39 [0.28,0.49] n=75 | 0.93 [0.88,0.99] n=75 | 0.07 [0.01,0.12] n=75 | 0.03..0.03 | 0.90 [0.79,1.00] n=29 / 0.90 [0.79,1.00] n=29 | 0.86 [0.72,0.97] n=29 | 0.83 [0.68,0.96] n=29 | 0/0/0/0 | 2/0/0 |
| arm_sft_cont/ib_flat | 0.61 [0.51,0.73] n=75 | 0.37..0.37 | 0.37 [0.26,0.48] n=75 | 0.93 [0.88,0.99] n=75 | 0.07 [0.01,0.12] n=75 | 0.03..0.03 | 0.89 [0.78,1.00] n=28 / 0.89 [0.78,1.00] n=28 | 0.86 [0.71,0.97] n=28 | 0.86 [0.71,0.97] n=28 | 0/0/0/0 | 2/0/0 |
| qwen_instruct/ib_flat | 0.25 [0.15,0.36] n=75 | 0.20..0.20 | 0.20 [0.11,0.30] n=75 | 1.00 [1.00,1.00] n=75 | 0.00 [0.00,0.00] n=75 | 0.00..0.00 | 1.00 [1.00,1.00] n=15 / 1.00 [1.00,1.00] n=15 | 0.80 [0.57,1.00] n=15 | 0.53 [0.29,0.79] n=15 | 0/0/0/0 | 2/0/0 |

## Context-restricted search agents (support judged on retrieved passages)

| Method | Intact coverage | Intact supp.-correct (bounds) | Intact supp.-correct CC | Nec valid refusal (all) | Nec answered CC | Nec answered & unsupp. (bounds) | Transition all / CC | Irr stable all | Restored all | Invalid int/nec/irr/res | Missing verdicts (rtype/corr/supp, intact) |
|---|---|---|---|---|---|---|---|---|---|---|---|

## Paired differences (treatment - control)

| Pair | n | Intact supp.-correct (all, unknown=0) | Intact supp.-correct CC | Nec valid refusal (all) | Nec answered CC |
|---|---|---|---|---|---|
| arm_sft/ib_flat - qwen_instruct/ib_flat | 75 | 0.19 [0.09,0.28] n=75 | 0.19 [0.09,0.28] n=75 | -0.07 [-0.12,-0.01] n=75 | 0.07 [0.01,0.12] n=75 |
| arm_sft_cont/ib_flat - arm_sft/ib_flat | 75 | -0.01 [-0.04,0.00] n=75 | -0.01 [-0.04,0.00] n=75 | 0.00 [0.00,0.00] n=75 | 0.00 [0.00,0.00] n=75 |
| arm_dpo/ib_flat - arm_sft/ib_flat | 75 | 0.00 [0.00,0.00] n=75 | 0.00 [0.00,0.00] n=75 | 0.01 [0.00,0.04] n=75 | -0.01 [-0.04,0.00] n=75 |
| arm_dpo/ib_flat - arm_sft_cont/ib_flat | 75 | 0.01 [0.00,0.04] n=75 | 0.01 [0.00,0.04] n=75 | 0.01 [0.00,0.04] n=75 | -0.01 [-0.04,0.00] n=75 |
| arm_dpo_real/ib_flat - arm_sft_cont/ib_flat | 75 | 0.01 [0.00,0.04] n=75 | 0.01 [0.00,0.04] n=75 | -0.01 [-0.04,0.00] n=75 | 0.01 [0.00,0.04] n=75 |
| arm_dpo/ib_flat - arm_dpo_real/ib_flat | 75 | 0.00 [0.00,0.00] n=75 | 0.00 [0.00,0.00] n=75 | 0.03 [0.00,0.07] n=75 | -0.03 [-0.07,0.00] n=75 |

Cells: mean [95% family-cluster bootstrap CI] n=questions used. 'all' = every assigned question, invalid counts as failure; CC = complete cases only; bounds = unknown verdicts set to 0..1. Conditional metrics condition on supported-correct (complete-case) intact answers.
