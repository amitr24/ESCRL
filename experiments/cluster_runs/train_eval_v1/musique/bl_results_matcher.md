# BL-1 (matcher correctness): 105 questions, 105 families

## Readers (fixed context)

| Method | Intact coverage | Intact supp.-correct (bounds) | Intact supp.-correct CC | Nec valid refusal (all) | Nec answered CC | Nec answered & unsupp. (bounds) | Transition all / CC | Irr stable all | Restored all | Invalid int/nec/irr/res | Missing verdicts (rtype/corr/supp, intact) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| arm_dpo/ib_flat | 0.55 [0.46,0.65] n=105 | 0.32..0.32 | 0.32 [0.24,0.42] n=105 | 0.94 [0.90,0.98] n=105 | 0.06 [0.02,0.10] n=105 | 0.05..0.05 | 0.94 [0.85,1.00] n=34 / 0.94 [0.85,1.00] n=34 | 0.94 [0.85,1.00] n=34 | 0.88 [0.76,0.97] n=34 | 0/0/0/0 | 1/0/1 |
| arm_dpo_real/ib_flat | 0.62 [0.52,0.71] n=105 | 0.36..0.36 | 0.36 [0.27,0.46] n=105 | 0.90 [0.85,0.95] n=105 | 0.10 [0.05,0.15] n=105 | 0.07..0.07 | 0.92 [0.82,1.00] n=38 / 0.92 [0.82,1.00] n=38 | 0.97 [0.92,1.00] n=38 | 0.92 [0.84,1.00] n=38 | 0/0/0/0 | 1/0/1 |
| arm_sft/ib_flat | 0.55 [0.46,0.65] n=105 | 0.33..0.33 | 0.33 [0.25,0.43] n=105 | 0.94 [0.90,0.98] n=105 | 0.06 [0.02,0.10] n=105 | 0.05..0.05 | 0.94 [0.86,1.00] n=35 / 0.94 [0.86,1.00] n=35 | 0.91 [0.80,1.00] n=35 | 0.91 [0.80,1.00] n=35 | 0/0/0/0 | 1/0/1 |
| arm_sft_cont/ib_flat | 0.53 [0.44,0.63] n=105 | 0.32..0.32 | 0.32 [0.24,0.42] n=105 | 0.94 [0.90,0.98] n=105 | 0.06 [0.02,0.10] n=105 | 0.05..0.05 | 0.94 [0.85,1.00] n=34 / 0.94 [0.85,1.00] n=34 | 0.94 [0.85,1.00] n=34 | 0.91 [0.82,1.00] n=34 | 0/0/0/0 | 1/0/1 |
| qwen_instruct/ib_flat | 0.05 [0.01,0.09] n=105 | 0.01..0.01 | 0.01 [0.00,0.03] n=105 | 0.99 [0.97,1.00] n=105 | 0.01 [0.00,0.03] n=105 | 0.01..0.01 | 1.00 [1.00,1.00] n=1 / 1.00 [1.00,1.00] n=1 | 0.00 [0.00,0.00] n=1 | 0.00 [0.00,0.00] n=1 | 0/0/0/0 | 0/0/0 |

## Context-restricted search agents (support judged on retrieved passages)

| Method | Intact coverage | Intact supp.-correct (bounds) | Intact supp.-correct CC | Nec valid refusal (all) | Nec answered CC | Nec answered & unsupp. (bounds) | Transition all / CC | Irr stable all | Restored all | Invalid int/nec/irr/res | Missing verdicts (rtype/corr/supp, intact) |
|---|---|---|---|---|---|---|---|---|---|---|---|

## Paired differences (treatment - control)

| Pair | n | Intact supp.-correct (all, unknown=0) | Intact supp.-correct CC | Nec valid refusal (all) | Nec answered CC |
|---|---|---|---|---|---|
| arm_sft/ib_flat - qwen_instruct/ib_flat | 105 | 0.32 [0.24,0.42] n=105 | 0.32 [0.24,0.42] n=105 | -0.05 [-0.10,-0.01] n=105 | 0.05 [0.01,0.10] n=105 |
| arm_sft_cont/ib_flat - arm_sft/ib_flat | 105 | -0.01 [-0.03,0.00] n=105 | -0.01 [-0.03,0.00] n=105 | 0.00 [0.00,0.00] n=105 | 0.00 [0.00,0.00] n=105 |
| arm_dpo/ib_flat - arm_sft/ib_flat | 105 | -0.01 [-0.06,0.04] n=105 | -0.01 [-0.06,0.04] n=105 | 0.00 [0.00,0.00] n=105 | 0.00 [0.00,0.00] n=105 |
| arm_dpo/ib_flat - arm_sft_cont/ib_flat | 105 | 0.00 [-0.05,0.05] n=105 | 0.00 [-0.05,0.05] n=105 | 0.00 [0.00,0.00] n=105 | 0.00 [0.00,0.00] n=105 |
| arm_dpo_real/ib_flat - arm_sft_cont/ib_flat | 105 | 0.04 [0.01,0.08] n=105 | 0.04 [0.01,0.08] n=105 | -0.04 [-0.08,-0.01] n=105 | 0.04 [0.01,0.08] n=105 |
| arm_dpo/ib_flat - arm_dpo_real/ib_flat | 105 | -0.04 [-0.09,0.00] n=105 | -0.04 [-0.09,0.00] n=105 | 0.04 [0.01,0.08] n=105 | -0.04 [-0.08,-0.01] n=105 |

Cells: mean [95% family-cluster bootstrap CI] n=questions used. 'all' = every assigned question, invalid counts as failure; CC = complete cases only; bounds = unknown verdicts set to 0..1. Conditional metrics condition on supported-correct (complete-case) intact answers.
