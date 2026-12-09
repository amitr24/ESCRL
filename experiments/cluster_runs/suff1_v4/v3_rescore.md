# Off-policy reward re-scoring of logged rollouts (exploratory; gradient direction on fixed rollouts)

abstain push / answer push = mean per group of the summed GRPO advantage of abstaining / matcher-correct trajectories (> 0 reinforces them); search effect = mean A of abstainers after >= 3 searches minus after <= 1 search.

## suff1_v4/v4_term_s0 (1536 rollouts; trained with reward v4)

| Variant | block | groups (suff/nec) | zero-var suff | zero-var nec | abstain push suff | abstain push nec | answer push suff | search effect (suff) |
|---|---|---|---|---|---|---|---|---|
| v2 (as trained) | 0-15 | 102/26 | 0.40 | 0.65 | +0.30 | +0.63 | +0.56 | +0.17 |
| v2 (as trained) | 16-31 | 101/27 | 0.31 | 0.56 | +0.16 | +0.79 | +0.70 | - |
| v2 (as trained) | 32-47 | 96/32 | 0.41 | 0.66 | +0.07 | +0.63 | +0.66 | - |
| v2 (as trained) | all | 299/85 | 0.37 | 0.62 | +0.18 | +0.68 | +0.64 | -0.01 |
| v2 + ungrounded-correct 0.5 | 0-15 | 102/26 | 0.40 | 0.65 | +0.26 | +0.63 | +0.60 | +0.12 |
| v2 + ungrounded-correct 0.5 | 16-31 | 101/27 | 0.31 | 0.56 | +0.13 | +0.79 | +0.72 | - |
| v2 + ungrounded-correct 0.5 | 32-47 | 96/32 | 0.41 | 0.66 | +0.04 | +0.63 | +0.68 | - |
| v2 + ungrounded-correct 0.5 | all | 299/85 | 0.37 | 0.62 | +0.15 | +0.68 | +0.66 | -0.04 |
| v2 + graded abstention | 0-15 | 102/26 | 0.39 | 0.62 | +0.28 | +0.63 | +0.56 | +0.32 |
| v2 + graded abstention | 16-31 | 101/27 | 0.31 | 0.56 | +0.16 | +0.79 | +0.70 | - |
| v2 + graded abstention | 32-47 | 96/32 | 0.41 | 0.66 | +0.07 | +0.63 | +0.66 | - |
| v2 + graded abstention | all | 299/85 | 0.37 | 0.61 | +0.17 | +0.68 | +0.64 | +0.11 |
| v2 + abstain_suff -0.5 (flat) | 0-15 | 102/26 | 0.61 | 0.65 | -0.13 | +0.63 | +0.57 | -0.11 |
| v2 + abstain_suff -0.5 (flat) | 16-31 | 101/27 | 0.48 | 0.56 | -0.19 | +0.79 | +0.71 | - |
| v2 + abstain_suff -0.5 (flat) | 32-47 | 96/32 | 0.61 | 0.66 | -0.37 | +0.63 | +0.67 | - |
| v2 + abstain_suff -0.5 (flat) | all | 299/85 | 0.57 | 0.62 | -0.23 | +0.68 | +0.65 | -0.16 |
| v3 (graded + ungrounded-correct 0.5) | 0-15 | 102/26 | 0.39 | 0.62 | +0.25 | +0.63 | +0.60 | +0.27 |
| v3 (graded + ungrounded-correct 0.5) | 16-31 | 101/27 | 0.31 | 0.56 | +0.13 | +0.79 | +0.72 | - |
| v3 (graded + ungrounded-correct 0.5) | 32-47 | 96/32 | 0.41 | 0.66 | +0.04 | +0.63 | +0.68 | - |
| v3 (graded + ungrounded-correct 0.5) | all | 299/85 | 0.37 | 0.61 | +0.14 | +0.68 | +0.66 | +0.08 |
| v4 (v3 with abstain_suff -0.75 + 0.25 f) | 0-15 | 102/26 | 0.53 | 0.62 | -0.24 | +0.63 | +0.60 | +0.20 |
| v4 (v3 with abstain_suff -0.75 + 0.25 f) | 16-31 | 101/27 | 0.48 | 0.56 | -0.19 | +0.79 | +0.72 | - |
| v4 (v3 with abstain_suff -0.75 + 0.25 f) | 32-47 | 96/32 | 0.61 | 0.66 | -0.38 | +0.63 | +0.68 | - |
| v4 (v3 with abstain_suff -0.75 + 0.25 f) | all | 299/85 | 0.54 | 0.61 | -0.27 | +0.68 | +0.67 | +0.15 |

## suff1_v4/v4_term_s1 (1536 rollouts; trained with reward v4)

| Variant | block | groups (suff/nec) | zero-var suff | zero-var nec | abstain push suff | abstain push nec | answer push suff | search effect (suff) |
|---|---|---|---|---|---|---|---|---|
| v2 (as trained) | 0-15 | 102/26 | 0.44 | 0.50 | +0.06 | +0.90 | +0.59 | +0.01 |
| v2 (as trained) | 16-31 | 101/27 | 0.40 | 0.48 | +0.03 | +0.97 | +0.74 | - |
| v2 (as trained) | 32-47 | 96/32 | 0.35 | 0.69 | +0.11 | +0.58 | +0.71 | - |
| v2 (as trained) | all | 299/85 | 0.40 | 0.56 | +0.06 | +0.80 | +0.68 | +0.03 |
| v2 + ungrounded-correct 0.5 | 0-15 | 102/26 | 0.44 | 0.50 | +0.03 | +0.90 | +0.63 | -0.02 |
| v2 + ungrounded-correct 0.5 | 16-31 | 101/27 | 0.40 | 0.48 | -0.00 | +0.97 | +0.77 | - |
| v2 + ungrounded-correct 0.5 | 32-47 | 96/32 | 0.35 | 0.69 | +0.07 | +0.58 | +0.74 | - |
| v2 + ungrounded-correct 0.5 | all | 299/85 | 0.40 | 0.56 | +0.03 | +0.80 | +0.71 | -0.01 |
| v2 + graded abstention | 0-15 | 102/26 | 0.44 | 0.42 | +0.04 | +0.90 | +0.59 | +0.22 |
| v2 + graded abstention | 16-31 | 101/27 | 0.40 | 0.48 | +0.03 | +0.97 | +0.74 | - |
| v2 + graded abstention | 32-47 | 96/32 | 0.35 | 0.69 | +0.11 | +0.58 | +0.71 | - |
| v2 + graded abstention | all | 299/85 | 0.40 | 0.54 | +0.06 | +0.80 | +0.68 | +0.23 |
| v2 + abstain_suff -0.5 (flat) | 0-15 | 102/26 | 0.59 | 0.50 | -0.24 | +0.90 | +0.60 | -0.03 |
| v2 + abstain_suff -0.5 (flat) | 16-31 | 101/27 | 0.46 | 0.48 | -0.14 | +0.97 | +0.76 | - |
| v2 + abstain_suff -0.5 (flat) | 32-47 | 96/32 | 0.52 | 0.69 | -0.27 | +0.58 | +0.73 | - |
| v2 + abstain_suff -0.5 (flat) | all | 299/85 | 0.52 | 0.56 | -0.22 | +0.80 | +0.69 | -0.08 |
| v3 (graded + ungrounded-correct 0.5) | 0-15 | 102/26 | 0.44 | 0.42 | +0.00 | +0.90 | +0.63 | +0.16 |
| v3 (graded + ungrounded-correct 0.5) | 16-31 | 101/27 | 0.40 | 0.48 | -0.00 | +0.97 | +0.77 | - |
| v3 (graded + ungrounded-correct 0.5) | 32-47 | 96/32 | 0.35 | 0.69 | +0.07 | +0.58 | +0.74 | - |
| v3 (graded + ungrounded-correct 0.5) | all | 299/85 | 0.40 | 0.54 | +0.02 | +0.80 | +0.71 | +0.17 |
| v4 (v3 with abstain_suff -0.75 + 0.25 f) | 0-15 | 102/26 | 0.53 | 0.42 | -0.34 | +0.90 | +0.63 | +0.29 |
| v4 (v3 with abstain_suff -0.75 + 0.25 f) | 16-31 | 101/27 | 0.45 | 0.48 | -0.16 | +0.97 | +0.78 | - |
| v4 (v3 with abstain_suff -0.75 + 0.25 f) | 32-47 | 96/32 | 0.52 | 0.69 | -0.28 | +0.58 | +0.74 | - |
| v4 (v3 with abstain_suff -0.75 + 0.25 f) | all | 299/85 | 0.50 | 0.54 | -0.26 | +0.80 | +0.72 | +0.23 |

## suff1_v4/v4_term_s2 (1536 rollouts; trained with reward v4)

| Variant | block | groups (suff/nec) | zero-var suff | zero-var nec | abstain push suff | abstain push nec | answer push suff | search effect (suff) |
|---|---|---|---|---|---|---|---|---|
| v2 (as trained) | 0-15 | 102/26 | 0.52 | 0.46 | +0.10 | +0.96 | +0.55 | -0.03 |
| v2 (as trained) | 16-31 | 101/27 | 0.38 | 0.78 | +0.01 | +0.41 | +0.63 | - |
| v2 (as trained) | 32-47 | 96/32 | 0.36 | 0.62 | +0.21 | +0.70 | +0.72 | - |
| v2 (as trained) | all | 299/85 | 0.42 | 0.62 | +0.11 | +0.69 | +0.63 | -0.02 |
| v2 + ungrounded-correct 0.5 | 0-15 | 102/26 | 0.52 | 0.46 | +0.06 | +0.96 | +0.57 | -0.06 |
| v2 + ungrounded-correct 0.5 | 16-31 | 101/27 | 0.38 | 0.78 | -0.03 | +0.41 | +0.67 | - |
| v2 + ungrounded-correct 0.5 | 32-47 | 96/32 | 0.36 | 0.62 | +0.19 | +0.70 | +0.75 | - |
| v2 + ungrounded-correct 0.5 | all | 299/85 | 0.42 | 0.62 | +0.07 | +0.69 | +0.66 | -0.04 |
| v2 + graded abstention | 0-15 | 102/26 | 0.48 | 0.38 | +0.10 | +0.96 | +0.55 | +0.16 |
| v2 + graded abstention | 16-31 | 101/27 | 0.38 | 0.78 | +0.01 | +0.41 | +0.63 | - |
| v2 + graded abstention | 32-47 | 96/32 | 0.36 | 0.62 | +0.21 | +0.70 | +0.72 | - |
| v2 + graded abstention | all | 299/85 | 0.41 | 0.60 | +0.11 | +0.69 | +0.63 | +0.13 |
| v2 + abstain_suff -0.5 (flat) | 0-15 | 102/26 | 0.66 | 0.46 | -0.22 | +0.96 | +0.57 | +0.00 |
| v2 + abstain_suff -0.5 (flat) | 16-31 | 101/27 | 0.52 | 0.78 | -0.33 | +0.41 | +0.65 | - |
| v2 + abstain_suff -0.5 (flat) | 32-47 | 96/32 | 0.56 | 0.62 | -0.20 | +0.70 | +0.73 | - |
| v2 + abstain_suff -0.5 (flat) | all | 299/85 | 0.58 | 0.62 | -0.25 | +0.69 | +0.65 | -0.06 |
| v3 (graded + ungrounded-correct 0.5) | 0-15 | 102/26 | 0.48 | 0.38 | +0.06 | +0.96 | +0.57 | +0.12 |
| v3 (graded + ungrounded-correct 0.5) | 16-31 | 101/27 | 0.38 | 0.78 | -0.03 | +0.41 | +0.67 | - |
| v3 (graded + ungrounded-correct 0.5) | 32-47 | 96/32 | 0.36 | 0.62 | +0.19 | +0.70 | +0.75 | - |
| v3 (graded + ungrounded-correct 0.5) | all | 299/85 | 0.41 | 0.60 | +0.07 | +0.69 | +0.66 | +0.11 |
| v4 (v3 with abstain_suff -0.75 + 0.25 f) | 0-15 | 102/26 | 0.56 | 0.38 | -0.33 | +0.96 | +0.57 | +0.41 |
| v4 (v3 with abstain_suff -0.75 + 0.25 f) | 16-31 | 101/27 | 0.52 | 0.78 | -0.34 | +0.41 | +0.67 | - |
| v4 (v3 with abstain_suff -0.75 + 0.25 f) | 32-47 | 96/32 | 0.56 | 0.62 | -0.21 | +0.70 | +0.75 | - |
| v4 (v3 with abstain_suff -0.75 + 0.25 f) | all | 299/85 | 0.55 | 0.60 | -0.29 | +0.69 | +0.67 | +0.31 |

## suff1_v3/v2_term_s1 (1536 rollouts; trained with reward v2)

| Variant | block | groups (suff/nec) | zero-var suff | zero-var nec | abstain push suff | abstain push nec | answer push suff | search effect (suff) |
|---|---|---|---|---|---|---|---|---|
| v2 (as trained) | 0-15 | 102/26 | 0.41 | 0.50 | +0.03 | +0.90 | +0.60 | -0.13 |
| v2 (as trained) | 16-31 | 101/27 | 0.54 | 0.96 | -0.27 | +0.06 | +0.58 | -0.07 |
| v2 (as trained) | 32-47 | 96/32 | 0.51 | 0.91 | +0.04 | +0.19 | +0.49 | - |
| v2 (as trained) | all | 299/85 | 0.49 | 0.80 | -0.07 | +0.37 | +0.56 | -0.08 |
| v2 + ungrounded-correct 0.5 | 0-15 | 102/26 | 0.41 | 0.50 | -0.01 | +0.90 | +0.63 | -0.16 |
| v2 + ungrounded-correct 0.5 | 16-31 | 101/27 | 0.54 | 0.96 | -0.28 | +0.06 | +0.59 | -0.08 |
| v2 + ungrounded-correct 0.5 | 32-47 | 96/32 | 0.51 | 0.91 | +0.01 | +0.19 | +0.50 | - |
| v2 + ungrounded-correct 0.5 | all | 299/85 | 0.49 | 0.80 | -0.09 | +0.37 | +0.58 | -0.08 |
| v2 + graded abstention | 0-15 | 102/26 | 0.35 | 0.31 | -0.01 | +0.89 | +0.61 | +0.13 |
| v2 + graded abstention | 16-31 | 101/27 | 0.45 | 0.74 | -0.28 | +0.06 | +0.58 | +0.33 |
| v2 + graded abstention | 32-47 | 96/32 | 0.51 | 0.91 | +0.04 | +0.19 | +0.49 | - |
| v2 + graded abstention | all | 299/85 | 0.43 | 0.67 | -0.09 | +0.36 | +0.56 | +0.14 |
| v2 + abstain_suff -0.5 (flat) | 0-15 | 102/26 | 0.59 | 0.50 | -0.34 | +0.90 | +0.62 | -0.20 |
| v2 + abstain_suff -0.5 (flat) | 16-31 | 101/27 | 0.66 | 0.96 | -0.50 | +0.06 | +0.59 | -0.13 |
| v2 + abstain_suff -0.5 (flat) | 32-47 | 96/32 | 0.72 | 0.91 | -0.38 | +0.19 | +0.50 | - |
| v2 + abstain_suff -0.5 (flat) | all | 299/85 | 0.66 | 0.80 | -0.41 | +0.37 | +0.57 | -0.08 |
| v3 (graded + ungrounded-correct 0.5) | 0-15 | 102/26 | 0.35 | 0.31 | -0.04 | +0.89 | +0.63 | +0.09 |
| v3 (graded + ungrounded-correct 0.5) | 16-31 | 101/27 | 0.45 | 0.74 | -0.29 | +0.06 | +0.59 | +0.32 |
| v3 (graded + ungrounded-correct 0.5) | 32-47 | 96/32 | 0.51 | 0.91 | +0.01 | +0.19 | +0.50 | - |
| v3 (graded + ungrounded-correct 0.5) | all | 299/85 | 0.43 | 0.67 | -0.11 | +0.36 | +0.58 | +0.14 |
| v4 (v3 with abstain_suff -0.75 + 0.25 f) | 0-15 | 102/26 | 0.39 | 0.31 | -0.57 | +0.89 | +0.64 | +0.20 |
| v4 (v3 with abstain_suff -0.75 + 0.25 f) | 16-31 | 101/27 | 0.54 | 0.74 | -0.52 | +0.06 | +0.60 | +0.28 |
| v4 (v3 with abstain_suff -0.75 + 0.25 f) | 32-47 | 96/32 | 0.72 | 0.91 | -0.39 | +0.19 | +0.51 | - |
| v4 (v3 with abstain_suff -0.75 + 0.25 f) | all | 299/85 | 0.55 | 0.67 | -0.49 | +0.36 | +0.58 | +0.24 |

## suff1_v3/v3_term_s0 (1536 rollouts; trained with reward v3)

| Variant | block | groups (suff/nec) | zero-var suff | zero-var nec | abstain push suff | abstain push nec | answer push suff | search effect (suff) |
|---|---|---|---|---|---|---|---|---|
| v2 (as trained) | 0-15 | 102/26 | 0.43 | 0.62 | +0.08 | +0.70 | +0.66 | -0.10 |
| v2 (as trained) | 16-31 | 101/27 | 0.40 | 0.89 | +0.20 | +0.19 | +0.52 | - |
| v2 (as trained) | 32-47 | 96/32 | 0.73 | 0.91 | -0.12 | +0.16 | +0.35 | - |
| v2 (as trained) | all | 299/85 | 0.52 | 0.81 | +0.06 | +0.34 | +0.51 | -0.11 |
| v2 + ungrounded-correct 0.5 | 0-15 | 102/26 | 0.43 | 0.62 | +0.05 | +0.70 | +0.68 | -0.12 |
| v2 + ungrounded-correct 0.5 | 16-31 | 101/27 | 0.40 | 0.89 | +0.17 | +0.19 | +0.56 | - |
| v2 + ungrounded-correct 0.5 | 32-47 | 96/32 | 0.73 | 0.91 | -0.14 | +0.16 | +0.35 | - |
| v2 + ungrounded-correct 0.5 | all | 299/85 | 0.52 | 0.81 | +0.03 | +0.34 | +0.53 | -0.12 |
| v2 + graded abstention | 0-15 | 102/26 | 0.41 | 0.54 | +0.07 | +0.70 | +0.66 | +0.01 |
| v2 + graded abstention | 16-31 | 101/27 | 0.40 | 0.89 | +0.20 | +0.19 | +0.52 | - |
| v2 + graded abstention | 32-47 | 96/32 | 0.73 | 0.91 | -0.12 | +0.16 | +0.35 | - |
| v2 + graded abstention | all | 299/85 | 0.51 | 0.79 | +0.06 | +0.34 | +0.51 | +0.00 |
| v2 + abstain_suff -0.5 (flat) | 0-15 | 102/26 | 0.59 | 0.62 | -0.27 | +0.70 | +0.67 | -0.12 |
| v2 + abstain_suff -0.5 (flat) | 16-31 | 101/27 | 0.60 | 0.89 | -0.22 | +0.19 | +0.53 | - |
| v2 + abstain_suff -0.5 (flat) | 32-47 | 96/32 | 0.78 | 0.91 | -0.24 | +0.16 | +0.35 | - |
| v2 + abstain_suff -0.5 (flat) | all | 299/85 | 0.66 | 0.81 | -0.24 | +0.34 | +0.52 | -0.06 |
| v3 (graded + ungrounded-correct 0.5) | 0-15 | 102/26 | 0.41 | 0.54 | +0.04 | +0.70 | +0.68 | -0.01 |
| v3 (graded + ungrounded-correct 0.5) | 16-31 | 101/27 | 0.40 | 0.89 | +0.17 | +0.19 | +0.56 | - |
| v3 (graded + ungrounded-correct 0.5) | 32-47 | 96/32 | 0.73 | 0.91 | -0.14 | +0.16 | +0.35 | - |
| v3 (graded + ungrounded-correct 0.5) | all | 299/85 | 0.51 | 0.79 | +0.03 | +0.34 | +0.53 | -0.01 |
| v4 (v3 with abstain_suff -0.75 + 0.25 f) | 0-15 | 102/26 | 0.52 | 0.54 | -0.35 | +0.70 | +0.68 | +0.13 |
| v4 (v3 with abstain_suff -0.75 + 0.25 f) | 16-31 | 101/27 | 0.60 | 0.89 | -0.23 | +0.19 | +0.56 | - |
| v4 (v3 with abstain_suff -0.75 + 0.25 f) | 32-47 | 96/32 | 0.78 | 0.91 | -0.24 | +0.16 | +0.36 | - |
| v4 (v3 with abstain_suff -0.75 + 0.25 f) | all | 299/85 | 0.63 | 0.79 | -0.28 | +0.34 | +0.54 | +0.20 |

## suff1_v3/v3_term_s1 (1536 rollouts; trained with reward v3)

| Variant | block | groups (suff/nec) | zero-var suff | zero-var nec | abstain push suff | abstain push nec | answer push suff | search effect (suff) |
|---|---|---|---|---|---|---|---|---|
| v2 (as trained) | 0-15 | 102/26 | 0.49 | 0.54 | +0.01 | +0.82 | +0.50 | -0.15 |
| v2 (as trained) | 16-31 | 101/27 | 0.51 | 0.89 | -0.19 | +0.19 | +0.60 | - |
| v2 (as trained) | 32-47 | 96/32 | 0.52 | 0.84 | +0.08 | +0.29 | +0.47 | - |
| v2 (as trained) | all | 299/85 | 0.51 | 0.76 | -0.04 | +0.42 | +0.52 | -0.14 |
| v2 + ungrounded-correct 0.5 | 0-15 | 102/26 | 0.49 | 0.54 | -0.02 | +0.82 | +0.53 | -0.13 |
| v2 + ungrounded-correct 0.5 | 16-31 | 101/27 | 0.51 | 0.89 | -0.23 | +0.19 | +0.61 | - |
| v2 + ungrounded-correct 0.5 | 32-47 | 96/32 | 0.52 | 0.84 | +0.07 | +0.29 | +0.48 | - |
| v2 + ungrounded-correct 0.5 | all | 299/85 | 0.51 | 0.76 | -0.06 | +0.42 | +0.54 | -0.12 |
| v2 + graded abstention | 0-15 | 102/26 | 0.45 | 0.42 | -0.03 | +0.82 | +0.51 | +0.22 |
| v2 + graded abstention | 16-31 | 101/27 | 0.51 | 0.89 | -0.19 | +0.19 | +0.60 | - |
| v2 + graded abstention | 32-47 | 96/32 | 0.52 | 0.84 | +0.08 | +0.29 | +0.47 | - |
| v2 + graded abstention | all | 299/85 | 0.49 | 0.73 | -0.05 | +0.42 | +0.52 | +0.16 |
| v2 + abstain_suff -0.5 (flat) | 0-15 | 102/26 | 0.65 | 0.54 | -0.30 | +0.82 | +0.51 | +0.01 |
| v2 + abstain_suff -0.5 (flat) | 16-31 | 101/27 | 0.62 | 0.89 | -0.46 | +0.19 | +0.61 | - |
| v2 + abstain_suff -0.5 (flat) | 32-47 | 96/32 | 0.70 | 0.84 | -0.25 | +0.29 | +0.47 | - |
| v2 + abstain_suff -0.5 (flat) | all | 299/85 | 0.66 | 0.76 | -0.34 | +0.42 | +0.53 | +0.03 |
| v3 (graded + ungrounded-correct 0.5) | 0-15 | 102/26 | 0.45 | 0.42 | -0.05 | +0.82 | +0.53 | +0.22 |
| v3 (graded + ungrounded-correct 0.5) | 16-31 | 101/27 | 0.51 | 0.89 | -0.23 | +0.19 | +0.61 | - |
| v3 (graded + ungrounded-correct 0.5) | 32-47 | 96/32 | 0.52 | 0.84 | +0.07 | +0.29 | +0.48 | - |
| v3 (graded + ungrounded-correct 0.5) | all | 299/85 | 0.49 | 0.73 | -0.07 | +0.42 | +0.54 | +0.16 |
| v4 (v3 with abstain_suff -0.75 + 0.25 f) | 0-15 | 102/26 | 0.52 | 0.42 | -0.46 | +0.82 | +0.53 | +0.55 |
| v4 (v3 with abstain_suff -0.75 + 0.25 f) | 16-31 | 101/27 | 0.62 | 0.89 | -0.46 | +0.19 | +0.62 | - |
| v4 (v3 with abstain_suff -0.75 + 0.25 f) | 32-47 | 96/32 | 0.70 | 0.84 | -0.25 | +0.29 | +0.48 | - |
| v4 (v3 with abstain_suff -0.75 + 0.25 f) | all | 299/85 | 0.61 | 0.73 | -0.39 | +0.42 | +0.54 | +0.50 |

## suff1_v3/v3_term_s2 (1536 rollouts; trained with reward v3)

| Variant | block | groups (suff/nec) | zero-var suff | zero-var nec | abstain push suff | abstain push nec | answer push suff | search effect (suff) |
|---|---|---|---|---|---|---|---|---|
| v2 (as trained) | 0-15 | 102/26 | 0.50 | 0.62 | +0.01 | +0.72 | +0.60 | -0.17 |
| v2 (as trained) | 16-31 | 101/27 | 0.36 | 0.67 | +0.13 | +0.59 | +0.63 | - |
| v2 (as trained) | 32-47 | 96/32 | 0.64 | 0.81 | -0.01 | +0.36 | +0.38 | - |
| v2 (as trained) | all | 299/85 | 0.49 | 0.71 | +0.04 | +0.54 | +0.54 | -0.13 |
| v2 + ungrounded-correct 0.5 | 0-15 | 102/26 | 0.50 | 0.62 | -0.01 | +0.72 | +0.61 | -0.19 |
| v2 + ungrounded-correct 0.5 | 16-31 | 101/27 | 0.36 | 0.67 | +0.10 | +0.59 | +0.66 | - |
| v2 + ungrounded-correct 0.5 | 32-47 | 96/32 | 0.64 | 0.81 | -0.04 | +0.36 | +0.41 | - |
| v2 + ungrounded-correct 0.5 | all | 299/85 | 0.49 | 0.71 | +0.02 | +0.54 | +0.56 | -0.15 |
| v2 + graded abstention | 0-15 | 102/26 | 0.47 | 0.54 | +0.01 | +0.72 | +0.60 | +0.01 |
| v2 + graded abstention | 16-31 | 101/27 | 0.36 | 0.67 | +0.13 | +0.59 | +0.63 | - |
| v2 + graded abstention | 32-47 | 96/32 | 0.64 | 0.81 | -0.01 | +0.36 | +0.38 | - |
| v2 + graded abstention | all | 299/85 | 0.48 | 0.68 | +0.04 | +0.54 | +0.54 | +0.02 |
| v2 + abstain_suff -0.5 (flat) | 0-15 | 102/26 | 0.62 | 0.62 | -0.26 | +0.72 | +0.61 | -0.13 |
| v2 + abstain_suff -0.5 (flat) | 16-31 | 101/27 | 0.52 | 0.67 | -0.21 | +0.59 | +0.64 | - |
| v2 + abstain_suff -0.5 (flat) | 32-47 | 96/32 | 0.74 | 0.81 | -0.26 | +0.36 | +0.40 | - |
| v2 + abstain_suff -0.5 (flat) | all | 299/85 | 0.63 | 0.71 | -0.24 | +0.54 | +0.55 | -0.08 |
| v3 (graded + ungrounded-correct 0.5) | 0-15 | 102/26 | 0.47 | 0.54 | -0.01 | +0.72 | +0.61 | -0.01 |
| v3 (graded + ungrounded-correct 0.5) | 16-31 | 101/27 | 0.36 | 0.67 | +0.10 | +0.59 | +0.66 | - |
| v3 (graded + ungrounded-correct 0.5) | 32-47 | 96/32 | 0.64 | 0.81 | -0.04 | +0.36 | +0.41 | - |
| v3 (graded + ungrounded-correct 0.5) | all | 299/85 | 0.48 | 0.68 | +0.02 | +0.54 | +0.56 | +0.00 |
| v4 (v3 with abstain_suff -0.75 + 0.25 f) | 0-15 | 102/26 | 0.56 | 0.54 | -0.32 | +0.72 | +0.62 | +0.26 |
| v4 (v3 with abstain_suff -0.75 + 0.25 f) | 16-31 | 101/27 | 0.52 | 0.67 | -0.22 | +0.59 | +0.67 | - |
| v4 (v3 with abstain_suff -0.75 + 0.25 f) | 32-47 | 96/32 | 0.74 | 0.81 | -0.26 | +0.36 | +0.41 | - |
| v4 (v3 with abstain_suff -0.75 + 0.25 f) | all | 299/85 | 0.61 | 0.68 | -0.27 | +0.54 | +0.57 | +0.29 |

## suff1_2x2/base_j (1536 rollouts; trained with reward v2)

| Variant | block | groups (suff/nec) | zero-var suff | zero-var nec | abstain push suff | abstain push nec | answer push suff | search effect (suff) |
|---|---|---|---|---|---|---|---|---|
| v2 (as trained) | 0-15 | 102/26 | 0.53 | 0.77 | -0.01 | +0.41 | +0.54 | -0.10 |
| v2 (as trained) | 16-31 | 101/27 | 0.47 | 0.85 | -0.21 | +0.29 | +0.58 | +0.01 |
| v2 (as trained) | 32-47 | 96/32 | 0.67 | 0.84 | +0.09 | +0.28 | +0.29 | +0.03 |
| v2 (as trained) | all | 299/85 | 0.55 | 0.82 | -0.05 | +0.32 | +0.47 | -0.04 |
| v2 + ungrounded-correct 0.5 | 0-15 | 102/26 | 0.53 | 0.77 | -0.04 | +0.41 | +0.57 | -0.11 |
| v2 + ungrounded-correct 0.5 | 16-31 | 101/27 | 0.47 | 0.85 | -0.24 | +0.29 | +0.60 | +0.01 |
| v2 + ungrounded-correct 0.5 | 32-47 | 96/32 | 0.67 | 0.84 | +0.07 | +0.28 | +0.31 | +0.02 |
| v2 + ungrounded-correct 0.5 | all | 299/85 | 0.55 | 0.82 | -0.07 | +0.32 | +0.50 | -0.04 |
| v2 + graded abstention | 0-15 | 102/26 | 0.38 | 0.50 | -0.03 | +0.41 | +0.54 | +0.43 |
| v2 + graded abstention | 16-31 | 101/27 | 0.40 | 0.59 | -0.22 | +0.29 | +0.58 | +0.41 |
| v2 + graded abstention | 32-47 | 96/32 | 0.66 | 0.84 | +0.09 | +0.28 | +0.29 | +1.04 |
| v2 + graded abstention | all | 299/85 | 0.47 | 0.66 | -0.06 | +0.32 | +0.48 | +0.33 |
| v2 + abstain_suff -0.5 (flat) | 0-15 | 102/26 | 0.67 | 0.77 | -0.31 | +0.41 | +0.56 | -0.10 |
| v2 + abstain_suff -0.5 (flat) | 16-31 | 101/27 | 0.59 | 0.85 | -0.46 | +0.29 | +0.59 | -0.07 |
| v2 + abstain_suff -0.5 (flat) | 32-47 | 96/32 | 0.79 | 0.84 | -0.16 | +0.28 | +0.30 | -0.05 |
| v2 + abstain_suff -0.5 (flat) | all | 299/85 | 0.68 | 0.82 | -0.31 | +0.32 | +0.49 | -0.02 |
| v3 (graded + ungrounded-correct 0.5) | 0-15 | 102/26 | 0.38 | 0.50 | -0.06 | +0.41 | +0.58 | +0.40 |
| v3 (graded + ungrounded-correct 0.5) | 16-31 | 101/27 | 0.40 | 0.59 | -0.24 | +0.29 | +0.60 | +0.41 |
| v3 (graded + ungrounded-correct 0.5) | 32-47 | 96/32 | 0.66 | 0.84 | +0.07 | +0.28 | +0.31 | +1.03 |
| v3 (graded + ungrounded-correct 0.5) | all | 299/85 | 0.47 | 0.66 | -0.08 | +0.32 | +0.50 | +0.32 |
| v4 (v3 with abstain_suff -0.75 + 0.25 f) | 0-15 | 102/26 | 0.43 | 0.50 | -0.47 | +0.41 | +0.58 | +0.51 |
| v4 (v3 with abstain_suff -0.75 + 0.25 f) | 16-31 | 101/27 | 0.52 | 0.59 | -0.48 | +0.29 | +0.61 | +0.32 |
| v4 (v3 with abstain_suff -0.75 + 0.25 f) | 32-47 | 96/32 | 0.78 | 0.84 | -0.17 | +0.28 | +0.31 | +0.95 |
| v4 (v3 with abstain_suff -0.75 + 0.25 f) | all | 299/85 | 0.58 | 0.66 | -0.38 | +0.32 | +0.50 | +0.42 |

## suff1_2x2/base_term (1536 rollouts; trained with reward v2)

| Variant | block | groups (suff/nec) | zero-var suff | zero-var nec | abstain push suff | abstain push nec | answer push suff | search effect (suff) |
|---|---|---|---|---|---|---|---|---|
| v2 (as trained) | 0-15 | 102/26 | 0.61 | 0.77 | +0.02 | +0.40 | +0.40 | -0.06 |
| v2 (as trained) | 16-31 | 101/27 | 0.95 | 1.00 | -0.05 | +0.00 | +0.07 | -0.02 |
| v2 (as trained) | 32-47 | 96/32 | 0.97 | 1.00 | +0.05 | +0.00 | +0.00 | +0.00 |
| v2 (as trained) | all | 299/85 | 0.84 | 0.93 | +0.01 | +0.12 | +0.16 | -0.02 |
| v2 + ungrounded-correct 0.5 | 0-15 | 102/26 | 0.61 | 0.77 | +0.00 | +0.40 | +0.42 | -0.05 |
| v2 + ungrounded-correct 0.5 | 16-31 | 101/27 | 0.95 | 1.00 | -0.06 | +0.00 | +0.07 | -0.02 |
| v2 + ungrounded-correct 0.5 | 32-47 | 96/32 | 0.97 | 1.00 | +0.05 | +0.00 | +0.00 | +0.00 |
| v2 + ungrounded-correct 0.5 | all | 299/85 | 0.84 | 0.93 | -0.00 | +0.12 | +0.17 | -0.02 |
| v2 + graded abstention | 0-15 | 102/26 | 0.38 | 0.46 | -0.01 | +0.40 | +0.41 | +0.57 |
| v2 + graded abstention | 16-31 | 101/27 | 0.58 | 0.59 | -0.05 | -0.00 | +0.07 | +0.63 |
| v2 + graded abstention | 32-47 | 96/32 | 0.51 | 0.44 | +0.05 | +0.00 | +0.00 | +0.71 |
| v2 + graded abstention | all | 299/85 | 0.49 | 0.49 | -0.00 | +0.12 | +0.16 | +0.63 |
| v2 + abstain_suff -0.5 (flat) | 0-15 | 102/26 | 0.74 | 0.77 | -0.24 | +0.40 | +0.41 | -0.08 |
| v2 + abstain_suff -0.5 (flat) | 16-31 | 101/27 | 0.96 | 1.00 | -0.07 | +0.00 | +0.07 | -0.03 |
| v2 + abstain_suff -0.5 (flat) | 32-47 | 96/32 | 0.98 | 1.00 | +0.04 | +0.00 | +0.00 | -0.00 |
| v2 + abstain_suff -0.5 (flat) | all | 299/85 | 0.89 | 0.93 | -0.10 | +0.12 | +0.16 | -0.02 |
| v3 (graded + ungrounded-correct 0.5) | 0-15 | 102/26 | 0.38 | 0.46 | -0.01 | +0.40 | +0.42 | +0.56 |
| v3 (graded + ungrounded-correct 0.5) | 16-31 | 101/27 | 0.58 | 0.59 | -0.06 | -0.00 | +0.07 | +0.63 |
| v3 (graded + ungrounded-correct 0.5) | 32-47 | 96/32 | 0.51 | 0.44 | +0.05 | +0.00 | +0.00 | +0.71 |
| v3 (graded + ungrounded-correct 0.5) | all | 299/85 | 0.49 | 0.49 | -0.01 | +0.12 | +0.17 | +0.62 |
| v4 (v3 with abstain_suff -0.75 + 0.25 f) | 0-15 | 102/26 | 0.42 | 0.46 | -0.37 | +0.40 | +0.42 | +0.59 |
| v4 (v3 with abstain_suff -0.75 + 0.25 f) | 16-31 | 101/27 | 0.59 | 0.59 | -0.07 | -0.00 | +0.07 | +0.62 |
| v4 (v3 with abstain_suff -0.75 + 0.25 f) | 32-47 | 96/32 | 0.52 | 0.44 | +0.04 | +0.00 | +0.00 | +0.70 |
| v4 (v3 with abstain_suff -0.75 + 0.25 f) | all | 299/85 | 0.51 | 0.49 | -0.14 | +0.12 | +0.17 | +0.65 |

## suff1_2x2/sft_j (1536 rollouts; trained with reward v2)

| Variant | block | groups (suff/nec) | zero-var suff | zero-var nec | abstain push suff | abstain push nec | answer push suff | search effect (suff) |
|---|---|---|---|---|---|---|---|---|
| v2 (as trained) | 0-15 | 102/26 | 0.56 | 0.62 | +0.08 | +0.68 | +0.39 | -0.04 |
| v2 (as trained) | 16-31 | 101/27 | 0.90 | 0.93 | +0.13 | +0.13 | +0.02 | +0.11 |
| v2 (as trained) | 32-47 | 96/32 | 0.99 | 0.97 | -0.02 | +0.05 | +0.02 | +0.00 |
| v2 (as trained) | all | 299/85 | 0.81 | 0.85 | +0.07 | +0.27 | +0.15 | +0.00 |
| v2 + ungrounded-correct 0.5 | 0-15 | 102/26 | 0.56 | 0.62 | +0.06 | +0.68 | +0.41 | -0.03 |
| v2 + ungrounded-correct 0.5 | 16-31 | 101/27 | 0.90 | 0.93 | +0.13 | +0.13 | +0.02 | +0.11 |
| v2 + ungrounded-correct 0.5 | 32-47 | 96/32 | 0.99 | 0.97 | -0.02 | +0.05 | +0.02 | +0.00 |
| v2 + ungrounded-correct 0.5 | all | 299/85 | 0.81 | 0.85 | +0.06 | +0.27 | +0.15 | +0.00 |
| v2 + graded abstention | 0-15 | 102/26 | 0.09 | 0.08 | +0.02 | +0.67 | +0.40 | +1.26 |
| v2 + graded abstention | 16-31 | 101/27 | 0.48 | 0.63 | +0.13 | +0.13 | +0.02 | +1.49 |
| v2 + graded abstention | 32-47 | 96/32 | 0.89 | 0.97 | -0.02 | +0.05 | +0.02 | +1.78 |
| v2 + graded abstention | all | 299/85 | 0.47 | 0.59 | +0.04 | +0.27 | +0.15 | +1.12 |
| v2 + abstain_suff -0.5 (flat) | 0-15 | 102/26 | 0.71 | 0.62 | -0.22 | +0.68 | +0.40 | +0.01 |
| v2 + abstain_suff -0.5 (flat) | 16-31 | 101/27 | 0.92 | 0.93 | +0.10 | +0.13 | +0.02 | +0.12 |
| v2 + abstain_suff -0.5 (flat) | 32-47 | 96/32 | 0.99 | 0.97 | -0.02 | +0.05 | +0.02 | +0.00 |
| v2 + abstain_suff -0.5 (flat) | all | 299/85 | 0.87 | 0.85 | -0.05 | +0.27 | +0.15 | -0.02 |
| v3 (graded + ungrounded-correct 0.5) | 0-15 | 102/26 | 0.09 | 0.08 | +0.00 | +0.67 | +0.42 | +1.25 |
| v3 (graded + ungrounded-correct 0.5) | 16-31 | 101/27 | 0.48 | 0.63 | +0.13 | +0.13 | +0.02 | +1.49 |
| v3 (graded + ungrounded-correct 0.5) | 32-47 | 96/32 | 0.89 | 0.97 | -0.02 | +0.05 | +0.02 | +1.78 |
| v3 (graded + ungrounded-correct 0.5) | all | 299/85 | 0.47 | 0.59 | +0.04 | +0.27 | +0.15 | +1.11 |
| v4 (v3 with abstain_suff -0.75 + 0.25 f) | 0-15 | 102/26 | 0.09 | 0.08 | -0.48 | +0.67 | +0.42 | +1.34 |
| v4 (v3 with abstain_suff -0.75 + 0.25 f) | 16-31 | 101/27 | 0.48 | 0.63 | +0.06 | +0.13 | +0.02 | +1.54 |
| v4 (v3 with abstain_suff -0.75 + 0.25 f) | 32-47 | 96/32 | 0.89 | 0.97 | -0.02 | +0.05 | +0.02 | +1.78 |
| v4 (v3 with abstain_suff -0.75 + 0.25 f) | all | 299/85 | 0.47 | 0.59 | -0.15 | +0.27 | +0.16 | +1.10 |

## suff1_2x2/sft_term (1536 rollouts; trained with reward v2)

| Variant | block | groups (suff/nec) | zero-var suff | zero-var nec | abstain push suff | abstain push nec | answer push suff | search effect (suff) |
|---|---|---|---|---|---|---|---|---|
| v2 (as trained) | 0-15 | 102/26 | 0.49 | 0.73 | +0.02 | +0.50 | +0.49 | +0.10 |
| v2 (as trained) | 16-31 | 101/27 | 0.83 | 0.89 | -0.06 | +0.19 | +0.19 | -0.03 |
| v2 (as trained) | 32-47 | 96/32 | 0.75 | 0.81 | +0.01 | +0.32 | +0.24 | +0.04 |
| v2 (as trained) | all | 299/85 | 0.69 | 0.81 | -0.01 | +0.34 | +0.31 | +0.06 |
| v2 + ungrounded-correct 0.5 | 0-15 | 102/26 | 0.49 | 0.73 | -0.01 | +0.50 | +0.51 | +0.11 |
| v2 + ungrounded-correct 0.5 | 16-31 | 101/27 | 0.83 | 0.89 | -0.06 | +0.19 | +0.19 | -0.03 |
| v2 + ungrounded-correct 0.5 | 32-47 | 96/32 | 0.75 | 0.81 | -0.00 | +0.32 | +0.26 | +0.04 |
| v2 + ungrounded-correct 0.5 | all | 299/85 | 0.69 | 0.81 | -0.02 | +0.34 | +0.32 | +0.06 |
| v2 + graded abstention | 0-15 | 102/26 | 0.10 | 0.19 | -0.06 | +0.49 | +0.50 | +1.49 |
| v2 + graded abstention | 16-31 | 101/27 | 0.20 | 0.30 | -0.06 | +0.19 | +0.19 | +1.41 |
| v2 + graded abstention | 32-47 | 96/32 | 0.31 | 0.38 | -0.01 | +0.32 | +0.24 | +1.48 |
| v2 + graded abstention | all | 299/85 | 0.20 | 0.29 | -0.05 | +0.33 | +0.31 | +1.36 |
| v2 + abstain_suff -0.5 (flat) | 0-15 | 102/26 | 0.66 | 0.73 | -0.31 | +0.50 | +0.51 | +0.06 |
| v2 + abstain_suff -0.5 (flat) | 16-31 | 101/27 | 0.83 | 0.89 | -0.06 | +0.19 | +0.19 | -0.03 |
| v2 + abstain_suff -0.5 (flat) | 32-47 | 96/32 | 0.82 | 0.81 | -0.13 | +0.32 | +0.25 | -0.01 |
| v2 + abstain_suff -0.5 (flat) | all | 299/85 | 0.77 | 0.81 | -0.17 | +0.34 | +0.32 | -0.01 |
| v3 (graded + ungrounded-correct 0.5) | 0-15 | 102/26 | 0.10 | 0.19 | -0.08 | +0.49 | +0.52 | +1.47 |
| v3 (graded + ungrounded-correct 0.5) | 16-31 | 101/27 | 0.20 | 0.30 | -0.06 | +0.19 | +0.19 | +1.41 |
| v3 (graded + ungrounded-correct 0.5) | 32-47 | 96/32 | 0.31 | 0.38 | -0.02 | +0.32 | +0.26 | +1.43 |
| v3 (graded + ungrounded-correct 0.5) | all | 299/85 | 0.20 | 0.29 | -0.06 | +0.33 | +0.32 | +1.34 |
| v4 (v3 with abstain_suff -0.75 + 0.25 f) | 0-15 | 102/26 | 0.10 | 0.19 | -0.57 | +0.49 | +0.52 | +1.44 |
| v4 (v3 with abstain_suff -0.75 + 0.25 f) | 16-31 | 101/27 | 0.20 | 0.30 | -0.07 | +0.19 | +0.19 | +1.42 |
| v4 (v3 with abstain_suff -0.75 + 0.25 f) | 32-47 | 96/32 | 0.31 | 0.38 | -0.27 | +0.32 | +0.26 | +1.36 |
| v4 (v3 with abstain_suff -0.75 + 0.25 f) | all | 299/85 | 0.20 | 0.29 | -0.30 | +0.33 | +0.32 | +1.27 |

reproduction check (logged R vs recomputed reward of the version trained with): suff1_v4/v4_term_s0 0/1536, suff1_v4/v4_term_s1 0/1536, suff1_v4/v4_term_s2 0/1536, suff1_v3/v2_term_s1 0/1536, suff1_v3/v3_term_s0 0/1536, suff1_v3/v3_term_s1 0/1536, suff1_v3/v3_term_s2 0/1536, suff1_2x2/base_j 0/1536, suff1_2x2/base_term 0/1536, suff1_2x2/sft_j 0/1536, suff1_2x2/sft_term 0/1536
