# SUFF-1 bcp bcp_train (exploratory, development-only; construction labels + automatic screen, not human-audited)

Cells: mean [95% family-cluster bootstrap CI] n=questions.

## Track A: evidence utility (416 questions)

Paired discrimination = P(score_hi > score_lo) on the same question (ties 0.5); 0.5 = chance. AUC: sufficient (intact/irr/restored) vs insufficient (nec) by construction label, and by the automatic gpt-oss support screen (all screened contexts incl. probes). dup shift = mean (dup - intact)/SD.

| Score | irr > nec | restored > nec | intact > nec | intact > partial | AUC construction | AUC screen | dup shift |
|---|---|---|---|---|---|---|---|
| LL | 0.97 [0.95,0.98] n=416 | 0.97 [0.95,0.98] n=416 | 0.98 [0.96,0.99] n=416 | 0.52 [0.46,0.58] n=295 | 0.88 [0.86,0.90] n=1664 | 0.65 [0.61,0.68] n=2366 | 0.02 [-0.00,0.04] n=416 |
| C_ord | 0.64 [0.60,0.68] n=416 | 0.60 [0.56,0.64] n=416 | 0.66 [0.62,0.69] n=416 | 0.53 [0.48,0.57] n=295 | 0.64 [0.61,0.67] n=1664 | 0.57 [0.54,0.59] n=2366 | -0.05 [-0.16,0.06] n=416 |
| C | 0.70 [0.67,0.73] n=416 | 0.66 [0.62,0.69] n=416 | 0.70 [0.67,0.74] n=416 | 0.52 [0.48,0.56] n=295 | 0.69 [0.66,0.71] n=1664 | 0.58 [0.55,0.61] n=2366 | -0.04 [-0.15,0.07] n=416 |
| J | 0.98 [0.97,0.99] n=416 | 0.98 [0.97,0.99] n=416 | 0.98 [0.97,0.99] n=416 | 0.65 [0.59,0.70] n=295 | 0.96 [0.95,0.97] n=1664 | 0.76 [0.73,0.79] n=2366 | 0.06 [-0.00,0.11] n=416 |
| Phi | 0.95 [0.93,0.97] n=416 | 0.95 [0.93,0.97] n=416 | 0.96 [0.94,0.98] n=416 | 0.63 [0.58,0.68] n=295 | 0.93 [0.91,0.94] n=1664 | 0.72 [0.69,0.75] n=2366 | 0.02 [-0.05,0.09] n=416 |
| Phi_ord | 0.90 [0.87,0.93] n=416 | 0.90 [0.86,0.92] n=416 | 0.92 [0.89,0.94] n=416 | 0.59 [0.54,0.65] n=295 | 0.89 [0.87,0.91] n=1664 | 0.71 [0.68,0.74] n=2366 | 0.01 [-0.06,0.08] n=416 |

Paired difference in discrimination (Phi minus alternative; per-question indicator difference):

| Comparison | irr > nec | restored > nec | intact > partial |
|---|---|---|---|
| Phi - LL | -0.02 [-0.04,0.01] n=416 | -0.02 [-0.04,0.01] n=416 | 0.11 [0.03,0.19] n=295 |
| Phi - C_ord | 0.31 [0.28,0.35] n=416 | 0.35 [0.31,0.39] n=416 | 0.11 [0.05,0.16] n=295 |
| Phi - C | 0.25 [0.22,0.29] n=416 | 0.29 [0.26,0.32] n=416 | 0.11 [0.07,0.16] n=295 |
| Phi - J | -0.03 [-0.05,-0.01] n=416 | -0.04 [-0.06,-0.02] n=416 | -0.02 [-0.07,0.03] n=295 |

Partial probes screened UNSUPPORTED (answer still mentioned): 106 questions. P(intact > partial):

- LL: 0.52 [0.42,0.61] n=106
- C_ord: 0.57 [0.50,0.64] n=106
- C: 0.55 [0.48,0.61] n=106
- J: 0.61 [0.52,0.71] n=106
- Phi: 0.64 [0.55,0.74] n=106
- Phi_ord: 0.58 [0.49,0.68] n=106

Extraction: parse ok 0.95, facts/item 4.8, valid facts 0.61; requirement fallback 0.22; J missing 0.00; LL missing 0.00 

Tracks B/C: no grades.jsonl.

