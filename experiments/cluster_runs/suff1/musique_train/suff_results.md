# SUFF-1 musique musique_train (exploratory, development-only; construction labels + automatic screen, not human-audited)

Cells: mean [95% family-cluster bootstrap CI] n=questions.

## Track A: evidence utility (595 questions)

Paired discrimination = P(score_hi > score_lo) on the same question (ties 0.5); 0.5 = chance. AUC: sufficient (intact/irr/restored) vs insufficient (nec) by construction label, and by the automatic gpt-oss support screen (all screened contexts incl. probes). dup shift = mean (dup - intact)/SD.

| Score | irr > nec | restored > nec | intact > nec | intact > partial | AUC construction | AUC screen | dup shift |
|---|---|---|---|---|---|---|---|
| LL | 0.91 [0.89,0.93] n=595 | 0.93 [0.91,0.95] n=595 | 0.91 [0.89,0.93] n=595 | 0.53 [0.49,0.58] n=578 | 0.76 [0.74,0.78] n=2380 | 0.69 [0.67,0.72] n=3550 | 0.07 [0.05,0.10] n=595 |
| C_ord | 0.70 [0.67,0.72] n=595 | 0.66 [0.64,0.69] n=595 | 0.68 [0.65,0.70] n=595 | 0.68 [0.65,0.70] n=578 | 0.68 [0.65,0.70] n=2380 | 0.64 [0.62,0.66] n=3550 | 0.10 [0.02,0.18] n=595 |
| C | 0.66 [0.63,0.68] n=595 | 0.64 [0.61,0.66] n=595 | 0.64 [0.62,0.66] n=595 | 0.63 [0.60,0.65] n=578 | 0.64 [0.62,0.66] n=2380 | 0.62 [0.59,0.64] n=3550 | 0.12 [0.03,0.20] n=595 |
| J | 0.85 [0.83,0.87] n=595 | 0.88 [0.86,0.90] n=595 | 0.86 [0.84,0.88] n=595 | 0.62 [0.58,0.65] n=578 | 0.83 [0.82,0.85] n=2380 | 0.72 [0.70,0.75] n=3550 | 0.25 [0.18,0.31] n=595 |
| Phi | 0.84 [0.81,0.86] n=595 | 0.85 [0.83,0.87] n=595 | 0.84 [0.81,0.86] n=595 | 0.68 [0.65,0.72] n=578 | 0.80 [0.78,0.82] n=2380 | 0.73 [0.70,0.75] n=3550 | 0.24 [0.17,0.31] n=595 |
| Phi_ord | 0.83 [0.80,0.86] n=595 | 0.82 [0.80,0.85] n=595 | 0.82 [0.79,0.85] n=595 | 0.71 [0.67,0.74] n=578 | 0.78 [0.76,0.80] n=2380 | 0.71 [0.69,0.73] n=3550 | 0.22 [0.15,0.29] n=595 |

Paired difference in discrimination (Phi minus alternative; per-question indicator difference):

| Comparison | irr > nec | restored > nec | intact > partial |
|---|---|---|---|
| Phi - LL | -0.07 [-0.11,-0.04] n=595 | -0.08 [-0.11,-0.05] n=595 | 0.15 [0.10,0.20] n=578 |
| Phi - C_ord | 0.14 [0.11,0.17] n=595 | 0.19 [0.16,0.21] n=595 | 0.01 [-0.03,0.04] n=578 |
| Phi - C | 0.18 [0.16,0.20] n=595 | 0.21 [0.19,0.23] n=595 | 0.06 [0.03,0.09] n=578 |
| Phi - J | -0.02 [-0.04,0.00] n=595 | -0.04 [-0.05,-0.02] n=595 | 0.07 [0.04,0.10] n=578 |

Partial probes screened UNSUPPORTED (answer still mentioned): 412 questions. P(intact > partial):

- LL: 0.56 [0.51,0.61] n=412
- C_ord: 0.70 [0.67,0.73] n=412
- C: 0.64 [0.61,0.66] n=412
- J: 0.64 [0.60,0.68] n=412
- Phi: 0.71 [0.67,0.75] n=412
- Phi_ord: 0.75 [0.71,0.78] n=412

Extraction: parse ok 0.99, facts/item 1.8, valid facts 0.73; requirement fallback 0.05; J missing 0.00; LL missing 0.00 

Tracks B/C: no grades.jsonl.

