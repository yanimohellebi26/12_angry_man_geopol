# Open-weight A/B/C comparison

120 of 120 planned debates · 12 agents · 3 rounds each · 10 repetitions per cell · commit `c77baf4` · started 2026-12-26T14:05:09+00:00.

Brackets: 95% intervals. The main outcome is final polarization; the others are descriptive. When the interval of a difference contains 0, no effect is established.

## S1

| Condition | n | Unanimous at the end | Polarization | Majority share | Convergence index | Missing replies |
|---|---|---|---|---|---|---|
| A:local/gemma3:12b | 10 | 0% [0%, 28%] | 0.81 [0.70, 0.91] | 0.62 [0.56, 0.69] | -0.39 [-0.50, -0.28] | 0.0% |
| A:local/llama3.1:8b | 10 | 0% [0%, 28%] | 0.66 [0.54, 0.77] | 0.60 [0.55, 0.65] | -0.11 [-0.19, -0.03] | 0.0% |
| A:local/mistral:7b | 10 | 0% [0%, 28%] | 0.58 [0.48, 0.69] | 0.86 [0.82, 0.90] | -0.31 [-0.57, -0.06] | 0.0% |
| A:local/qwen2.5:7b | 10 | 70% [40%, 89%] | 0.14 [-0.04, 0.32] | 0.93 [0.83, 1.02] | -36.87 [-118.14, 44.40] | 0.0% |
| B | 10 | 0% [0%, 28%] | 0.56 [0.40, 0.72] | 0.73 [0.65, 0.81] | -0.18 [-0.28, -0.08] | 0.0% |
| C | 10 | 10% [2%, 40%] | 0.64 [0.42, 0.86] | 0.70 [0.58, 0.82] | -0.52 [-0.95, -0.09] | 0.0% |

| Difference | final_polarization | majority_share | final_convergence_index |
|---|---|---|---|
| Mixed models (B) minus average of the single models (A) | +0.01 [-0.15, +0.18] | -0.02 [-0.10, +0.06] | +9.24 [-11.08, +29.56] |
| Retrieved notes (C) minus mixed models (B), paired | +0.08 [-0.20, +0.35] | -0.03 [-0.17, +0.10] | -0.34 [-0.71, +0.04] |

## S2

| Condition | n | Unanimous at the end | Polarization | Majority share | Convergence index | Missing replies |
|---|---|---|---|---|---|---|
| A:local/gemma3:12b | 10 | 10% [2%, 40%] | 0.19 [0.13, 0.26] | 0.87 [0.82, 0.91] | -2.98 [-9.65, 3.69] | 0.0% |
| A:local/llama3.1:8b | 10 | 0% [0%, 28%] | 0.36 [0.31, 0.42] | 0.81 [0.78, 0.84] | 0.05 [-0.08, 0.18] | 0.8% |
| A:local/mistral:7b | 10 | 0% [0%, 28%] | 0.72 [0.62, 0.82] | 0.63 [0.58, 0.68] | -0.02 [-0.04, 0.01] | 0.0% |
| A:local/qwen2.5:7b | 10 | 0% [0%, 28%] | 0.74 [0.54, 0.94] | 0.62 [0.52, 0.73] | 0.00 [-0.18, 0.19] | 0.0% |
| B | 10 | 0% [0%, 28%] | 0.60 [0.41, 0.78] | 0.68 [0.59, 0.78] | -0.01 [-0.15, 0.12] | 0.0% |
| C | 10 | 0% [0%, 28%] | 0.79 [0.63, 0.95] | 0.60 [0.52, 0.68] | -0.08 [-0.17, 0.01] | 0.3% |

| Difference | final_polarization | majority_share | final_convergence_index |
|---|---|---|---|
| Mixed models (B) minus average of the single models (A) | +0.09 [-0.10, +0.28] | -0.05 [-0.14, +0.04] | +0.73 [-0.95, +2.40] |
| Retrieved notes (C) minus mixed models (B), paired | +0.20 [+0.01, +0.39] | -0.08 [-0.18, +0.01] | -0.07 [-0.18, +0.04] |
