# Stage 4 results

Hand-written TransE and PyKEEN TransE/RotatE, settings {'dim': 32, 'epochs': 300, 'margin': 1.0, 'lr': 0.01},
seeds [0, 1, 2, 3, 4], same held-out groups and scoring as stage 3.

## Exact techniques

Bar on all steps: Most common next step. Bar on new pairs: Most common next step. Gains are MRR against
the bar for that column, averaged over seeds, with a 95% interval from resampling
held-out groups. ± is the spread across seeds.

| Model | MRR | Hits@10 | MRR, new pairs | Gain | Gain, new pairs |
|---|---|---|---|---|---|
| Most common next step (bar, both) | 0.114 | 0.190 | 0.123 | | |
| Follower, then most common | 0.113 | 0.183 | 0.045 | | |
| Hand TransE, next steps only | 0.062 ± 0.002 | 0.132 ± 0.005 | 0.041 ± 0.002 | -0.052 (-0.086 to -0.023) | -0.083 (-0.158 to -0.026) |
| Hand TransE | 0.057 ± 0.001 | 0.127 ± 0.006 | 0.044 ± 0.004 | -0.057 (-0.091 to -0.027) | -0.079 (-0.154 to -0.022) |
| PyKEEN TransE | 0.057 ± 0.001 | 0.127 ± 0.008 | 0.046 ± 0.003 | -0.057 (-0.091 to -0.027) | -0.077 (-0.153 to -0.020) |
| PyKEEN RotatE | 0.063 ± 0.003 | 0.139 ± 0.011 | 0.034 ± 0.003 | -0.051 (-0.084 to -0.021) | -0.089 (-0.159 to -0.040) |

Hand TransE minus PyKEEN TransE, MRR: +0.000 (-0.002 to +0.002)

## Parent techniques

Bar on all steps: Follower, then most common. Bar on new pairs: Most common next step. Gains are MRR against
the bar for that column, averaged over seeds, with a 95% interval from resampling
held-out groups. ± is the spread across seeds.

| Model | MRR | Hits@10 | MRR, new pairs | Gain | Gain, new pairs |
|---|---|---|---|---|---|
| Most common next step (bar, new pairs) | 0.148 | 0.288 | 0.093 | | |
| Follower, then most common (bar) | 0.165 | 0.290 | 0.043 | | |
| Hand TransE, next steps only | 0.095 ± 0.002 | 0.219 ± 0.008 | 0.072 ± 0.006 | -0.071 (-0.100 to -0.043) | -0.021 (-0.060 to +0.020) |
| Hand TransE | 0.096 ± 0.003 | 0.219 ± 0.009 | 0.068 ± 0.003 | -0.069 (-0.097 to -0.044) | -0.025 (-0.062 to +0.013) |
| PyKEEN TransE | 0.096 ± 0.004 | 0.215 ± 0.016 | 0.065 ± 0.001 | -0.070 (-0.099 to -0.043) | -0.028 (-0.065 to +0.010) |
| PyKEEN RotatE | 0.109 ± 0.006 | 0.234 ± 0.013 | 0.041 ± 0.001 | -0.057 (-0.081 to -0.036) | -0.052 (-0.076 to -0.030) |

Hand TransE minus PyKEEN TransE, MRR: +0.001 (-0.003 to +0.004)

Fit check, MRR on training steps (exact, seed 0): Hand TransE, next steps only 0.544; Hand TransE 0.497; PyKEEN TransE 0.517; PyKEEN RotatE 0.995.

## Upper bound: settings picked by held-out score (exact techniques)

| dim | epochs | MRR | MRR, new pairs |
|---|---|---|---|
| 16 | 100 | 0.045 | 0.042 |
| 16 | 1000 | 0.056 | 0.046 |
| 64 | 100 | 0.056 | 0.040 |
| 64 | 1000 | 0.056 | 0.041 |
| 128 | 100 | 0.054 | 0.039 |
| 128 | 1000 | 0.057 | 0.042 |

Best (dim 128, 1000 epochs) vs bar: MRR -0.057 (-0.090 to -0.028),
new pairs -0.081 (-0.157 to -0.025). Picking the best by test score biases this upward.
