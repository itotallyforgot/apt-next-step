# Stage 3 results

40 incident files in 33 groups

## Exact techniques

33 held-out groups, 829 transitions

- pair seen: 81 (9.8%)
- new pair, both known: 462 (55.7%)
- technique unknown: 286 (34.5%)

| Predictor | MRR | SD across groups | Hits@10 | SD across groups |
|---|---|---|---|---|
| random order | 0.018 | 0.006 | 0.030 | 0.010 |
| most common next step | 0.114 | 0.103 | 0.190 | 0.200 |
| most common follower | 0.063 | 0.050 | 0.111 | 0.097 |
| follower, then most common | 0.113 | 0.089 | 0.183 | 0.132 |
| full fallback | 0.099 | 0.070 | 0.193 | 0.127 |

- follower, then most common vs most common next step: MRR -0.001 (95% interval -0.014 to +0.013)
- full fallback vs most common next step: MRR -0.015 (95% interval -0.036 to +0.005)

## Parent techniques only

33 held-out groups, 786 transitions

- pair seen: 174 (22.1%)
- new pair, both known: 498 (63.4%)
- technique unknown: 114 (14.5%)

| Predictor | MRR | SD across groups | Hits@10 | SD across groups |
|---|---|---|---|---|
| random order | 0.034 | 0.008 | 0.062 | 0.014 |
| most common next step | 0.148 | 0.107 | 0.288 | 0.203 |
| most common follower | 0.119 | 0.073 | 0.222 | 0.129 |
| follower, then most common | 0.165 | 0.103 | 0.290 | 0.163 |
| full fallback | 0.156 | 0.090 | 0.291 | 0.139 |

- follower, then most common vs most common next step: MRR +0.017 (95% interval -0.002 to +0.036)
- full fallback vs most common next step: MRR +0.008 (95% interval -0.017 to +0.031)

## Tactics only

32 held-out groups, 477 transitions

- pair seen: 418 (87.6%)
- new pair, both known: 39 (8.2%)
- technique unknown: 20 (4.2%)

| Predictor | MRR | SD across groups | Hits@3 | SD across groups |
|---|---|---|---|---|
| random order | 0.155 | 0.029 | 0.124 | 0.024 |
| most common next step | 0.395 | 0.151 | 0.447 | 0.219 |
| most common follower | 0.430 | 0.155 | 0.488 | 0.225 |
| follower, then most common | 0.444 | 0.159 | 0.517 | 0.244 |
| full fallback | 0.444 | 0.159 | 0.517 | 0.244 |

- follower, then most common vs most common next step: MRR +0.049 (95% interval +0.011 to +0.087)
- full fallback vs most common next step: MRR +0.049 (95% interval +0.011 to +0.087)

Gate A: 9.8% of held-out transitions appear in training. STOP: most held-out transitions never appear in training
