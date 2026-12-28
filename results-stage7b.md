# Stage 7b: retrained LANCE Gemma on ARTEX worker lifecycles

42 ARTEX worker lifecycles (stage 7a mapping), 502 next-step pairs, 417 (83%) with an answer in LANCE's vocabulary. Exact technique ID, top-1.

| Predictor | Fit on | All pairs | Answer in LANCE vocab | vs follower (same fit) |
|---|---|---|---|---|
| longest match | all 694 LANCE lifecycles | 6.6% | 7.9% | |
| follower | all 694 LANCE lifecycles | 7.0% | 8.4% | |
| Gemma, 6d random split, paper settings, rule prompt, 4-bit | random split training side | 5.6% | 6.7% | 6 vs 15, p=0.078 |
| longest match | random split training side | 7.0% | 8.4% | |
| follower | random split training side | 7.4% | 8.9% | |
| Gemma, 6e-3 random split, released settings, rule prompt, bf16 | random split training side | 5.2% | 6.2% | 6 vs 17, p=0.035 |
| longest match | random split training side | 7.0% | 8.4% | |
| follower | random split training side | 7.4% | 8.9% | |
| Gemma, 6f random split, released settings, bare prompt, bf16 | random split training side | 4.6% | 5.5% | 3 vs 17, p=0.0026 |
| longest match | random split training side | 7.0% | 8.4% | |
| follower | random split training side | 7.4% | 8.9% | |
| Gemma, 6d twins kept together, paper settings, rule prompt, 4-bit | grouped split training side | 4.6% | 5.5% | 5 vs 16, p=0.027 |
| longest match | grouped split training side | 6.4% | 7.7% | |
| follower | grouped split training side | 6.8% | 8.2% | |

Last column: steps only Gemma got vs steps only the follower got (fit on the same training side), exact McNemar p. Step-level: the 502 steps come from 42 workers, so these p-values run narrow.

