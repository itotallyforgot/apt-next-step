# Stage 6e/6f scoring

## Lifecycle splits, seed 0

| Run | Exact ID | Twin steps | Other steps | vs longest match | vs follower | vs 6d random |
|---|---|---|---|---|---|---|
| 6d random, paper settings, 4-bit inference | 41.4% | 85.7% (n=335) | 23.9% (n=846) | 41.7%, 73 vs 77, p=0.81 | 30.5%, 230 vs 101, p=1e-12 |  |
| 6e-1 same adapter, bf16 inference | 41.9% | 86.0% (n=335) | 24.5% (n=846) | 41.7%, 81 vs 79, p=0.94 | 30.5%, 236 vs 101, p=1.4e-13 | 24 vs 18, p=0.44 |
| 6e-3 released script settings, rule prompt | 42.3% | 85.1% (n=335) | 25.4% (n=846) | 41.7%, 78 vs 71, p=0.62 | 30.5%, 234 vs 94, p=6.4e-15 | 59 vs 48, p=0.33 |
| 6f released script settings, bare prompt | 43.1% | 84.8% (n=335) | 26.6% (n=846) | 41.7%, 77 vs 61, p=0.2 | 30.5%, 236 vs 87, p=4.9e-17 | 77 vs 57, p=0.1 |
| 6d twins kept together | 24.0% | n/a | 24.0% (n=1344) | 24.2%, 98 vs 100, p=0.94 | 26.4%, 100 vs 132, p=0.042 |  |

Cells for counters and runs: their accuracy, then steps only Gemma got vs steps only the other got, exact McNemar p.

## Pair-level split, seed 0

1188 test pairs, 3562 train pairs; 39.5% of test pairs appear verbatim in training.

| Predictor | Exact ID | vs Gemma (Gemma-only vs other-only, p) |
|---|---|---|
| Gemma | 43.8% | |
| longest match | 41.9% | 98 vs 76, p=0.11 |
| follower | 29.6% | 261 vs 93, p=1.4e-19 |
| extension lookup | 75.2% | 48 vs 421, p=1.6e-75 |

- prefix extended by a training input: n=1018, Gemma 41.7%, extension 79.6%

- not extended: n=170, Gemma 55.9%, extension 48.8%

