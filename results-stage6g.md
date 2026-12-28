# Stage 6g: near-twins and a clustered bootstrap

## Near-twin clusters

- 694 lifecycles fall into 367 clusters (twins and one-edit chains joined)
- largest clusters: 217, 4, 4, 4, 2 lifecycles; 261 lifecycles stand alone
- the largest is mostly one-technique lifecycles, which are all one swap apart by definition (median 1, 114 distinct sequences); it is bigger than a test set, so the near-grouped split always trains on it and draws the test set from the rest
- 88 lifecycles have a one-edit neighbour but no exact twin, so the grouped split can put them on opposite sides

## Counters with near-twins held out

Mean over 20 splits (min to max), 25% of lifecycles held out.

| Split | Test lifecycles | (prefix, next) seen | Follower | Longest match |
|---|---|---|---|---|
| grouped (twins together) | 174 to 181 | 10.7% (8.5% to 12.9%) | 26.9% (25.0% to 29.2%) | 24.0% (22.1% to 26.4%) |
| near-grouped (one-edit chains together) | 174 to 175 | 9.8% (7.9% to 12.5%) | 27.3% (24.8% to 29.0%) | 24.6% (22.4% to 26.7%) |

## Gemma on the grouped split, seed 0, by near-twin in training

| Test steps | n | Gemma | Follower | Longest match |
|---|---|---|---|---|
| lifecycle has a one-edit neighbour in training | 75 | 20.0% | 16.0% | 16.0% |
| no near-twin in training | 1269 | 24.3% | 27.0% | 24.7% |

## Clustered bootstrap, seed 0

95% intervals from 10,000 resamples. Step-level resamples single steps, as the McNemar tests in stage 6e assume. Twin groups resamples lifecycles with identical sequences together. Near clusters resamples whole one-edit chains, the most cautious choice; differences use near clusters.

| Run | Exact ID | Step-level | Twin groups | Near clusters | Gemma minus follower | Gemma minus longest match |
|---|---|---|---|---|---|---|
| 6d random, paper settings, 4-bit inference | 41.4% | 38.7% to 44.2% | 35.3% to 47.5% | 35.6% to 47.8% | +10.9% (4.8% to 17.8%, p<1e-4) | -0.3% (-2.5% to 1.8%, p=0.77) |
| 6e-1 same adapter, bf16 inference | 41.9% | 39.2% to 44.7% | 35.8% to 47.9% | 36.0% to 48.2% | +11.4% (5.5% to 18.1%, p<1e-4) | +0.2% (-2.4% to 2.6%, p=0.94) |
| 6e-3 released script settings, rule prompt | 42.3% | 39.5% to 45.2% | 36.4% to 48.4% | 36.6% to 48.5% | +11.9% (6.1% to 18.3%, p<1e-4) | +0.6% (-1.3% to 2.3%, p=0.56) |
| 6f released script settings, bare prompt | 43.1% | 40.4% to 46.0% | 37.3% to 49.0% | 37.3% to 49.2% | +12.6% (7.0% to 18.9%, p<1e-4) | +1.4% (-0.6% to 3.1%, p=0.18) |
| 6d twins kept together | 24.0% | 21.7% to 26.3% | 21.5% to 26.5% | 21.6% to 26.5% | -2.4% (-4.5% to -0.3%, p=0.025) | -0.1% (-2.4% to 2.2%, p=0.91) |

Difference cells: mean per-step difference, clustered 95% interval, two-sided bootstrap p.

Twin steps and other steps on the random split, near-cluster 95% intervals:

| Run | Twin steps | Other steps |
|---|---|---|
| 6d random, paper settings, 4-bit inference | 85.7% (81.5% to 88.9%) | 23.9% (20.7% to 27.2%) |
| 6e-1 same adapter, bf16 inference | 86.0% (82.0% to 88.9%) | 24.5% (21.0% to 28.2%) |
| 6e-3 released script settings, rule prompt | 85.1% (80.8% to 88.5%) | 25.4% (22.4% to 28.4%) |
| 6f released script settings, bare prompt | 84.8% (80.6% to 88.2%) | 26.6% (23.2% to 29.9%) |

