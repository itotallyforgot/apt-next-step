# Stage 6 results: counting on the LANCE lifecycles

## The file

- 694 lifecycles, 4750 techniques, 148 distinct
- 483 distinct sequences; 345 lifecycles share theirs with another
- 4750 prefix-to-next pairs, 694 of them ending in null
- 4056 technique-to-technique steps, 1154 distinct
- the technique ID rises in 64.1% of steps

## 6a: what the test set has already been shown

Share of held-out pairs, mean over 20 splits (min to max).

| Split | Test pairs | (last, next) seen | (prefix, next) seen | Whole sequence seen |
|---|---|---|---|---|
| random | 1208 | 85.8% (83.2% to 88.3%) | 38.2% (33.2% to 47.4%) | 30.7% (25.1% to 39.9%) |
| grouped | 1208 | 78.7% (76.1% to 82.3%) | 10.7% (8.5% to 12.9%) | 0.0% (0.0% to 0.0%) |

## 6b: counting baselines, exact match

LANCE reports top-1 63.7 to 65.4% and top-3 75.3 to 77.1%. Mean over 20 splits (min to max).

| Predictor | Split | Top-1 | Top-3 |
|---|---|---|---|
| most common next | random | 14.5% (12.7% to 17.2%) | 21.8% (19.7% to 24.4%) |
| most common next | grouped | 14.6% (12.5% to 16.6%) | 21.8% (19.5% to 24.9%) |
| follower of last technique | random | 29.8% (27.5% to 31.8%) | 53.7% (50.7% to 56.0%) |
| follower of last technique | grouped | 26.9% (25.0% to 29.2%) | 49.5% (47.1% to 53.4%) |
| longest matching history | random | 41.7% (37.6% to 47.3%) | 61.4% (57.4% to 64.2%) |
| longest matching history | grouped | 24.0% (22.1% to 26.4%) | 48.2% (45.2% to 51.0%) |
| next higher technique ID | random | 3.7% (2.9% to 4.5%) | 7.8% (6.4% to 9.1%) |
| next higher technique ID | grouped | 3.5% (2.6% to 4.6%) | 7.6% (6.5% to 8.9%) |

## 6c: how lenient is LANCE's scorer?

149 label strings (148 techniques plus `null`), 11026 pairs of different labels.
0 pairs reach cosine 0.90, so a prediction of one would be scored correct for the other.

The scorer reads the description far more than the ID. Give each label the next
technique's ID but keep its own description, and 147 of 148 still score as correct.

Keep the ID and drop the description, and the mean cosine to the full label is 0.40.

Top-1 for the best counting baseline, scored both ways (mean over 20 splits):

| Split | Exact match | Cosine >= 0.90 |
|---|---|---|
| random | 41.7% | 41.7% |
| grouped | 24.0% | 24.0% |

