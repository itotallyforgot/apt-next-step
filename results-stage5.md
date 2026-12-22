# Stage 5 results: how much leakage lifts the score

Counting predictors and hand TransE (settings {'dim': 32, 'epochs': 300, 'margin': 1.0, 'lr': 0.01}, seeds [0, 1, 2, 3, 4]),
same groups and scoring as stages 3 and 4. Only the choice of training data changes.

## Exact techniques

Share of scored steps by what training could have taught (random splits
averaged over 5 shuffles):

| Regime | Pair seen | New pair, both known | Technique unknown |
|---|---|---|---|
| Honest | 9.8% | 55.7% | 34.5% |
| Rule leak | 100.0% | 0.0% | 0.0% |
| Random step split | 8.2% | 86.3% | 5.5% |
| Random triple split | 0.0% | 94.1% | 5.9% |

MRR gain is against the same model's honest score, with a 95% interval from
resampling groups. Hand TransE is averaged over 5 seeds.

| Model | Regime | MRR | Hits@10 | MRR gain over honest |
|---|---|---|---|---|
| Most common next step | Honest | 0.114 | 0.190 |  |
| Most common next step | Rule leak | 0.127 | 0.231 | +0.013 (+0.010 to +0.017) |
| Most common next step | Random step split | 0.119 | 0.197 | +0.005 (+0.001 to +0.008) |
| Most common next step | Random triple split | 0.115 | 0.190 | +0.001 (-0.003 to +0.004) |
| Most common follower | Honest | 0.063 | 0.111 |  |
| Most common follower | Rule leak | 0.590 | 0.910 | +0.527 (+0.478 to +0.583) |
| Most common follower | Random step split | 0.055 | 0.098 | -0.008 (-0.014 to -0.003) |
| Most common follower | Random triple split | 0.017 | 0.022 | -0.046 (-0.064 to -0.030) |
| Follower, then most common | Honest | 0.113 | 0.183 |  |
| Follower, then most common | Rule leak | 0.589 | 0.899 | +0.476 (+0.420 to +0.537) |
| Follower, then most common | Random step split | 0.101 | 0.186 | -0.012 (-0.021 to -0.004) |
| Follower, then most common | Random triple split | 0.052 | 0.120 | -0.061 (-0.087 to -0.039) |
| Hand TransE | Honest | 0.057 | 0.127 |  |
| Hand TransE | Rule leak | 0.308 | 0.855 | +0.251 (+0.219 to +0.285) |
| Hand TransE | Random step split | 0.057 | 0.126 | -0.000 (-0.007 to +0.006) |
| Hand TransE | Random triple split | 0.045 | 0.078 | -0.012 (-0.021 to -0.003) |

## Parent techniques

Share of scored steps by what training could have taught (random splits
averaged over 5 shuffles):

| Regime | Pair seen | New pair, both known | Technique unknown |
|---|---|---|---|
| Honest | 22.1% | 63.4% | 14.5% |
| Rule leak | 100.0% | 0.0% | 0.0% |
| Random step split | 19.1% | 78.3% | 2.7% |
| Random triple split | 0.0% | 96.7% | 3.3% |

MRR gain is against the same model's honest score, with a 95% interval from
resampling groups. Hand TransE is averaged over 5 seeds.

| Model | Regime | MRR | Hits@10 | MRR gain over honest |
|---|---|---|---|---|
| Most common next step | Honest | 0.148 | 0.288 |  |
| Most common next step | Rule leak | 0.165 | 0.313 | +0.017 (+0.009 to +0.027) |
| Most common next step | Random step split | 0.150 | 0.280 | +0.002 (-0.006 to +0.011) |
| Most common next step | Random triple split | 0.140 | 0.268 | -0.008 (-0.017 to -0.000) |
| Most common follower | Honest | 0.119 | 0.222 |  |
| Most common follower | Rule leak | 0.500 | 0.856 | +0.382 (+0.337 to +0.437) |
| Most common follower | Random step split | 0.108 | 0.201 | -0.011 (-0.016 to -0.006) |
| Most common follower | Random triple split | 0.023 | 0.028 | -0.096 (-0.123 to -0.072) |
| Follower, then most common | Honest | 0.165 | 0.290 |  |
| Follower, then most common | Rule leak | 0.494 | 0.852 | +0.328 (+0.283 to +0.386) |
| Follower, then most common | Random step split | 0.151 | 0.269 | -0.014 (-0.022 to -0.006) |
| Follower, then most common | Random triple split | 0.047 | 0.126 | -0.118 (-0.151 to -0.090) |
| Hand TransE | Honest | 0.096 | 0.219 |  |
| Hand TransE | Rule leak | 0.277 | 0.783 | +0.181 (+0.151 to +0.215) |
| Hand TransE | Random step split | 0.093 | 0.208 | -0.003 (-0.007 to +0.002) |
| Hand TransE | Random triple split | 0.065 | 0.089 | -0.031 (-0.040 to -0.022) |

## Against the paper's MRR 0.589

These numbers are not comparable to the paper's MRR 0.589 (Hits@10 0.673), and
a row that lands near 0.589 is a coincidence, not a reproduction. The paper
averages every relation in its graph, most of which are not sequence edges; ranks
among about 1,285 entities, not the few hundred techniques here; splits triples at
random with no incident held out; and its test set appears to include triples its
own mined rules produced. What carries over is the mechanism. Compare the rule
leak rows, where the held-out incident's own steps are in training, with the
random split rows, where they are not: the lift comes from the answers being in
training, not from shuffling incidents together.
