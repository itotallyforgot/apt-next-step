Seed 0. Top-1 on held-out pairs.

| Split | Gemma, exact ID | Gemma, cosine 0.90 | Longest match | Follower |
|---|---|---|---|---|
| random | 41.4% | 41.4% | 41.7% | 30.5% |
| grouped | 24.0% | 24.1% | 24.2% | 26.4% |

## Stage 6e: closing the gap to LANCE's 63.7%

Same seed 0. Each run changes one thing.

| Run | Change | Gemma, exact ID | Longest match | Follower | Extension lookup |
|---|---|---|---|---|---|
| 6d random | baseline (4-bit inference) | 41.4% | 41.7% | 30.5% | |
| 6e-1 | bf16 inference, same adapter | 41.9% | 41.7% | 30.5% | |
| 6e-2 | pair-level split (3,562 / 1,188 pairs) | 43.8% | 41.9% | 29.6% | 75.2% |
| 6e-3 | their released settings (rank 16, 25 epochs, batch 1, bf16 inference) | 42.3% | 41.7% | 30.5% | |

- 6e-1: bf16 vs 4-bit differ on 42 of 1,181 steps (24 vs 18), McNemar p=0.44. Inference precision is not the gap.
- 6e-2: 39.5% of test pairs appear verbatim in training. An "extension" lookup that reads the answer off longer training inputs would score 75.2% (tie order differs slightly from the first scorer, which gave 75.0%; `results-stage6e.md`); Gemma doesn't learn that (41.7% on the 1,018 steps where it was available). Gemma vs longest match: 98 vs 76 wins, p=0.11. A pair-level split alone does not reach 63.7%.
- 6e-3: 107 steps differ from 6d (59 vs 48), McNemar p=0.33. Pairs seen verbatim in training (428): 74.5% for both runs. Unseen pairs (753): 24.0% vs 22.6%. Final train loss 0.17; 197 `null` replies vs 174 gold nulls; no unparseable replies.
- Both training scripts mask the prompt (labels -100 on the prompt, loss on the answer only), so the model never trains on the sequences inside its inputs. The extension shortcut in 6e-2 can't be learned under either setup.

Verdict: with LANCE's released training settings, model, inference and scoring, we get 42.3% with our prompt (the paper's one-line formatting rule before the technique list) and 43.1% with their scripts' bare prompt (stage 6f, `gpu/run-6f.sh`; 77 vs 57 steps against 6e-3, McNemar p=0.10; near-cluster 95% interval 37.3% to 49.2%). Reaching 63.7% would need about 54% on steps not seen verbatim in training; every model and counter here scores 22 to 30% on them. What remains is what wasn't released: the split files, and the gap between the paper's 600 lifecycles and the 694 in the released file. Seed sweep (`results-sweep.md`, `python -m apt_next_step.sweep`): 63.7% at the 6e-3 rates needs a 64.2% twin share; across 1,000 random 75/25 splits of all 694 and 1,000 random 600-lifecycle 450/150 splits, the max is 44.7% (expected 52.1%) and none reach it.
