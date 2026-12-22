"""Stage 5: how much does leakage lift the score?

Same groups, scoring and settings as stages 3 and 4. Only the way training data is
chosen changes:

- Honest: hold out a whole incident group, train on the rest (stages 3 and 4).
- Rule leak: score the held-out group, but count and train on the whole corpus,
  the held-out group included, the way rules mined before a split would.
- Random step split: shuffle incident steps into 5 folds, ignoring incidents.
- Random triple split: each distinct (src, dst) pair once, shuffled into 5 folds,
  the way a knowledge-graph benchmark is usually split.

Scores are still credited to the group each step came from, so every regime is
compared with the honest one group by group.
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from statistics import mean

import torch

from apt_next_step import predict
from apt_next_step.embed import embedding_predictor
from apt_next_step.evaluate import (
    coverage,
    evaluate,
    honest_folds,
    leaky_folds,
    paired_gain,
    row_folds,
    triple_folds,
)
from apt_next_step.stage4 import (
    SEEDS,
    SETTINGS,
    _average,
    _fit,
    _once,
    _overall,
    groups_at,
)

REGIMES = {
    "Honest": lambda seed: honest_folds,
    "Rule leak": lambda seed: leaky_folds,
    "Random step split": lambda seed: partial(row_folds, k=5, seed=seed),
    "Random triple split": lambda seed: partial(triple_folds, k=5, seed=seed),
}
COUNTS = {
    "Most common next step": predict.popular,
    "Most common follower": predict.follower,
    "Follower, then most common": predict.follower_then_popular,
}
CATEGORIES = ("pair seen", "new pair, both known", "technique unknown")


def _seeds(regime):
    """Honest and leak folds do not depend on a seed; random splits get one per seed."""
    return SEEDS if regime.startswith("Random") else [0]


def run(job):
    """Hand TransE, one regime, one seed, one level: per-group (MRR, Hits@10)."""
    level, regime, seed = job
    torch.set_num_threads(1)
    predictor = _once(embedding_predictor(_fit("hand", SETTINGS), taxonomy=True, seed=seed))
    return evaluate(groups_at(level), predictor, folds=REGIMES[regime](seed))


def _shares(groups, regime):
    counts = [coverage(groups, folds=REGIMES[regime](s)) for s in _seeds(regime)]
    total = sum(counts[0].values())
    return {c: mean(n[c] for n in counts) / total for c in CATEGORIES}


def _gain(a, b):
    gain, low, high = paired_gain(a, b)
    return f"{gain:+.3f} ({low:+.3f} to {high:+.3f})"


def section(level, pool):
    groups = groups_at(level)
    print(f"\n## {level.capitalize()} techniques\n")
    print("Share of scored steps by what training could have taught (random splits")
    print("averaged over 5 shuffles):\n")
    print("| Regime | Pair seen | New pair, both known | Technique unknown |\n|---|---|---|---|")
    for regime in REGIMES:
        shares = _shares(groups, regime)
        print(f"| {regime} | " + " | ".join(f"{shares[c]:.1%}" for c in CATEGORIES) + " |")

    results = {}
    for name, predictor in COUNTS.items():
        for regime, folds in REGIMES.items():
            runs = [evaluate(groups, predictor, folds=folds(s)) for s in _seeds(regime)]
            results[name, regime] = _average(runs)
    jobs = [(level, regime, s) for regime in REGIMES for s in SEEDS]
    for regime in REGIMES:
        mine = [job for job in jobs if job[1] == regime]
        results["Hand TransE", regime] = _average(list(pool.map(run, mine)))

    print("\nMRR gain is against the same model's honest score, with a 95% interval from")
    print("resampling groups. Hand TransE is averaged over 5 seeds.\n")
    print("| Model | Regime | MRR | Hits@10 | MRR gain over honest |\n|---|---|---|---|---|")
    for name in [*COUNTS, "Hand TransE"]:
        honest = results[name, "Honest"]
        for regime in REGIMES:
            result = results[name, regime]
            gain = "" if regime == "Honest" else _gain(result, honest)
            print(f"| {name} | {regime} | {_overall(result):.3f} | {_overall(result, 1):.3f} | {gain} |")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    print("# Stage 5 results: how much leakage lifts the score\n")
    print(f"Counting predictors and hand TransE (settings {SETTINGS}, seeds {list(SEEDS)}),")
    print("same groups and scoring as stages 3 and 4. Only the choice of training data changes.")
    with ProcessPoolExecutor(8) as pool:
        section("exact", pool)
        section("parent", pool)
    print(PAPER)


PAPER = """
## Against the paper's MRR 0.589

These numbers are not comparable to the paper's MRR 0.589 (Hits@10 0.673), and
a row that lands near 0.589 is a coincidence, not a reproduction. The paper
averages every relation in its graph, most of which are not sequence edges; ranks
among about 1,285 entities, not the few hundred techniques here; splits triples at
random with no incident held out; and its test set appears to include triples its
own mined rules produced. What carries over is the mechanism. Compare the rule
leak rows, where the held-out incident's own steps are in training, with the
random split rows, where they are not: the lift comes from the answers being in
training, not from shuffling incidents together."""


if __name__ == "__main__":
    main()
