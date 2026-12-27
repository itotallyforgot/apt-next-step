"""Seed sweep: how twin-heavy can a random split of the LANCE file get by chance?

Twin share = share of test pairs whose whole lifecycle appears in training
(the "whole sequence seen" column of stage 6a). Two ways: a 75/25 split of all
694 lifecycles, and the paper's sizes, a random 600 split 450/150.
"""

import random
import sys
from statistics import mean, quantiles

from apt_next_step import lance

DATA = "data/lance/lifecycles.csv"
SEEDS = range(1000)
TEST_FRAC = 0.25
PAPER_POOL = 600
TARGET = 0.637
# 6e-3 rates: exact-ID accuracy on twin steps and on the rest (results-stage6e.md).
TWIN_RATE, OTHER_RATE = 0.851, 0.254


def twin_share(lifecycles, seed, pool=None):
    if pool:
        keep = random.Random(seed).sample(sorted(lifecycles), pool)
        lifecycles = {i: lifecycles[i] for i in keep}
    train, test = lance.random_split(lifecycles, TEST_FRAC, seed)
    cov = lance.coverage([lifecycles[i] for i in train], [lifecycles[i] for i in test])
    return cov.get("sequence seen", 0) / cov["pairs"]


def expected(share, twin_rate=TWIN_RATE, other_rate=OTHER_RATE):
    return share * twin_rate + (1 - share) * other_rate


def main():
    lifecycles, _ = lance.load(sys.argv[1] if len(sys.argv) > 1 else DATA)
    need = (TARGET - OTHER_RATE) / (TWIN_RATE - OTHER_RATE)
    print(f"# Seed sweep: twin share over {len(SEEDS)} random splits\n")
    print(f"Twin share needed for {TARGET:.1%} at the 6e-3 rates: {need:.1%}\n")
    print("| Split | Mean | 1st to 99th percentile | Max | Expected score at max | Splits at or above needed |")
    print("|---|---|---|---|---|---|")
    notes = []
    for name, pool in (("75/25 of all 694", None), ("random 600, 450/150", PAPER_POOL)):
        shares = [twin_share(lifecycles, s, pool) for s in SEEDS]
        pct = quantiles(shares, n=100)
        print(
            f"| {name} | {mean(shares):.1%} | {pct[0]:.1%} to {pct[-1]:.1%} | {max(shares):.1%} | "
            f"{expected(max(shares)):.1%} | {sum(x >= need for x in shares)} |"
        )
        top = max(shares)
        notes.append(
            f"- {name}: at the max share ({top:.1%}), 63.7% needs {(TARGET - top * TWIN_RATE) / (1 - top):.1%} "
            f"on the other steps at the 6e-3 twin rate, or {(TARGET - top) / (1 - top):.1%} with every twin step right."
        )
    print()
    print("\n".join(notes))


if __name__ == "__main__":
    main()
