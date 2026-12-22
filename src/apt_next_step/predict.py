"""Counting predictors.

A predictor takes training transitions and returns score(technique, tactic), which
returns a function mapping a candidate next technique to a tuple. Bigger is better,
and later tuple entries only break ties in earlier ones.
"""

import re
from collections import Counter, defaultdict


def parent(technique):
    return re.sub(r"\.\d{3}$", "", technique)


def _followers(train, key):
    counts = defaultdict(Counter)
    for t in train:
        counts[key(t)][t.dst] += 1
    return counts


def uniform(train):
    return lambda src, tactic: lambda c: (0,)


def popular(train):
    count = Counter(t.dst for t in train)
    return lambda src, tactic: lambda c: (count[c],)


def follower(train):
    after = _followers(train, lambda t: t.src)
    return lambda src, tactic: lambda c: (after.get(src, {}).get(c, 0),)


def follower_then_popular(train):
    first, second = follower(train), popular(train)
    return lambda src, tactic: lambda c: first(src, tactic)(c) + second(src, tactic)(c)


def backoff(train):
    """Exact technique, then its parent's family, then its tactic, then popularity."""
    exact, popularity = follower(train), popular(train)
    by_parent = _followers(train, lambda t: parent(t.src))
    by_tactic = _followers([t for t in train if t.src_tactic], lambda t: t.src_tactic)
    usual_tactic = defaultdict(Counter)
    for t in train:
        if t.src_tactic:
            usual_tactic[parent(t.src)][t.src_tactic] += 1

    def score(src, tactic):
        family = by_parent.get(parent(src), {})
        if not tactic and parent(src) in usual_tactic:
            tactic = usual_tactic[parent(src)].most_common(1)[0][0]
        same_tactic = by_tactic.get(tactic, {})
        first, last = exact(src, tactic), popularity(src, tactic)
        return lambda c: first(c) + (family.get(c, 0), same_tactic.get(c, 0)) + last(c)

    return score
