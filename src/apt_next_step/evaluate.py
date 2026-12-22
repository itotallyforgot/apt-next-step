"""Leave-one-incident-group-out scoring on the `next` relation."""

import random
from collections import Counter
from dataclasses import replace
from statistics import mean

from apt_next_step.predict import parent


def _merge(transitions):
    """One entry per (src, dst) pair, keeping a tactic if any copy has one."""
    pairs = {}
    for t in transitions:
        old = pairs.get((t.src, t.dst))
        if old is None or (t.src_tactic and not old.src_tactic):
            pairs[t.src, t.dst] = t
    return list(pairs.values())


def by_group(incidents):
    groups = {}
    for i in incidents:
        groups.setdefault(i.group, []).extend(i.transitions)
    return {name: _merge(ts) for name, ts in groups.items() if ts}


def to_parents(groups):
    return {
        name: _merge(replace(t, src=parent(t.src), dst=parent(t.dst)) for t in ts) for name, ts in groups.items()
    }


def honest_folds(groups):
    """Hold out one whole incident group; train on the others."""
    for name, held_out in groups.items():
        yield [(name, t) for t in held_out], [t for other, ts in groups.items() if other != name for t in ts]


def leaky_folds(groups):
    """Score one group at a time, but train on every group, the held-out one included."""
    everything = [t for ts in groups.values() for t in ts]
    for name, held_out in groups.items():
        yield [(name, t) for t in held_out], everything


def _deal(items, k, seed):
    items = list(items)
    random.Random(seed).shuffle(items)
    return [items[i::k] for i in range(k)]


def row_folds(groups, k=5, seed=0):
    """Shuffle incident steps into k folds, ignoring which incident each came from."""
    rows = [(name, t) for name, ts in groups.items() for t in ts]
    for held_out in _deal(rows, k, seed):
        out = set(held_out)
        yield held_out, [row[1] for row in rows if row not in out]


def triple_folds(groups, k=5, seed=0):
    """Knowledge-graph style: each distinct (src, dst) pair once, shuffled into k folds.

    A held-out pair is scored for every group that contains it.
    """
    pairs = _merge(t for ts in groups.values() for t in ts)
    for held in _deal(pairs, k, seed):
        out = {(t.src, t.dst) for t in held}
        held_out = [(name, t) for name, ts in groups.items() for t in ts if (t.src, t.dst) in out]
        yield held_out, [t for t in pairs if (t.src, t.dst) not in out]


def _techniques(transitions):
    return {t.src for t in transitions} | {t.dst for t in transitions}


def tie_aware(scores, target):
    """Expected (reciprocal rank, hit at 10) if tied candidates are ordered at random."""
    if target not in scores:
        return 0.0, 0.0
    mine = scores[target]
    better = sum(s > mine for s in scores.values())
    ranks = range(better + 1, better + sum(s == mine for s in scores.values()) + 1)
    return mean(1 / r for r in ranks), mean(float(r <= 10) for r in ranks)


def _category(t, pairs, known):
    if (t.src, t.dst) in pairs:
        return "pair seen"
    if t.src in known and t.dst in known:
        return "new pair, both known"
    return "technique unknown"


def evaluate(groups, predictor, subset=None, folds=honest_folds):
    """Mean (MRR, Hits@10) per group, over that group's held-out steps.

    With `subset`, only held-out steps of that coverage category are scored, and
    groups with none are left out.

    Candidates are the techniques seen in training, so a target that never appears
    there scores zero. Other correct next steps from the same held-out group are
    removed from the ranking so they do not count against the target.

    `folds(groups)` yields (held-out (group, step) rows, training steps).
    """
    points = {}
    for held_out, train in folds(groups):
        score, vocabulary = predictor(train), _techniques(train)
        pairs = {(t.src, t.dst) for t in train}
        for name, t in held_out:
            if subset and _category(t, pairs, vocabulary) != subset:
                continue
            also_right = {o.dst for g, o in held_out if g == name and o.src == t.src and o.dst != t.dst}
            rate = score(t.src, t.src_tactic)
            points.setdefault(name, []).append(tie_aware({c: rate(c) for c in vocabulary - also_right}, t.dst))
    return {name: (mean(p[0] for p in ps), mean(p[1] for p in ps)) for name, ps in points.items()}


def coverage(groups, folds=honest_folds):
    """How much of each held-out step its training data could have taught."""
    counts = Counter({"pair seen": 0, "new pair, both known": 0, "technique unknown": 0})
    for held_out, train in folds(groups):
        pairs, known = {(t.src, t.dst) for t in train}, _techniques(train)
        counts.update(_category(t, pairs, known) for _, t in held_out)
    return dict(counts)


def paired_gain(a, b, resamples=10_000, seed=0):
    """Mean MRR gain of a over b, with a 95% interval from resampling held-out groups."""
    gains = [a[g][0] - b[g][0] for g in a]
    rng = random.Random(seed)
    means = sorted(mean(rng.choices(gains, k=len(gains))) for _ in range(resamples))
    return mean(gains), means[int(0.025 * resamples)], means[int(0.975 * resamples)]
