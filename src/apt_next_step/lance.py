"""Stage 6 building blocks: counting baselines on the LANCE lifecycle file.

A lifecycle is an ordered tuple of technique IDs. LANCE's prediction task turns
each lifecycle into prefix-to-next pairs, with null after the last technique.
"""

import csv
import random
import re
from collections import Counter, defaultdict
from statistics import mean

import numpy as np

from apt_next_step.evaluate import tie_aware


def load(path):
    """(lifecycles by ID in file order, label string per technique as LANCE writes it)."""
    steps, descriptions = defaultdict(list), defaultdict(Counter)
    with open(path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            steps[row["ID"]].append(row["Technique"])
            descriptions[row["Technique"]][row["Summary_en"]] += 1
    labels = {
        t: f"{t}:{c.most_common(1)[0][0]}" for t, c in sorted(descriptions.items())
    }
    return {i: tuple(s) for i, s in steps.items()}, labels


def prefix_pairs(seq):
    return [
        (seq[: k + 1], seq[k + 1] if k + 1 < len(seq) else None)
        for k in range(len(seq))
    ]


def random_split(lifecycles, test_frac, seed):
    ids = sorted(lifecycles)
    random.Random(seed).shuffle(ids)
    cut = round(len(ids) * test_frac)
    return sorted(ids[cut:]), sorted(ids[:cut])


def grouped_split(lifecycles, test_frac, seed):
    """Like random_split, but lifecycles with the same sequence stay on the same side."""
    groups = defaultdict(list)
    for i, seq in lifecycles.items():
        groups[seq].append(i)
    order = sorted(groups.values())
    random.Random(seed).shuffle(order)
    test, target = [], round(len(lifecycles) * test_frac)
    for ids in order:
        if len(test) >= target:
            break
        test += ids
    held = set(test)
    return sorted(i for i in lifecycles if i not in held), sorted(test)


def _all_pairs(seqs):
    return [p for s in seqs for p in prefix_pairs(s)]


def coverage(train, test):
    """How many test pairs training already shows: as (last, next), as (prefix, next), as a whole sequence."""
    seen_pairs = {(prefix[-1], nxt) for prefix, nxt in _all_pairs(train)}
    seen_prefixes = set(_all_pairs(train))
    seen_seqs = set(train)
    counts = Counter()
    for seq in test:
        for prefix, nxt in prefix_pairs(seq):
            counts["pairs"] += 1
            counts["pair seen"] += (prefix[-1], nxt) in seen_pairs
            counts["prefix seen"] += (prefix, nxt) in seen_prefixes
            counts["sequence seen"] += seq in seen_seqs
    return dict(counts)


def candidates(train):
    return {t for s in train for t in s} | {None}


def backoff(depth):
    """Count what followed the last `depth` techniques, then fewer, down to plain popularity.

    Scores are tuples, longest context first, so a longer match decides and shorter
    ones only break its ties. depth 0 is "most common next", depth 1 is "follower".
    """

    def build(train):
        counts = defaultdict(Counter)
        for prefix, nxt in _all_pairs(train):
            for n in range(min(depth, len(prefix)) + 1):
                counts[prefix[len(prefix) - n :]][nxt] += 1

        def score(prefix):
            levels = [
                counts.get(prefix[len(prefix) - n :], Counter())
                for n in range(min(depth, len(prefix)), -1, -1)
            ]
            return lambda c: tuple(level[c] for level in levels)

        return score

    return build


def _number(technique):
    return float(technique[1:]) if technique else -1.0


def higher_id(train):
    """Guess the technique with the nearest larger ID, then popularity, to probe ID-sorted lifecycles."""
    popular = Counter(nxt for _, nxt in _all_pairs(train))

    def score(prefix):
        last = _number(prefix[-1])

        def rate(c):
            gap = _number(c) - last if c else -1
            return (gap > 0, -gap if gap > 0 else 0, popular[c])

        return rate

    return score


def _hits(train, test, predictor, k):
    score, pool = predictor(train), candidates(train)
    for prefix, nxt in _all_pairs(test):
        rate = score(prefix)
        yield tie_aware({c: rate(c) for c in pool}, nxt, k)[1]


def accuracy(train, test, predictor, k=1):
    """Share of test pairs whose true successor is in the top k, ties ordered at random."""
    return mean(_hits(train, test, predictor, k))


def top1(train, test, predictor):
    """The top-ranked candidate for each test pair, ties broken by sorted order."""
    score, pool = predictor(train), sorted(candidates(train), key=lambda c: c or "")
    return [(max(pool, key=score(prefix)), nxt) for prefix, nxt in _all_pairs(test)]


def _unit(v):
    v = np.asarray(v, dtype=float)
    return v / np.linalg.norm(v)


def near_duplicates(vectors, threshold):
    """Label pairs whose cosine similarity reaches the threshold."""
    names = list(vectors)
    unit = {n: _unit(vectors[n]) for n in names}
    out = []
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            sim = float(unit[a] @ unit[b])
            if sim >= threshold:
                out.append((a, b, sim))
    return out


def swap_id(label, technique):
    """The same label string with another technique ID in front."""
    return f"{technique}:{label.split(':', 1)[1]}"


def cosine_hit(vectors, predicted, label, threshold):
    """LANCE's scorer: correct if the two label strings embed close enough."""
    return float(_unit(vectors[predicted]) @ _unit(vectors[label])) >= threshold


def chat_records(seqs, labels):
    """LANCE's prediction pairs as chat text: the prefix one label per line, the successor or null."""
    return [
        {
            "input": "\n".join(labels[t] for t in prefix),
            "output": labels[nxt] if nxt else "null",
        }
        for prefix, nxt in _all_pairs(seqs)
    ]


def reply_id(reply):
    """The technique ID a model reply names: the first Txxxx, None for null, "" for neither."""
    found = re.search(r"T\d{4}", reply)
    if found:
        return found.group()
    return None if reply.strip().lower().startswith("null") else ""
