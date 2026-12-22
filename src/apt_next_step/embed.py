"""Embedding predictors: train a knowledge-graph model on one fold, rank `next` tails.

`fit(triples, seed)` trains any model and returns a Scorer. This module builds the
training graph and handles sources the model never saw, so every model gets the
same treatment.
"""

from collections.abc import Callable
from dataclasses import dataclass
from functools import cache

from apt_next_step.predict import parent, popular

NEXT, PARENT, TACTIC = "next", "subtechnique_of", "in_tactic"


@dataclass(frozen=True)
class Scorer:
    entity_ids: dict[str, int]
    # head id -> score of (head, next, tail) for every entity id; bigger is better
    score_tails: Callable[[int], list[float]]


def graph(train, taxonomy=True):
    """Triples from training transitions only, plus the ATT&CK structure they reveal."""
    triples = {(t.src, NEXT, t.dst) for t in train}
    if taxonomy:
        for technique in {t.src for t in train} | {t.dst for t in train}:
            if parent(technique) != technique:
                triples.add((technique, PARENT, parent(technique)))
        triples |= {(t.src, TACTIC, t.src_tactic) for t in train if t.src_tactic}
    return sorted(triples)


def embedding_predictor(fit, taxonomy=True, seed=0):
    """Embedding score first; popularity only breaks ties, so it decides only when
    neither the source nor its parent technique has an embedding."""

    def predictor(train):
        scorer = fit(graph(train, taxonomy), seed)
        ids = scorer.entity_ids
        by_popularity = popular(train)

        @cache
        def tails(head):
            scores = scorer.score_tails(ids[head])
            return {entity: float(scores[i]) for entity, i in ids.items()}

        def score(src, tactic):
            head = next((h for h in (src, parent(src)) if h in ids), None)
            learned = tails(head) if head else {}
            popularity = by_popularity(src, tactic)
            return lambda c: (learned.get(c, 0.0),) + popularity(c)

        return score

    return predictor
