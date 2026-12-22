from collections import Counter
from functools import partial

import pytest

from apt_next_step.evaluate import (
    coverage,
    evaluate,
    honest_folds,
    leaky_folds,
    row_folds,
    triple_folds,
)
from apt_next_step.parse import Transition as T
from apt_next_step.predict import follower, popular

GROUPS = {
    "A": [T("a", "x"), T("a", "y"), T("b", "x"), T("c", "z"), T("d", "x")],
    "B": [T("a", "x"), T("b", "y"), T("e", "x")],
    "C": [T("c", "z"), T("f", "y"), T("a", "y"), T("g", "x")],
}


def _rows(folds):
    return [row for held_out, _ in folds for row in held_out]


def test_honest_folds_hold_out_one_whole_group_at_a_time():
    folds = list(honest_folds(GROUPS))
    assert [{g for g, _ in held} for held, _ in folds] == [{"A"}, {"B"}, {"C"}]
    _, train = folds[1]
    assert Counter(train) == Counter(GROUPS["A"] + GROUPS["C"])


def test_leaky_folds_train_on_everything_including_the_held_out_group():
    for held, train in leaky_folds(GROUPS):
        assert {t for _, t in held} <= set(train)
    assert coverage(GROUPS, folds=leaky_folds)["pair seen"] == 12


def test_row_folds_hold_out_every_row_exactly_once():
    rows = _rows(row_folds(GROUPS, k=3, seed=0))
    assert Counter(rows) == Counter((g, t) for g, ts in GROUPS.items() for t in ts)


def test_row_folds_train_on_every_row_not_held_out():
    for held, train in row_folds(GROUPS, k=3, seed=0):
        assert len(held) + len(train) == 12


def test_row_folds_ignore_incident_boundaries():
    folds = list(row_folds(GROUPS, k=3, seed=0))
    assert sum(any(g == "A" for g, _ in held) for held, _ in folds) >= 2


def test_row_folds_depend_on_the_seed_only():
    assert list(row_folds(GROUPS, k=3, seed=1)) == list(row_folds(GROUPS, k=3, seed=1))
    assert list(row_folds(GROUPS, k=3, seed=1)) != list(row_folds(GROUPS, k=3, seed=2))


def test_triple_folds_never_train_on_a_held_out_pair():
    for held, train in triple_folds(GROUPS, k=3, seed=0):
        assert not {(t.src, t.dst) for _, t in held} & {(t.src, t.dst) for t in train}


def test_triple_folds_keep_each_pair_once_and_credit_every_group_that_has_it():
    folds = list(triple_folds(GROUPS, k=3, seed=0))
    rows = _rows(folds)
    assert Counter(rows) == Counter((g, t) for g, ts in GROUPS.items() for t in ts)
    for held, train in folds:
        assert len(train) == len({(t.src, t.dst) for t in train})
    assert {g for g, t in rows if t == T("a", "x")} == {"A", "B"}


def test_triple_folds_see_no_pair_twice():
    assert coverage(GROUPS, folds=partial(triple_folds, k=3, seed=0))["pair seen"] == 0


def test_default_folds_are_the_honest_ones():
    assert evaluate(GROUPS, popular) == evaluate(GROUPS, popular, folds=honest_folds)
    assert coverage(GROUPS) == coverage(GROUPS, folds=honest_folds)


def test_leak_lets_a_follower_count_name_every_step():
    result = evaluate({"A": [T("a", "x")], "B": [T("b", "y")]}, follower, folds=leaky_folds)
    assert result == {"A": (1.0, 1.0), "B": (1.0, 1.0)}


def test_only_the_same_groups_other_answers_are_removed():
    # One fold holds out a>x from A and a>y from B. y is not a right answer for A.
    def folds(groups):
        yield [("A", T("a", "x")), ("B", T("a", "y"))], [T("a", "y"), T("a", "x"), T("a", "y")]

    result = evaluate({}, follower, folds=folds)
    assert result["A"][0] == pytest.approx(1 / 2)
    assert result["B"][0] == pytest.approx(1.0)
