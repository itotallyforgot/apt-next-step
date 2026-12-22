import pytest

from apt_next_step.evaluate import (
    by_group,
    coverage,
    evaluate,
    paired_gain,
    tie_aware,
    to_parents,
)
from apt_next_step.parse import Incident
from apt_next_step.parse import Transition as T
from apt_next_step.predict import follower, popular


def test_clear_winner_scores_one():
    assert tie_aware({"a": (2,), "b": (1,)}, "a") == (1.0, 1.0)


def test_ties_are_averaged_and_not_resolved_in_our_favour():
    assert tie_aware({"a": (0,), "b": (0,)}, "a") == (pytest.approx((1 + 1 / 2) / 2), 1.0)


def test_hits_at_10_is_the_chance_of_landing_in_the_top_10():
    assert tie_aware({i: (0,) for i in range(20)}, 3)[1] == pytest.approx(0.5)


def test_target_never_seen_in_training_scores_zero():
    assert tie_aware({"a": (1,)}, "z") == (0.0, 0.0)


def test_siblings_merge_and_shared_pairs_count_once():
    pair = T("T1", "T2")
    groups = by_group([Incident("x1", "X", (pair,)), Incident("x2", "X", (pair, T("T1", "T3")))])
    assert groups == {"X": [pair, T("T1", "T3")]}


def test_held_out_group_is_not_in_training():
    seen = []

    def spy(train):
        seen.append({t.src for t in train})
        return lambda src, tactic: lambda c: (0,)

    evaluate({"A": [T("a", "x")], "B": [T("b", "x")], "C": [T("c", "x")]}, spy)
    assert seen == [{"b", "c"}, {"a", "c"}, {"a", "b"}]


def test_other_right_answers_do_not_push_the_target_down():
    groups = {"A": [T("a", "x"), T("a", "y")], "B": [T("a", "x"), T("a", "y")]}
    assert evaluate(groups, follower)["A"] == (1.0, 1.0)


def test_scores_are_averaged_within_a_group():
    groups = {"A": [T("a", "x"), T("b", "never")], "B": [T("a", "x")]}
    assert evaluate(groups, popular)["A"] == (0.5, 0.5)


def test_coverage_splits_held_out_pairs_three_ways():
    groups = {
        "A": [T("a", "x"), T("b", "x"), T("a", "new")],
        "B": [T("a", "x"), T("b", "y")],
    }
    # A: a>x seen; b>x both known but new pair; a>new unknown. B: a>x seen; b>y unknown.
    assert coverage(groups) == {"pair seen": 2, "new pair, both known": 1, "technique unknown": 2}


def test_new_source_counts_as_unknown():
    assert coverage({"A": [T("q", "x")], "B": [T("a", "x")]})["technique unknown"] == 2


def test_to_parents_collapses_and_merges():
    groups = to_parents({"A": [T("T1.001", "T2.001", "TA1"), T("T1.002", "T2.003")]})
    assert groups == {"A": [T("T1", "T2", "TA1")]}


def test_paired_gain_is_the_mean_difference_with_an_interval_around_it():
    a = {"A": (0.4, 0), "B": (0.6, 0), "C": (0.5, 0)}
    b = {"A": (0.1, 0), "B": (0.2, 0), "C": (0.3, 0)}
    mean, low, high = paired_gain(a, b)
    assert mean == pytest.approx(0.3)
    assert 0.2 <= low <= mean <= high <= 0.4


def test_subset_scores_only_that_kind_of_step():
    # A: a>x was seen in B; b>x is a new pair of known techniques.
    groups = {"A": [T("a", "x"), T("b", "x")], "B": [T("a", "x"), T("b", "y")]}
    result = evaluate(groups, follower, subset="new pair, both known")
    assert set(result) == {"A"}
    # b>x: y beats x, and x ties with a and b, so ranks 2-4.
    assert result["A"][0] == pytest.approx((1 / 2 + 1 / 3 + 1 / 4) / 3)
