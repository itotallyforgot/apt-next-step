import pytest

from apt_next_step.evaluate import (
    by_group,
    coverage,
    evaluate,
    paired_gain,
    tie_aware,
    to_parents,
    to_tactics,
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


def test_hits_at_k_is_the_chance_of_landing_in_the_top_k():
    assert tie_aware({i: (0,) for i in range(20)}, 3, k=5)[1] == pytest.approx(0.25)


def test_merge_keeps_a_known_tactic_from_either_copy():
    groups = by_group([Incident("x1", "X", (T("T1", "T2", "TA1"),)), Incident("x2", "X", (T("T1", "T2", None, "TA2"),))])
    assert groups == {"X": [T("T1", "T2", "TA1", "TA2")]}


def test_tactic_level_maps_steps_to_tactic_pairs_and_merges_them():
    groups = {"X": [T("T1190", "T1059", "TA0001", "TA0002"), T("T1566", "T1204", "TA0001", "TA0002")]}
    assert to_tactics(groups) == {"X": [T("TA0001", "TA0002", "TA0001", "TA0002")]}


def test_tactic_level_drops_steps_without_a_clean_tactic():
    groups = {"X": [T("T1", "T2", None, "TA0002"), T("T3", "T4", "de", "TA0002"), T("T5", "T6", "AML.TA0003", "TA0002")]}
    assert to_tactics(groups) == {"X": [T("AML.TA0003", "TA0002", "AML.TA0003", "TA0002")]}


def test_evaluate_scores_hits_at_the_requested_k():
    train = [T("a", "b"), T("a", "b"), T("c", "d"), T("c", "d"), T("e", "f")]
    groups = {"train": train, "test": [T("a", "f")]}
    # popular ranks b and d (count 2) above f (count 1): f is third.
    result = evaluate({"test": groups["test"], "train": train}, popular, k=2)
    assert result["test"] == (pytest.approx(1 / 3), 0.0)
