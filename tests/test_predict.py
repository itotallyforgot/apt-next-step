from apt_next_step.parse import Transition as T
from apt_next_step.predict import (
    backoff,
    follower,
    follower_then_popular,
    popular,
    uniform,
)


def order(predictor, train, src, tactic=None):
    """Candidates from best to worst; ties broken by name so tests are stable."""
    score = predictor(train)(src, tactic)
    return sorted({t.dst for t in train}, key=lambda c: (tuple(-x for x in score(c)), c))


def test_uniform_scores_everything_the_same():
    score = uniform([T("T1", "T2"), T("T1", "T3")])("T1", None)
    assert score("T2") == score("T3")


def test_popular_ranks_by_how_often_a_technique_comes_next():
    train = [T("T1", "T9"), T("T2", "T9"), T("T3", "T5")]
    assert order(popular, train, "T3") == ["T9", "T5"]


def test_follower_ranks_by_what_followed_this_technique():
    train = [T("T1", "T9"), T("T2", "T9"), T("T3", "T5")]
    assert order(follower, train, "T3") == ["T5", "T9"]


def test_follower_knows_nothing_about_an_unseen_technique():
    score = follower([T("T1", "T9"), T("T2", "T9"), T("T3", "T5")])("T7", None)
    assert score("T9") == score("T5")


def test_follower_then_popular_breaks_ties_by_popularity():
    train = [T("T1", "T9"), T("T2", "T9"), T("T3", "T5")]
    assert order(follower_then_popular, train, "T7") == ["T9", "T5"]


def test_backoff_uses_sibling_subtechniques():
    train = [T("T1059.001", "T5"), T("T1", "T9"), T("T2", "T9")]
    assert order(backoff, train, "T1059.003") == ["T5", "T9"]


def test_backoff_prefers_the_exact_technique_over_siblings():
    train = [T("T1059.001", "T5"), T("T1059.005", "T5"), T("T1059.003", "T9")]
    assert order(backoff, train, "T1059.003") == ["T9", "T5"]


def test_backoff_uses_tactic_when_the_technique_is_new():
    train = [T("T1", "T5", "TA1"), T("T2", "T9", "TA2"), T("T3", "T9", "TA2")]
    assert order(backoff, train, "T7", "TA1") == ["T5", "T9"]


def test_backoff_infers_a_missing_tactic_from_training():
    train = [T("T1", "T5", "TA1"), T("T4", "T6", "TA1"), T("T2", "T9", "TA2"), T("T3", "T9", "TA2")]
    assert order(backoff, train, "T1", None) == ["T5", "T6", "T9"]


def test_backoff_keeps_atlas_parents_apart():
    train = [T("AML.T0069.000", "T5"), T("T1", "T9"), T("T2", "T9")]
    assert order(backoff, train, "AML.T0051.000") == ["T9", "T5"]
