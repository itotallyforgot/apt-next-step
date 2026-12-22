import torch

from apt_next_step.embed import NEXT
from apt_next_step.transe import corrupt, fit_transe

TRIPLES = [("a", NEXT, "x"), ("b", NEXT, "y"), ("c", NEXT, "x"), ("d", NEXT, "y"), ("x", NEXT, "b")]


def tail_scores(scorer, head):
    ids = scorer.entity_ids
    scores = scorer.score_tails(ids[head])
    return {e: scores[i] for e, i in ids.items()}


def test_learns_which_tail_follows_each_head():
    scorer = fit_transe(TRIPLES, seed=0, dim=8, epochs=200)
    a, b = tail_scores(scorer, "a"), tail_scores(scorer, "b")
    assert a["x"] > a["y"]
    assert b["y"] > b["x"]


def test_same_seed_gives_the_same_model():
    one = tail_scores(fit_transe(TRIPLES, seed=3, dim=8, epochs=20), "a")
    two = tail_scores(fit_transe(TRIPLES, seed=3, dim=8, epochs=20), "a")
    assert one == two


def test_different_seeds_give_different_models():
    one = tail_scores(fit_transe(TRIPLES, seed=1, dim=8, epochs=20), "a")
    two = tail_scores(fit_transe(TRIPLES, seed=2, dim=8, epochs=20), "a")
    assert one != two


def test_corrupt_replaces_exactly_one_end_and_keeps_the_relation():
    batch = torch.tensor([[0, 0, 1]] * 200)
    bad = corrupt(batch, n_entities=50, generator=torch.Generator().manual_seed(0))
    assert (bad[:, 1] == 0).all()
    head_changed, tail_changed = bad[:, 0] != 0, bad[:, 2] != 1
    assert not (head_changed & tail_changed).any()
    assert head_changed.any() and tail_changed.any()


def test_corrupt_never_returns_the_original_triple():
    batch = torch.tensor([[0, 0, 1]] * 500)
    bad = corrupt(batch, n_entities=3, generator=torch.Generator().manual_seed(0))
    assert not (bad == batch).all(dim=1).any()
