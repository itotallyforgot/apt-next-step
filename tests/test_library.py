import pytest
from test_transe import TRIPLES, tail_scores

from apt_next_step.library import fit_library


@pytest.mark.parametrize("model", ["TransE", "RotatE"])
def test_library_model_learns_which_tail_follows_each_head(model):
    scorer = fit_library(model)(TRIPLES, seed=0, dim=8, epochs=200)
    a, b = tail_scores(scorer, "a"), tail_scores(scorer, "b")
    assert a["x"] > a["y"]
    assert b["y"] > b["x"]


def test_library_same_seed_gives_the_same_model():
    fit = fit_library("TransE")
    one = tail_scores(fit(TRIPLES, seed=3, dim=8, epochs=20), "a")
    two = tail_scores(fit(TRIPLES, seed=3, dim=8, epochs=20), "a")
    assert one == two
