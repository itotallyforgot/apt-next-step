from apt_next_step.embed import NEXT, PARENT, TACTIC, Scorer, embedding_predictor, graph
from apt_next_step.parse import Transition as T


def test_graph_without_taxonomy_is_just_the_next_steps():
    train = [T("T1059.001", "T1003", "TA2"), T("T1059.001", "T1003", "TA2")]
    assert graph(train, taxonomy=False) == [("T1059.001", NEXT, "T1003")]


def test_taxonomy_adds_parents_and_tactics_seen_in_training():
    train = [T("T1059.001", "T1003", "TA2"), T("T1003", "T1021.002")]
    assert set(graph(train)) == {
        ("T1059.001", NEXT, "T1003"),
        ("T1003", NEXT, "T1021.002"),
        ("T1059.001", PARENT, "T1059"),
        ("T1021.002", PARENT, "T1021"),
        ("T1059.001", TACTIC, "TA2"),
    }


def fake_fit(calls):
    """Scores tail entities by a fixed table so the fallback logic can be tested alone."""

    def fit(triples, seed):
        calls.append((triples, seed))
        entities = sorted({h for h, _, _ in triples} | {t for _, _, t in triples})
        table = {"T1": {"T5": 2.0, "T9": 1.0}, "T1059": {"T5": 1.0, "T9": 2.0}}
        return Scorer(
            {e: i for i, e in enumerate(entities)},
            lambda head: [table.get(entities[head], {}).get(e, 0.0) for e in entities],
        )

    return fit


TRAIN = [T("T1", "T5"), T("T1059.001", "T9"), T("T2", "T9"), T("T3", "T9")]


def ranks(score, *candidates):
    return sorted(candidates, key=lambda c: score(c), reverse=True)


def test_known_source_uses_the_embedding_over_popularity():
    score = embedding_predictor(fake_fit([]))(TRAIN)("T1", None)
    assert ranks(score, "T9", "T5") == ["T5", "T9"]


def test_new_subtechnique_borrows_its_parents_embedding():
    score = embedding_predictor(fake_fit([]))(TRAIN)("T1059.003", None)
    assert ranks(score, "T5", "T9") == ["T9", "T5"]
    assert score("T9")[0] == 2.0


def test_unknown_source_falls_back_to_popularity():
    score = embedding_predictor(fake_fit([]))(TRAIN)("T7", None)
    assert score("T5")[0] == score("T9")[0]
    assert ranks(score, "T5", "T9") == ["T9", "T5"]


def test_fit_gets_the_training_graph_and_seed():
    calls = []
    embedding_predictor(fake_fit(calls), taxonomy=False, seed=4)(TRAIN)
    assert calls == [(graph(TRAIN, taxonomy=False), 4)]
