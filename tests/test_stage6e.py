from apt_next_step import stage6e


def test_mcnemar_counts_discordant_pairs():
    a = [True, True, True, False, False]
    b = [True, False, False, True, False]
    a_only, b_only, p = stage6e.mcnemar(a, b)
    assert (a_only, b_only) == (2, 1)
    assert p == 1.0


def test_mcnemar_is_small_when_one_side_wins_every_disagreement():
    a = [True] * 20
    b = [False] * 20
    assert stage6e.mcnemar(a, b)[2] < 1e-5


def test_twin_flags_follow_whole_lifecycle_membership():
    lifecycles = {0: ("T1", "T2"), 1: ("T1", "T2"), 2: ("T3", "T4")}
    # train holds lifecycle 0; test holds its twin 1 and the unique 2.
    flags = stage6e.twin_flags(lifecycles, train=[0], test=[1, 2])
    # each two-technique lifecycle yields 2 prefix-to-next pairs (the last is null)
    assert flags == [True, True, False, False]


def test_extends_train_input_matches_longer_prefixes_only():
    train = [(("T1", "T2", "T3"), "T4")]
    assert stage6e.extends_train(("T1", "T2"), train)
    assert not stage6e.extends_train(("T1", "T2", "T3"), train)
    assert not stage6e.extends_train(("T9",), train)
