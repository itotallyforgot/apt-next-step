from apt_next_step import sweep


def test_twin_share_is_one_when_every_lifecycle_has_a_twin():
    lifecycles = {i: ("T1", "T2") for i in range(8)}
    assert sweep.twin_share(lifecycles, seed=0) == 1.0


def test_twin_share_is_zero_when_every_lifecycle_is_unique():
    lifecycles = {i: (f"T{i}", "T999") for i in range(8)}
    assert sweep.twin_share(lifecycles, seed=0) == 0.0


def test_pool_draws_a_subset_before_splitting():
    # 4 twins plus 96 unique: a pool of 4 can only be twin-free if it misses the twins.
    lifecycles = {i: ("T1", "T2") for i in range(4)}
    lifecycles |= {i: (f"T{i}", "T999") for i in range(4, 100)}
    shares = {sweep.twin_share(lifecycles, seed=s, pool=4) for s in range(50)}
    assert shares <= {0.0, 1.0}
    assert 0.0 in shares


def test_expected_score_mixes_the_two_rates():
    assert sweep.expected(0.5, twin_rate=0.8, other_rate=0.2) == 0.5
