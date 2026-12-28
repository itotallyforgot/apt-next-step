import numpy as np

from apt_next_step import stage6g


def test_one_edit_counts_insert_delete_and_swap_only():
    a = ("T1", "T2", "T3")
    assert stage6g.one_edit(a, ("T1", "T2", "T3", "T4"))  # insert
    assert stage6g.one_edit(a, ("T1", "T3"))  # delete
    assert stage6g.one_edit(a, ("T1", "T9", "T3"))  # swap
    assert not stage6g.one_edit(a, a)  # identical is a twin, not a near-twin
    assert not stage6g.one_edit(a, ("T2", "T1", "T3"))  # transposition is two edits
    assert not stage6g.one_edit(a, ("T1",))


def test_near_clusters_join_chains_of_one_edit_neighbours():
    lifecycles = {
        0: ("T1", "T2"),
        1: ("T1", "T2"),  # twin of 0
        2: ("T1", "T2", "T3"),  # one edit from 0
        3: ("T1", "T2", "T3", "T4"),  # one edit from 2, two from 0
        4: ("T7", "T8", "T9"),
    }
    clusters = stage6g.near_clusters(lifecycles)
    assert sorted(map(sorted, clusters)) == [[0, 1, 2, 3], [4]]


def test_cluster_split_never_puts_one_cluster_on_both_sides():
    lifecycles = {i: (f"T{i // 2}", "T0") for i in range(20)}
    clusters = [[i, i + 1] for i in range(0, 20, 2)]
    train, test = stage6g.cluster_split(lifecycles, clusters, 0.25, seed=3)
    assert set(train).isdisjoint(test) and len(train) + len(test) == 20
    side = {i: i in test for i in lifecycles}
    assert all(side[a] == side[b] for a, b in clusters)
    assert len(test) >= 5


def test_cluster_split_keeps_a_cluster_bigger_than_the_test_set_in_training():
    lifecycles = {i: ("T1",) for i in range(40)}
    big = list(range(30))
    clusters = [big] + [[i] for i in range(30, 40)]
    for seed in range(10):
        train, test = stage6g.cluster_split(lifecycles, clusters, 0.25, seed)
        assert set(big) <= set(train)
        assert len(test) == 10


def test_cluster_bootstrap_is_seeded_and_brackets_the_point_estimate():
    hits = np.array([1, 1, 0, 0, 1, 0, 1, 1], dtype=float)
    units = np.array([0, 0, 1, 1, 2, 2, 3, 3])
    lo, hi = stage6g.cluster_ci(hits, units, reps=2000, seed=1)
    assert lo <= hits.mean() <= hi
    assert (lo, hi) == stage6g.cluster_ci(hits, units, reps=2000, seed=1)


def test_cluster_bootstrap_is_wider_when_steps_move_together():
    rng = np.random.default_rng(0)
    per_unit = rng.integers(0, 2, 40).astype(float)
    hits = np.repeat(per_unit, 10)  # every step in a unit agrees
    clustered = stage6g.cluster_ci(hits, np.repeat(np.arange(40), 10), reps=2000, seed=0)
    naive = stage6g.cluster_ci(hits, np.arange(400), reps=2000, seed=0)
    assert clustered[1] - clustered[0] > 2 * (naive[1] - naive[0])
