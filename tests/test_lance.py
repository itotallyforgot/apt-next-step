import numpy as np
import pytest

from apt_next_step import lance


def write_csv(tmp_path, rows):
    p = tmp_path / "l.csv"
    p.write_text(
        "ID,Technique,Summary_en\n" + "".join(f"{a},{b},{c}\n" for a, b, c in rows),
        encoding="utf-8",
    )
    return p


def test_load_keeps_step_order_and_most_common_description(tmp_path):
    p = write_csv(
        tmp_path,
        [(1, "T2", "two"), (1, "T1", "one"), (2, "T1", "one"), (3, "T1", "uno")],
    )
    lifecycles, labels = lance.load(p)
    assert lifecycles == {"1": ("T2", "T1"), "2": ("T1",), "3": ("T1",)}
    assert labels == {"T1": "T1:one", "T2": "T2:two"}


def test_every_prefix_predicts_its_successor_and_the_full_sequence_predicts_null():
    assert lance.prefix_pairs(("A", "B")) == [(("A",), "B"), (("A", "B"), None)]


def test_random_split_is_disjoint_sized_and_seeded():
    lifecycles = {str(i): ("A",) for i in range(40)}
    train, test = lance.random_split(lifecycles, 0.25, seed=1)
    assert (
        len(test) == 10 and not set(train) & set(test) and len(train) + len(test) == 40
    )
    assert lance.random_split(lifecycles, 0.25, seed=1) == (train, test)


def test_grouped_split_never_puts_identical_sequences_on_both_sides():
    lifecycles = {str(i): ("A", str(i % 7)) for i in range(70)}
    for seed in range(5):
        train, test = lance.grouped_split(lifecycles, 0.25, seed=seed)
        assert not {lifecycles[i] for i in train} & {lifecycles[i] for i in test}
        assert len(train) + len(test) == 70


def test_coverage_counts_what_training_already_shows():
    train = [("A", "B", "C")]
    test = [("A", "B", "C"), ("X", "B", "C")]
    got = lance.coverage(train, test)
    # Pairs from the second lifecycle: (X)->B new, (X,B)->C pair seen not prefix, (X,B,C)->null pair seen.
    assert got == {"pairs": 6, "pair seen": 5, "prefix seen": 3, "sequence seen": 3}


def ranked(predictor, train, prefix):
    score = predictor(train)(prefix)
    candidates = lance.candidates(train)
    return sorted(candidates, key=lambda c: score(c), reverse=True)


TRAIN = [("X", "A", "B"), ("Y", "A", "C"), ("Z", "A", "C"), ("W", "D", "C")]


def test_popular_ignores_the_prefix():
    assert ranked(lance.backoff(0), TRAIN, ("X", "A"))[0] in ("C", None)


def test_follower_uses_only_the_last_technique():
    assert ranked(lance.backoff(1), TRAIN, ("X", "A"))[0] == "C"


def test_longest_match_uses_more_history_when_it_has_been_seen():
    assert ranked(lance.backoff(50), TRAIN, ("X", "A"))[0] == "B"


def test_higher_id_picks_the_nearest_larger_technique_id():
    train = [("T1003", "T1007"), ("T1005", "T1010"), ("T1002", "T1003")]
    assert ranked(lance.higher_id, train, ("T1005",))[0] == "T1007"


def test_accuracy_is_tie_aware_and_counts_top_k():
    train = [("A", "B"), ("A", "C")]
    test = [("A", "B")]
    # Step 1, after A: B and C tie, so top-1 is a coin flip. Step 2, after B: null is the only follower.
    assert lance.accuracy(train, test, lance.backoff(1), k=1) == pytest.approx(
        (0.5 + 1) / 2
    )
    assert lance.accuracy(train, test, lance.backoff(1), k=2) == pytest.approx(1.0)


def test_near_duplicates_lists_label_pairs_at_or_above_the_threshold():
    vectors = {"T1:a": [1, 0], "T2:b": [0.99, 0.14], "T3:c": [0, 1]}
    pairs = lance.near_duplicates(vectors, 0.9)
    assert pairs == [("T1:a", "T2:b", pytest.approx(0.99, abs=0.01))]


def test_cosine_hit_counts_a_wrong_label_that_is_close_enough():
    vectors = {"T1:a": np.array([1.0, 0]), "T2:b": np.array([0.99, 0.14])}
    assert lance.cosine_hit(vectors, "T1:a", "T2:b", 0.9)
    assert not lance.cosine_hit(vectors, "T1:a", "T2:b", 0.995)


def test_swap_id_keeps_the_description_and_changes_only_the_technique():
    assert (
        lance.swap_id("T1082:Gather system information", "T1083")
        == "T1083:Gather system information"
    )


def test_chat_records_list_the_prefix_line_by_line_and_end_with_null():
    labels = {"T1": "T1:one", "T2": "T2:two"}
    assert lance.chat_records([("T1", "T2")], labels) == [
        {"input": "T1:one", "output": "T2:two"},
        {"input": "T1:one\nT2:two", "output": "null"},
    ]


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        ("T1105:Ingress tool transfer", "T1105"),
        ("  T1105 | EndLC: No", "T1105"),
        ("null", None),
        ("Null | EndLC: Yes", None),
        ("I think it is lateral movement", ""),
    ],
)
def test_reply_id_reads_the_first_technique_id_or_null(reply, expected):
    assert lance.reply_id(reply) == expected
