"""Stage 7b: LANCE-format test records from ARTEX worker lifecycles (synthetic rows only)."""

from apt_next_step import lance, stage7b


def write_csv(path, rows):
    path.write_text("ID,Technique\n" + "".join(f"{i},{t}\n" for i, t in rows), encoding="utf-8")
    return path


def test_worker_lifecycles_drop_whole_run_and_unknown(tmp_path):
    path = write_csv(
        tmp_path / "l.csv",
        [("unknown", "T1595"), ("i001", "T1046"), ("i001", "T1021"), ("all", "T1046"), ("i002", "T1003")],
    )
    assert stage7b.worker_lifecycles(path) == {"i001": ("T1046", "T1021"), "i002": ("T1003",)}


def test_labels_reuse_lance_text_and_leave_unseen_ids_bare():
    lance_labels = {"T1046": "T1046:Scan the network"}
    labels = stage7b.labels_for([("T1046", "T1649")], lance_labels)
    assert labels == {"T1046": "T1046:Scan the network", "T1649": "T1649"}


def test_records_follow_lance_pair_order_with_null_at_the_end():
    seqs = {"i001": ("T1046", "T1649")}
    rows = stage7b.records(seqs, {"T1046": "T1046:Scan the network"})
    assert rows == [
        {"input": "T1046:Scan the network", "output": "T1649"},
        {"input": "T1046:Scan the network\nT1649", "output": "null"},
    ]
    # aligned with the counters' pair order
    assert [n for _, n in lance._all_pairs(seqs.values())] == ["T1649", None]


def test_hits_compare_technique_ids_only():
    rows = [
        {"output": "T1649", "prediction": "T1649:whatever text"},
        {"output": "null", "prediction": "null"},
        {"output": "T1021:Remote services", "prediction": "T1046:Scan"},
    ]
    assert stage7b.hits(rows) == [True, True, False]


def test_scored_hits_refuse_predictions_for_other_pairs():
    rows = [{"output": "T1649", "prediction": "T1649"}, {"output": "null", "prediction": "null"}]
    assert stage7b.scored_hits(rows, ["T1649", None]) == [True, True]
    import pytest

    with pytest.raises(ValueError):
        stage7b.scored_hits(rows, ["T1021", None])
