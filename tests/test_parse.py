import json

import pytest
from afb import action, flow, node

from apt_next_step.parse import Transition, clean_id, load_corpus, transitions


def pairs(doc):
    return {(t.src, t.dst) for t in transitions(doc)}


def test_direct_edge_becomes_a_transition_with_both_tactics():
    doc = flow([action("a", "T1190", "TA0001"), action("b", "T1059.001", "TA0002")], [("a", "b")])
    assert transitions(doc) == [Transition("T1190", "T1059.001", "TA0001", "TA0002")]


@pytest.mark.parametrize("kind", ["AND_operator", "OR_operator", "condition"])
def test_edge_passes_through_logic_nodes(kind):
    doc = flow([action("a", "T1190"), node("x", kind), action("b", "T1003")], [("a", "x"), ("x", "b")])
    assert pairs(doc) == {("T1190", "T1003")}


def test_edge_does_not_pass_through_assets():
    doc = flow([action("a", "T1190"), node("x", "asset"), action("b", "T1003")], [("a", "x"), ("x", "b")])
    assert pairs(doc) == set()


def test_only_the_nearest_action_follows():
    doc = flow([action("a", "T1190"), action("b", "T1003"), action("c", "T1021")], [("a", "b"), ("b", "c")])
    assert pairs(doc) == {("T1190", "T1003"), ("T1003", "T1021")}


def test_logic_loop_terminates():
    doc = flow(
        [action("a", "T1190"), node("x", "condition"), node("y", "condition"), action("b", "T1003")],
        [("a", "x"), ("x", "y"), ("y", "x"), ("y", "b")],
    )
    assert pairs(doc) == {("T1190", "T1003")}


def test_technique_read_from_ttp_field_when_id_is_missing():
    doc = flow([action("a", ttp=("T1190", "TA0001")), action("b", ttp=("T1003", "TA0006"))], [("a", "b")])
    assert transitions(doc) == [Transition("T1190", "T1003", "TA0001", "TA0006")]


def test_action_without_technique_breaks_the_chain():
    doc = flow([action("a", "T1190"), action("b"), action("c", "T1021")], [("a", "b"), ("b", "c")])
    assert pairs(doc) == set()


def test_repeated_pair_counts_once_and_keeps_a_known_tactic():
    doc = flow(
        [action("a", "T1190"), action("b", "T1003"), action("c", "T1190", "TA0001"), action("d", "T1003")],
        [("a", "b"), ("c", "d")],
    )
    assert transitions(doc) == [Transition("T1190", "T1003", "TA0001")]


def test_repeated_pair_keeps_a_known_next_step_tactic():
    doc = flow(
        [action("a", "T1190"), action("b", "T1003"), action("c", "T1190"), action("d", "T1003", "TA0006")],
        [("a", "b"), ("c", "d")],
    )
    assert transitions(doc) == [Transition("T1190", "T1003", None, "TA0006")]


@pytest.mark.parametrize(
    "raw, want",
    [
        ("T1059.001", "T1059.001"),
        ("[ATL] AML.T0095.000 Code Repositories", "AML.T0095.000"),
        ("T1076", "T1021.001"),
        ("", None),
        (None, None),
        ("Lateral Movement", None),
    ],
)
def test_clean_id(raw, want):
    assert clean_id(raw) == want


def write(tmp_path, name, scope="incident"):
    doc = flow([action("a", "T1190"), action("b", "T1003")], [("a", "b")], scope)
    (tmp_path / f"{name}.afb").write_text(json.dumps(doc), encoding="utf-8")


def test_related_files_share_a_group(tmp_path):
    for name in ["OpenClaw", "OpenClaw Command & Control via Prompt Injection", "NotPetya"]:
        write(tmp_path, name)
    groups = {i.name: i.group for i in load_corpus(tmp_path)}
    assert groups["OpenClaw"] == groups["OpenClaw Command & Control via Prompt Injection"]
    assert groups["NotPetya"] == "NotPetya"


def test_attack_trees_are_not_incidents(tmp_path):
    write(tmp_path, "Tree", scope="attack-tree")
    write(tmp_path, "NotPetya")
    assert [i.name for i in load_corpus(tmp_path)] == ["NotPetya"]


def test_empty_corpus_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_corpus(tmp_path)
