"""Builds minimal Attack Flow Builder (.afb) documents for tests."""


def action(key, technique=None, tactic=None, ttp=None):
    props = [["name", key], ["tactic_id", tactic], ["technique_id", technique]]
    if ttp:
        props.append(["ttp", [["tactic", ttp[1]], ["technique", ttp[0]]]])
    return {"id": "action", "key": key, "properties": props}


def node(key, kind):
    return {"id": kind, "key": key, "properties": []}


def flow(nodes, edges, scope="incident"):
    """edges are (from_key, to_key), wired through anchors and latches as in real files."""
    objects = [{"id": "flow", "instance": "flow", "properties": [["name", "x"], ["scope", scope]]}]
    latches = {n["key"]: [] for n in nodes}
    for i, (a, b) in enumerate(edges):
        latches[a].append(f"L{i}s")
        latches[b].append(f"L{i}t")
        objects.append({"id": "dynamic_line", "instance": f"line{i}", "source": f"L{i}s", "target": f"L{i}t"})
    for n in nodes:
        k = n["key"]
        objects.append({"id": n["id"], "instance": k, "properties": n["properties"], "anchors": {"0": f"A{k}"}})
        objects.append({"id": "horizontal_anchor", "instance": f"A{k}", "latches": latches[k]})
    return {"schema": "attack_flow_v2", "objects": objects}
