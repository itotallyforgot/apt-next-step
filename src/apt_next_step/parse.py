"""Turn Attack Flow Builder (.afb) files into technique-to-technique transitions."""

import json
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

# Logic nodes only join steps together, so an edge passes through them.
LOGIC = {"AND_operator", "OR_operator", "condition"}
TECHNIQUE = re.compile(r"(?<![\w.])(?:AML\.)?T\d{4}(?:\.\d{3})?(?!\d)")
# Built from MITRE's redirects by scripts/build-retired-ids.py.
RETIRED = json.loads(Path(__file__).with_name("retired-ids.json").read_text(encoding="utf-8"))

# Files about the same incident, actor, or malware family. They are held out
# together, so no predictor is tested on a sibling of something it trained on.
RELATED = {
    "CISA AA22-138B VMWare Workspace (Alt)": "CISA AA22-138B",
    "CISA AA22-138B VMWare Workspace (TA1)": "CISA AA22-138B",
    "CISA AA22-138B VMWare Workspace (TA2)": "CISA AA22-138B",
    "Conti CISA Alert": "Conti",
    "Conti PWC": "Conti",
    "Conti Ransomware": "Conti",
    "FIN13 Case 1": "FIN13",
    "FIN13 Case 2": "FIN13",
    "OpenClaw": "OpenClaw",
    "OpenClaw Command & Control via Prompt Injection": "OpenClaw",
    "Turla - Carbon Emulation Plan": "Turla",
    "Turla - Snake Emulation Plan": "Turla",
}


@dataclass(frozen=True)
class Transition:
    src: str
    dst: str
    src_tactic: str | None = None
    dst_tactic: str | None = None


@dataclass(frozen=True)
class Incident:
    name: str
    group: str
    transitions: tuple[Transition, ...]


def clean_id(raw):
    match = TECHNIQUE.search(raw or "")
    return RETIRED.get(match[0], match[0]) if match else None


def _properties(obj):
    return {p[0]: p[1] for p in obj.get("properties", [])}


def _label(obj):
    """(technique, tactic). Newer files fill only `ttp`; older ones fill the *_id fields."""
    props = _properties(obj)
    ttp = dict(props.get("ttp") or [])
    return (
        clean_id(props.get("technique_id") or ttp.get("technique")),
        props.get("tactic_id") or ttp.get("tactic"),
    )


def _edges(objects):
    """Lines join latches, latches sit on anchors, anchors belong to nodes."""
    anchor_owner = {a: o["instance"] for o in objects for a in o.get("anchors", {}).values()}
    latch_owner = {
        latch: anchor_owner[o["instance"]] for o in objects for latch in o.get("latches", []) if o["instance"] in anchor_owner
    }
    following = defaultdict(list)
    for o in objects:
        if o["id"] == "dynamic_line" and o["source"] in latch_owner and o["target"] in latch_owner:
            following[latch_owner[o["source"]]].append(latch_owner[o["target"]])
    return following


def _next_actions(start, following, kind):
    stack, seen = list(following[start]), set()
    while stack:
        node = stack.pop()
        if node in seen:
            continue
        seen.add(node)
        if kind[node] == "action":
            yield node
        elif kind[node] in LOGIC:
            stack += following[node]


def transitions(doc):
    """Distinct (technique, next technique) pairs. Steps with no technique ID are dropped."""
    objects = doc["objects"]
    kind = {o["instance"]: o["id"] for o in objects}
    labels = {o["instance"]: _label(o) for o in objects if o["id"] == "action"}
    following = _edges(objects)
    tactics = {}
    for action, (src, tactic) in labels.items():
        for after in _next_actions(action, following, kind):
            dst, dst_tactic = labels[after]
            if src and dst:
                old_src, old_dst = tactics.get((src, dst), (None, None))
                tactics[src, dst] = (old_src or tactic, old_dst or dst_tactic)
    return [Transition(src, dst, *pair) for (src, dst), pair in sorted(tactics.items())]


def load_corpus(folder):
    incidents = []
    for path in sorted(Path(folder).glob("*.afb")):
        doc = json.loads(path.read_text(encoding="utf-8"))
        flow = next(o for o in doc["objects"] if o["id"] == "flow")
        if _properties(flow).get("scope") == "attack-tree":
            continue
        incidents.append(Incident(path.stem, RELATED.get(path.stem, path.stem), tuple(transitions(doc))))
    if not incidents:
        raise FileNotFoundError(f"no .afb incidents in {folder}; run scripts/fetch-attack-flow.sh")
    return incidents
