"""Rebuild src/apt_next_step/retired-ids.json from MITRE's own redirects.

Looks up every ATT&CK ID used in the corpus. A retired ID's page redirects to its
replacement. ATLAS (AML.*) IDs are not checked.
"""
import json
import re
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ID = re.compile(r"(?<![\w.])T\d{4}(?:\.\d{3})?(?!\d)")


def corpus_ids():
    ids = set()
    for path in (ROOT / "data/attack-flow/corpus").glob("*.afb"):
        for obj in json.loads(path.read_text(encoding="utf-8"))["objects"]:
            if obj["id"] == "action":
                props = {p[0]: p[1] for p in obj["properties"]}
                raw = props.get("technique_id") or dict(props.get("ttp") or []).get("technique") or ""
                ids.update(ID.findall(raw))
    return sorted(ids)


def replacement(tid):
    """Follow redirects until a page that does not redirect. Returns (id, final_id or None if no page)."""
    current = tid
    for _ in range(5):
        url = f"https://attack.mitre.org/techniques/{current.replace('.', '/')}/"
        request = urllib.request.Request(url, headers={"User-Agent": "attack-id-check"})
        try:
            page = urllib.request.urlopen(request, timeout=30).read().decode("utf-8", "replace")
        except urllib.error.HTTPError as err:
            if err.code == 404:
                return tid, None
            raise
        hit = re.search(r'http-equiv="refresh"[^>]*url=/techniques/(T\d{4})(?:/(\d{3}))?', page, re.IGNORECASE)
        if not hit:
            return tid, current
        current = ".".join(filter(None, hit.groups()))
    raise RuntimeError(f"redirect loop for {tid}")


with ThreadPoolExecutor(6) as pool:
    results = dict(pool.map(replacement, corpus_ids()))
missing = [k for k, v in results.items() if v is None]
moved = {k: v for k, v in results.items() if v and v != k}
out = ROOT / "src/apt_next_step/retired-ids.json"
out.write_text(json.dumps(moved, indent=2) + "\n", encoding="utf-8", newline="\n")
print(f"{len(results)} IDs checked, {len(moved)} retired, no page for: {missing or 'none'}")
