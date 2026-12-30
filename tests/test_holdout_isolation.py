"""Guards for the sealed part 3 holdout set (see HOLDOUT.md).

The holdout chains live outside this repo. These tests fail if the canary or
the holdout path leaks into code, results or training data, or if a chain file
changed after its hash was committed.
"""

import hashlib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CANARY = "d8f84c4f-0022-4ba1-97cf-f50e8366eb7d"
HOLDOUT_DIR = Path("E:/Projects/apt-next-step-holdout")
# The only repo files allowed to name the canary or the holdout folder.
ALLOWED = {ROOT / "HOLDOUT.md", ROOT / "holdout.sha256", Path(__file__).resolve()}
TEXT_SUFFIXES = {".py", ".md", ".csv", ".json", ".jsonl", ".afb", ".txt", ".toml", ".tsv"}
MAX_BYTES = 50 * 1024 * 1024


def scanned_files():
    roots = [ROOT / "src", ROOT / "scripts", ROOT / "tests", ROOT / "gpu",
             ROOT / "data" / "attack-flow", ROOT / "data" / "lance"]
    files = [p for p in ROOT.glob("*") if p.is_file()]
    for root in roots:
        if root.exists():
            files.extend(p for p in root.rglob("*") if p.is_file())
    for path in files:
        if path.resolve() in ALLOWED or path.suffix.lower() not in TEXT_SUFFIXES:
            continue
        if path.stat().st_size > MAX_BYTES:
            continue
        yield path


def test_canary_never_leaks_into_repo_or_training_data():
    leaks = [str(p.relative_to(ROOT)) for p in scanned_files()
             if CANARY in p.read_text(encoding="utf-8", errors="ignore")]
    assert leaks == []


def test_no_code_references_the_holdout_folder():
    leaks = [str(p.relative_to(ROOT)) for p in scanned_files()
             if p.suffix == ".py" and "apt-next-step-holdout" in p.read_text(encoding="utf-8", errors="ignore")]
    assert leaks == []


def test_holdout_chains_match_committed_hashes():
    if not HOLDOUT_DIR.exists():
        pytest.skip("holdout folder not on this machine")
    committed = {}
    for line in (ROOT / "holdout.sha256").read_text(encoding="utf-8").splitlines():
        digest, name = line.split(maxsplit=1)
        committed[name.strip()] = digest
    on_disk = {f"chains/{p.name}": hashlib.sha256(p.read_bytes()).hexdigest()
               for p in sorted((HOLDOUT_DIR / "chains").glob("*.json"))}
    assert on_disk == committed
