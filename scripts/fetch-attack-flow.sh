#!/usr/bin/env bash
# Fetch the public Attack Flow incidents (Apache-2.0) at a pinned commit.
set -euo pipefail
sha=5f904bb759786d57268e0517a360add8a8c50243
dest="$(cd "$(dirname "$0")/.." && pwd)/data/attack-flow"
if [ -e "$dest" ]; then echo "$dest already exists" >&2; exit 1; fi
git init -q "$dest"
cd "$dest"
git remote add origin https://github.com/center-for-threat-informed-defense/attack-flow.git
git sparse-checkout set --no-cone '/corpus/*' '/LICENSE'
git fetch -q --depth 1 --filter=blob:none origin "$sha"
git checkout -q FETCH_HEAD
echo "$(ls corpus/*.afb | wc -l) incident files at $(git rev-parse HEAD)"
