#!/usr/bin/env bash
# Fetch the LANCE lifecycle file (Lin et al., IEEE TMLCN 2026) at a pinned commit.
# The upstream repository has no license, so the file is fetched, never committed.
set -euo pipefail
sha=7072319c59e776b11c3733c8dd1469ed6ee42bff
repo=lucien095/LLM-driven-Alert-Correlation-and-Lifecycle-Prediction-with-Threat-Intelligence-for-Attack-Forensics
path='issue1_Alert_Correlation_without_CTI/Fw%2BIDS%2BNDR%2BEDR/LCS/lifecycle_techniques_summarized_clean.csv'
dest="$(cd "$(dirname "$0")/.." && pwd)/data/lance"
mkdir -p "$dest"
curl -fsSL "https://raw.githubusercontent.com/$repo/$sha/$path" -o "$dest/lifecycles.csv"
echo "$(($(wc -l < "$dest/lifecycles.csv") - 1)) technique rows at $sha"
