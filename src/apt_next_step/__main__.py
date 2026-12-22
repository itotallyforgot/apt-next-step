"""Run the stage 3 test: can counting name the next technique in an unseen incident?"""

import sys
from pathlib import Path
from statistics import mean, stdev

from apt_next_step import predict
from apt_next_step.evaluate import (
    by_group,
    coverage,
    evaluate,
    paired_gain,
    to_parents,
    to_tactics,
)
from apt_next_step.parse import load_corpus

CORPUS = Path("data/attack-flow/corpus")
PREDICTORS = {
    "random order": predict.uniform,
    "most common next step": predict.popular,
    "most common follower": predict.follower,
    "follower, then most common": predict.follower_then_popular,
    "full fallback": predict.backoff,
}


def report(title, groups, k=10):
    seen = coverage(groups)
    total = sum(seen.values())
    print(f"\n## {title}\n")
    print(f"{len(groups)} held-out groups, {total} transitions\n")
    for name, n in seen.items():
        print(f"- {name}: {n} ({n / total:.1%})")
    print(f"\n| Predictor | MRR | SD across groups | Hits@{k} | SD across groups |\n|---|---|---|---|---|")
    results = {name: evaluate(groups, p, k=k) for name, p in PREDICTORS.items()}
    for name, result in results.items():
        cells = [f(r[i] for r in result.values()) for i in (0, 1) for f in (mean, stdev)]
        print(f"| {name} | " + " | ".join(f"{c:.3f}" for c in cells) + " |")
    print()
    for a, b in [("follower, then most common", "most common next step"), ("full fallback", "most common next step")]:
        gain, low, high = paired_gain(results[a], results[b])
        print(f"- {a} vs {b}: MRR {gain:+.3f} (95% interval {low:+.3f} to {high:+.3f})")
    return seen["pair seen"] / total


def main():
    incidents = load_corpus(sys.argv[1] if len(sys.argv) > 1 else CORPUS)
    groups = by_group(incidents)
    print(f"# Stage 3 results\n\n{len(incidents)} incident files in {len({i.group for i in incidents})} groups")
    seen = report("Exact techniques", groups)
    report("Parent techniques only", to_parents(groups))
    # Only about twenty tactics exist, so Hits@10 is nearly free; Hits@3 is the useful bar.
    report("Tactics only", to_tactics(groups), k=3)
    verdict = "STOP: most held-out transitions never appear in training" if seen < 0.5 else "CONTINUE"
    print(f"\nGate A: {seen:.1%} of held-out transitions appear in training. {verdict}")


if __name__ == "__main__":
    main()
