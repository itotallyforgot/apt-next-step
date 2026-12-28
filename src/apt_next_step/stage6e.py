"""Stage 6e/6f scoring: where the retrain's hits come from, and whether runs differ.

For each lifecycle-split run under data/lance/6d/seed<N>/ it prints exact-ID top-1,
the split into steps whose whole lifecycle is in training ("twins") and the rest,
and exact McNemar tests against the counters and against the 6d run. For the
pair-level run it compares Gemma with counters and an extension lookup fit on the
same training pairs.

    uv run python -m apt_next_step.stage6e [--seed 0]
"""

import argparse
import json
import re
from collections import Counter, defaultdict
from math import comb
from statistics import mean

from apt_next_step import lance
from apt_next_step.stage6 import DATA, SPLITS, TEST_FRAC

OUT = DATA.parent / "6d"
# run directory, split it was built from, prediction file, label
RUNS = [
    ("random", "random", "predictions.jsonl", "6d random, paper settings, 4-bit inference"),
    ("random", "random", "predictions-bf16.jsonl", "6e-1 same adapter, bf16 inference"),
    ("random-code", "random", "predictions.jsonl", "6e-3 released script settings, rule prompt"),
    ("random-bare", "random", "predictions.jsonl", "6f released script settings, bare prompt"),
    ("grouped", "grouped", "predictions.jsonl", "6d twins kept together"),
]


def _read(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def mcnemar(a, b):
    """Exact two-sided McNemar: (a right b wrong, b right a wrong, p)."""
    a_only = sum(x and not y for x, y in zip(a, b, strict=True))
    b_only = sum(y and not x for x, y in zip(a, b, strict=True))
    n = a_only + b_only
    if not n:
        return 0, 0, 1.0
    tail = sum(comb(n, i) for i in range(min(a_only, b_only) + 1))
    return a_only, b_only, min(1.0, 2 * tail / 2**n)


def twin_flags(lifecycles, train, test):
    """One flag per test pair, in chat_records order: is its whole lifecycle in training?"""
    seen = {lifecycles[i] for i in train}
    return [
        lifecycles[i] in seen for i in test for _ in lance.prefix_pairs(lifecycles[i])
    ]


def extends_train(prefix, train_pairs):
    """Does some training input start with this prefix and run longer?"""
    n = len(prefix)
    return any(len(p) > n and p[:n] == prefix for p, _ in train_pairs)


def _hits(rows):
    return [lance.reply_id(r["prediction"]) == lance.reply_id(r["output"]) for r in rows]


def _rate(hits, flags, want):
    sel = [h for h, f in zip(hits, flags, strict=True) if f == want]
    return f"{mean(sel):.1%} (n={len(sel)})" if sel else "n/a"


def lifecycle_runs(seed):
    lifecycles, _ = lance.load(DATA)
    base = {}
    print(f"## Lifecycle splits, seed {seed}\n")
    print("| Run | Exact ID | Twin steps | Other steps | vs longest match | vs follower | vs 6d random |")
    print("|---|---|---|---|---|---|---|")
    for run, split_name, pred, label in RUNS:
        path = OUT / f"seed{seed}" / run / pred
        if not path.exists():
            print(f"| {label} | not run | | | | | |")
            continue
        hits = _hits(_read(path))
        tr, te = SPLITS[split_name](lifecycles, TEST_FRAC, seed)
        train, test = [lifecycles[i] for i in tr], [lifecycles[i] for i in te]
        flags = twin_flags(lifecycles, tr, te)
        cells = []
        for depth in (50, 1):
            counter = [p == n for p, n in lance.top1(train, test, lance.backoff(depth))]
            a, b, p = mcnemar(hits, counter)
            cells.append(f"{mean(counter):.1%}, {a} vs {b}, p={p:.2g}")
        if split_name == "random" and "random" not in base:
            base["random"] = hits
            cells.append("")
        elif split_name == "random":
            a, b, p = mcnemar(hits, base["random"])
            cells.append(f"{a} vs {b}, p={p:.2g}")
        else:
            cells.append("")
        print(
            f"| {label} | {mean(hits):.1%} | {_rate(hits, flags, True)} | "
            f"{_rate(hits, flags, False)} | " + " | ".join(cells) + " |"
        )
    print("\nCells for counters and runs: their accuracy, then steps only Gemma got vs steps only the other got, exact McNemar p.\n")


def _ids(text):
    return tuple(re.findall(r"T\d{4}(?:\.\d{3})?", text))


def _counter(train, depth):
    counts = defaultdict(Counter)
    for pre, nxt in train:
        for n in range(min(depth, len(pre)) + 1):
            counts[pre[len(pre) - n :]][nxt] += 1

    def predict(pre):
        for n in range(min(depth, len(pre)), -1, -1):
            key = pre[len(pre) - n :]
            if key in counts:
                return counts[key].most_common(1)[0][0]

    return predict


def _extension(train, depth):
    """Read the answer off a longer training input when one exists, else count."""
    ext = defaultdict(Counter)
    for pre, nxt in train:
        for k in range(1, len(pre)):
            ext[pre[:k]][pre[k]] += 1
        ext[pre][nxt] += 1
    fallback = _counter(train, depth)
    return lambda pre: ext[pre].most_common(1)[0][0] if pre in ext else fallback(pre)


def pair_run(seed):
    d = OUT / f"seed{seed}" / "pairs"
    if not (d / "predictions.jsonl").exists():
        print("## Pair-level split: not run\n")
        return
    gold = lambda r: lance.reply_id(r["output"])  # noqa: E731
    train = [(_ids(r["input"]), gold(r)) for r in _read(d / "train.jsonl")]
    rows = _read(d / "predictions.jsonl")
    test = [(_ids(r["input"]), gold(r)) for r in rows]
    hits = _hits(rows)
    seen = set(train)
    print(f"## Pair-level split, seed {seed}\n")
    print(f"{len(test)} test pairs, {len(train)} train pairs; {mean(p in seen for p in test):.1%} of test pairs appear verbatim in training.\n")
    print("| Predictor | Exact ID | vs Gemma (Gemma-only vs other-only, p) |\n|---|---|---|")
    print(f"| Gemma | {mean(hits):.1%} | |")
    others = {}
    for name, f in (("longest match", _counter(train, 50)), ("follower", _counter(train, 1)), ("extension lookup", _extension(train, 50))):
        others[name] = [f(pre) == nxt for pre, nxt in test]
        a, b, p = mcnemar(hits, others[name])
        print(f"| {name} | {mean(others[name]):.1%} | {a} vs {b}, p={p:.2g} |")
    ext = [extends_train(pre, train) for pre, _ in test]
    for flag, label in ((True, "prefix extended by a training input"), (False, "not extended")):
        sel = [i for i, e in enumerate(ext) if e == flag]
        print(f"\n- {label}: n={len(sel)}, Gemma {mean(hits[i] for i in sel):.1%}, extension {mean(others['extension lookup'][i] for i in sel):.1%}")
    print()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    print("# Stage 6e/6f scoring\n")
    lifecycle_runs(args.seed)
    pair_run(args.seed)


if __name__ == "__main__":
    main()
