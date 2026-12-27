"""Stage 6g: near-twin grouping and a clustered bootstrap.

Two checks on how far the stage 6 and 6d/6e numbers can be trusted:

- Near-twins. The grouped split keeps identical sequences together, but a lifecycle
  one technique away from a training lifecycle still leaks most of its answers.
  Here lifecycles within one edit (insert, delete or swap of a technique) are
  chained into clusters and whole clusters are held out. Counters are rerun on
  that split, and the 6d grouped Gemma run is scored on steps with and without a
  near-twin in training.
- Clustered bootstrap. Steps from one lifecycle, and from its twins, are not
  independent, so step-level McNemar tests and intervals run too narrow. Here
  whole clusters are resampled.

    uv run python -m apt_next_step.stage6g
"""

import json
from statistics import mean

import numpy as np

from apt_next_step import lance
from apt_next_step.stage6 import DATA, SEEDS, SPLITS, TEST_FRAC, _spread
from apt_next_step.stage6e import OUT, RUNS

REPS = 10_000
COUNTERS = {"follower": 1, "longest match": 50}


def one_edit(a, b):
    """Are two sequences exactly one insert, delete or swap apart?"""
    if abs(len(a) - len(b)) > 1 or a == b:
        return False
    if len(a) == len(b):
        return sum(x != y for x, y in zip(a, b, strict=True)) == 1
    short, long_ = sorted((a, b), key=len)
    i = 0
    while i < len(short) and short[i] == long_[i]:
        i += 1
    return short[i:] == long_[i + 1 :]


def near_clusters(lifecycles):
    """Lifecycle IDs grouped so twins and chains of one-edit neighbours share a group."""
    seqs = sorted(set(lifecycles.values()))
    parent = list(range(len(seqs)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, a in enumerate(seqs):
        for j in range(i + 1, len(seqs)):
            if one_edit(a, seqs[j]):
                parent[find(i)] = find(j)
    index = {s: i for i, s in enumerate(seqs)}
    groups = {}
    for lid, seq in lifecycles.items():
        groups.setdefault(find(index[seq]), []).append(lid)
    return list(groups.values())


def cluster_split(lifecycles, clusters, test_frac, seed):
    """Like lance.grouped_split, but over the given clusters.

    A cluster bigger than the whole test set always stays in training, so one
    long chain can't swallow the held-out side.
    """
    order = sorted(sorted(c) for c in clusters)
    rng = np.random.default_rng(seed)
    rng.shuffle(order)
    test, target = [], round(len(lifecycles) * test_frac)
    for ids in order:
        if len(test) >= target:
            break
        if len(ids) <= target:
            test += ids
    held = set(test)
    return sorted(i for i in lifecycles if i not in held), sorted(test)


def cluster_boot(values, units, reps=REPS, seed=0):
    """Means of `values` over `reps` resamples of whole units, with replacement."""
    values, units = np.asarray(values, dtype=float), np.asarray(units)
    _, unit_of = np.unique(units, return_inverse=True)
    sums = np.bincount(unit_of, weights=values)
    counts = np.bincount(unit_of).astype(float)
    pick = np.random.default_rng(seed).integers(0, len(sums), (reps, len(sums)))
    return sums[pick].sum(axis=1) / counts[pick].sum(axis=1)


def cluster_ci(values, units, reps=REPS, seed=0):
    lo, hi = np.percentile(cluster_boot(values, units, reps, seed), [2.5, 97.5])
    return float(lo), float(hi)


def _boot_p(diffs, units):
    """Two-sided bootstrap p for a mean difference of zero."""
    boot = cluster_boot(diffs, units)
    return min(1.0, 2 * min(np.mean(boot <= 0), np.mean(boot >= 0)))


def _p(p):
    return f"p<{1 / REPS:.0e}".replace("e-0", "e-") if p == 0 else f"p={p:.2g}"


def _ci(lo_hi):
    return f"{lo_hi[0]:.1%} to {lo_hi[1]:.1%}"


def profile(lifecycles, clusters):
    sizes = sorted((len(c) for c in clusters), reverse=True)
    twins = {s for s in lifecycles.values() if list(lifecycles.values()).count(s) > 1}
    seq_list = sorted(set(lifecycles.values()))
    has_near = {
        a for a in seq_list for b in seq_list if one_edit(a, b)
    }
    near_only = sum(s in has_near and s not in twins for s in lifecycles.values())
    print("## Near-twin clusters\n")
    print(f"- {len(lifecycles)} lifecycles fall into {len(clusters)} clusters (twins and one-edit chains joined)")
    biggest = max(clusters, key=len)
    lengths = sorted(len(lifecycles[i]) for i in biggest)
    print(f"- largest clusters: {', '.join(map(str, sizes[:5]))} lifecycles; {sum(s == 1 for s in sizes)} lifecycles stand alone")
    print(
        f"- the largest is mostly one-technique lifecycles, which are all one swap apart by definition (median {lengths[len(lengths) // 2]}, "
        f"{len({lifecycles[i] for i in biggest})} distinct sequences); it is bigger than a test set, so the "
        "near-grouped split always trains on it and draws the test set from the rest"
    )
    print(f"- {near_only} lifecycles have a one-edit neighbour but no exact twin, so the grouped split can put them on opposite sides\n")


def counters(lifecycles, clusters):
    splits = {
        "grouped (twins together)": lambda seed: lance.grouped_split(lifecycles, TEST_FRAC, seed),
        "near-grouped (one-edit chains together)": lambda seed: cluster_split(lifecycles, clusters, TEST_FRAC, seed),
    }
    print("## Counters with near-twins held out\n")
    print(f"Mean over {len(SEEDS)} splits (min to max), 25% of lifecycles held out.\n")
    print("| Split | Test lifecycles | (prefix, next) seen | Follower | Longest match |\n|---|---|---|---|---|")
    for name, split in splits.items():
        sizes, seen, acc = [], [], {k: [] for k in COUNTERS}
        for seed in SEEDS:
            tr, te = split(seed)
            train, test = [lifecycles[i] for i in tr], [lifecycles[i] for i in te]
            c = lance.coverage(train, test)
            sizes.append(len(te))
            seen.append(c["prefix seen"] / c["pairs"])
            for k, depth in COUNTERS.items():
                acc[k].append(mean(p == n for p, n in lance.top1(train, test, lance.backoff(depth))))
        print(
            f"| {name} | {min(sizes)} to {max(sizes)} | {_spread(seen)} | "
            f"{_spread(acc['follower'])} | {_spread(acc['longest match'])} |"
        )
    print()


def _run(lifecycles, seed, run, split_name, pred):
    path = OUT / f"seed{seed}" / run / pred
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    tr, te = SPLITS[split_name](lifecycles, TEST_FRAC, seed)
    train, test = [lifecycles[i] for i in tr], [lifecycles[i] for i in te]
    hits = np.array([lance.reply_id(r["prediction"]) == lance.reply_id(r["output"]) for r in rows], dtype=float)
    step_ids = [i for i in te for _ in lance.prefix_pairs(lifecycles[i])]
    others = {
        k: np.array([p == n for p, n in lance.top1(train, test, lance.backoff(d))], dtype=float)
        for k, d in COUNTERS.items()
    }
    return tr, step_ids, hits, others


def grouped_gemma(lifecycles, seed):
    got = _run(lifecycles, seed, "grouped", "grouped", "predictions.jsonl")
    if got is None:
        print("## Gemma on the grouped split: not run\n")
        return
    tr, step_ids, hits, others = got
    train_seqs = {lifecycles[i] for i in tr}
    near = {i: any(one_edit(lifecycles[i], s) for s in train_seqs) for i in set(step_ids)}
    flags = np.array([near[i] for i in step_ids])
    print(f"## Gemma on the grouped split, seed {seed}, by near-twin in training\n")
    print("| Test steps | n | Gemma | Follower | Longest match |\n|---|---|---|---|---|")
    for want, label in ((True, "lifecycle has a one-edit neighbour in training"), (False, "no near-twin in training")):
        sel = flags == want
        print(
            f"| {label} | {int(sel.sum())} | {hits[sel].mean():.1%} | "
            f"{others['follower'][sel].mean():.1%} | {others['longest match'][sel].mean():.1%} |"
        )
    print()


def bootstrap(lifecycles, clusters, seed):
    cluster_of = {i: n for n, c in enumerate(clusters) for i in c}
    print(f"## Clustered bootstrap, seed {seed}\n")
    seq_no = {s: n for n, s in enumerate(sorted(set(lifecycles.values())))}
    print(
        f"95% intervals from {REPS:,} resamples. Step-level resamples single steps, as the "
        "McNemar tests in stage 6e assume. Twin groups resamples lifecycles with identical "
        "sequences together. Near clusters resamples whole one-edit chains, the most "
        "cautious choice; differences use near clusters.\n"
    )
    print("| Run | Exact ID | Step-level | Twin groups | Near clusters | Gemma minus follower | Gemma minus longest match |\n|---|---|---|---|---|---|---|")
    split_rows = []
    for run, split_name, pred, label in RUNS:
        got = _run(lifecycles, seed, run, split_name, pred)
        if got is None:
            continue
        tr, step_ids, hits, others = got
        units = np.array([cluster_of[i] for i in step_ids])
        cells = []
        for k in COUNTERS:
            d = hits - others[k]
            cells.append(f"{d.mean():+.1%} ({_ci(cluster_ci(d, units))}, {_p(_boot_p(d, units))})")
        print(
            f"| {label} | {hits.mean():.1%} | {_ci(cluster_ci(hits, np.arange(len(hits))))} | "
            f"{_ci(cluster_ci(hits, [seq_no[lifecycles[i]] for i in step_ids]))} | "
            f"{_ci(cluster_ci(hits, units))} | " + " | ".join(cells) + " |"
        )
        if split_name == "random":
            seen = {lifecycles[i] for i in tr}
            twin = np.array([lifecycles[i] in seen for i in step_ids])
            split_rows.append((label, hits, units, twin))
    print("\nDifference cells: mean per-step difference, clustered 95% interval, two-sided bootstrap p.\n")
    if split_rows:
        print("Twin steps and other steps on the random split, near-cluster 95% intervals:\n")
        print("| Run | Twin steps | Other steps |\n|---|---|---|")
        for label, hits, units, twin in split_rows:
            cells = [f"{hits[twin == w].mean():.1%} ({_ci(cluster_ci(hits[twin == w], units[twin == w]))})" for w in (True, False)]
            print(f"| {label} | " + " | ".join(cells) + " |")
        print()


def main():
    lifecycles, _ = lance.load(DATA)
    clusters = near_clusters(lifecycles)
    print("# Stage 6g: near-twins and a clustered bootstrap\n")
    profile(lifecycles, clusters)
    counters(lifecycles, clusters)
    grouped_gemma(lifecycles, 0)
    bootstrap(lifecycles, clusters, 0)


if __name__ == "__main__":
    main()
