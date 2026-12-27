"""Stage 6: counting baselines on the LANCE lifecycle file (Lin et al., IEEE TMLCN 2026).

LANCE reports 63.7 to 65.4% top-1 and 75 to 77% top-3 for next-technique prediction
on a 450/150 lifecycle split, with no baseline. Its split file is not published, so
this averages 20 seeded splits of the released file, 25% of lifecycles held out:

- Random: lifecycles shuffled, as a plain 450/150 split would be.
- Grouped: lifecycles with an identical sequence kept on the same side.

6c checks the scorer in LANCE's code, which counts a prediction as correct when the
all-MiniLM-L6-v2 cosine between predicted and true label strings is at least 0.90.

Run scripts/fetch-lance.sh first.
"""

import sys
from collections import Counter
from itertools import pairwise
from pathlib import Path
from statistics import mean

from apt_next_step import lance

DATA = Path("data/lance/lifecycles.csv")
SEEDS = range(20)
TEST_FRAC = 0.25
SPLITS = {"random": lance.random_split, "grouped": lance.grouped_split}
PREDICTORS = {
    "most common next": lance.backoff(0),
    "follower of last technique": lance.backoff(1),
    "longest matching history": lance.backoff(50),
    "next higher technique ID": lance.higher_id,
}
NULL = "null"


def _sides(lifecycles, split, seed):
    train, test = split(lifecycles, TEST_FRAC, seed)
    return [lifecycles[i] for i in train], [lifecycles[i] for i in test]


def _spread(values):
    return f"{mean(values):.1%} ({min(values):.1%} to {max(values):.1%})"


def profile(lifecycles):
    seqs = Counter(lifecycles.values())
    lengths = [len(s) for s in lifecycles.values()]
    steps = [p for s in lifecycles.values() for p in pairwise(s)]
    print("## The file\n")
    print(
        f"- {len(lifecycles)} lifecycles, {sum(lengths)} techniques, {len({t for s in seqs for t in s})} distinct"
    )
    print(
        f"- {len(seqs)} distinct sequences; {sum(c for c in seqs.values() if c > 1)} lifecycles share theirs with another"
    )
    print(
        f"- {sum(lengths)} prefix-to-next pairs, {len(lifecycles)} of them ending in null"
    )
    print(f"- {len(steps)} technique-to-technique steps, {len(set(steps))} distinct")
    rising = sum(lance._number(b) > lance._number(a) for a, b in steps)
    print(f"- the technique ID rises in {rising / len(steps):.1%} of steps\n")


def stage_6a(lifecycles):
    print("## 6a: what the test set has already been shown\n")
    print("Share of held-out pairs, mean over 20 splits (min to max).\n")
    print(
        "| Split | Test pairs | (last, next) seen | (prefix, next) seen | Whole sequence seen |\n|---|---|---|---|---|"
    )
    for name, split in SPLITS.items():
        rows = [lance.coverage(*_sides(lifecycles, split, s)) for s in SEEDS]
        cells = [
            _spread([r[key] / r["pairs"] for r in rows])
            for key in ("pair seen", "prefix seen", "sequence seen")
        ]
        print(
            f"| {name} | {mean(r['pairs'] for r in rows):.0f} | "
            + " | ".join(cells)
            + " |"
        )
    print()


def stage_6b(lifecycles):
    print("## 6b: counting baselines, exact match\n")
    print(
        "LANCE reports top-1 63.7 to 65.4% and top-3 75.3 to 77.1%. Mean over 20 splits (min to max).\n"
    )
    print("| Predictor | Split | Top-1 | Top-3 |\n|---|---|---|---|")
    for pname, predictor in PREDICTORS.items():
        for sname, split in SPLITS.items():
            sides = [_sides(lifecycles, split, s) for s in SEEDS]
            t1 = [lance.accuracy(tr, te, predictor, k=1) for tr, te in sides]
            t3 = [lance.accuracy(tr, te, predictor, k=3) for tr, te in sides]
            print(f"| {pname} | {sname} | {_spread(t1)} | {_spread(t3)} |")
    print()


def stage_6c(lifecycles, labels):
    from sentence_transformers import SentenceTransformer

    names = [*labels.values(), NULL]
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    vectors = dict(
        zip(names, model.encode(names, convert_to_numpy=True, show_progress_bar=False))
    )
    close = lance.near_duplicates(vectors, 0.90)
    total = len(names) * (len(names) - 1) // 2
    print("## 6c: how lenient is LANCE's scorer?\n")
    print(
        f"{len(names)} label strings ({len(labels)} techniques plus `{NULL}`), {total} pairs of different labels."
    )
    print(
        f"{len(close)} pairs reach cosine 0.90, so a prediction of one would be scored correct for the other.\n"
    )
    if close:
        print("| Label | Label | Cosine |\n|---|---|---|")
        for a, b, sim in sorted(close, key=lambda x: -x[2]):
            print(f"| {a} | {b} | {sim:.3f} |")
        print()
    ids = sorted(labels)
    swapped = [
        lance.swap_id(labels[t], ids[(i + 1) % len(ids)]) for i, t in enumerate(ids)
    ]
    swapped_vectors = dict(
        zip(
            swapped,
            model.encode(swapped, convert_to_numpy=True, show_progress_bar=False),
        )
    )
    both = {**vectors, **swapped_vectors}
    passed = sum(
        lance.cosine_hit(both, s, labels[t], 0.90) for s, t in zip(swapped, ids)
    )
    print(
        "The scorer reads the description far more than the ID. Give each label the next"
    )
    print(
        f"technique's ID but keep its own description, and {passed} of {len(ids)} still score as correct.\n"
    )
    bare = model.encode(ids, convert_to_numpy=True, show_progress_bar=False)
    id_only = mean(
        float(v @ vectors[labels[t]])
        / float((v @ v) ** 0.5 * (vectors[labels[t]] @ vectors[labels[t]]) ** 0.5)
        for v, t in zip(bare, ids, strict=True)
    )
    print(
        f"Keep the ID and drop the description, and the mean cosine to the full label is {id_only:.2f}.\n"
    )
    label = {**labels, None: NULL}
    print(
        "Top-1 for the best counting baseline, scored both ways (mean over 20 splits):\n"
    )
    print("| Split | Exact match | Cosine >= 0.90 |\n|---|---|---|")
    for sname, split in SPLITS.items():
        exact, loose = [], []
        for s in SEEDS:
            pairs = lance.top1(*_sides(lifecycles, split, s), lance.backoff(50))
            exact.append(mean(p == t for p, t in pairs))
            loose.append(
                mean(
                    lance.cosine_hit(vectors, label[p], label[t], 0.90)
                    for p, t in pairs
                )
            )
        print(f"| {sname} | {mean(exact):.1%} | {mean(loose):.1%} |")
    print()


def main():
    lifecycles, labels = lance.load(sys.argv[1] if len(sys.argv) > 1 else DATA)
    print("# Stage 6 results: counting on the LANCE lifecycles\n")
    profile(lifecycles)
    stage_6a(lifecycles)
    stage_6b(lifecycles)
    stage_6c(lifecycles, labels)


if __name__ == "__main__":
    main()
