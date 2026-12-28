"""Stage 7b: the retrained LANCE Gemma adapters on ARTEX (Mizan Chain) worker lifecycles.

Stage 7a mapped ARTEX's tool calls to techniques and wrote one first-seen lifecycle
per worker to data/mizan/derived/lifecycles.csv. This stage turns those into
LANCE-format prediction pairs, runs the 6d/6e/6f adapters on them (GPU, see
gpu/run-7b.sh), and scores Gemma against the counters on the same pairs. Each
counter is fit twice: on all 694 LANCE lifecycles, as in 7a, and on the training
side of the split its adapter learned from.

Techniques LANCE never saw keep their bare ID as the label; nothing can predict
them, so the table also reports the steps whose answer is in LANCE's vocabulary.

    uv run python -m apt_next_step.stage7b build
    bash gpu/run-7b.sh
    uv run python -m apt_next_step.stage7b score > results-stage7b.md
"""

import argparse
import csv
import json
from statistics import mean

from apt_next_step import lance, mizan
from apt_next_step.stage6 import DATA, SPLITS, TEST_FRAC
from apt_next_step.stage6e import mcnemar

OUT = mizan.OUT / "7b"
ADAPTERS = DATA.parent / "6d" / "seed0"
# adapter run, split it learned from, label (prompt and precision live in run-7b.sh)
RUNS = [
    ("random", "random", "6d random split, paper settings, rule prompt, 4-bit"),
    ("random-code", "random", "6e-3 random split, released settings, rule prompt, bf16"),
    ("random-bare", "random", "6f random split, released settings, bare prompt, bf16"),
    ("grouped", "grouped", "6d twins kept together, paper settings, rule prompt, 4-bit"),
]


def worker_lifecycles(path=mizan.OUT / "lifecycles.csv"):
    """One lifecycle per ARTEX worker, in file order; the whole-run and unknown rows dropped."""
    out = {}
    with open(path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["ID"] not in ("all", "unknown"):
                out.setdefault(row["ID"], []).append(row["Technique"])
    return {k: tuple(v) for k, v in out.items()}


def labels_for(seqs, lance_labels):
    """LANCE's label text where it has one, else the bare technique ID."""
    return {t: lance_labels.get(t, t) for s in seqs for t in s}


def records(seqs, lance_labels):
    return lance.chat_records(list(seqs.values()), labels_for(seqs.values(), lance_labels))


def hits(rows):
    return [lance.reply_id(r["prediction"]) == lance.reply_id(r["output"]) for r in rows]


def scored_hits(rows, gold):
    """hits(), after checking the predictions answer exactly these gold pairs, in order."""
    if [lance.reply_id(r["output"]) for r in rows] != gold:
        raise ValueError("predictions are for other pairs: rerun stage7b build and gpu/run-7b.sh")
    return hits(rows)


def _read(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build():
    seqs = worker_lifecycles()
    _, lance_labels = lance.load(DATA)
    rows = records(seqs, lance_labels)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "test.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    print(f"{len(seqs)} worker lifecycles, {len(rows)} pairs -> {OUT / 'test.jsonl'}")


def _rate(values, mask):
    sel = [v for v, m in zip(values, mask, strict=True) if m]
    return f"{mean(sel):.1%}" if sel else "n/a"


def score():
    seqs = worker_lifecycles()
    test = list(seqs.values())
    lifecycles, _ = lance.load(DATA)
    vocab = {t for s in lifecycles.values() for t in s} | {None}
    gold = [n for _, n in lance._all_pairs(test)]
    known = [n in vocab for n in gold]
    print("# Stage 7b: retrained LANCE Gemma on ARTEX worker lifecycles\n")
    print(
        f"{len(test)} ARTEX worker lifecycles (stage 7a mapping), {len(gold)} next-step pairs, "
        f"{sum(known)} ({mean(known):.0%}) with an answer in LANCE's vocabulary. Exact technique ID, top-1.\n"
    )

    def counters(train):
        return {
            name: [p == n for p, n in lance.top1(train, test, lance.backoff(depth))]
            for name, depth in (("longest match", 50), ("follower", 1))
        }

    print("| Predictor | Fit on | All pairs | Answer in LANCE vocab | vs follower (same fit) |")
    print("|---|---|---|---|---|")
    for name, h in counters(list(lifecycles.values())).items():
        print(f"| {name} | all 694 LANCE lifecycles | {mean(h):.1%} | {_rate(h, known)} | |")
    for run, split_name, label in RUNS:
        path = OUT / f"predictions-{run}.jsonl"
        if not path.exists():
            print(f"| Gemma, {label} | | not run | | |")
            continue
        g = scored_hits(_read(path), gold)
        tr, _ = SPLITS[split_name](lifecycles, TEST_FRAC, 0)
        c = counters([lifecycles[i] for i in tr])
        a, b, p = mcnemar(g, c["follower"])
        print(
            f"| Gemma, {label} | {split_name} split training side | {mean(g):.1%} | {_rate(g, known)} | "
            f"{a} vs {b}, p={p:.2g} |"
        )
        for name, h in c.items():
            print(f"| {name} | {split_name} split training side | {mean(h):.1%} | {_rate(h, known)} | |")
    print(
        "\nLast column: steps only Gemma got vs steps only the follower got (fit on the same "
        "training side), exact McNemar p. Step-level: the 502 steps come from 42 workers, so "
        "these p-values run narrow.\n"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["build", "score"])
    args = ap.parse_args()
    build() if args.command == "build" else score()


if __name__ == "__main__":
    main()
