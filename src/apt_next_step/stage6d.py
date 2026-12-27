"""Stage 6d: retrain LANCE's prediction adapter on a random and a grouped split.

`build` writes chat-format train/test files for one seed of each split, the same
splits stage 6 counts on. Training and generation run in `gpu/` (CUDA torch).
`score` reads the predictions back and puts exact match, LANCE's cosine rule and
the counting baselines for that same split side by side.

    uv run python -m apt_next_step.stage6d build [--seed 0]
    uv run --group lance python -m apt_next_step.stage6d score [--seed 0]
"""

import argparse
import json
import random
from statistics import mean

from apt_next_step import lance
from apt_next_step.stage6 import DATA, SPLITS, TEST_FRAC

OUT = DATA.parent / "6d"


def _write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def _read(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build(seed):
    lifecycles, labels = lance.load(DATA)
    for name, split in SPLITS.items():
        train, test = split(lifecycles, TEST_FRAC, seed)
        for side, ids in (("train", train), ("test", test)):
            rows = lance.chat_records([lifecycles[i] for i in ids], labels)
            _write(OUT / f"seed{seed}" / name / f"{side}.jsonl", rows)
            print(f"{name:8} {side:5} {len(ids):4} lifecycles {len(rows):5} pairs")


def build_pairs(seed):
    """A pair-level split: shuffle prefix-to-next pairs, not lifecycles.

    Not what the paper describes (450/150 lifecycles), but their split file is
    unpublished and this is the leak that could reach their number: a test prefix
    often has a longer prefix of the same lifecycle, answer included, in training.
    """
    lifecycles, labels = lance.load(DATA)
    rows = lance.chat_records(list(lifecycles.values()), labels)
    random.Random(seed).shuffle(rows)
    cut = round(len(rows) * TEST_FRAC)
    for side, part in (("train", rows[cut:]), ("test", rows[:cut])):
        _write(OUT / f"seed{seed}" / "pairs" / f"{side}.jsonl", part)
        print(f"pairs    {side:5} {len(part):5} pairs")


def score(seed):
    from sentence_transformers import SentenceTransformer

    lifecycles, _ = lance.load(DATA)
    encoder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    print(f"Seed {seed}. Top-1 on held-out pairs.\n")
    print("| Split | Gemma, exact ID | Gemma, cosine 0.90 | Longest match | Follower |")
    print("|---|---|---|---|---|")
    for name, split in SPLITS.items():
        path = OUT / f"seed{seed}" / name / "predictions.jsonl"
        if not path.exists():
            print(f"| {name} | missing {path.name} | | | |")
            continue
        rows = _read(path)
        exact = mean(
            lance.reply_id(r["prediction"]) == lance.reply_id(r["output"]) for r in rows
        )
        pred = encoder.encode([r["prediction"].strip() for r in rows])
        gold = encoder.encode([r["output"].strip() for r in rows])
        cosine = mean(
            float(a @ b) / float((a @ a) ** 0.5 * (b @ b) ** 0.5) >= 0.90
            for a, b in zip(pred, gold, strict=True)
        )
        train, test = split(lifecycles, TEST_FRAC, seed)
        sides = [lifecycles[i] for i in train], [lifecycles[i] for i in test]
        longest = lance.accuracy(*sides, lance.backoff(50))
        follower = lance.accuracy(*sides, lance.backoff(1))
        print(
            f"| {name} | {exact:.1%} | {cosine:.1%} | {longest:.1%} | {follower:.1%} |"
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["build", "build-pairs", "score"])
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    {"build": build, "build-pairs": build_pairs, "score": score}[args.step](args.seed)


if __name__ == "__main__":
    main()
