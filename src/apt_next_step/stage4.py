"""Stage 4: do knowledge-graph embeddings beat counting on whole held-out incidents?

Settings were fixed before any held-out score was seen. The --sweep section then
picks the best of several settings by held-out score, which flatters the model:
treat it as an upper bound, not a result.
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from statistics import mean, stdev

import torch

from apt_next_step import predict
from apt_next_step.__main__ import CORPUS
from apt_next_step.embed import embedding_predictor
from apt_next_step.evaluate import (
    by_group,
    evaluate,
    paired_gain,
    tie_aware,
    to_parents,
)
from apt_next_step.parse import load_corpus

SETTINGS = {"dim": 32, "epochs": 300, "margin": 1.0, "lr": 0.01}
SEEDS = range(5)
NEW = "new pair, both known"
MODELS = {  # name: (fit, use taxonomy)
    "Hand TransE, next steps only": ("hand", False),
    "Hand TransE": ("hand", True),
    "PyKEEN TransE": ("TransE", True),
    "PyKEEN RotatE": ("RotatE", True),
}
COUNTS = {"Most common next step": predict.popular, "Follower, then most common": predict.follower_then_popular}
SWEEP = [{"dim": d, "epochs": e, "margin": 1.0, "lr": 0.01} for d, e in product((16, 64, 128), (100, 1000))]


def groups_at(level):
    groups = by_group(load_corpus(CORPUS))
    return to_parents(groups) if level == "parent" else groups


def _fit(kind, settings):
    if kind == "hand":
        from apt_next_step.transe import fit_transe

        return lambda triples, seed: fit_transe(triples, seed, **settings)
    from apt_next_step.library import fit_library

    library = fit_library(kind)
    return lambda triples, seed: library(triples, seed, **settings)


def _once(predictor):
    """Fit once per fold, so scoring the subset does not retrain."""
    fitted = {}

    def once(train):
        key = tuple(train)
        if key not in fitted:
            fitted[key] = predictor(train)
        return fitted[key]

    return once


def run(job):
    """One model, one seed, one level: per-group scores on all steps and on new pairs."""
    level, kind, taxonomy, seed, settings = job
    torch.set_num_threads(1)  # faster on tensors this small, and reproducible
    groups = groups_at(level)
    predictor = _once(embedding_predictor(_fit(kind, settings), taxonomy=taxonomy, seed=seed))
    return evaluate(groups, predictor), evaluate(groups, predictor, subset=NEW)


def _average(runs):
    """Average each group's (MRR, Hits@10) over seeds."""
    return {g: tuple(mean(r[g][i] for r in runs) for i in (0, 1)) for g in runs[0]}


def _overall(result, i=0):
    return mean(r[i] for r in result.values())


def _spread(runs, i=0):
    values = [_overall(r, i) for r in runs]
    return f"{mean(values):.3f} ± {stdev(values):.3f}" if len(values) > 1 else f"{values[0]:.3f}"


def _gain(a, b):
    gain, low, high = paired_gain(a, b)
    return f"{gain:+.3f} ({low:+.3f} to {high:+.3f})"


def section(level, pool):
    groups = groups_at(level)
    counts = {n: (evaluate(groups, p), evaluate(groups, p, subset=NEW)) for n, p in COUNTS.items()}
    bar = max(counts, key=lambda n: _overall(counts[n][0]))
    bar_new = max(counts, key=lambda n: _overall(counts[n][1]))
    jobs = {n: [(level, kind, tax, s, SETTINGS) for s in SEEDS] for n, (kind, tax) in MODELS.items()}
    runs = {n: list(pool.map(run, js)) for n, js in jobs.items()}

    print(f"\n## {level.capitalize()} techniques\n")
    print(f"Bar on all steps: {bar}. Bar on new pairs: {bar_new}. Gains are MRR against")
    print("the bar for that column, averaged over seeds, with a 95% interval from resampling")
    print("held-out groups. ± is the spread across seeds.\n")
    print("| Model | MRR | Hits@10 | MRR, new pairs | Gain | Gain, new pairs |\n|---|---|---|---|---|---|")
    for name, (full, new) in counts.items():
        mark = {(True, True): " (bar, both)", (True, False): " (bar)", (False, True): " (bar, new pairs)"}.get(
            (name == bar, name == bar_new), ""
        )
        print(f"| {name}{mark} | {_overall(full):.3f} | {_overall(full, 1):.3f} | {_overall(new):.3f} | | |")
    for name, rs in runs.items():
        full, new = [r[0] for r in rs], [r[1] for r in rs]
        print(
            f"| {name} | {_spread(full)} | {_spread(full, 1)} | {_spread(new)} "
            f"| {_gain(_average(full), counts[bar][0])} | {_gain(_average(new), counts[bar_new][1])} |"
        )
    hand, lib = (_average([r[0] for r in runs[n]]) for n in ("Hand TransE", "PyKEEN TransE"))
    print(f"\nHand TransE minus PyKEEN TransE, MRR: {_gain(hand, lib)}")
    return counts[bar][0], counts[bar_new][1]


def sweep(pool, bar):
    print("\n## Upper bound: settings picked by held-out score (exact techniques)\n")
    print("| dim | epochs | MRR | MRR, new pairs |\n|---|---|---|---|")
    best = None
    for settings in SWEEP:
        rs = list(pool.map(run, [("exact", "hand", True, s, settings) for s in range(3)]))
        full, new = _average([r[0] for r in rs]), _average([r[1] for r in rs])
        print(f"| {settings['dim']} | {settings['epochs']} | {_overall(full):.3f} | {_overall(new):.3f} |")
        if best is None or _overall(full) > _overall(best[0]):
            best = (full, new, settings)
    full, new, settings = best
    print(f"\nBest (dim {settings['dim']}, {settings['epochs']} epochs) vs bar: MRR {_gain(full, bar[0])},")
    print(f"new pairs {_gain(new, bar[1])}. Picking the best by test score biases this upward.")


def fit_check(level):
    """MRR on the training steps themselves, all groups in: shows the models learn."""
    groups = groups_at(level)
    train = [t for ts in groups.values() for t in ts]
    vocabulary = {t.src for t in train} | {t.dst for t in train}
    rows = []
    for name, (kind, taxonomy) in MODELS.items():
        torch.set_num_threads(1)
        score = embedding_predictor(_fit(kind, SETTINGS), taxonomy=taxonomy, seed=0)(train)
        points = []
        for t in train:
            also_right = {o.dst for o in train if o.src == t.src and o.dst != t.dst}
            rate = score(t.src, t.src_tactic)
            points.append(tie_aware({c: rate(c) for c in vocabulary - also_right}, t.dst)[0])
        rows.append(f"{name} {mean(points):.3f}")
    print(f"\nFit check, MRR on training steps ({level}, seed 0): " + "; ".join(rows) + ".")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    print(f"# Stage 4 results\n\nHand-written TransE and PyKEEN TransE/RotatE, settings {SETTINGS},")
    print(f"seeds {list(SEEDS)}, same held-out groups and scoring as stage 3.")
    with ProcessPoolExecutor(8) as pool:
        bar = section("exact", pool)
        section("parent", pool)
        fit_check("exact")
        if "--sweep" in sys.argv:
            sweep(pool, bar)


if __name__ == "__main__":
    main()
