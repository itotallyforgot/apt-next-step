# apt-next-step

Given the technique an intruder just used, can a model trained on public
incidents name the next one? Stage 3 tests simple counting. Stage 4 tests
knowledge-graph embeddings against it. Stage 5 measures how much leakage lifts
the score.

**Result: mostly no.** When a whole incident is held out, 9.8% of its
technique-to-technique steps appear anywhere in the other incidents. Looking up
what followed the current technique does no better than always guessing the most
common next steps. Full tables are in [results.md](results.md).

| Held-out steps (exact techniques) | Share | What it means |
|---|---|---|
| Pair seen in training | 9.8% | Counting can look it up |
| New pair, both techniques known | 55.7% | Only a model that generalizes can help |
| A technique never seen in training | 34.5% | No model trained only on this data can use both ends of the step |

**Zoomed out to tactics, counting works.** Mapping each step to its ATT&CK or
ATLAS tactic (from the flow's own labels; steps without a clean tactic ID are
dropped), 87.6% of held-out tactic pairs appear in training. "Follower, then
most common" reaches MRR 0.444 against 0.155 for random order, beats plain
popularity by +0.049 (95% interval +0.011 to +0.087), and puts the next tactic
in its top three 51.7% of the time (random: 12.4%). Only about twenty tactics
exist, so this section reports Hits@3, not Hits@10.

**Stage 4: embeddings do worse.** TransE (hand-written and PyKEEN) and RotatE all
score below "always guess the most common next steps", at both exact and parent
level, and the 95% intervals exclude zero. On the 55.7% that embeddings are meant
to handle (new pairs of known techniques) they also lose: clearly at exact level,
and at parent level by 0.02 to 0.05 with intervals that reach zero. Picking the
best of six settings by held-out score still loses. The models do fit their
training steps (training MRR about 0.5 for TransE, 0.99 for RotatE), so this is a
failure to generalize, not a broken pipeline. Tables are in
[results-stage4.md](results-stage4.md).

| Exact techniques | MRR | MRR, new pairs |
|---|---|---|
| Most common next step | 0.114 | 0.123 |
| Hand TransE | 0.057 | 0.044 |
| PyKEEN TransE | 0.057 | 0.046 |
| PyKEEN RotatE | 0.063 | 0.034 |

**Stage 5: leakage, not modeling, makes the big numbers.** Scoring the same
held-out groups but counting over the whole corpus, held-out incident included,
lifts "follower, then most common" from MRR 0.113 to 0.589 and hand TransE from
0.057 to 0.308. Shuffling steps or distinct pairs into random folds, with no
incident's answers left in training, lifts MRR by at most 0.005; most scores
stay level or drop. The 0.589 matches the paper's headline only by coincidence; the paper
measures something else (all relations, about 1,285 candidates, a random triple
split, rule-made triples in its test set). Tables are in
[results-stage5.md](results-stage5.md).

| Exact techniques, MRR | Honest | Rule leak | Random step split | Random triple split |
|---|---|---|---|---|
| Most common next step | 0.114 | 0.127 | 0.119 | 0.115 |
| Follower, then most common | 0.113 | 0.589 | 0.101 | 0.052 |
| Hand TransE | 0.057 | 0.308 | 0.057 | 0.045 |

## Run it

Needs `uv`, `git`, and Bash.

```bash
bash scripts/fetch-attack-flow.sh   # pinned commit, about 10 MB
uv run python -m apt_next_step          # stage 3, under 2 seconds
uv run python -m apt_next_step.stage4   # stage 4, about 4 minutes; add --sweep for the upper bound
uv run python -m apt_next_step.stage5   # stage 5, about 1 minute
bash scripts/fetch-lance.sh            # LANCE lifecycle file, pinned commit, not committed here
uv run --group lance python -m apt_next_step.stage6   # stage 6, about 2 minutes
uv run pytest
```

## How it is scored

- **Data:** 40 incident files from MITRE's
  [Attack Flow](https://github.com/center-for-threat-informed-defense/attack-flow)
  corpus (Apache-2.0). The one attack tree is skipped because it is not an incident.
- **A step** is an arrow from one action to the next, passing through AND, OR, and
  condition nodes. Each distinct pair counts once per group.
- **Held out by group.** Files on the same incident, actor, or malware family are
  held out together, giving 33 groups. The two OpenClaw files contain identical steps.
- **Candidates** are the techniques seen in training. A target outside that list scores 0.
- **Ties** get the average score over random orderings.
- **Other correct next steps** from the held-out group are removed from the ranking.
- **Averages** weight every group equally.

## How the embeddings are trained (stage 4)

- **Graph per fold**, built from training groups only: `next` edges, plus
  `subtechnique_of` (from the ID) and `in_tactic` (from training labels). One run
  uses `next` edges alone.
- **Same training for every model:** margin ranking loss (margin 1), one corrupted
  triple per true triple, Adam at 0.01, full batch, 300 epochs, 32 dimensions
  (RotatE's 32 are complex, so 64 real numbers). Set before any held-out score was
  seen. Five seeds each.
- **Unseen source:** use its parent technique's embedding if there is one;
  otherwise fall back to popularity. Popularity also breaks exact ties.
- **Same scoring as stage 3:** same held-out groups, candidates, and tie handling.
- **Torch runs on one thread.** It is faster on tensors this small, and the
  hand-written TransE gave slightly different numbers at 16 threads.
- **PyKEEN's per-epoch garbage collection is skipped** during training. It was 96%
  of the run time and changes no numbers.
- **Hand-written TransE matches PyKEEN's** to within 0.002 MRR on every fold
  average.

## How the leakage regimes work (stage 5)

- **Honest:** hold out one incident group, train on the rest (stages 3 and 4).
- **Rule leak:** score the held-out group, but count and train on every group,
  the held-out one included. This is the limit of rules mined before a split: the
  answers themselves are in training.
- **Random step split:** shuffle incident steps into 5 folds, ignoring which
  incident each came from. Five shuffles.
- **Random triple split:** each distinct (src, dst) pair once, shuffled into 5
  folds, as knowledge-graph benchmarks usually split. A held-out pair is never in
  training, so a pure lookup cannot score. Five shuffles.
- Every scored step is credited to its own group, so each regime is compared with
  the honest one group by group, with the same bootstrap interval. Other correct
  answers are removed only from the same group. Hand TransE uses the stage 4
  settings and seeds.

## Stage 6: counting on the LANCE lifecycles

[LANCE](https://doi.org/10.1109/TMLCN.2026.3736372) (Lin et al., IEEE TMLCN 2026)
fine-tunes a small LLM to predict the next ATT&CK technique and reports 63.7 to
65.4% top-1 and 75 to 77% top-3, with no baseline. Its repository has no license,
so `scripts/fetch-lance.sh` downloads the lifecycle file at a pinned commit
instead of copying it here. The split file is not published, so stage 6 averages
20 seeded 75/25 lifecycle splits. Full numbers in `results-stage6.md`.

- **The file repeats itself.** 694 lifecycles hold only 483 distinct sequences;
  345 share theirs with another. In a random split, 31% of held-out pairs come
  from a lifecycle whose whole sequence is also in training.
- **Counting does not reach the paper.** The best counting baseline (longest
  matching history) scores 41.7% top-1 and 61.4% top-3 on random splits. The
  model's reported 64% is about 22 points higher.
- **Duplicates carry much of what counting gets.** Keep identical sequences on
  one side and the same baseline falls to 24.0% top-1 and 48.2% top-3. The paper
  does not say how its model does on such a split; that is the open question.
- **The scorer grades the description.** LANCE's code counts a prediction as
  correct when its sentence embedding is within cosine 0.90 of the label string.
  No two different labels are that close, but a label with the wrong technique
  ID and the right description passes in 147 of 148 cases.

### Stage 6d to 6f: retraining the model (GPU)

`gpu/` retrains a LANCE-style Gemma 3-4B prediction adapter on seed 0 of the
random and grouped splits. It is a separate uv project because it needs CUDA
torch. Defaults follow the paper (NF4 base, rank-32 LoRA on all projections,
lr 2e-4, effective batch 4, 10 epochs, and the paper's example prompt with its
one-line formatting rule). Flags reproduce the released scripts instead:
`--rank 16 --epochs 25 --batch 1 --accum 1` for training, `--bf16` for
inference, and `--bare-prompt` on both for their user turn (technique list
alone). Both setups mask the prompt, so loss is on the answer only.

- **6d:** 41.4% top-1 on the random split, 24.0% with twins kept together,
  within half a point of the longest-match counter on both. Full numbers in
  `results-stage6d.md`.
- **6e:** bf16 inference (41.9%), a pair-level split (43.8%) and the released
  script settings (42.3%) leave the gap to the paper's 63.7% open. On steps
  whose whole lifecycle is in training the model gets about 85%; on the rest,
  about 25%. `results-stage6e.md`.
- **6f:** the released settings with the bare prompt: 43.1%, under a point
  over the rule prompt (p=0.10). The prompt doesn't explain the gap either.
- **Seed sweep:** 63.7% at the 6e rates needs about 64% of test steps to come
  from lifecycles training has seen. Across 1,000 random splits of all 694
  lifecycles, and 1,000 of a random 600 at 450/150, none exceeds 45%.
  `results-sweep.md`, CPU, seconds.
- **6g:** chaining lifecycles one technique apart into families and holding
  each family out moves the counters by under a point (that split never tests
  the largest family, 217 mostly one-technique lifecycles, so its test set
  differs too). Gemma's grouped run scores 24.3% on lifecycles without a close
  neighbour in training, the same as overall, and 20.0% on the 75 steps with
  one. Resampling whole families instead of steps widens the random-split
  interval to 36 to 48% for 6d (37 to 49% for 6f), and the follower's 2.4-point edge on the grouped split holds
  (p=0.025). `results-stage6g.md`, CPU, about 15 seconds.

Gemma 3 is gated: accept its license on Hugging Face and run `hf auth login`
first. From the repository root, about 2 hours per paper-settings split and
about 5 hours per released-settings split on an RTX 4080 SUPER (16 GB):

```bash
bash gpu/run-6d.sh 0       # build, train and predict both splits, write results-stage6d.md
bash gpu/run-6e.sh         # bf16 inference, pair-level split, released settings
bash gpu/run-6f.sh         # released settings with the bare prompt
uv run python -m apt_next_step.stage6e > results-stage6e.md   # twin split, McNemar tests
uv run python -m apt_next_step.sweep > results-sweep.md       # no GPU needed
uv run python -m apt_next_step.stage6g > results-stage6g.md   # near-twins, clustered bootstrap
```

### Stage 7: ARTEX (Mizan Chain)

Unit 42 researcher Renzon Cruz's Mizan Chain dataset logs an ARTEX agent's intrusion of a
15-machine lab. It is gated on Hugging Face (CC BY-NC 4.0); download it to
`data/mizan/` yourself. Nothing from it is committed.

- **7a:** 38 regex rules map ARTEX's tool calls to parent technique IDs and write
  one first-seen lifecycle per worker. `results-stage7a.md`.
- **7b:** the 6d/6e/6f adapters on those 42 worker lifecycles (502 pairs). Every
  retrain scores 4.6 to 5.6%, below the follower counter fit on the same training
  side (6.8 to 7.4%; step-level McNemar p 0.003 to 0.08, 42 workers). The models over-predict the end
  of a lifecycle (84 to 128 nulls against 42). `results-stage7b.md`.

```bash
uv run python -m apt_next_step.mizan                       # 7a mapping
uv run python -m apt_next_step.stage7b build               # LANCE-format pairs
bash gpu/run-7b.sh                                         # about 12 minutes
uv run python -m apt_next_step.stage7b score > results-stage7b.md
```

## Data problems handled

- Newer files store the technique only in a `ttp` field. Reading just
  `technique_id` silently loses six files.
- Eleven technique IDs in the corpus have since been retired by ATT&CK. They are
  mapped to their replacements using MITRE's redirects
  (`scripts/build-retired-ids.py`).
- Actions with no technique ID are dropped, along with the steps on either side.

## Limits

- Arrows are an analyst's reading of an incident, not a timestamped log.
- 33 groups is small, and scores vary widely between them.
- The corpus favors well-documented incidents, and two files are emulation plans.
- These scores are not comparable to published knowledge-graph results, which use
  different splits and score other relation types too.
- Stage 4 tried two models, one loss, and one negative sampler. Hard negatives and
  mined rules are stage 5.
- Tactic labels are the flow author's choice for that step; ATT&CK maps many
  techniques to more than one tactic. Distinct technique pairs that share a tactic
  pair collapse into one step per group, and one group has no clean tactic labels.
