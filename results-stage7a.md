# Stage 7a: ARTEX (Mizan Chain) commands mapped to ATT&CK

Source: `Artex Logs/Tool Executions/tool_execution_commands.jsonl` (3,965 tool calls, gitignored under `data/mizan/`).
Mapper: `src/apt_next_step/mizan.py`, 38 regex rules to top-level technique IDs, each label keeps the rule that fired.

## Coverage

- Tool calls with text: 3,121; labeled 1,945 (62%).
- Calls that touch a lab host: 1,625; labeled 1,464 (90%). Most unlabeled calls read ARTEX's own loot on its server.
- Techniques: 38, 32 in LANCE's vocabulary. Outside it: T1528, T1580, T1609, T1613, T1649, T1651 (cloud, Kubernetes, certificates).
- Worker lifecycles (first-seen order per `tasks/13/iNNN` worker): 42, median length 12, range 1 to 25; 460 next-step pairs, 85 with a successor outside LANCE's vocabulary.

## Against the public write-up

The write-up (agenticir.si, part 2) names 38 top-level techniques with confirmed-success times; we name 38 from attempts. 29 overlap.
Write-up only: T1018, T1039, T1068, T1074, T1135, T1525, T1530, T1569, T1570. Ours only: T1007, T1016, T1049, T1070, T1083, T1134, T1140, T1187, T1528.
Our first-seen times usually lead the write-up by 10 to 60 minutes: rules fire on the first attempt or script write, the write-up dates the confirmed step.

## Counters fit on all 600 LANCE lifecycles, tested on Mizan

| View | Lifecycles | Pairs | Successors in LANCE vocab | Longest match | Follower |
|---|---|---|---|---|---|
| Attempts, per worker | 39 | 499 | 82% | 6.0% | 6.4% |
| Attempts, whole run | 1 | 38 | 84% | 0.0% | 0.0% |
| Confirmed steps (write-up) | 1 | 37 | 81% | 2.7% | 2.7% |

LANCE lifecycle patterns barely transfer to an agent intrusion (vs 41.7% / 30.5% on LANCE's own random split). Gemma adapters pending GPU (run 6e-3 holds it).
