# V3-E-01: solo against swarm, three runs

**No run showed a reliable benefit from the swarm.** Three runs finished on 2026-12-31 (New York time). All are listed here:

| Run | Turns | Episodes per arm | Solo passes | Swarm passes | Evidence tier of the passes |
| --- | ---: | ---: | ---: | ---: | --- |
| [Pilot](#pilot-8-turns) | 8 | 12 | 0 | 1 | `LIMITED` |
| [v1](#v1-24-turns) | 24 | 12 | 4 | 0 | `LIMITED` |
| [v2](#v2-24-turns) | 24 | 12 | 2 | 0 | `VERIFIED_ORACLE` |

The settings differ, so the counts must not be added up. This is an unsigned report.

## v2, 24 turns

Solo agents produced 2 verified passes in 12 episodes. The swarm submitted nothing in 12 episodes.

The run started on 2026-12-31 at 22:20 UTC and ended on 2027-01-01 at 01:00 UTC.

### Results

| | Solo | Swarm |
| --- | ---: | ---: |
| Episodes | 12 | 12 |
| Submitted patches | 2 | 0 |
| Verified passes | 2 | 0 |
| Promoted to the frontier | 2 | 0 |
| Ended at the turn limit | 4 | 7 |
| Rejected by the screen | 3 | 1 |
| Model errors | 3 | 4 |
| Best verified time (s) | 2.056244 | None. The baseline stayed at 2.094906 |

The best solo patch was 1.85% faster than the baseline. That is far behind the 0.939757 s of the separate [FP2 climb](fp2-witness-6wave-climb.md), whose patches were not given to these agents as a starting point.

### Setup

- Problem `fp2-verifier-indexer-cpu`, FlashProve base `12e02cc2c09834385fe202cb0fd27a4ec8ac4adf`.
- Worker commit `2654dcdfef690528fd9fd649e516cb24732ae091` on node-01, node-02, node-04, node-05 and node-06. node-03 was excluded.
- Both arms used the same six models, 24 turns, 4 concurrent episodes and one Witness on node-01.
- Solo episodes shared no code. Swarm episodes could hand code over, and stale patches could be rebased. No patch was rebased in either arm.
- The baseline is the median of three runs on node-01: 2.097350, 2.092627 and 2.094906 s. Two hostile controls, `merkle` and `pow`, were detected before the start.

Main settings of each arm, without hosts, keys and prices:

```bash
python3 -m swarmlab.cluster.fleet_runner --episodes 12 --concurrency 4 --max-turns 24 \
  --max-budget-usd 7.0 --async-witness --evidence-floor verified_oracle --handoff none
# Swarm arm: --handoff code --stale-patch-policy rebase
```

### Cost and cleanup

Paid API calls cost $0.412047, with another $0.011979 held for calls with an unclear bill. Calls through subscriptions are not in this figure. All five nodes were free of leftover guests afterwards.

## Earlier runs

Both used the same problem, base commit and six models as v2, on worker commit `178fbfa0ae75ef300ad83e58e36027c718317817`. They had no Surface C hostile controls, so a pass could reach only `LIMITED`. The frontier required `VERIFIED_ORACLE`, so nothing was promoted. Neither run measured its own baseline, so their times show no speedup.

### Pilot, 8 turns

From 14:49 to 16:07 UTC on six nodes, with 3 concurrent episodes.

| | Solo | Swarm |
| --- | ---: | ---: |
| Episodes | 12 | 12 |
| Submitted patches | 0 | 1 |
| Verified passes | 0 | 1 |
| Promoted to the frontier | 0 | 0 |
| Ended at the turn limit | 12 | 11 |
| Model errors | 0 | 0 |
| Time of the pass (s) | None | 2.079978 |

This is the only swarm pass in the three runs. Almost every episode ran out of turns, so the next runs allowed 24. Paid API calls cost $0.069763, including test calls. The check at the end found one jailer process on node-03. A separate FP2 verification used that node until 16:14 UTC, so the process may belong to it. The other five nodes were clean.

### v1, 24 turns

From 16:09 to 18:26 UTC on the same five nodes as v2, with 4 concurrent episodes.

| | Solo | Swarm |
| --- | ---: | ---: |
| Episodes | 12 | 12 |
| Submitted patches | 4 | 0 |
| Verified passes | 4 | 0 |
| Promoted to the frontier | 0 | 0 |
| Ended at the turn limit | 7 | 7 |
| Model errors | 1 | 5 |
| Times of the passes (s) | 1.827956, 2.091052, 2.107470, 2.108370 | None |

Two of the four solo patches were identical. Paid API calls cost $0.423757, with another $0.022786 held for calls with an unclear bill. All five nodes were free of leftover guests afterwards.

## Limits

- 12 episodes per arm is too small to claim that solo is better.
- The arms ran one after the other, solo first, in all three runs.
- No swarm used a shared board or received notes from other agents. The runs tested code handoff, not full collaboration.
- In v2, 7 of 24 episodes ended in a model error, so the run also measured the reliability of the model endpoints.
