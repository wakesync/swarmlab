# V3-E-01 v2: solo against swarm, 24 turns

**The swarm showed no benefit.** Solo agents produced 2 verified passes in 12 episodes. The swarm submitted nothing in 12 episodes. This is an unsigned report.

The run started on 2026-12-31 at 22:20 UTC and ended on 2027-01-01 at 01:00 UTC.

## Results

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

## Setup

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

## Cost and cleanup

Paid API calls cost $0.412047, with another $0.011979 held for calls with an unclear bill. Calls through subscriptions are not in this figure. All five nodes were free of leftover guests afterwards.

## Limits

- 12 episodes per arm is too small to claim that solo is better.
- The arms ran one after the other, solo first.
- 7 of 24 episodes ended in a model error, so the run also measured the reliability of the model endpoints.
- Earlier runs on the same day had 8 and 24 turns and other settings. They are not pooled with this one.
