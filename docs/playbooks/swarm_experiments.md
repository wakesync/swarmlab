# Replay the offline swarm experiments

From the repository root, run `.venv/bin/python -B -m pytest -p no:cacheprovider tests/test_swarm_experiments.py --durations=3`. For a report, use this Python example:

```python
from pathlib import Path
from swarmlab.cluster import experiments as ex

root = Path(".runs/showcase")
lift = ex.run_collaborative_lift_offline(ex.CollaborativeLiftConfig(), root)
relay = ex.run_evidence_relay_offline(ex.EvidenceRelayConfig(), root)
for report in (lift, relay):
    print(report.report_sha256, report.verdict)
    (root / (report.report_sha256 + ".json")).write_text(report.to_canonical_json())
```

Both tasks are scripted controls, not estimates of model performance. Budget and provider fields describe the plan only. No inference, VM, DNS or HTTP client is used. Compare SHA-256 over UTF-8 canonical JSON without a trailing newline. Board keys, lease tokens, timestamps and SQLite paths are ephemeral and excluded.

## Collaborative lift

Each round covers every seed from `shared_seed` through `shared_seed + agents_per_cohort - 1`. Separate databases keep the two shared arms independent. Even rounds propose a trap unless a signed coordinator failure rules it out. A ridge finding improves the next proposal. Only Fork & Compound can extend the previous round's best immutable workspace.

The verifier takes trusted synthetic outcomes, not unsigned agent self-reports. It orders by round then seed. Pass and repeated dead-end rates use all episodes as denominator; only verified results contribute to the numerator. Frontier advances strictly beat the running best starting at baseline, in the reported metric and the configured direction; the first winner keeps ties. Every row's parent must equal the expected value exactly, nulls included: the pre-round verified frontier for Fork & Compound (None until one exists), always None for Solo and Whisper Board. The runner picks parents with the same rule. Each workspace gains at most `1 + (seed % 3) + 4 * hint <= 7` per round, regardless of cohort size.

The runner and verifier take `n, d = baseline_metric.as_integer_ratio()` and require `abs(n) + 7 * rounds * d < 2**53`. This keeps every score `(n ± gain * d) / d` exactly representable in float64. The strict limit on baseline magnitude plus maximum gain is `2**53` for integers, `2**52` for halves and `2**51` for odd quarters. The rule applies to the stored float: `2**52 - 0.25` already rounds to an integer, while `0.1` has too large a binary denominator and is rejected. Use a binary fraction such as `0.125` instead.

Failed episodes must have a null metric. Lift averages direction-adjusted differences of per-seed best scores. Dead-end reductions subtract each shared rate from Solo's rate.

## Evidence relay

The default four manifests each supply one leg of a parcel route. Each shard contributes a local claim; every subsequent shard must also cite the entire route so far. Repeated local claims vary case. Four negative controls per shard exercise unsupported statements, unknown receipts, incorrect digests and fabricated excerpts. Set `total_agents`, `shard_count` and `agents_per_shard` together to resize.

Precision counts verified submissions including duplicates over all submissions. Recall counts unique discoveries against the expected local facts and route prefixes. Depth counts verified cross-shard transitions. The verifier requires the complete ordered challenge and a `RelayOracle`, which exposes its receipt log for checking against the seed-derived corpus. Public JSON preserves graph data, not the in-process provenance seal. Re-run to obtain a trusted export rather than reconstructing one from JSON.
