# Matched fleet bake-offs

`uv run swarmlab-bakeoff experiment.yaml --root .runs/trial --dry-run` prints run IDs, arms, packs, rotation seeds and per-pool caps without raw command arguments. Planning is the default and does not open packs, create directories or start workers. YAML and JSON use the same schema:

```yaml
budget_per_arm_equiv_usd: 160
pools_per_arm: 8
seeds: [21, 22, 23, 24, 25, 26, 27, 28]
holdout_packs: [reserved]
packs:
  - name: latency
    problem: inputs/latency.json
    baseline: 100
    noise_floor_ratio: 0.01
    min_witness_replicates: 3
    evidence_floor: verified_oracle
  - {name: throughput, problem: inputs/throughput.json, baseline: 50, direction: maximize}
extra_args: [--worker, 'http://localhost:9001', --worker, 'http://localhost:9002',
             --price, 'alpha=3,10', --price, 'beta-high=4,12', --price, 'alpha-high=4,12']
arms:
  - {name: control, model: alpha, K: 6, max_turns: 32}
  - name: mixed
    mix: {'alpha-{effort}': 2, 'beta-{effort}': 1}
    reasoning_effort: high
    harness_profile: v1
    K: 6
    max_turns: 32
    board: true
    handoff: code+notes
    extra_args: [--max-tokens, '4096']
```

Use trusted operator specs. Paths are relative to the working directory. Supply real worker, mirror, router and pricing options via `extra_args`; use environment variable names, never credentials. The first arm is the control. Each seed (default 0 through 7) runs once per selection pack per arm, rotating the starting arm within each pack. Holdout IDs are forbidden in selection, not run separately. K sets both concurrency and episode count. Choose `model`, a `models` list or an integer `mix`. The seed shuffles the repeated model rotation; stock fleet does **not** seed provider sampling. Choose K divisible by rotation length for exact proportions. Effort requires configured router aliases using the `{effort}` template. Stock fleet uses v1; other profiles emit `--harness-profile` and require a compatible fleet build.

`--execute` invokes fleet sequentially. It does not provision infrastructure. `budget_per_arm_equiv_usd` is **per arm** (320 total in this example), divided equally across packs and blocks as `--max-budget-usd`. Fleet meters provider USD, not necessarily equivalent USD. **Configure an equivalent-cost ceiling per job on the external router before execution**, especially for subscription routes. The reporter flags overruns; it cannot stop live calls. Each problem must specify a nonzero `baseline_metric` matching `baseline`, plus matching ID and direction. Optional `min_delta` defaults to zero.

Use a fresh, trusted operator-owned root per study. Each launch exclusively creates `attempts/<run_id>.jsonl` **outside** the pool directory before starting fleet. This records the planned arm, pack, rotation seed, budget and problem digest, then a failure or a digest of the observed coordinator evidence on exit. A failed launch does not stop later jobs. Interrupted launches, failed launches and missing pools stay in the report. A pool sealed before stored levels were checked is reported as `coordinator observations changed` if it had counted a pass that is not proven. Nothing is rewritten. Such a study needs a new run. Deleting a pool does not allow a rerun. Do not edit manifests or mix studies: hashes detect mismatches, not forgery by an operator with write access.

Use `--report` with the same spec and root after completion. Each run needs its launch record, `status.json`, closed `telemetry.sqlite` (or, only without that database, exported full SwarmEvents in `events.jsonl`), submission ledger and `router/events.jsonl`. Old, unbound runs are not accepted. Keep the artifact tree quiescent and free of symlinks. Alternatively pass `--router-events PATH` for a shared log with run IDs. Untagged lines are attributed by time only: use a dedicated serial router with no unrelated traffic or costs can be misattributed. Calls versus turns and VM deletions versus episodes are warning-only cross-checks. The report flags untagged router attribution. Tokens include prompt and completion. Missing paid nanodollars use the reservation, counted in `estimated_charges`. VM-seconds cover research session start to deletion only.

The runner leaves a gap in `seq` where it lost telemetry. A pool with a gap, or without a finish as its last event, fails with `telemetry_incomplete`. That failure is permanent and nothing reruns by itself. It says the evidence is incomplete, not that no money was spent. Pools whose start events lack `gap_tracking: 1` predate this: they stay valid, with a warning that events may be missing without a trace. Some losses leave no mark in newer pools either; `contracts/telemetry_stream.py` lists them.

The scorer joins run-scoped VM, model and `oracle.verdict` events to content-checked attempts and receipts. It cross-checks ordered `ledger/relay` batches against live `ledger/transcripts` Witness runs. Three separate replays may have the same receipt ID only for legacy receipts that name no Witness run. A run ID in a receipt must equal the one in its transcript entry, otherwise the pool fails as `replay outcome mismatch`, before it is scored or compared with its seal. The same Witness run cannot count twice. Reusing attempts, receipt IDs or Witness runs invalidates every involved pool, even if one later fails accounting, budget or K checks. A solve requires quorum and exclusively security-accepted passes from the pinned base in a consistent environment at the requested evidence floor (default E4; `limited` permits E2). A stored level is only a claim: above E2 it needs a valid Witness signature with current signed hostile rejections, for this patch and verifier command. If the plan passes `--witness-pubkey` to fleet, every counted pass must be signed by one of those keys. Without pins, a signature shows only that the receipt is intact, not who signed it. Both rates divide by completed episodes. In publication order, take the worse middle metric for even quorums. Credit distinct patches strictly beyond both `min_delta` and the running frontier's relative noise threshold. Each pool starts fresh.

`report.json` retains observations, best metrics, and relative improvements (distance from baseline divided by its absolute value). Within each rotation block subtract control relative improvement from the variant. Frontier steps break ties in pair outcomes only and cannot manufacture statistical evidence. Invalid pairs are explicit variant losses (delta is the smaller of -1 and the negative magnitude of control improvement, or -1 without a control score), never removed. Any failed pair rules out an exploratory win for that variant. Cost efficiency is diagnostic only.

Average pack differences within each block. Test the overall differences and each pack separately using one-sided sign flips, exact up to 16 nonzero differences, then 20,000 fixed-seed draws. An `exploratory_win` requires at least eight blocks, `min_nonzero_pairs` (default 5), positive mean and p <= `alpha` (default 0.05), overall and on at least two packs (one for a single-pack experiment). These unadjusted comparisons are **unseeded**. Without evidence of seeded provider sampling, `promote` is always false, even for a statistically significant win. No automatic deployment occurs.

Arm totals cover valid pools only; incomplete arms cannot be Pareto winners. `pareto.tsv` shows cost versus summed relative improvement and failed pool counts. `--plot` also writes `pareto.png` when matplotlib is installed. A report with failures is written before the command exits nonzero.
