# Matched fleet bake-offs

`uv run swarmlab-bakeoff experiment.yaml --root .runs/trial --dry-run` prints run IDs, arms, packs, rotation seeds and per-pool caps without raw command arguments. Planning is the default and does not open packs, create directories or start workers. YAML and JSON use the same schema:

```yaml
budget_equiv_usd: 160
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

`--execute` invokes fleet sequentially. It does not provision infrastructure. `budget_equiv_usd` is **per arm** (320 total in this example), divided equally across packs and blocks as `--max-budget-usd`. Fleet meters provider USD, not necessarily equivalent USD. **Configure an equivalent-cost ceiling per job on the external router before execution**, especially for subscription routes. The reporter flags overruns; it cannot stop live calls. Each problem must specify a nonzero `baseline_metric` matching `baseline`, plus matching ID and direction. Optional `min_delta` defaults to zero.

Use a fresh, trusted operator-owned root per study. Each launch exclusively creates `attempts/<run_id>.jsonl` **outside** the pool directory before starting fleet. This records the planned arm, pack, rotation seed, budget and problem digest, then a failure or a digest of the observed coordinator evidence on exit. A failed launch does not stop later jobs. Interrupted launches, failed launches and missing pools stay in the report. Deleting a pool does not allow a rerun. Do not edit manifests or mix studies: hashes detect mismatches, not forgery by an operator with write access.

Use `--report` with the same spec and root after completion. Each run needs its launch record, `status.json`, closed `telemetry.sqlite` (or exported full SwarmEvents in `events.jsonl`), submission ledger and `router/events.jsonl`. Old, unbound runs are not accepted. Keep the artifact tree quiescent and free of symlinks. Alternatively pass `--router-events PATH` for a shared log with run IDs. Untagged lines are attributed by time only: use a dedicated serial router with no unrelated traffic or costs can be misattributed. Successful calls must match telemetry turns. Tokens include prompt and completion. Missing paid nanodollars use the reservation, counted in `estimated_charges`. VM-seconds cover research session start to deletion only.

The scorer joins run-scoped VM, model and `oracle.verdict` events to content-checked attempts and receipts. It cross-checks ordered `ledger/relay` batches against live `ledger/transcripts` Witness runs. Three separate replays may have the same receipt ID; the same Witness run cannot count twice. Reusing attempts or Witness runs across pools invalidates both. A solve requires quorum and exclusively security-accepted passes from the pinned base in a consistent environment at the requested evidence floor (default E4; `limited` permits E2). Both rates divide by completed episodes. In publication order, take the worse middle metric for even quorums. Credit distinct patches strictly beyond both `min_delta` and the running frontier's relative noise threshold. Each pool starts fresh.

`report.json` retains observations, best metrics, and relative improvements (distance from baseline divided by its absolute value). Frontier step counts are diagnostic only. Compare relative improvement per 100 equivalent USD against control within each pack and rotation block. Average pack differences within a block for the overall comparison. Overall and per-pack exploratory signals require at least eight blocks, positive mean difference and an exact one-sided sign test at 0.05, excluding ties from the binomial trials. `transfer` lists packs meeting this test. These are unadjusted, **unseeded sampling comparisons**, never paired-seed promotion (`promote: false`). No automatic deployment occurs.

Invalid pools, including incomplete VM or turn telemetry, appear as failures. Affected comparisons list failed pairs instead of testing a selected subset. Arm totals cover valid pools only; incomplete arms cannot be Pareto winners. `pareto.tsv` shows cost versus summed relative improvement and failed pool counts. `--plot` also writes `pareto.png` when matplotlib is installed. A report with failures is written before the command exits nonzero.
