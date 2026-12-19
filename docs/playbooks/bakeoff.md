# Matched fleet bake-offs

`uv run swarmlab-bakeoff experiment.yaml --root .runs/trial --dry-run` prints JSON with argv arrays. Planning is the default and does not open packs, create directories or start workers. YAML and JSON use the same schema:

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

Use trusted operator specs. Paths are relative to the working directory. Supply real worker, mirror, router and pricing options via `extra_args`; use environment variable names, never credentials. The first arm is the control. Each seed (default 0 through 7) runs once per selection pack per arm, rotating the starting arm within each pack. Holdout IDs are forbidden in selection, not run separately. K sets both concurrency and episode count. Choose `model`, a `models` list or an integer `mix`. The seed shuffles the repeated model rotation and is exported as `SWARMLAB_POOL_SEED`; stock fleet does **not** seed provider sampling. Choose K divisible by rotation length for exact proportions. Effort requires configured router aliases using the `{effort}` template. Stock fleet uses v1; other profiles emit `--harness-profile` and require a compatible fleet build.

`--execute` invokes fleet sequentially in fresh run directories. It does not provision infrastructure. The arm budget is split equally across packs and seeds as `--max-budget-usd`. Fleet meters provider USD, not necessarily equivalent USD. **Configure an equivalent-cost ceiling per job on the external router before execution**, especially for subscription routes. The reporter rejects overruns; it cannot stop live calls.

Use `--report` with the same spec and root after completion. Each run needs `status.json`, `ledger/{problems,attempts,receipts}`, `telemetry.sqlite` (or exported SwarmEvents in `events.jsonl`) and `router/events.jsonl`. Alternatively pass `--router-events PATH` for a shared log with run IDs or a dedicated serial router with timestamps and no unrelated traffic. Successful router calls must match telemetry turn count. VM-seconds sum worker session start-to-delete intervals, excluding independent replay time. Tokens include prompt and completion. Cash uses paid nanodollars.

Use only trusted coordinator outputs: content IDs detect corruption, not forged provenance. Each solve is one submitted attempt with quorum and exclusively security-accepted passes at the requested evidence floor (default E4; `limited` explicitly permits E2). Both rates divide by completed episodes. Rank replicate medians by last verification time then attempt ID; credit distinct patches strictly beyond the running frontier's relative noise threshold starting at the declared baseline. Each pool starts fresh.

`report.json` retains credited receipt IDs, pool metrics and comparisons. For each variant subtract control gains per 100 equivalent USD within pack and seed, average across packs per seed and bootstrap those paired differences (5,000 draws, percentile 95% CI). Promotion requires eight seeds, a positive lower bound overall and positive lower bounds on two packs (one for single-pack studies). These are per-comparison intervals, not adjusted for multiple variants. `pareto.tsv` flags nondominated aggregate cost/gain points. `--plot` also writes `pareto.png` when matplotlib is installed. No automatic deployment or ledger writes occur in reporting.
