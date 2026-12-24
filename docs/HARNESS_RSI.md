# Outer Harness RSI Loop

The loop improves SwarmLab's own agent loop. It changes one object, `HarnessPolicy`
(`src/swarmlab/contracts/harness_policy.py`), and promotes a change only when paired evidence
supports it. It never changes verifiers, tasks, gates or model weights.

## One generation

1. Ask a proposer tier for candidates. It sees the incumbent's latest train results, which are
   measured first when there are none. Tiers rotate per generation, and the next tier is tried
   when one returns nothing usable.
2. Measure the incumbent and all candidates on the same `(pack, task, seed)` grid, interleaved
   per task and seed, so that a host problem hits every arm.
3. Use only these fresh scores in the gates. Older incumbent scores never reach a gate.
4. Apply the train gate to each candidate.
5. Send only the best passing candidate to the sealed held-out evaluator.
6. Promote it if the held-out gate passes. Every candidate gets an archive record either way, and
   a promotion writes its record before it changes a policy.

| Pack | Train | Held out | Score of a verified episode |
| --- | --- | --- | --- |
| `cpu-perf-regression-v1` | 8 | 4 | `1 + log1p(speedup)` minus penalties |
| `oss-ticket-pack-v1` | 8 | 4 | `1` minus penalties |

Penalties are 0.03 per turn after the first and 0.05 per USD. A failed episode scores 0.

## Gates

`src/swarmlab/rsi/harness_rsi.py` holds the gates. `RSIGateConfig` holds the thresholds.

- **Train:** at least 8 tasks and 4 nonzero task deltas, mean delta of at least 0.03, a one-sided
  sign-flip p-value at or below alpha, a candidate error rate of at most 10%, and no pack worse
  by more than 0.01. Alpha is 0.05 divided by the number of candidates in the generation.
- **Held out:** no pack may score lower than the incumbent, and the incumbent must have no
  unmeasured episode.
- Seeds are averaged per task first. More seeds reduce noise but never add independent pairs.
- Unmatched pairs, duplicate keys, mixed policies and wrong splits raise an error.
- An infrastructure error in the incumbent arm never counts as a candidate win. This includes a
  verifier failure. When a submission fails, the verifier checks the pinned baseline as well, and
  if that fails too, the episode is an error and not a wrong answer.

The held-out gate is a non-regression check, not a second significance test. With one seed it
covers eight tasks, and CPU timing noise alone can fail it. Its default tolerance is zero, so a
good candidate can be refused. Use more `--seeds` for a more reliable result.

Repeated use weakens any held-out set. Each generation spends at most one held-out comparison
and returns one bit to the proposer. Refresh the held-out tasks before a long-running daemon has
used them many times.

## Held-out firewall

- Only `sealed_holdout` opens tasks with `allow_held_out=True`.
- Its transcripts are dropped in memory. `episodes.jsonl` accepts verified train rows only.
- `HoldoutGateResult` has no field for a task ID or an error text.
- `build_proposer_messages` refuses any observation outside the train split. It shows held-out
  results as `PASS`, `FAIL` or `NOT_RUN`.

Held-out prompts do reach the model router. If the router stores traces, exclude them from
training there.

## Running

Offline check with a scripted model and synthetic tasks:

```bash
python3 -B scripts/run_harness_rsi.py --dry-run-smoke --generations 2 --state-dir .runs/rsi-smoke
```

Live:

```bash
python3 -B scripts/run_harness_rsi.py --state-dir .runs/rsi --token-file router.token \
  --generations 3 --seeds 2 --max-budget-usd 25 \
  --live-policy-out .runs/rsi-live/policy.json \
  --allow-unsandboxed-reason "disposable guest without secrets"
```

The pack verifiers run model-written code and are not a sandbox. Use a disposable guest. The
reason is recorded in `status.json`, which always reports `security_acceptance: false`.

`--max-budget-usd` applies to one invocation. Each call reserves its upper-bound price from
`--price-ceiling` first. Pool routes report almost no cost, so tokens are priced at that ceiling
as well. A route that ignores `max_tokens` can overshoot the cap by the calls in flight.

## State directory

| File | Content |
| --- | --- |
| `incumbent.json`, `incumbent.json.bak` | Current policy and the one before it |
| `archive.jsonl` | One record per evaluated candidate, with gate results |
| `episodes.jsonl` | Verified train episodes with messages, reasoning and `data_rights_lane` |
| `pending-promotion.json` | Exists only during a promotion |
| `status.json` | Live phase, budget and counters |

A lock allows one loop per directory, and smoke and live runs cannot share one. `--live-policy-out`
and its `.bak` must not be one of these files.

A failed promotion restores both policies, their `.bak` files and the archive. After a crash, the
next start finishes the pending promotion. It needs the same `--live-policy-out`.

## Data rights

An episode contains the policy text, so its `data_rights_lane` covers the solver and the proposer.
A closed solver or proposer makes it `red`. An unknown one makes it at most `amber`. Only a
verified open-weight solver with an open-weight policy is `green`. A policy inherits the class of
the incumbent and of every earlier proposal in the archive. The archive stores the class,
so it survives a restart. Records without one count as unknown. Filter by `data_rights_lane` before
any training use.

To roll back, stop the loop and copy the `.bak` file over the policy file. Do this for the live
policy file too.

## Using a policy

```bash
python3 -m swarmlab.cluster.fleet_runner --harness-policy .runs/rsi-live/policy.json ...
```

The fleet reads the file once at startup. The live agent uses only some levers:

| Lever | RSI runner | Live fleet |
| --- | --- | --- |
| `system_strategy`, `planning_mode`, `self_critique_before_submit` | yes | yes |
| `reasoning_effort`, `temperature`, `max_tokens`, `max_turns` | yes | yes |
| `tool_output_bytes` | caps feedback | caps tool output, at most 64000, `v2` profile only |
| `feedback_style`, `continue_after_pass`, `refinement_turns` | yes | no |
| `retry_temperature_bump`, `stall_patience`, model escalation | yes | no |
| `turn0_brief_enabled`, `turn0_max_chars` | yes | no |

Explicit `--max-turns`, `--max-tokens` and `--tool-output-bytes` flags override the policy.
`max_turns` is tuned on short tasks, so pass `--max-turns` for longer fleet problems. Without
`--harness-policy`, prompts, payloads and defaults are unchanged.

`reasoning_effort: "none"` omits the field, so the route applies its own default, which may
include reasoning. A route may also ignore `temperature`. On such a route these levers have no
effect, and the gate should not promote a change to them alone.
