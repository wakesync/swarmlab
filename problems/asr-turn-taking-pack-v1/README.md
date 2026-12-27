# Guardian Angel Streaming Turn-Taking Pack (`asr-turn-taking-pack-v1`)

Causal streaming voice activity detection, end-of-turn (EOT) endpointing, and
barge-in / backchannel disambiguation benchmark pack wired for `FleetRunner` and
the jailed Witness.

**Pipeline smoke only until the pack is decoupled from the `swarmlab` repo.** Agents with a full
`swarmlab` checkout can read the reference policies in `src/`, so scores from such
runs say nothing about a model or a coordination arm.

## Editable Surface

Each advertised task family has its own editable baseline target file under
`problems/asr-turn-taking-pack-v1/`:

- `joint_turn_policy`: `problems/asr-turn-taking-pack-v1/target.py`
- `streaming_vad`: `problems/asr-turn-taking-pack-v1/target_streaming_vad.py`
- `eot_endpointing`: `problems/asr-turn-taking-pack-v1/target_eot_endpointing.py`
- `bargein_backchannel`: `problems/asr-turn-taking-pack-v1/target_bargein_backchannel.py`

For any single task `ProblemSpec`, `allowed_paths` permits editing **only** that
task's family target file. All sibling family target files, other pack files
(`bench.py`, `manifest.json`, `lock.json`, `README.md`), adapters (`src/**`),
verifier scripts (`scripts/**`), tests (`tests/**`), docs (`docs/**`), and specs
(`specs/**`) are frozen.

## Streaming Policy Contract (`target*.py`)

Each editable target file must be a pure ASCII file (at most 2048 bytes, no
comments or imports) defining a single causal function:

```python
def step(frame, state):
    return (speech, endpoint_pulse, overlap_event, (s0, s1, s2, s3))
```

- `frame` is a 4-tuple of non-negative integers `(energy, pitch, flux, running_silence_ms)`
  emitted every 20 ms.
- `state` is a 4-tuple of bounded integers `(s0, s1, s2, s3)` in `0..65535`,
  initialized to `(0, 0, 0, 0)` at episode start.
- Return values:
  - `speech`: `bool`
  - `endpoint_pulse`: `bool` (emit once at true end of speaker turn)
  - `overlap_event`: `int` (`0` = none, `1` = barge-in takeover, `2` = backchannel acknowledgment)
  - next state: 4-tuple of `int` in `0..65535`
- AST / size guard: at most 2048 bytes and 128 return AST nodes; only literal
  `frame[0..3]` / `state[0..3]` subscripts, bool or `0..65535` integer literals,
  single comparisons, `+`/`-`, and conditional expressions are permitted.

## Objective, Hard Gates, and MAP-Elites Niches

Primary objective: **minimize `turn_taking_loss`** (`parse_mode="json_stdout"`).

Every candidate is evaluated across three cohorts (`public`, label-preserving
`jitter`, and fresh `ood`) and checked by a strict prefix-invariance causality
probe verifying that mutating future frames never alters prior actions or state.

Both pooled metrics and every individual cohort must satisfy all hard gates:

- `false_interruption_rate <= 0.08`
- `missed_turn_rate <= 0.05`
- `vad_error <= 0.10`
- `overlap_error <= 0.10`

`bench.py` resolves the task's family target file automatically from `--task`
and emits a single-line JSON object to stdout containing `turn_taking_loss`,
raw Pareto metrics (`p50_eot_latency_ms`, `p95_eot_latency_ms`,
`false_interruption_rate`, `missed_turn_rate`, `vad_error`, `overlap_error`,
`rtfx`), and a MAP-Elites niche descriptor over
`(p95_eot_latency_ms, false_interruption_rate)` bins.

## Local Execution

```bash
python3 -B problems/asr-turn-taking-pack-v1/bench.py \
  --task train_joint_turn_policy_0 \
  --replay-seeds 111 222
```

Emit the pinned `ProblemSpec` JSON for `FleetRunner`:

```bash
python3 -B scripts/verify_asr_turn_taking.py --emit-problem-json
```

## Benchmark Scope and Oracle Visibility Boundary

`asr-turn-taking-pack-v1` is a **public-control synthetic benchmark**, not a
hidden-oracle evaluation when an agent has full-repository read access. The
deterministic synthetic generator and public control/reference policies live in
the repository adapter (`src/swarmlab/adapters/asr_turn_taking_pack.py`) and
test suite (`tests/`).

The pack-local directory (`problems/asr-turn-taking-pack-v1/`) is kept free of
reference/control parameters and solution implementations. Any blind or sealed
evaluation run must mount pack-local files only
(`problems/asr-turn-taking-pack-v1/`), without exposing
`src/swarmlab/adapters/` or `tests/`.

Results on this deterministic synthetic streaming generator are for fast
offline CPU verification and do not transfer directly to real speech corpora.
Held-out splits require explicit `--allow-held-out` opt-in and must never be
used for training.
