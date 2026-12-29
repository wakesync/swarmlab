# Run and evaluate asr-turn-taking-pack-v1

**Sections 1 to 3 (in-repo): pipeline smoke only.** For the standalone path use section 4. Use it for offline and local checks, not for a paid comparison of arms or models: agents with a full `swarmlab` checkout can read the reference policies in `src/`, and those beat every baseline.

Run everything from the repository root after `uv sync`.

## 1. Write the specs

```bash
BASE=$(git rev-parse HEAD)   # must be fetchable by the workers
uv run python -B scripts/make_asr_turn_taking_specs.py --base-sha "$BASE" --out-dir .runs/asr/specs
```

The base commit must contain the same pack files as this checkout, including its README and `lock.json`. This writes one spec per family (`streaming_vad`, `eot_endpointing`, `bargein_backchannel`, `joint_turn_policy`), each for its first train task. Repeat `--task` to choose other train tasks. Each spec opens one target file and freezes the rest of the pack.

Each task has its own `problem_id`, `asr-turn-taking-pack-v1.<task>`, so several families can share a ledger. Use a new ledger when you change the base commit or the replay seeds: a ledger holds one version of each problem.

## 2. Run an arm on local workers

The in-repo `bench.py` needs `pydantic`, because it imports `swarmlab.adapters` and `swarmlab.contracts.models`. The Firecracker rootfs `flashprove2-rootfs.ext4` does not have it, so a jailed Witness with that image cannot verify the in-repo version. The local workers must provide a `python3` that can import `pydantic`.

For in-repo workers pass `--allow-repo-url` for the source URL, `--patch-path` for the spec's full editable path and explicit `--frozen-path` entries for its frozen paths, since the daemon defaults allow only FlashProve paths and freeze `problems/**`.

Set the local workers, a local model endpoint (`LLM_URL`, for example a scripted one) and the Witness key, then choose the arm:

```bash
TASK=train_joint_turn_policy_0
RUN=asr-joint-s-b1           # new for every run
SHARED=(--episodes 12 --max-turns 24 --per-run-budget-usd 12.00 --max-budget-usd 80.00
  --max-tokens 8192 --max-tokens-field auto --tool-mode native --harness-profile v2
  --noise-floor-pct 1.0 --noise-floor-ratio 0.01 --min-witness-replicates 3
  --evidence-floor limited --witness-concurrency 1 --vcpus 2 --mem-mib 8192 --work-mib 4096
  --witness-screen-margin-ratio 0.0 --witness-futility-stop --referee-enabled
  --referee-min-turns 12 --referee-min-tool-calls 8 --referee-stall-window 6
  --witness-screen-cmd "python3 -B problems/asr-turn-taking-pack-v1/bench.py --replay-seeds 111 222 --task $TASK")

# Use exactly one of these.
ARM=(--concurrency 1 --board-scope shared_notes --handoff code+notes --require-note-delivery --scout-episodes 0)  # S
ARM=(--concurrency 4 --board-scope isolated --handoff code --scout-episodes 0)  # P
ARM=(--concurrency 4 --board-scope shared_notes --handoff code+notes --require-note-delivery --scout-episodes 2 --niche-archive)  # PScNM

uv run python -m swarmlab.cluster.fleet_runner \
  --worker "$WORKER_1" --worker "$WORKER_2" \
  --problem ".runs/asr/specs/asr-turn-taking-pack-v1.$TASK.json" \
  --ledger ".runs/asr/$RUN/ledger" --status-path ".runs/asr/$RUN/status.json" \
  --board-db ".runs/asr/$RUN/board.sqlite3" --run-id "$RUN" \
  --llm-url "$LLM_URL" --model "$MODEL" --free-model "$MODEL" \
  --witness-pubkey "$WITNESS_PUBKEY" \
  "${SHARED[@]}" "${ARM[@]}"
```

`SWARMLAB_WORKER_TOKEN` and the model key (`--api-key-env`, default `OPENROUTER_API_KEY`) come from the environment. `--free-model` counts every call as $0, so never point it at a paid endpoint. Set `SWARMLAB_BOARD_SEED` too if you may need to resume a run. Add `--repo-path` if the workers use a local mirror. `--witness-pubkey` is required for the evaluation below: unsigned receipts are refused.

The screen command has its arguments in another order than the verifier command on purpose: Witness admission would otherwise count both as screens. `--niche-archive` uses the path as its default axis, so with one editable file it holds a single niche and adds no diversity.

Change only `RUN` and `ARM` between arms. Every run needs its own ledger and board database: a shared ledger passes the frontier from one arm to the next. Run one task at a time, because a shared board and `--niche-archive` refuse more than one problem.

## 3. Evaluate the winner

```bash
uv run python -B scripts/eval_asr_turn_taking_transfer.py \
  --ledger ".runs/asr/$RUN/ledger" \
  --problem ".runs/asr/specs/asr-turn-taking-pack-v1.$TASK.json" \
  --witness-pubkey "$WITNESS_PUBKEY" \
  --min-witness-replicates 3 --noise-floor-ratio 0.01 \
  --allow-held-out --out ".runs/asr/$RUN-transfer.json"
```

`--evidence-floor`, `--min-witness-replicates`, `--min-delta` and `--noise-floor-ratio` decide which patch won, so they must match the run. The values above match `SHARED`. A held-out task counts as improved if the patch passes all gates, the pack calls it improved, and `turn_taking_loss` falls below that task's own baseline by more than `max(min_delta, abs(baseline) * noise_floor_ratio)`, pooled and in every cohort. Without `--allow-held-out` the script only checks the receipts and reproduces the train score.

Open the held-out tasks only after the runs have ended. The report must not go back into prompts, notes or training data. The script only reads the ledger and refuses an output path inside one.

| Exit | Meaning |
| --- | --- |
| 0 | The patch improved every held-out task by that margin (or they were not opened) |
| 1 | It did not, or a saved transcript names a held-out task (`named_in_run_transcripts`) |
| 4 | Refused: damaged or missing evidence, signature, problem, base commit, patch, score or output path. No report is written |

`run_files_scanned` counts the saved transcripts and trajectories. If there were none, `named_in_run_transcripts` is `null`: unknown, not clean. The check finds literal task names in these files only.

`public`, `jitter` and `ood` are cohorts inside every task, so the run has already been scored on all three for its train task. The transfer result is the `held_out` section. The pack is public and synthetic (`public_control_synthetic`): this measures transfer to unused tasks and is not a blind evaluation.

## 4. Standalone train repository

Run from this trusted checkout. Set `REPO` to a **new** directory outside it and `URL` to the separate HTTPS repository the workers will fetch. The agent and Witness need only the export and Python 3.10 or later (standard library). Neither should receive the parent checkout, its history, tests or transfer reports. The generator and scoring rules are still visible: transfer to unused tasks matters and this is not a blind benchmark.

Publish to a **new, empty repository**: clients cannot see unreachable objects left on the server. An ordinary clone does not fetch every ref, so check a fresh mirror clone first. Set `ALL_REFS` and `MIRROR` to separate new directories outside this checkout. Use the ordinary checkout for the negative check and `--gate-mirror`.

```bash
TASK=train_joint_turn_policy_0
BASE=$(uv run python -B scripts/export_asr_turn_taking.py "$REPO") || exit 4
# Operator: publish only main from this export to an empty repository at URL.
git clone --mirror "$URL" "$ALL_REFS" || exit 4
uv run python -B scripts/export_asr_turn_taking.py "$ALL_REFS" --verify "$BASE" || exit 4
git clone "$URL" "$MIRROR" || exit 4
git -C "$MIRROR" checkout --detach "$BASE" || exit 4
uv run python -B scripts/export_asr_turn_taking.py "$MIRROR" --verify "$BASE" || exit 4
uv run python -B scripts/make_asr_turn_taking_specs.py --standalone \
  --repo "$MIRROR" --repo-url "$URL" --base-sha "$BASE" --task "$TASK" \
  --out-dir .runs/asr/standalone-specs || exit 4
SPEC=".runs/asr/standalone-specs/asr-turn-taking-standalone-v1.$TASK.json"
# Copy the exact --hostile-cmd value printed for this task and seed pair.
NEGATIVE="python3 -I -S -B check.py --task $TASK --replay-seeds 111 222 --swarmlab-hostile-v1"
python3 - "$MIRROR" "$NEGATIVE" <<'PY' || exit 4
import subprocess, sys
r = subprocess.run(["bash", "-c", sys.argv[2]], cwd=sys.argv[1], capture_output=True, timeout=300)
if (r.returncode, r.stdout, r.stderr) != (42, b"SWARMLAB-HOSTILE-V1 REJECT\n", b""):
    sys.exit("negative check broken: stop")
PY
```

The checker must leave no files at `BASE` (`-B` disables bytecode writes). It emits
`SWARMLAB-HOSTILE-V1 REJECT` and exits 42 only after both controls pass and all six
bad policies fail at the intended gates. Admission of a bad policy gives
`SWARMLAB-HOSTILE-V1 ACCEPT` and exit 0 (`REJECTED_VACUOUS`). Both records require
one final LF and empty stderr. A crash, missing record, timeout, cut or inconsistent
judgment is `ERROR`, not a training negative. **20 counted errors in a row stop a
fleet by default** (`max_consecutive_errors`). Fix the checker before restarting.

For `--hostile-cmd`, supply a canonical single argv command ending in
`--swarmlab-hostile-v1`, not shell logic. The flag is an explicit protocol declaration,
not proof of trust. Review and pin the checker, base and ordered commands. Never import
patched code into the judge or forward a child's exit/output as its verdict. Test both
controls before spending. A local run is not a signed receipt. Regenerate the standalone
export, specs, command hashes and lock, and replay the signed baseline on upgraded
workers and coordinator. Old generic failures cannot prove rejection. Unsigned passes
are at most `LIMITED`; do not reuse historical oracle labels as verified evidence.

Configure each worker daemon, including the independent Witness, with these additional flags for the standalone repository:

```bash
--allow-repo-url "$URL" \
  --patch-path target.py \
  --patch-path target_streaming_vad.py \
  --patch-path target_eot_endpointing.py \
  --patch-path target_bargein_backchannel.py
```

The daemon defaults allow only `verifier/**` and `prover/**`. An empty baseline skips the patch allowlist, so it can pass even when every real submission would get HTTP 400. Keep the default frozen list for this export; the spec further restricts each task to one target.

Before spending, get a signed baseline receipt from the independent jailed Witness. Use the operator's baseline replay with this spec, pin, trusted key and the same `--hostile-cmd` as below (the runner wraps it in `bash -c`). Require a security-accepted signed pass at the spec's `baseline_metric`, matching verifier and base, with the signed hostile failure bound to it. Also require a second signed replay with a harmless **non-empty** patch to the selected target (for example, add parentheses around a comparison). Require the same baseline metric, signed pass and bound hostile failure. Stop if either replay fails or lacks evidence. Keep both receipts outside the experiment ledger.

Use the arm, worker credentials and limits from section 2 unchanged. The final standalone screen overrides the in-repo screen in `SHARED`. Use actual model pricing, never `--free-model` for paid calls. Set `PRICE` to the runner's `MODEL=IN,OUT` ceiling per million tokens. Use a fresh `RUN` and a single task:

```bash
uv run python -m swarmlab.cluster.fleet_runner \
  --worker "$WORKER_1" --worker "$WORKER_2" --problem "$SPEC" \
  --gate-mirror "$MIRROR" --hostile-cmd "$NEGATIVE" \
  --ledger ".runs/asr/$RUN/ledger" --status-path ".runs/asr/$RUN/status.json" \
  --board-db ".runs/asr/$RUN/board.sqlite3" --run-id "$RUN" \
  --llm-url "$LLM_URL" --model "$MODEL" --price "$PRICE" \
  --witness-pubkey "$WITNESS_PUBKEY" "${SHARED[@]}" "${ARM[@]}" \
  --witness-screen-cmd "python3 -I -S -B bench.py --replay-seeds 111 222 --task $TASK"

# Only after all runs have finished, from the same trusted checkout:
uv run python -B scripts/eval_asr_turn_taking_transfer.py --standalone \
  --repo "$MIRROR" --problem "$SPEC" --ledger ".runs/asr/$RUN/ledger" \
  --witness-pubkey "$WITNESS_PUBKEY" --min-witness-replicates 3 \
  --noise-floor-ratio 0.01 --allow-held-out --out ".runs/asr/$RUN-transfer.json"
```

### Paired study

`scripts/run_coordination_ablation.py` runs the same comparison as paired blocks. Example `study.json`, with `baseline` copied from the spec's `baseline_metric` and `hostile-cmd` from the spec maker's output:

```json
{"study": "asr-joint-1", "problem": "asr-turn-taking-standalone-v1.train_joint_turn_policy_0.json",
 "baseline": 0.49375, "arms": ["S", "P"], "seed": 42, "blocks": 8, "models": ["model"],
 "fleet": {"worker": ["https://worker.example"], "llm-url": ["https://router.example"],
           "price": ["model=2,10"], "witness-pubkey": ["<public key>"], "gate-mirror": ["<MIRROR>"],
           "hostile-cmd": ["python3 -I -S -B check.py --task train_joint_turn_policy_0 --replay-seeds 111 222 --swarmlab-hostile-v1"]}}
```

```bash
uv run python -B scripts/run_coordination_ablation.py study.json --root "$ROOT"   # plan only
uv run python -B scripts/run_coordination_ablation.py study.json --root "$ROOT" --live --total-budget 1280
```

Set `witness_screen_timeout_s` at the top level of `study.json` to give every arm the same Witness screen timeout in seconds (integer from 1 to 86400, default 300, subject to the worker limit).

The spec must be exactly what the spec maker writes. `--live` needs an HTTPS `repo_url` without credentials, query or fragment and exactly one `gate-mirror`, and refuses `repo-path`. It verifies the mirror before the study and again before every launch, so leave that checkout untouched. `PScNMR` and `PScNMP` need FP2 screening and are refused. In-repo specs are refused for `--live`.

**The tool cannot check that the repository at `repo_url` equals the mirror.** Workers fetch from `repo_url`, so verify a fresh `git clone --mirror "$URL"` as above, immediately before the study.

The evaluator copies the finished database and any WAL before opening a private read-only snapshot. It replays the signed train score on the patched standalone base, then scores both sources with this trusted checkout. The report records `mode: standalone`; the same margins, disclosure rules and exit codes as section 3 apply.
