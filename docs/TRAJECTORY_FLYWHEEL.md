# Trajectory Flywheel

Every token spent on a SwarmLab problem should produce reusable training signal. This document describes how attempts become scrubbed trajectories, how they are scored, and how they are exported for training.

## Principle

Capture every attempt: pass, fail, error, timeout, hostile rejection, and orchestrator rescue. Failures are as useful as successes. They supply the negative half of preference pairs and the low-reward tail of RL groups. Nothing is deleted.

## Record Format

Each rollout is one `TrajectoryRecord` (see [src/swarmlab/contracts/models.py](../src/swarmlab/contracts/models.py)):

| Field | Meaning |
| --- | --- |
| `trajectory_id` | SHA-256 digest over the canonical scrubbed content. Identical rollouts get identical IDs. A tamper-detection digest, not a signature. |
| `attempt_id`, `problem_id`, `base_sha` | Links to the `Attempt` and the pinned checkout it targets. |
| `prompt_sha256` | Hash of the scrubbed prompt. Groups rollouts that share a prompt. |
| `model` | `ModelInfo`: `family`, `model_name`, `inference_mode` (`api`, `local_gpu`, `external_cli`, `human`, `unknown`). |
| `steps` | Ordered `ToolStep` entries: `step_index` (non-negative integer position in the rollout), `tool_name`, `input_summary`, `output_summary`, `exit_code`, `duration_ms`, optional `reasoning_content` on `llm.turn`. |
| `patch_diff` | The submitted patch. |
| `verdict` | Witness `Verdict`: `pass`, `fail`, `error`, `timeout`, `rejected_hostile`. |
| `metric_value` | Witness-measured metric, if any. |
| `marginal_delta` | Strict frontier improvement credited to this attempt, else `0.0`. |
| `reward_scalar` | Deterministic reward derived from `verdict` and `marginal_delta`. |
| `scrubbed` | Must be `true` before storage or export. |
| `recorded_at` | ISO-8601 UTC timestamp. |

## Storage

Trajectories live under `ledger/trajectories/<trajectory_id>.jsonl`, one record per file. Concurrent agents and PRs never touch the same file, and the content-addressed name makes edits detectable.

## Pipeline

Layer 0 schema validation in [src/swarmlab/contracts/models.py](../src/swarmlab/contracts/models.py) only checks that each `TrajectoryRecord` is well-formed: required fields, ID and hash length bounds, enum membership, and `step_index >= 0`. It does not scrub text, recompute digests, or compute rewards. Every stage below is a Layer 1 pipeline component in `swarmlab.sandbox` or `swarmlab.harness`. This document specifies their contract; implementation work is tracked on the task board.

```
Attempt + patch
   -> patch_guard            (reject hostile diffs before execution)
   -> Witness replay         (fresh checkout of base_sha, frozen verifier, sandbox)
   -> VerificationReceipt    (verdict, metric, hashes, sandbox label)
   -> frontier replay        (marginal_delta, 0.0 unless strict improvement)
   -> build trajectory       (reward_scalar, secret scrubbing, content-addressed ID)
   -> ledger/trajectories/   (append-only, one file per record)
   -> exporters              (RLVR/GRPO JSONL, DPO pairs, SFT)
```

## Reward

The reward is a pure function of Witness outputs. No model judges another model.

| Verdict | Condition | `reward_scalar` |
| --- | --- | --- |
| `pass` | strictly improves a known frontier (`marginal_delta > 0`) | `1.0 + clip(marginal_delta / max(abs(reference_best), 1e-9), 0, 1)` |
| `pass` | establishes the first frontier (no reference value) | `1.0` |
| `pass` | duplicate or empty patch | `0.0` |
| `pass` | any other valid, non-improving patch | `0.1` |
| `fail` | | `0.0` |
| `error`, `timeout` | | `-0.5` |
| `rejected_hostile`, `rejected_vacuous` | | `-1.0` |

Rewards are bounded in `[-1.0, 2.0]`, so GRPO group normalization is stable across problems with different metric units. A correct but non-improving patch earns a small positive reward so the policy learns correctness first, while resubmitting the same bytes earns nothing so it cannot farm that reward. Frontier advances earn more in proportion to the relative improvement, using the same `marginal_delta` that `swarmlab.contracts.frontier` replays. Hostile and vacuous patches are the most negative outcome so the policy learns to stay inside `allowed_paths` and to bind its proofs to the spec.

Every identifier (`attempt_id`, `receipt_id`, `trajectory_id`) is `sha256(domain || 0x00 || canonical_json(record))` from `swarmlab.contracts.hashing`, excluding only the identifier itself and observational timestamps. The Witness, the research loop, and `LedgerStore(verify_content_ids=True)` all use this single definition, and each trajectory carries the `receipt_id` that produced its reward.

## Rescues

When an orchestrator or a stronger model rescues a failed rollout, both rollouts are recorded as separate trajectories against the same `problem_id` and `base_sha`. The failed rollout and the rescue become a natural preference pair when they also share `prompt_sha256`. A rescue run with a different prompt is a separate group and is not paired with the failed rollout.

## Scrubbing

Scrubbing runs before the trajectory ID is computed, so IDs are stable across machines. Prompts, tool inputs and outputs, and patches are scrubbed of private keys, Bearer tokens, API keys, GitHub and cloud tokens, home directory paths, and email addresses, each replaced by a fixed `[REDACTED:<kind>]` placeholder. See [docs/SECURITY_MODEL.md](SECURITY_MODEL.md).

## Exports

All exports are deterministic: the same ledger contents produce byte-identical files. Exporters must refuse records with `scrubbed: false`. Only trajectories whose receipts came from a trusted Witness are exported.

- **RLVR / GRPO.** One scrubbed `TrajectoryRecord` per JSONL line. Group by `(problem_id, base_sha, prompt_sha256)` to form GRPO groups and compute group-relative advantages from `reward_scalar`.
- **DPO.** Pairs only within the same `(problem_id, base_sha, prompt_sha256)` where the chosen side has a strictly higher reward. Trajectories for the same problem and base with different prompts MUST NOT be paired, so differing prompts are never silently collapsed under a single `prompt_sha256`. Each line carries `prompt_sha256`, `chosen_patch`, `rejected_patch`, `reward_margin`, `problem_id`, `base_sha`, `chosen_trajectory_id`, and `rejected_trajectory_id`.
- **SFT.** Verdict `pass` trajectories, optionally filtered to `marginal_delta > 0` for frontier-only fine-tuning.

## Verified corpus bridge

For `swarmlab.rlvr.trace_harvester`, use the measured baseline for each problem. The default positive gate requires three replicates and at least limited evidence. Use `--include-negatives` to retain negative candidates. Preference export is separately opt-in via `swarmlab.rlvr.corpus_bridge --include-dpo`. Even then, only comparable decisions under the same history, tool inventory and base qualify.

A stored `evidence_level` is only a claim. Above `LIMITED` it needs a valid Witness signature with current signed hostile rejections, for the exact patch, base and verifier command. An unsigned higher level counts as `LIMITED`. A broken signature, a proof for another patch or command, receipts from different environments, or one signed run counted twice refuses the attempt (`rejected_unverified`). So does an attempt or receipt on another base than the problem record, or a blank or null base. A receipt with a signature, any part of one or a level above `LIMITED` needs the same base in the receipt, the attempt and the problem record. Only a plain unsigned development record whose base field is absent still counts, up to `LIMITED`. Each positive or negative trace carries its receipts in `witness_receipts`, and the bridge checks them again: an edited label or metric in the JSONL cannot raise a level, and a row whose `patch_diff` is not the text that its receipts name is invalid. The metric must be the median of the replicates, and with an even number the worse middle one. If an older receipt without a run ID stands for several replicates, the metric must be a median that some split of them can give. Traces harvested before this field, and traces whose patch or receipts were changed by redaction or a size limit, have at most `LIMITED`. Re-harvest from the ledger to get more.

### Witness keys

Both tools accept `--witness-pubkey HEX` (repeatable, off by default). Every positive record must then be signed by one of these keys. The harvest report, the bridge report, `manifest.json` and the exported rows carry `witness_key_check`: `pinned`, `unpinned` or `unsigned`. A summary shows the weakest value among its positive records. **Unpinned is not trusted oracle proof**: the signatures show that the signed measurement and proof fields are intact, not who signed them. A trace does not hold the verifier command, so the bridge can only check that the receipts agree on it. `swarmlab.rlvr.distill` compares the patch and, if a row names one, the base with its receipts, but not the verifier command, because its rows hold no problem record.

### Appending to an existing file

`--append-dedup` does not rewrite the rows that it keeps. It checks their fields and receipts with the same functions as the bridge, under the current `--witness-pubkey`, `--direction` and secret options, and refuses to append if one is invalid, does not match its own receipts, or if the current redaction makes its metadata invalid, changes the patch covered by its proof or withholds a value in its receipts. Use the same values as before, or harvest into a new file.

`--min-evidence-level` and `--min-replicates` apply to newly harvested rows only, not to the rows that an append keeps; the bridge applies its own floors to all rows.

### Metric names and withheld receipts

Receipts are published unchanged or not at all: a configured secret in any text or number, or a metric named like a credential such as `password`, `api_key` or `access_tokens`, withholds them. The only names exempt from the credential name rule are:

- `completion_tokens`, `total_tokens`, `tokens_per_second`, `ms_per_token`
- `cost_per_token`, `token_throughput`, `tests_pass`, `verified_pass`

Common names that **do withhold receipts** include `tokens_per_s`, `cached_tokens`, `reasoning_tokens`, `generated_tokens`, `accepted_tokens`, `n_tokens`, `usd_per_token`, `loss_per_token`, `token_accuracy` and `all_tests_pass`. Rename a harmless metric before verification. You cannot rename it in a signed receipt: run verification again to get a new receipt.

Names written as one word, such as `accesstoken`, are recognised only for access, api, auth, bearer, client, discord, npm, oauth, refresh, session and user tokens; write others with a separator, as in `github_token`.

### Scores that match secrets

**A score that is a configured secret is never published and never changed.** If a score field of the row or of a step in `tool_trace` holds one:

| Operation | Result |
| --- | --- |
| Fresh harvest | Skip the row. `skipped_secret_scores` counts these skips within `rejected_unverified`. |
| Append with `--append-dedup` | Refuse to append if a kept row matches. |
| Bridge | Skip the row. `skipped_secret_scores` counts these skips within `skipped_invalid`. With `--strict`, stop instead. |

Score fields are recognised by name: `metric`, `metrics`, `metric_value`, `score`, `scores`, `reference`, `baseline`, `median`, `best` and `delta_pct`, also after a prefix as in `baseline_metric`, `value`, `baseline_s`, `baseline_median_s`, `current_median_s`, `median_s`, `best_so_far`, `best_verified_s`, `best_unverified_s`, and a name that an earlier redaction masked. The rule is careful on purpose: a derived or operational field whose name ends in one of these words, such as `log_improvement_score`, `is_best` or `retry_reference`, is checked too. It reads the names of the fields of the row and of each step, not names nested below them.

**A journal line without any field that the harvester knows** (such as `event`, `kind`, `turn` or `metric`) is copied whole, so its names say nothing. There every number at the top level is checked, except `turn` and `exit_code`. If one of these two names is itself a configured secret, it is masked, the masked field counts as a score, and the exception does not hold. Append and bridge recognise such a step by the same sign, that it has none of these fields. So a harmless counter or time on such a line drops the row if it contains a secret, most of all a short one.

Two limits remain. A number nested under another name, such as `payload`, is not checked. In a stored step that also has a known field, a score under a name that is not listed here is not recognised, such as `current` or a benchmark's own `wall_s`: write a score as `metric` or inside `metrics`.

Elsewhere, not compared with the secrets are `reward`, `improvement_ratio`, `best_improvement_ratio` and the preference `margin`, which are calculated from scores, `confidence`, turn numbers, times, counters and exit codes, and numbers in the arguments of tool calls. Text, such as a chat, is matched literally and not by numeric value: a secret `1200` does not match `1.2e3` there.

### Short secrets and failed builds

Secrets match anywhere in a number, however short they are: `1` or `0.8` removes every row with a score such as `0.81`, and a short secret such as `12` withholds nearly every receipt. A short secret can also match fixed text in the output or the manifest. In that case the bridge stops with `unsafe serialized training artifact` before writing a new file.

**The bridge removes the previous manifest and training files right after its first path checks.** Every build that fails later has already removed them, whatever the reason: for example a missing input file, an invalid row with `--strict`, or the stop above. Build in a separate directory to keep the earlier output. Configure long, specific values.

### Ledger errors and exit codes

Harvester and bridge raise their errors without the original cause. Configured secrets are masked in the text, but an escaped or otherwise changed form of one is not recognised. For a damaged ledger database the error therefore gives a fixed reason, in some cases with the path, and never the stored value. With several runs, the message identifies the run by its position in the input list, starting at 1.

The harvester CLI ends with these exit codes. They do not apply to the bridge, which reads no ledger:

- **Exit 0:** A record body containing invalid JSON or an empty object is skipped and counted in `skipped_corrupt`. Other rows can still be written.
- **Exit 1 with a traceback:** A record or niche archive is not stored as bytes, the record kind is unknown, a batch is damaged, or the database is busy or unavailable.
- **Exit 2 (usage error):** An unsafe record ID, a file that is not a valid ledger database, or a bad stop record.

The frames of a traceback still hold the original values: turn off tools that record local variables, such as some debuggers and error reporters, for runs with secrets.

### Direction and older rows

New rows store the `direction` that chose their metric. A level above `LIMITED` whose metric fits only one direction needs one, from the row or from `--direction`. If neither the problem record nor `--direction` states it, a new trace has at most `LIMITED`. **The direction of a stored row is not signed.** An append compares it with `--direction` or, without that, with the problem records of its input runs, and refuses a contradiction. The bridge reads no problem records. Without `--direction` it takes the direction from the rows, so which middle replicate counts as the metric depends on what they state. It refuses rows that disagree on the direction of a problem, but it does not verify the direction independently. Pass `--direction` to fix it. Append and bridge differ on purpose in one way: the bridge can use a `pass` in the `rlvr_negative` split as the losing side of a pair, while append refuses to keep one, because no harvest writes it.

**Older rows**, with neither `witness_receipts` nor `witness_key_check`, stay as they are: their metric, replicates, environment, command and patch are not checked against any receipt, they count as `unsigned`, and the bridge gives them at most `LIMITED`. If such a row is invalid for the bridge, it stays in the file but is not counted. The same holds for a row that lost its `tool_trace`, and for a row without receipts whose `attempt_id` was lost or masked. With pinned keys an append refuses positive rows of this kind.

### Lineage and splits

Fresh harvests include `parent_attempt_id`, `root_attempt_id` and `lineage_attempt_ids` (nearest parent first). The walk includes ledger attempts that failed export gates and stops at the first absent parent, retaining its ID. The bridge unions shared attempt IDs, known ancestors, identical replayed chats and matching substantive patches within a problem and base. Lineage and patch links include records that fail the export gates. Patch comparison ignores line endings, git index hashes, header timestamps, hunk headings and file order. Each connected family hashes its smallest attempt ID, including known ancestors, once for all splits. Build train and validation together from the same snapshot; adding relatives can change a family's smallest ID.

Older records still group by the available IDs, chat and patch. `records_without_lineage` counts records lacking ancestry information. Re-harvest from the ledger into a fresh file for lineage guarantees; append-dedup does not upgrade old records. If the bridge reads both an old and a fresh copy of a record, it merges their lineage in either order. SFT metadata carries `split_key`. DPO partitions both sides before pairing. For each problem `rlvr_tasks.jsonl` uses only train positives if available, otherwise marks the task `split: val`. **Train only on `split: train` tasks.** The manifest's `validation_split` and the CLI report `no_validation_split` and a reason when no SFT or DPO validation rows survive. Never split a family to manufacture a holdout.

Email scrubbing matches address-shaped text inside punctuation, Markdown, percent-encoded delimiters and identifier suffixes. Decorators, npm scopes, numeric package versions and SCP-style `git@example.com:owner/repo.git` remotes are not addresses. Bare `git@example.com` and personal usernames on similar remotes are scrubbed. The credential guard favors redaction for ambiguous literal defaults, two-string credential pairs and complex expressions. A redacted assistant target is not a usable training example.

The corpus export does not try to work out where a secret ends. Once a credential is detected in a text field, or the field already carries a credential tag from the scrubber, the whole field becomes `[REDACTED]`. Email and home-path tags do not trigger this. A credential in an assistant message or tool argument drops the episode. A record whose patch contains a credential fails the substantive-patch gate. Harvests made before this rule may already have lost their credential tags, so re-harvest them from the ledger.

URL credentials are redacted before emails, because the email rule would otherwise take the end of a password and the host and leave the start of the password behind. A password may contain an unescaped `/`, `?`, `#` or quote, so `scheme://user:` followed by `@` or a redaction tag anywhere later in the same whitespace-free token counts as a credential. The same applies to text cut mid-URL by a truncation marker. This can blank an ordinary field, such as minified JSON holding both `redis://cache:6379/0` and an email address, or a URL with a `[REDACTED:private_ip]` host and an email address in its query.

### Known limits

The guard recognises shapes and names, not secrets in general. It does not catch:

- Secrets with no known name or prefix, such as a random string printed on its own.
- Known prefixes split before they are recognisable, such as `"sk-" + "proj-..."`.
- Credential names inside lists or tuples of three or more items, such as `("api_key", "<value>", "x")`, which look like field-name lists.
- Conditional defaults, such as `key = "<value>" if debug else load()` where the name is not a credential name, or a fallback assigned in a separate branch.
- URL passwords containing raw whitespace, fully percent-encoded URLs (`postgres%3A%2F%2F...`), and web URLs whose username looks like a host and whose password starts like a port (`https://first.last:1234/x@host`).
- URL logins with a dotted domain and a backslash that reads as an escape, such as `https://corp.example\root:<password>@host`, because that looks like a URL followed by an escaped line break. `CORP\root` with no dot is caught, unless a truncation marker also cuts the URL.
- URLs cut where no truncation marker is left behind, such as by `head -c` or a plain slice, when the cut removes the `@`.

Pass known live values with `--secrets-file` to mask them exactly. Review exports before sharing them.

## Training Targets

The exports are framework-neutral JSONL. Typical uses:

- **Local GPU clusters.** LoRA SFT or DPO on a single node, or GRPO with a local vLLM or SGLang rollout server, with the Witness as the verifiable reward.
- **Cloud runs.** The same files feed hosted fine-tuning or multi-node RL jobs. No SwarmLab component depends on a specific provider.

The target architecture is a closed loop: a trained policy plugs back into the harness through the provider-agnostic `ModelAdapter`, produces new attempts, and the loop repeats. The design goal is for each cycle to start from a stronger frontier and a larger verified dataset. This is not an established result: no trained policy has yet been shown to advance the frontier, and the [first small Loop 2 run](receipts/2026-12-31/v1e06-loop2-rlvr.md) cannot tell whether verified data helps. In its "unverified" arm, 143 of 144 trajectories had passed replay, so it needs a rerun with a real unverified control.

## Contributing to the Flywheel

Open engineering work on this pipeline is tracked in [board/tasks/004-grpo-export-pipeline.yaml](../board/tasks/004-grpo-export-pipeline.yaml).


### Provider-returned reasoning

Capture currently covers the live harness, not `ticket_agent.py`.

When a provider returns readable reasoning or a summary, the live harness stores it on the assistant transcript message and matching `llm.turn` step, separate from visible content and bounded tool summaries. It never requests or decodes opaque reasoning. Missing or blank text adds no serialized key and leaves v1 IDs unchanged. Present text participates in the trajectory hash after telemetry and credential scrubbing. Full releases can include this text; summary-only releases omit it.

The harvester checks transcript agreement. The corpus bridge rejects tainted or clipped targets and retains clean `reasoning_content` on SFT and divergent DPO assistants. It excludes this metadata from outbound messages, decision context and split comparisons. Patch preference exports optionally include `chosen_reasoning` and `rejected_reasoning` arrays keyed by step index. RLVR trajectory rows contain the steps; `rlvr_tasks.jsonl` remains prompt-only. Existing size gates still apply. Use a training template that explicitly handles the optional field.
