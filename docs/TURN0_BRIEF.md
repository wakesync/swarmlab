# Turn-0 context brief

Prepare a compact prompt block before turn 1. This opt-in helper does not change
agent prompts, execute repository code, verify receipts or grant edit permission.
Only supply history from the relevant task and trust scope. Treat the result as
untrusted data, not instructions. The patch guard remains authoritative.

```sh
python -m swarmlab.harness.turn0_brief --workspace . \
  --editable src --frozen tests --frozen oracle \
  --journal attempts.jsonl --ledger-db ledger.sqlite3 --hotspots profile.json \
  --max-chars 4800 --format markdown
```

Only `--workspace` is required. Repeat `--editable` and `--frozen` for more
paths. `--format json` returns an object with a `markdown` string. The limit
counts characters, including the JSON wrapper and escaping when requested.

```python
from pathlib import Path
from swarmlab.harness.turn0_brief import (
    Turn0BriefConfig,
    build_turn0_brief,
    render_turn0_markdown,
)

config = Turn0BriefConfig(
    workspace=Path("."),
    editable_paths=("src",),
    frozen_paths=("tests",),
    journal=Path("attempts.jsonl"),
    top_n=5,
    top_k=8,
)
context = render_turn0_markdown(build_turn0_brief(config))
```

## Inputs and limits

- `summarize_workspace_map` samples one sorted file per directory before second
  files, preferring shallower directories on ties. Matching paths are marked
  editable or frozen using the patch guard's case-insensitive path and glob
  rules, including directory prefixes and trailing slashes. Frozen matches win.
  An invalid pattern disables all editable labels. Labels describe the supplied
  patterns, not additional verifier restrictions. The walk skips symlinks, `.git`,
  `.venv`, `node_modules`, `target`, `__pycache__`, `.build`, `.runs`, `.cache`,
  `.pytest_cache`, `.ruff_cache`, `.mypy_cache`, `.tox`, `.hypothesis`,
  `.openclaw`, `dist` and `build`.
  The default limits are 160 files and five nested directories. At most 8,193
  entries are inspected; an overflowing directory is omitted, not sampled.
  Supply a non-symlink workspace on a POSIX filesystem.
- `extract_dead_ends` reads UTF-8 JSONL objects such as
  `{"status":"rejected","reason":"frozen file","files_touched":["oracle.rs"]}`.
  It accepts `verdict` or `status`, `failure_reason`, `rejection_reason`, `reason`
  or `error`, plus optional `patch_summary`, `files_touched` and numeric `metric`.
  A failing nested `gate` verdict takes precedence over episode `status` and
  supplies the reason and `touched_paths`. Only the normalized reason determines
  the cluster. Gate paths can be files accepted before a rejection, not the file
  responsible. These and `files_touched` are labelled as patch context only.
  `oracle.verdict` payloads work too. Raw
  `ExecJournal` events from live and ticket agents record tool execution, not
  candidate verdicts. Nonzero tool exits, unknown outcomes, errors and timeouts
  are not evidence against an idea. Infrastructure outcomes are counted separately.
  A test name mentioning a timeout or unavailable resource does not disqualify a
  failure. Supply attempt results or receipts alongside raw execution journals.
- SQLite inputs must be **offline snapshots**. Use a closed, checkpointed
  database, not a live writer. Read-only immutable mode bypasses locking and
  never creates sidecars. Existing journal, WAL or SHM files, detected changes,
  symlink paths and unreadable sources produce notices. Supported layouts include
  ledger `records` receipt bodies, telemetry `events.event_json` and ordinary
  tables with status or verdict columns. Telemetry without a reason contributes
  only its failure category. The two sources count observations independently;
  avoid supplying the same history twice. Counts group normalized causes, not
  attempt IDs. ISO timestamps, temporary run directories, UUIDs, addresses and
  long hex digests are replaced; ties sort by cause.
- `summarize_hotspots` accepts a JSON array such as
  `[{"symbol":"solve","file":"solver.rs","pct":42.5}]`, the same array under a
  `hotspots` key, or lines like
  `42.5% solve solver.rs`. Only finite numbers in the range 0 through 100 count.
  Pass a path via the config or CLI, or decoded rows or text to the helper.
  A supplied profile with no usable rows produces a notice.
- Profiles are limited to 4 MiB and 4,096 rows. Journals use the most recent
  4,096 complete lines within the last 4 MiB. Malformed lines and lines over
  64 KiB are counted and skipped. SQLite scans at most 64 tables in name order,
  using descending `seq` where present, then descending rowid (or primary key
  for tables without rowid). Oversized fields over 64 KiB cause the row to be
  skipped and counted. The 4,096-row and 4 MiB selected-data caps retain the
  bounded sample with a notice. An independent instruction budget limits queries.

Each displayed field is scrubbed before clipping and rendered as single-line
code, with prompt labels and delimiters neutralized. Secret detection is
pattern-based, not permission to expose private data. The assembled output is
checked again before release. Guardrails and source notices are mandatory;
remaining space goes to ranked failures, hotspots and then files. Truncation is
marked. An unsafe final result or insufficient room for required text raises
`ValueError` (CLI exit 2), rather than returning a partial guardrail.
