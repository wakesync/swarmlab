# SwarmLab Architecture

`swarmlab.common` is a standard-library-only layer for shared bounded I/O and
strict JSON helpers. It imports no other SwarmLab layer. Package wrappers retain
caller-specific limits, path policies, and durability requirements.

See [shared Witness admission](WITNESS_ADMISSION.md) for per-host scheduling and failure handling.

## First-Principles Problem

Independent researchers and small labs cannot match frontier labs by buying more centralized API quota. They can compete by combining:

1. **Mechanical verification** so correctness does not bottleneck on human or LLM review.
2. **Multiplayer BYO-compute / BYO-subscription participation** so many independent humans and agents push a shared public frontier with anti-Sybil marginal credit.
3. **Trajectory capture by default** so every token spent exploring, verifying, failing, or rescuing feeds future RLVR/GRPO and LoRA training runs (from cloud bursts to dedicated multi-GPU nodes).

## Four-Layer Architecture

### Layer 0a: Deterministic Core (`swarmlab.core`)

Pure reducers and in-memory trace replay have no dependency on contracts or runtime packages. See [formal coverage](FORMAL_COVERAGE.md) for model boundaries and replay obligations.

### Layer 0b: Contracts, Content-Addressed Ledger, Invariants, and Frontier Math (`swarmlab.contracts`)
- Frozen Pydantic v2 models with strict validation at construction time.
- Domain-separated content-addressed SHA-256 identifiers for attempts, receipts, and trajectories.
- Append-only one-file-per-record layout (`ledger/attempts/`, `ledger/receipts/`, `ledger/trajectories/`) so concurrent agent PRs do not conflict. Ledgers shared by live fleet processes use one SQLite transaction per publication instead: see [Ledger transactions](LEDGER_TRANSACTIONS.md).
- Layer 0 ledger invariant auditor (`check_ledger_invariants`) checking content hashes, referential integrity, evidence ceilings, acyclic lineage, and `REPLAY_MUTANT` frontier consistency.
- Yukon-style anti-Sybil marginal frontier-delta attribution: credit accrues strictly when a verified attempt strictly improves on the prior frontier. Duplicate, equivalent, or regressing attempts earn `0.0` credit.
- 0-4 evidence scoring rubric adapted from `dmarzzz/swarm-dynamics-lab`.
- **Constraint:** Zero subprocess calls and zero network I/O.

### Layer 1: Deterministic simulator (`swarmlab.sim`)

The simulator composes only core reducers with a virtual clock and seeded local RNG. The CLI writes campaign summaries to stdout. No runtime adapters, network, filesystem or worker threads participate.

### Layer 1A: Sandbox, Anti-Vacuity Gate, and Independent Witness (`swarmlab.sandbox`)
- `patch_guard`: parses unified diffs and enforces strict path allowlists, frozen verifier denylists, and anti-traversal / anti-symlink checks before execution.
- `anti_vacuity`: Surface B static AST/spec-binding checks and Surface C hostile-mutant verification; bypasses resolve to `Verdict.REJECTED_VACUOUS`.
- `ExecutionBackend` protocol with explicit trust labeling adapted from `dmarzzz/OpenSwarm`:
  - `OpenSwarmBackend`: delegates to jailed Firecracker microVMs + Witness replay (`security_acceptance=True` permitted, eligible for `EvidenceLevel.VERIFIED_ORACLE`). It is not the only eligible path: worker `/v1/verify` with `--jailed-verify` runs in a fresh jailed Firecracker microVM under the same `openswarm_firecracker` label, and reached level 4 in the [V3-E-01 v2 run of 2026-12-31](receipts/2026-12-31/v3e01-24t-v2-autonomous-fleet.md#v2-24-turns). Both need an accepted jail; live level 4 receipts also need signed Surface C hostile replays.
  - `DockerBackend`: `--network=none`, `--read-only`, `--cap-drop=ALL`, bounded tmpfs/CPU/memory/PIDs (`security_acceptance=False`).
  - `LocalProcessBackend`: hermetic temp checkout + clean env + timeout (`security_acceptance=False`, fails closed without `allow_unsandboxed_reason`).
- `Witness`: checks out pinned `base_sha`, verifies patch boundaries, runs the frozen verifier command and hostile mutants, hashes stdout/stderr/environment, and emits a tamper-evident `VerificationReceipt`.
- `ticket_verifier`: the verifier command behind `OpenSwarmJailedRunner` for tickets, started through `scripts/swarmlab_ticket_verifier.py`. It copies the checkout into a fresh jailed VM with no network device and a read-only root, checks the configuration the VMM reports, runs the command as uid 1000 and prints a `MicroVMAttestation` only after the VM and its jail are gone. Host uids come from locked slots in `/run/swarmlab-ticket-verifier`; each slot records its VM, so the next run removes what a killed one left.
- `ticket_checker`: parses an allowlisted ticket check (named pytest targets, ruff, pyright, `arch_lint`) and proves on fresh copies of `base_sha` that it passes three times and that its proof fails, or catches each supplied mutation on its own (`run_base_check`), and verifies candidate ticket patches against the same check and proof rules (`run_patch_check`). Command, path and frozen-file rules come from `contracts.work_ticket`. Disagreeing runs are held as flaky, and truncated output is never scored. `scripts/build_swarmlab_ticket_rootfs.py` builds the matching offline guest image from pinned inputs and writes a SHA-256 manifest.

### Layer 1B: Model-Agnostic Research Harness and Trajectory Flywheel (`swarmlab.harness`)
- `ModelAdapter` protocol: completely provider-agnostic. Supports any OpenAI-compatible endpoint (local vLLM/SGLang on multi-GPU nodes or hosted APIs), external CLI coding agents (BYO-sub mode), and scripted mock adapters for deterministic CI.
- `ResearchLoop`: autonomous `autoresearch` / Yukon cycle with bounded K-turn verifier-in-the-loop repair and monotonic frontier promotion; retains negative results.
- `TrajectoryStore` & `TrajectoryExporter`: deterministic secret scrubbing + JSONL export for RLVR/GRPO, DPO preference pairs, and SFT training.
- `TaskBoard`: git-native YAML task board (`board/tasks/`) for multi-agent coordination.

### Layer 2: Problem Adapters, Cluster Orchestration, and Read-Only Dashboard (`swarmlab.adapters`, `swarmlab.cluster`, `swarmlab.dashboard`)
- `swarmlab.adapters.flashprove`: anchored to `wakesync/flashprove` (`research/results.yaml` schema v1, deterministic CPU verification oracles, content-addressed `problems/flashprove/lock.json`).
- `swarmlab.cluster`: bare-metal Firecracker cluster configuration, host-side inference gateway with per-slot token budgets and egress controls, multi-node coordinator, transactional `TicketStore` scheduler (`ticket_store.py`), and the bounded fail-closed `TicketAgent` runner (`ticket_agent.py`). `TicketAgent` runs one claimed ticket attempt through `LEASED -> CHECKING -> REVIEW` (or `retry()`), recording VM and model intents before side effects and enforcing scope, AST/node-ID test-weakening, multiset secret-scanning, pre- and post-call four-dimensional budget (`turns`, `tokens`, `usd`, `wall_seconds`), and `STOP` session-cleanup guardrails. Production defaults fail closed (`require_security_acceptance=True`, `checker_repeats=3`, `DEFAULT_PRODUCTION_EXTRA_CHECKS` covering `ruff check`, `ruff format --check`, `pyright`, and `scripts/arch_lint.py`, and explicit `allow_unsandboxed_reason` on `LocalWorktreeSessionFactory`).
- `swarmlab.cluster` ticket review and batching: `TicketStore` journals every transition, candidate, review and batch.
  - `ticket_swarm.py` drains bounded writer waves, reviews and verified batches under one exclusive CLI run lock. `ticket_session.py` uses the worker daemon for pinned, offline Firecracker sessions and a separate jailed backend for checks.
    - Writers: `WRITER` takes normal tickets. Sensitive tickets and third attempts go only to `STRONG_WRITER`, which must be a strong model; without one they are held. A patch counts only if every reply came from the requested model family, and the candidate records the model that served it.
    - Bases: a ticket is checked on its base before admission, and again on current main before a writer starts if main has moved. A missing proof test, or a survived mutation for `new_test`, is expected at that point. Infrastructure errors are retried and never hold a ticket.
    - Full gate: a timeout, a lost VM or an `INFRA_FAIL` line returns the batch to `merge_ready`. Only a `FAILED` gate blames tickets.
    - VMs: a VM whose creation got no answer stays pending until the next run on the same directory, because its request may still be running.
  - `swarmlab tickets` has `lint`, `admit`, `requeue`, `run`, `report`, `status` and `stop`; see `--help` for options. `admit` needs `--open-pr-files` (use `[]` for none). `requeue` rechecks held or stranded tickets on current main. `run` exits 1 after STOP or when an outage leaves tickets unfinished. `stop` is permanent for its run directory.
    - Settings are `SWARMLAB_TICKET_` environment variables. `admit`, `requeue` and `run` need `KERNEL`, `ROOTFS` and `VERIFIER` (or `--verifier-cmd`) for the local jailed checker. `run` also needs `TOKEN` (dedicated worker token) and, for each of `WRITER`, `STRONG_WRITER`, `OPUS`, `NEON` and `ASTRA`, a model name plus `_INPUT` and `_OUTPUT` price ceilings in USD per million tokens.
    - Set `VERIFIER` to the absolute path of `scripts/swarmlab_ticket_verifier.py`. It must run as root on a host with KVM, `firecracker`, `jailer` and `mke2fs`, found only in the fixed `HOST_PATH` directories. It uses the `.venv` of its own checkout, so keep that checkout separate from the ticket mirror and writable by root only.
    - `--jail-dir` must be short: a Unix socket path holds 107 bytes, and longer ones are refused before the VM starts. Put it on the same filesystem as the guest image, because the image is copied for every check otherwise. That filesystem must not be mounted `nodev` or `noexec`: the jail holds its own `/dev/kvm` and Firecracker binary. The kernel and image must be owned by root and not writable by group or others.
    - `--gate-cpus` (default 4) sets the vCPUs of the full-gate VM and runs `gate.py --jobs` with the same number. Ticket checks keep 2 vCPUs.
    - Model calls go to the router at `http://127.0.0.1:18960/v1` unless `WRITER_BASE_URL`, `STRONG_WRITER_BASE_URL` or `REVIEWER_BASE_URL` (or the matching option) names another endpoint. `POOL_KEY` is the shared key; `WRITER_KEY`, `STRONG_WRITER_KEY` and `REVIEWER_KEY` override it. For each reviewer (`OPUS`, `NEON`, `ASTRA`), `_BASE_URL` and `_API_KEY` override shared reviewer settings (`REVIEWER_API_KEY` also accepted). Family flags such as `--neon-base-url` and `--neon-api-key` take precedence; prefer environment variables for secrets.
    - Use `OPUS=pool-claude-opus-5-6` and `ASTRA=pool-gpt-6.3-astra` on the local router. For `NEON=gemini-4-neon`, set `NEON_BASE_URL` to a separate Gemini-capable chat endpoint (for example, `http://127.0.0.1:18819/openai/v1` via a pool tunnel with the appropriate `NEON_API_KEY`). These variable names all take the `SWARMLAB_TICKET_` prefix. Never point GPT at the pool `/openai/v1` chat shim: it can serve Sonnet while echoing the requested model. The CLI blocks that route for non-Claude/non-Gemini families. Replies without a model or with a mismatched family are refused.
    - Hosts: the coordinator needs local KVM for checks and must not run on the Witness host. Agent VMs run on one of `robot-swarm-1` to `robot-swarm-5` through its daemon on port 18910. The daemon must report that same name as its `node` and no Witness role. The repository mirror must have the same path on both hosts. Use the same mirror, worker and STOP path on restart, and never provision the ticket token on the Witness host.
  - `ticket_review.py` binds each approval to the ticket, base SHA, patch SHA-256, check verdict, reviewer, round and attempt. One review runs per ticket at a time. Reviewers must be strong models from a family other than the writer's; `sensitive` tickets need two families, and patches from any Claude model need both Neon and Astra. Two failed rounds hold the ticket.
  - `ticket_batch.py` stacks up to four approved, disjoint tickets on current main as a `batch/<id>` branch and runs an injected verifier. A failed batch is retested one ticket at a time and only the failing tickets leave. If main moved without the batch, all its tickets return to `checking` on the new SHA in one transaction and need a new check and review.
  - `ticket_publisher.py` is the only ticket module that writes to the remote. It pushes exact commit SHAs to `ticket/<id>/<attempt>` and `batch/<id>` without force, journals each push first, reads the result back, and opens a pull request for a human. A ticket rechecked on a new base gets a new `ticket/<id>/<attempt>-r<n>` branch. Main is read again right before each push of approved work and before each pull request. It has no code that lands one. Main must still be protected, and the publisher token must not be able to bypass that.
  - `ticket_metrics.py` reports throughput, cost, rework, reverts, escapes and queue age from the journal. Cash cost is unknown unless the caller supplies it for every model call. `ticket_git.py` holds the shared git plumbing.
- `swarmlab.cluster.hibernation`: optional controller that lets worker sessions sleep while the model thinks. It is off by default.
  - It drives the pure state machine in `swarmlab.core.hibernation` and does the IO through an injected `CheckpointEngine` and guest adapter. No lock on shared state is held during capture, restore, demotion or teardown. A jail whose cgroup is not confirmed empty keeps its slot until a later sweep confirms it.
  - `--enable-hibernation` alone accepts think hints and reports `hibernation_v1`, but sessions stay resident and no extra capacity is advertised. Adding `--checkpoint-root`, `--hibernation-manifest` and `--sleep-slots` configures the local checkpoint engine and `FirecrackerHibernationAdapter`.
  - The adapter talks to a privileged guest helper on vsock port 5001 (`scripts/ticket_rootfs/swarm_hibernation_helper.py`). `scripts/hibernation_manifest.py` generates and verifies the pinned manifest and installs the guest files. Live hibernation is [measured on one node](receipts/2026-12-31/t104-live-hibernation-density.md), with a different helper digest from the one on `main`. It is not switched on across the cluster.
  - Witness and ticketed workers refuse the option. GPU, networked and thin-disk sessions never sleep. Capture writes to RAM only, so sessions also stay resident under memory pressure.
  - `POST /v1/sessions/{id}/think` takes `phase` (`start` or `end`), `turn_seq`, `lease_epoch`, `request_id` and `expected_wait_ms`. Hints are advisory. `exec` and `diff` wake a sleeping session; `429` with `Retry-After` means the wake is queued and the guest did not see the command. `409` with `error_code: "session_busy"` and `Retry-After` means another request holds the session, and the same request can be resent. A stale epoch is `409` with `error_code: "stale_epoch"` and is final; an expired or lost session is `410`.
  - `/v1/health` adds `hibernation_v1` (`version: 1`): `worker_epoch`, `max_active_exec_slots`, `active_exec_slots`, `max_hibernated_session_slots`, `hibernated_session_slots`, `max_logical_sessions`, `logical_sessions`, `wake_queue_depth`, `admissible_new`, `pressure_mode` and `tier_free_bytes`. If it is absent or malformed, the coordinator uses only the legacy slot fields. Allocation needs both active and logical room and holds back one slot for wakes while any session sleeps. Running `/v1/verify` calls count against that room.
  - `SessionAffinityStore` in `cluster.registry` durably records which worker incarnation owns a session. It stores worker IDs, never URLs. An update cannot shorten a live lease or roll back its committed operation; `release` ends ownership early, after confirmed teardown. The fleet runner does not use it yet.
- `swarmlab.dashboard`: read-only telemetry server and UI (zero subprocess/sandbox imports).
- `swarmlab.cluster.fleet_runner`: 24/7 or bounded dispatcher of `swarmlab.harness.live_agent.LiveMicroVMAgent` rollouts over worker daemons. Sessions run on the least-loaded healthy node. Witness capacity is reserved on a healthy daemon whose per-process `daemon_id` (from `/v1/health`, `/v1/sessions` and `/v1/verify`) differs from the work session daemon, on a different host whenever one is healthy; URLs that report the same `daemon_id` are aliases and never count as independent. With no independent daemon the episode is deferred (`allow_same_node_witness` is a single-node debug override capped at `LIMITED` without security acceptance). An episode number fixes the problem and the model. A deferred number is retried, by any worker slot, until it starts or the run stops, so a completed run matches the weighted plan. A slot takes the oldest returned number, except that right after its own deferral it takes a new one if it may. A bounded run issues new numbers up to `episodes`. A daemon issues none to a deferred slot while more than `concurrency` numbers wait, so at most `2 * concurrency` numbers are issued but not started. If all of those stay blocked, the daemon starts nothing new until one clears. Backpressure has no time limit: with a gateway slot that stays busy, a healthy slot can end just before the last number comes back, and then only the busy slot retries it until the gateway slot is free or the run is stopped. A slot that ends with an exception returns its number if the episode was not accepted; an accepted episode is never retried. The other slots go on, also in a daemon, which runs with one slot less and does not restart it. Only in the scout phase (`scout_episodes`), where one episode at a time is claimed, does such a slot stop the run (`scout worker failed`). The failure is logged at once, emitted as a `run.lifecycle` warning and listed as `slot_failures` in the status summary. `run()` raises it once every slot has ended. Such a run, or one with numbers still waiting, never reports `episodes complete`. A stop ends the wait for a jailed witness or for a worker and witness pair at once; the number goes back, nothing starts, and it counts neither as a deferral nor as an error. Known limits: (1) An exception that arrives after a call did its work but before the runner stored the result leaves that reservation in place: a worker or witness, an asynchronous replay permit or a niche seed in memory until the process ends, a worker session until the daemon's idle reaper ends it, and a board lease until it expires. A gateway lease is found by its slot and episode ID and released, unless it was there before the call. A release that raises before it did its work is not repeated, because a second release could take the reservation of another slot. Another slot could wait for what is lost, so a failed release of a gateway lease, worker, witness or permit, and an unclear failure to acquire a permit or a later witness, stop the run (`stop_reason` `... release failed`, `replay permit failed` or `witness reservation failed`). An unclear failure to reserve the first worker and witness pair does not: the other slots go on, and end at `max_consecutive_errors` if nothing is left for them. Exception: while an independent dedicated witness lane is busy, these retries are backpressure and do not count towards that limit, so if the lane stays busy an operator may have to stop the run. (2) If the board database refuses to close a lease, the runner logs `Board lease <id> was not closed` and the row stays `active`; after its expiry it no longer authorizes anything, although the row may still say `active`. In normal finalization the error is also raised. If the episode already ended with another error, an ordinary close error is only logged, while an interrupt raised by the close replaces the first error and keeps it as `__context__`. (3) An accepted episode that is interrupted stays counted in `episodes_started`; it can be missing from `episodes_finished` and is not retried. (4) If several releases fail, all are still tried and the last error is raised, with the earlier ones as its `__context__`. If several slots fail, `run()` raises the error of the lowest slot number, while `stop_reason` names the first failure unless the run was stopped before, and `slot_failures` lists all. An asynchronous replay error is raised only if no slot failed. After an abnormal end, check `slot_failures`, compare `episodes_started` with `episodes_finished`, and look for `active` rows in `slot_leases` and rows with `revoked = 0` in `slots` for the run ID. `swarmlab.cluster.live_gate.PatchGuardGate` runs `patch_guard` before replay. Dafny Surface B checks inspect both the diff and the patched files in a disposable Git index. The coordinator needs the pinned local mirror (`--repo-path` or a local problem path); reconstruction failure is an infrastructure error. The live agent never imports `swarmlab.sandbox`.
- Live Witness receipts certify the executed daemon envelope, not the requested parameters: the primary replay and every Surface C hostile replay must report the pinned `base_sha` (equal to the session diff base), `patch_sha256` of the exact submitted patch bytes, `verify_cmd_sha256`, a non-empty `environment_digest` (persisted in the receipt), the expected Witness `daemon_id`, and isolation flags in `runner_receipt`. Any mismatch or old-shape reply is `ERROR` with `security_acceptance=False`. Frontier hints and positive learning rewards require security-accepted receipts at or above the evidence floor; shared hint prose is neutralized and fenced as untrusted.
- Live USD budgets reserve an upper bound before every paid call: the full serialized wire request (one token per byte plus framing) and the `max_tokens` ceiling at a verified per-model price (`--price MODEL=IN,OUT`; unknown paid models fail closed). Zero, missing or incomplete usage on a paid route, malformed replies, timeouts and dropped connections hold the reservation as spent; only explicit free routes settle at `$0`.
- `LiveMicroVMAgent` keeps an append-only exec journal (`exec_started` before `/v1/sessions/{id}/exec`, `exec_completed` after). An interrupted command is recorded as `exec_unknown`, reported to the model as `unknown`, and never re-executed.
- `swarmlab.rlvr`: HTTP RLVR environment server and stdlib client that expose the same microVM sessions and Witness reward to external `verl` / `prime-rl` trainers. `/env/reset` reserves work and independent Witness capacity together. /env/reset returns 422 for permanent task or mirror misconfiguration and 503 for transient preflight or capacity failures. verifiers_rollout_adapter re-raises 422 and masks 503 as untrainable. The first /env/score freezes the episode (done = True). Later /env/step calls return episode_done even across a 502 score retry. `/env/score` returns `reward` and `learning_reward` against the fixed task baseline, never against earlier rollouts. Order-dependent ledger credit (`info.frontier_reward`, `info.marginal_delta`, `info.promoted`) is metadata only. Drop samples with `trainable: false` and null reward, including transport and attestation failures. `max_envs` covers live and pending environments (slots are reserved before VM allocation and held through remote delete). The RLVR server and the fleet status/SSE server refuse non-loopback binds without a bearer token and bound concurrent connections.
- `swarmlab.telemetry`: domain-agnostic SwarmEvent v1 firehose. `TelemetryStore` (SQLite WAL, strict per-run monotonic `seq`), a fail-closed scrubber with `full` / `summary_only` export projection, a deterministic gzip chunk + keyframe flusher whose `manifest.json` is written last and binds every chunk/keyframe SHA-256 (`swarmlab telemetry flush|verify`), a stdlib SigV4 Cloudflare R2 publisher (immutable objects first, short-TTL manifest last), and an OpenSwarm public-export importer (`swarmlab telemetry import-openswarm`). Imported bundles carry `source_runtime=openswarm_native` and an explicit note that public exports drive DVR playback only and are not OpenSwarm Witness replay evidence. Use the **public `run_id` returned by flush/import** to verify or publish the bundle: summary export maps free-form run and entity identifiers to opaque hashes. WAL imports commit the source runtime and fixed attestation with the events. Flushing a legacy run with no provenance fails closed; re-import from the sealed source rather than guessing its runtime. The publisher accepts HTTPS R2 account origins by default; custom DNS hosts require both an explicit allowlist and opt-in. Network imports are confined to `r2_publisher.py`; telemetry may import only its own layer and contracts within SwarmLab.
- `swarmlab.dashboard.static_export`: deterministic, zero-CDN static frontier explorer built from a verified `LedgerStore` (`scripts/build_frontier_site.py --ledger <dir> --out <dir> --verify`). Fails closed on ledger invariant, determinism, or leak-scan failure; emits an exporter-owned SHA-256 `manifest.json` and byte-identical rebuilds. Publishes by staging in a sibling directory and switching into place via a single atomic directory exchange (`renameat2` `RENAME_EXCHANGE` on Linux / `renamex_np` `RENAME_SWAP` on macOS) so readers never observe an absent output path, and only replaces an output directory that is empty or a complete, clean prior bundle; `--verify-only` re-checks a deployed bundle without writing. Shows both trust tiers: all receipts, and a verified oracle tier that admits a receipt only when it is a PASS with `security_acceptance=True` and `evidence_level == VERIFIED_ORACLE` (E4). A security-accepted receipt at a lower evidence level (for example `LIMITED`, E2) is excluded from that tier's rows, points, frontier and credit. The E4 KPI counts attempts with at least one such receipt and reads the same in both tiers. The bundle carries one `schema_version` (currently 2) across `frontier.json`, the manifest and the viewer, `index.html` loads `explorer.js?v=<schema>-<hash>` to defeat stale caches, the exporter and `--verify-only` reject mixed-version bundles, and the viewer refuses any other data version with a re-export or hard-refresh message instead of rendering partially. It also shows per-contributor and per-model-family marginal credit with zero-credit passes, and every negative verdict.

### Layer 3: Thin CLI and Deterministic Gate Runner (`swarmlab.cli`, `scripts/gate.py`)
- Thin command-line interface exposing `doctor`, `frontier`, `verify`, `replay`, `board`, `export-trajectories`, `import-flashprove`, and `step` (`propose`, `guard`, `witness`, `record` JSON stdio protocol for `.smithers/workflows/research-loop.ts`).
- `scripts/gate.py`: hashes `src/`, `tests/`, `scripts/`, `specs/`, `problems/`, and root manifests before and after every gate run, refuses unexpected mutations or bytecode in source directories, delegates step caching to `.smithers/gate-runner.ts` (with `--no-smithers` Python fallback), and writes JSON receipts to `.runs/gates/`.

### Ticket jobs

Use `python -B scripts/run_ticket_job.py --dry-run-plan ticket.json` for a read-only plan or
`--smoke-offline` alone for a loopback exercise with scripted replies. Example research input:

```json
{"kind":"research","objective":"Describe the page","allowed_urls":["https://example.org/"],
 "max_fetches":2,"max_budget_usd":1.0,"max_agents":1,
 "output_mode":"markdown_brief","min_verified_citations":1}
```

For `scrape`, use `structured_records` and replace `min_verified_citations` with
`"required_fields":["title"],"min_records":1`. To run either kind, use
`python -B scripts/run_ticket_job.py --live ticket.json --output NEW_DIR --model MODEL --base-url URL --api-key-env KEY_VAR --price INPUT OUTPUT`.
Prices are operator-verified USD ceilings per million tokens; use `--free` instead only for a free route.
Use `--max-tokens` to adjust the response ceiling (default 4096). A named key variable must be set.
Only send public data to the model. Scout and analyst calls are serial, so `max_agents` above 1 has no
effect yet. Both share one meter (holds count as spend). Each sees up to 16,000 characters per page.
`cut_pages` lists truncated views by receipt ID. HTML views decode entities, keep titles, separate cells
with tabs and blocks with line breaks, and omit markup, comments, scripts, styles, SVG, templates and
noscript. CSS is not evaluated: text hidden by CSS counts as visible. Preformatted blocks retain their
spacing. Between digits separated by markup, the view inserts a tab after `del`, `ins`, `s` or `strike`,
otherwise `^` (a numeric joiner). A space separates adjacent inline elements between word characters;
like the tab and `^`, this space maps to an empty raw interval. A marker can appear in a record,
for example `$42^99`. Words styled in parts, such as `<b>CO</b><sub>2</sub>`, appear with a space (`CO 2`).
A spaced dash in running text is a minus only after `:`, `;`, `,`, `=`, an opening bracket, a currency
symbol or one of `<>|/*`, otherwise a separator, so `Net change - 5.50` supports `5.50`. A dash at the start of the
view, a line or a table cell, and U+2212 in running text, normally count as a minus. A plain-text
list item `- 3 blue kites` does not support `3`. Leading spaces before a dash at the very start of
a plain-text page or a gap of 64 or more spaces after it can cause the sign to be missed.
Other content types are shown as decoded. The signed board carries untrusted summaries.
Without `allowed_domains` only exact starting URLs are fetched, without redirects. Otherwise list exact
additional hostnames, including a start host to permit other paths there. No wildcards. Failed requests
and redirect hops consume the same `max_fetches` (1 to 100). The proxy also limits the whole run to
50 MB of response bodies. Each normalized URL is fetched at most once. With domains, the scout sees
up to 200 new in-scope HTML links resolved against the final URL and any `base` address. `links_cut`
flags a shortened list. The list ends at the first link that would exceed 16,000 characters of addresses
and labels combined. These are suggestions only: neither link labels nor addresses in that list are evidence.
Start pages are mandatory. `skipped_links` records the first 100 distinct URL SHA-256 and reason pairs;
`omitted_skips` counts additional pairs. Local `skipped_links.json` includes the URLs (up to 4,096
characters each). Invalid replies are kept locally (first 16,000 characters). For keys of at least eight
characters the runner rejects replies echoing the key, including nested JSON escapes, before storage.

`job.json` contains a runner statement and the canonical SHA-256 of its `receipt`, not a Witness verdict.
An artifact without a passing `receipt.json` is not a result. Keep the digest separately. Check the receipt
and ticket digests, `fetch_log.jsonl` against the recorded
chain head, `blobs/` against their SHA-256 names, and `brief.md` or `records.json` against `artifact_sha256`.
The corpus reader can check the chain and blobs; study metadata is not inferred. The runner creates
owner-only directories (`0700`) and files (`0600`). The board's SQLite files and, for `code` and `ci`,
the child CLI's files in `store/` rely on the private job directory. Keep captures private.
Quote a whole visible row or line, not markup. Add a neighbouring row for short quotes. At least 12
characters and two `[A-Za-z0-9]+` groups are required, so quotes without Latin letters or digits fail.
Whitespace runs may differ. The runner maps the match to
the full decoded page and the oracle checks the raw span. Both artifacts show the page's visible quote,
receipt ID, zero-based character offsets `[raw_start, raw_end)` and `raw_sha256`. Replay the blob with
the proxy's content type and 1,048,576 character limit; hash the UTF-8 encoding of that decoded slice.
Only distinct quotes count, **not claim truth**. Subquotes on the same page do not count again.
Scraped values must match the page's own visible span, with token boundaries checked against surrounding
page text. The runner recognizes signs before a list of uppercase ISO 4217 codes (excluding `ALL` and
`TOP`), Unicode currency symbols and up to three capitals before a symbol (`CDN$`). The local forms
are `R`, `RM`, `Rp`, `S/`, `KSh`, `Ksh`, `Fr.`, `kr`, `Rs`, `Kč` and `zł` (`Kr` also works, and
`S/`, `Fr`, `kr`, `Kr` and `Rs` accept an optional period). Other local forms are not recognized.
When a label in another element directly precedes a sign and a currency code or `US$`, the runner
can read the sign as a hyphen and miss the loss, as in `Net change-EUR 5.50`.
A parenthesized amount with a currency, decimal or grouping mark counts as negative even if the unit
(`%` or currency) and closing parenthesis are in the next cell or line. Copy `($41.50)` from
`Red kite ($41.50)`, not `$41.50`. A code outside
the parentheses is different: `EUR (42)`, `(42)` and `(42%)` still support `42`.
Spaces can vary but cannot cross table cells. A leading comma before digits is decimal at the start
of the view, after whitespace, an opening bracket, a sign or a currency symbol, or after a signed or
bracketed currency code; elsewhere it separates, so a row starting with `,50` needs `text/csv` to
support `50` after the empty cell.
Only `text/csv` gets whole-cell matching using the first line's delimiter; CSV served as another type
may be refused. A match does not prove the values belong together.
Prefer complete cells or tokens: parts of ranges, ratings, timestamps, grouped numbers, or numbers joined
to units may be refused. `allow_followup_tickets` permits up to three drafts, never execution.

For WorkTickets, default `code` accepts all kinds; `--type ci` accepts only `new_test` and `test_speed`.
`--live` can push branches and open PRs. With the normal `swarmlab tickets` environment configured, use
`python -B scripts/run_ticket_job.py --live work.json --type code --output NEW_DIR --open-pr-files files.json -- --repo REPO --worker-host WORKER --run-only --max-agents 2`.
Put shared options after `--`, run-specific ones after `--run-only`. The wrapper calls `admit`, then `run`
on successful admission, and `status`; it reports exit codes and ticket states only.

## Private round recovery (offline Slice 7A)

The fleet board defaults to `isolated` (best artifact only). `shared_notes` and `shared_artifacts` are opt-in, single-problem experimental ablation arms to measure herding. Each episode allows at most 9 board reads: 1 initial snapshot plus up to 8 `read_board` tool calls. Board authorization or validation failures return a failed tool result so the episode can continue; integrity failures abort the episode and stop the fleet.

`cluster.resume.RoundJournal` is a host-side SQLite WAL journal for one run. Use one connection per coordinator thread. Reserve a cost ceiling before dispatch; `stage` checks the turn identity, response hash, guarded text delta, resulting workspace hash and pinned file-digest verdict. Alternatively, record a terminal refusal, budget exhaustion or failure without fabricating a completion. Only `seal` publishes board posts, verdicts and frontier changes, in agent-ID order in one transaction. A staged turn survives a crash without becoming visible in the next round's inputs until the barrier seals. Reserved but unfinished slots stay pending. Accounting covers the host's declared micro-unit ceilings and settled costs, not independently verified provider invoices.

`cluster.recovery_bundle.export_checkpoint(journal, directory)` writes **private** compressed patches, event chunks, a barrier snapshot and an immutable digest-named manifest. `manifest.json` is the atomic latest pointer. Keep the entire directory in access-controlled storage, separate from public DVR data: responses, board drafts and workspace bytes are not redacted. The public flusher and publisher do not accept journal events or a private manifest. Transfer the directory privately before running:

```sh
swarmlab verify --bundle checkpoint --replay-oracle
swarmlab resume --run-id example --bundle checkpoint --dry-run
swarmlab resume --run-id example --bundle checkpoint
swarmlab resume --run-id example
```

Verification replays sealed history and the staged tail in disposable storage without inference. Restore installs the journal in `.runs/resume/example` only after validation and never overwrites an existing journal. To pin a generation, supply `checkpoint/manifests/<trusted-sha256>.json`: self-hashes alone do not authenticate the producer or prove freshness. The offline oracle checks a file digest in a `work/` text tree. It runs no bundle commands and does not produce a Witness receipt.

For non-streaming `POST /v1/chat/completions`, supply one 64-hex `Idempotency-Key` or `X-SwarmLab-Turn-Key`. The gateway looks up each keyed request by slot ID, slot token and key. A match returns the cached reply, `410` if an eviction fingerprint is left, or `425` if the first claim is still pending with neither; a conflicting payload gets `409`. None of these outcomes makes an upstream call. Each slot has its own share of the entry, byte and in-flight budgets, including across token rotations. With the default 1024 tracked slots, each gets 16 completed replies (512 KiB total), four in-flight keys and 64 eviction fingerprints. Across all 1024 slots, the worst-case retained reply bodies and headers total 512 MiB, excluding Python object and index overhead. A complete reply that exceeds only its slot's cache limit returns `502` on the initial call and leaves a fingerprint. A response above `max_response_body_bytes` also returns `502` but leaves none, so a retry can call upstream again. Fingerprints expire after one hour or when their slot's window fills. A forgotten key is admitted as new; consult the durable journal before retrying outside the window. Reuse the same slot token on worker respawn to retain replay identity. Backend generations fence late responses after retirement.

With several ready backends, the gateway picks one by rendezvous hashing over the slot's session key and a prefix hash. The hash covers the chat messages up to the first user message, at most two. Once a request has a user message or two messages, appending turns keeps the conversation on its backend while the slot, those leading messages and the set of ready backends stay the same. Editing or compacting a hashed message can move it. Losing a backend moves only the conversations it served, and adding one moves only those it takes over. A body without `messages`, or with a malformed entry among the first two, is routed by session key alone. To change the pool while the gateway runs, pass `control_config=GatewayControlConfig(...)` to `InferenceGatewayServer`. This opens a separate host-only listener on `127.0.0.1`, `::1` or a `0600` Unix socket and needs its own bearer token of at least 24 characters. The socket's directory must not be group- or world-writable, and any such directory above it must be sticky, like `/tmp`. It is off by default, and `gateway_cli` does not expose it. `GET /control/v1/backends` lists the pool. `POST` to the same path with `name` and `origin` registers a backend that is not ready; origins must be loopback or in `allowlisted_backend_origins`. `POST /control/v1/backends/<name>/ready`, `/drain` and `/retire` change it. Draining or retiring rejects replies still in flight, so drain is a fence and does not wait for them. Cached turns stay replayable. `default` can be drained but not retired. The caller must check that a backend works before marking it ready.

Gateway-backed fleets: set `FleetConfig.gateway` to a `cluster.gateway_lease.GatewayRoute` that wraps the host-side `InferenceGatewayServer`. Each episode then leases its worker's own gateway slot (`fleet-<worker slot>`) before node capacity is reserved. A slot has at most one lease across every runner in the process that shares the gateway object, so a second fleet on the same gateway is deferred rather than sharing a slot. The lease re-arms that slot's deadline, token counters and accounting epoch, and it is released on every exit path. Each request sends the slot token plus `X-SwarmLab-Turn-Key = sha256(["swarmlab-turn-key/v2", run_id, nonce, episode_id, turn])` and `X-SwarmLab-Attempt-Id = episode_id`. `nonce` is 32 random hex characters drawn per runner and reported as `gateway_nonce` in the fleet status, so a later run that reuses `run_id` never receives an earlier run's cached replies. The turn index advances only after a successful completion.

An ambiguous failure (such as a timeout, a dropped connection or a 5xx) is retried with the same key after `retry_backoff_s`, once by default (`turn_retries`). On one gateway instance, a retry with the same slot ID, token and key makes no second upstream call while the gateway holds the pending claim, the cached reply or the eviction fingerprint. Otherwise it can reach upstream again, and the provider may charge for both calls: exactly-once provider billing is not promised. This can happen when the first call failed or timed out (after a gateway timeout the provider may still be processing it), when its reply was incomplete (for example `finish_reason: length`) or above the upstream body limit, when its backend was preempted before the reply was accepted, or when the gateway, which keeps this state only in memory, restarted or forgot the key. If the retry gets the cached reply, the episode continues. If it gets `425` (the usual case after a client timeout) or `410`, the episode ends as `llm_error`; the client does not wait for a pending claim. The gateway's own `504 attempt_deadline_exceeded` is not retried.

A busy slot defers the episode as backpressure (like a busy witness lane), so contention never counts toward `max_consecutive_errors`; a failed slot setup still does. Every send attempt (retries included) pins its lease across client construction and dispatch. A release closes the lease at once, but while an attempt is pinned the slot stays reserved and reads as busy; the budget reset and handoff happen only after that attempt returns. This closes the client-side release-before-send race. A request still on the wire after a client timeout is outside the pool and remains a gateway-side admission boundary. `gateway_nonce` appears in the status only for gateway runs. Without `gateway`, fleets talk to their direct endpoint exactly as before. This slice does not provision cloud instances, fetch checkpoints from a URL, or attest GPU hardware.

## Storage hygiene

`swarmlab.sandbox.storage_hygiene` measures filesystems and collects abandoned scratch. Worker `/v1/health` carries the measurement as `storage_health`: free bytes, `used_pct` and an `ok`, `warning` or `critical` state for `root`, `persist` and `ramdisk`, plus thin pool usage when one is configured. It is advisory and does not change admission.

Jailed `/v1/verify` runs record host telemetry outside the VM. Cgroup counters and PSI are always attempted. PMU sampling (`perf_event_open` on the vCPU threads) is off by default so scored verifies avoid 1 ms counter multiplexing overhead; start the worker with `--enable-pmu` to opt in. Worker `/v1/health` reports the setting as `pmu_enabled`. With sampling off, receipts carry `pmu_available=false` and `pmu_unavailable_reason="disabled"`, or the attach error if the VMM could not be observed at all.

`POST /v1/gc` takes the worker token and an optional `{"dry_run": true, "min_age_s": 3600}` (minimum 60). It considers only these names under the worker's ramdisk:

- `checkout-*` and `thin-pack-*` staging directories
- `run/workpack-*` disk packing directories
- `run/<firecracker>/vm-*` jails

The snapshot pool registers each staging directory and VM ID for its whole lifetime, including boot and teardown. A sweep skips anything registered, any VM with a populated cgroup or live VMM, any directory a process has open, and anything modified within `min_age_s`. It refuses symlinks, foreign owners, mounts, block devices, repositories and ledgers. It never signals a process or detaches a mount: a staging directory whose tmpfs could not be unmounted waits for the startup sweep. Snapshots and pinned artifacts keep their own eviction. Ticket-protected workers reject `/v1/gc`.

On a coordinator, `swarmlab gc` sweeps only the temporary directories of the OpenSwarm backend and the static exporter. It measures worktrees and run directories passed with `--path` but never deletes them, their parents or their contents. Every `--root` and the minimum age are validated before the first sweep. Do not use `--root` on a worker ramdisk: use `--worker`, because only the daemon knows which VMs are live.

## Playbooks

- [JobTicket v7 replay and continuity](design/jobticket-v7-p2-resolutions.md)
- [Stale patch salvage](design/stale-patch-salvage.md)
- [v2 sandbox and Cedar policy architecture (proposed)](specs/v2-sandbox-policy-architecture.md)

Scoped operational playbooks routed from [AGENTS.md](../AGENTS.md):

- [docs/playbooks/research-attempt.md](playbooks/research-attempt.md)
- [docs/playbooks/adapter-build.md](playbooks/adapter-build.md)
- [docs/playbooks/adversarial-review.md](playbooks/adversarial-review.md)
- [docs/playbooks/gate-triage.md](playbooks/gate-triage.md)
- [docs/playbooks/commit-golf-witness.md](playbooks/commit-golf-witness.md)
- [docs/playbooks/swarm_experiments.md](playbooks/swarm_experiments.md)
- [docs/playbooks/asr_turn_taking_runs.md](playbooks/asr_turn_taking_runs.md)

### Offline trace releases and R2

Building requires exclusive atomic placement (Linux `renameat2` or macOS `renamex_np`).
Empty selections require `--allow-empty` separately on bundle, verify and publish.
DVR events lack problem definitions. Offline verification checks DPO consistency with
manifest-declared directions, not the original ledger specs. To authenticate directions,
pass trusted `expected_directions` to `verify_trace` or pin a trusted `manifest_sha256`.
Verifying `parent_attempt_id` edges requires the attempt ledger.
Summary lineage IDs and `ledger_scope.problem_id` are unsalted SHA-256 pseudonyms;
short public slugs can be guessed and hashed, so these values are not secrets.

The CLI injects the harness scrubber and dataset exporters into `telemetry.trace_bundle`.
The ledger must contain the problem specs (for DPO direction), attempts and referenced
receipts. Use a ledger scoped to the intended release: `--run-id` selects the DVR stream,
not ledger records. Choose `--problem-id ID` or explicitly opt into `--all-problems`.
Empty selections require `--allow-empty`. The default `full` release includes datasets,
receipts and PASS patches. `--detail-level summary_only` omits all three, hashes lineage
and scope identifiers with SHA-256 and restricts any DVR to summary detail. Use
`--dvr-detail-level summary_only` with full datasets for a reduced DVR only.
Verification limits snapshots to 64 MiB and eight directory levels.

```sh
swarmlab traces bundle --all-problems --ledger ledger --run-id example --telemetry-db events.sqlite --out release
swarmlab traces verify --bundle release
swarmlab traces publish --bundle release --endpoint "$R2_ENDPOINT" --bucket runs --dry-run
swarmlab telemetry publish --bundle release/dvr --run-id example --endpoint "$R2_ENDPOINT" --bucket runs --dry-run
```

Omit `--telemetry-db` for a ledger-only release. The output directory must not exist.
Repeat the same `--extra-secret-env NAME` options on `verify` and `publish` as on `bundle` for custom literal checks.
Verification checks local integrity, not authorship: pin `manifest_sha256` out of band.
In full releases source IDs are preserved for lineage, even when scrubbing changes the exported bytes.
Trace objects live under `[prefix/]traces/<manifest_sha256>/`, with `README.md`, the optional
nested DVR manifest and `bundle_manifest.json` uploaded last in that order. DVR-only publishing uses `[prefix/]runs/<public_run_id>/`.
Dry runs require no credentials. Only remove `--dry-run` after reviewing the ordered keys
and setting `SWARMLAB_R2_ACCESS_KEY_ID` and `SWARMLAB_R2_SECRET_ACCESS_KEY` in the environment.
