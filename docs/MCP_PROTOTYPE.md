# User-facing MCP server (prototype)

`python -m swarmlab.mcp` lets an outside contributor work on SwarmLab bounties from any MCP client. The client gets a lease, commits to a patch, reveals it, and receives a signed receipt.

This is a prototype. The bundled bounties are two small combinatorics problems checked by a data-only Witness. No jailed Witness is connected yet.

## Trust boundary

- The server never touches `pool-proxy` and never asks for, stores or forwards OAuth tokens or API keys. Your client uses your own model subscription, and SwarmLab does not see it.
- The server accepts unified diffs and treats them as untrusted. It never runs submitted code in its own process.
- Each server is bound to one configured contributor ID. The server does not verify real-world identity, so the open arena ranks names, not proven identities.
- A receipt signature proves which server issued the result. It does not prove how strong the sandbox was. Read `sandbox_kind`, `security_acceptance` and `evidence_level` for that. Receipts from the bundled Witness say `local_process`, `security_acceptance: false`.

## Run it

```sh
uv sync
uv run python -B -m swarmlab.mcp.demo              # end-to-end check over stdio
uv run python -m swarmlab.mcp                      # stdio server
uv run python -m swarmlab.mcp --transport http --host 127.0.0.1 --port 8765
```

State lives in `$XDG_STATE_HOME/swarmlab-mcp` (default `~/.local/state/swarmlab-mcp`). Use `--state-dir` to change it. The directory holds the SQLite database, the private receipt key (mode 0600) and `receipt_public_key.hex`. Back up the database and key together: the server refuses to start if they do not match.

Schema v2 does not auto-migrate v1. Stop the server, archive the entire old state directory including its signing key, then start with `--state-dir /path/to/fresh-v2` (an empty directory). This resets the ledger and creates a new signing identity. Distribute the new public key.

The stdio principal defaults to `operator`. Set `SWARMLAB_MCP_CONTRIBUTOR` to change it. All writes must use that contributor ID. HTTP binds its bearer to the same principal; without a token loopback is read-only. HTTP writes always require a bearer token.

HTTP serves JSON-RPC at `POST /mcp`, without SSE streaming or MCP sessions. Set `SWARMLAB_MCP_HTTP_TOKEN` (16 characters or more) and send `Authorization: Bearer <token>`. A non-loopback bind refuses to start without it. There is no TLS, so put a TLS proxy in front of any remote deployment.

## Client configuration

Replace `/path/to/swarmlab` with your checkout.

Claude Desktop (`claude_desktop_config.json`) and Cursor (`.cursor/mcp.json`):

```json
{
  "mcpServers": {
    "swarmlab": {
      "command": "uv",
      "args": ["run", "--directory", "/path/to/swarmlab", "python", "-m", "swarmlab.mcp", "--transport", "stdio"]
    }
  }
}
```

Codex CLI (`~/.codex/config.toml`):

```toml
[mcp_servers.swarmlab]
command = "uv"
args = ["run", "--directory", "/path/to/swarmlab", "python", "-m", "swarmlab.mcp", "--transport", "stdio"]
```

## Tools

| Tool | Purpose |
| --- | --- |
| `swarmlab_list_bounties` | Open bounties with metric, baseline, current best, paths and scoring |
| `swarmlab_claim_lease` | Time-limited lease, base files, local check command and commit rules |
| `swarmlab_commit_patch` | Record the hash of a patch before revealing it |
| `swarmlab_submit_patch` | Reveal patch and nonce, then screen and verify |
| `swarmlab_get_receipt` | Status and signed receipt, by `submission_id` or `receipt_id` |
| `swarmlab_leaderboard` | One track: `open_arena` or `attested_evals` |

Unknown arguments are errors. In particular, there is no `model_id` argument.

## Commit and reveal

```text
commit_hash = sha256(patch + "|" + nonce + "|" + lease_id + "|" + contributor_id)
```

Encode as UTF-8, use LF line endings, and end the patch with a newline. The nonce is 32 to 128 characters from `A-Z a-z 0-9 _ -`. Use a new random one each time: a guessable nonce lets others test guesses about your patch. Keep `lease_id` private too.

A lease moves `leased -> committed -> revealed -> queued -> running -> verified` or `rejected`. Unused leases expire. Reveal within 60 seconds of committing or before lease expiry, whichever comes first. A verified result waiting for an earlier commitment is `pending` and frees its active lease slot. Repeating the same call after a lost reply returns the original result. If the Witness crashes, the submission stays `queued` and is retried when the server restarts or the client sends the same call again. After three failures it gets an `error` receipt.

## Screening and limits

Before the Witness sees a patch, the server rejects patches that are over 256 KiB, binary, malformed, outside the allowed paths, on a frozen path, or that seem to contain a credential. The text of a patch that fails this screen is not stored.

Each contributor gets 3 active leases, 20 claims and 20 submissions per hour. The server allows 500 active leases in total. At most 200 accepted submissions per bounty may wait for a receipt, including `pending` ones. Above that, a submission is refused with `pending_full` before it is verified, unless no earlier commitment to the bounty is open. Send the same call again before the reveal time ends. The prototype binds one principal per server, not one per model. A public deployment needs authenticated contributors and its own `DepositLedger`.

## Scoring

The score is `log(old_best / new_best)` when minimizing and `log(new_best / old_best)` when maximizing. It is additive, so splitting an improvement into small patches earns no more than submitting it once. Copies and regressions score 0. A completed passing quorum settles the patch SHA-256 for that bounty across all contributors, even if it earned zero. A later duplicate receives no new timing draw or credit.

In a receipt, `baseline_metric` is the best value at the time of scoring, not the original baseline.

## Leaderboards

`open_arena` ranks contributors by verified improvement. `security_accepted_advances` counts the advances that ran in an accepted sandbox.

`attested_evals` ranks models and accepts only records signed by a runner key the operator lists with `--attested-runner-key`. MCP submissions cannot reach it: they use a separate table, the server's database connections are denied write access to that table, and signatures are checked again on every read.

## Check a receipt

Get the public key from the operator, not from the receipt:

```sh
uv run python -m swarmlab.mcp --verify-receipt receipt.json --public-key <64 hex characters>
```

## Connecting a real Witness

`BountyService` takes any `WitnessBackend`, a callable `(ProblemSpec, Attempt) -> VerificationReceipt`. This is the same shape the research loop uses. The server checks that the returned receipt matches the submission and does not claim more evidence than its sandbox allows. A signature, if there is one, must be valid. A receipt above `LIMITED`, or a `pass` that names a set of hostile checks, also needs a current signed rejection for each of them. A receipt that names a patch or verifier command must name the submitted ones. Otherwise the submission ends as `error` without credit, and the reason is in `failure_reason`. This also applies to submissions that were waiting for a receipt during an upgrade, but receipts that the service had already signed are not checked again. No Witness keys are pinned here, so a valid signature shows that the proof is intact, not who signed it.

A `timed` bounty needs `min_replicates` independent replicates. All of them must have the same `environment_digest` and `sandbox_kind`. If one is signed or has a `run_id` or `request_nonce`, every one needs both, and no two may share either; outer whitespace does not count. Only a quorum without any of these fields is accepted without this check. Its replicates are unsigned, so it supports at most `LIMITED`, and equal ones cannot be told from a repeated receipt. The metric is that of the median replicate, and `witness_receipt_id` names it, but `evidence_level` is the lowest of all replicates and `security_acceptance` is true only if it is for all of them. The same 1 MiB limit applies to direct and waiting timed results. It counts the combined UTF-8 bytes of the serialized receipts, excluding the envelope and separators. A result that waits for an earlier commitment is stored with all of its replicates. The reader also bounds the stored text before parsing, allowing only the compact envelope and separators beyond that limit. When it settles, each replicate and the quorum are checked again by the same rules, so an edited, removed, added or moved replicate cannot give more than the receipts themselves prove. The Witness signature does not cover the level itself or prove membership in the original quorum. A changed signed measurement no longer verifies, but the service pins no Witness keys, so a valid signature does not show who signed: whoever can write to the state directory can sign invented replicates with their own key and must therefore be trusted. The receipt that the service issues identifies the Witness receipt only by its ID and holds neither its signature nor the key of its signer. Unsigned receipts prove nothing about their origin: whoever can write to the database can invent them, also with `security_acceptance`, but they support at most `LIMITED`. A timed result that an older server parked holds only one receipt and ends as `error`: submit it again. So does a stored result that cannot be read. A waiting receipt that is not a `pass` keeps its own verdict and earns nothing.

**Rollback.** The schema version is unchanged, so an older server can open the database. That does not make a rollback safe. While a timed result written by this version waits, an older server that offers its bounty fails at start and on every request that settles results, for all bounties. It signs nothing for that row, and the row settles normally once this version runs again. Before a rollback:

1. Stop new claims and commitments on every writer. Let outstanding commitments be revealed or expire. Drain revealed, queued and running work and let all pending results settle on the current version.
2. Stop all writers, including workers. Confirm there are no unrevealed commitments or revealed, queued, running or `pending` submissions. A single poll showing no pending results while work is live is not enough.
3. Only then start the older server. Never run both versions against the same database at the same time.

Stdio verifies synchronously. HTTP enqueues verification asynchronously; poll `swarmlab_get_receipt` with the submission ID. Accepted queue entries do not expire while waiting for the four workers. Background retries use exponential backoff. Startup recovers queued work and stale running jobs. The execution deadline (`verification_seconds`) covers the whole quorum. Late results are discarded; backends must enforce their own cancellation for external resources. A call that ignores the deadline keeps one of 16 places until it returns. When all places are taken, submissions stay `queued` with a `waiting_reason`. A returned call does not start them. They start with the next `swarmlab_list_bounties`, `swarmlab_claim_lease`, `swarmlab_submit_patch`, `swarmlab_get_receipt` or `swarmlab_leaderboard` request that finds a free place and a free worker, or after another background check ends. A request can come too early, while an earlier start of the same submission is still ending, so keep polling. A request that is refused for its arguments or contributor, or a claim refused for its bounty, quota or deposit, does not start checks. Neither does `swarmlab_commit_patch`. Queued submissions do not expire, and a restart frees all places and checks them.
