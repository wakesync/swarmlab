# User-facing MCP server (prototype)

`python -m swarmlab.mcp` lets an outside contributor work on SwarmLab bounties from any MCP client. The client gets a lease, commits to a patch, reveals it, and receives a signed receipt.

This is a prototype. The bundled bounties are two small combinatorics problems checked by a data-only Witness. No jailed Witness is connected yet.

## Trust boundary

- The server never touches `pool-proxy` and never asks for, stores or forwards OAuth tokens or API keys. Your client uses your own model subscription, and SwarmLab does not see it.
- The server accepts unified diffs and treats them as untrusted. It never runs submitted code in its own process.
- Contributor IDs are self-asserted. Anyone can use any name, so the open arena ranks names, not proven identities.
- A receipt signature proves which server issued the result. It does not prove how strong the sandbox was. Read `sandbox_kind`, `security_acceptance` and `evidence_level` for that. Receipts from the bundled Witness say `local_process`, `security_acceptance: false`.

## Run it

```sh
uv sync
uv run python -B -m swarmlab.mcp.demo              # end-to-end check over stdio
uv run python -m swarmlab.mcp                      # stdio server
uv run python -m swarmlab.mcp --transport http --host 127.0.0.1 --port 8765
```

State lives in `$XDG_STATE_HOME/swarmlab-mcp` (default `~/.local/state/swarmlab-mcp`). Use `--state-dir` to change it. The directory holds the SQLite database, the private receipt key (mode 0600) and `receipt_public_key.hex`. Back up the database and key together: the server refuses to start if they do not match.

HTTP serves JSON-RPC at `POST /mcp`, without SSE streaming or MCP sessions. Set `SWARMLAB_MCP_HTTP_TOKEN` (16 characters or more) to require `Authorization: Bearer <token>`. A non-loopback bind refuses to start without it. There is no TLS, so put a TLS proxy in front of any remote deployment.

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

Encode as UTF-8, use LF line endings, and end the patch with a newline. The nonce is 32 to 128 characters from `A-Z a-z 0-9 _ -`. Use a new random one each time: a guessable nonce lets others test guesses about your patch. Keep `lease_id` private too, since it authorizes the submission.

A lease moves `leased -> committed -> revealed -> queued -> verified` or `rejected`. Unused leases expire. Repeating the same call after a lost reply returns the original result. If the Witness crashes, the submission stays `queued` and is retried when the server restarts or the client sends the same call again. After three failures it gets an `error` receipt.

## Screening and limits

Before the Witness sees a patch, the server rejects patches that are over 256 KiB, binary, malformed, outside the allowed paths, on a frozen path, or that seem to contain a credential. The text of a patch that fails this screen is not stored.

Each contributor gets 3 active leases, 20 claims and 20 submissions per hour. The server allows 500 active leases in total. Because IDs are free to invent, these limits do not stop a determined Sybil attack, and someone can use up another ID's claims by claiming under its name. A public deployment needs authenticated contributors and its own `DepositLedger`.

## Scoring

The score is `log(old_best / new_best)` when minimizing and `log(new_best / old_best)` when maximizing. It is additive, so splitting an improvement into small patches earns no more than submitting it once. Copies and regressions score 0.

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

`BountyService` takes any `WitnessBackend`, a callable `(ProblemSpec, Attempt) -> VerificationReceipt`. This is the same shape the research loop uses. The server checks that the returned receipt matches the submission and does not claim more evidence than its sandbox allows.

Verification currently runs inside the `swarmlab_submit_patch` call. A slow Witness needs a separate queue worker.
