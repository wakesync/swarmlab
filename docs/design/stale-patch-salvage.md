# Pre-screen stale patch handling

The default `--stale-patch-policy reject` leaves existing Witness decisions alone. Regardless of policy, the agent writes each nonempty submission that passes the sensitive-content and base checks to `<ledger_root>/submitted-patches/` before deferral or Witness. Each private JSON file records the base, parent, patch, and SHA-256. Duplicate submissions remain distinct. Archive failures warn under reject and stop submission under rebase or port. These files are **not** ledger attempts, replay evidence, or seeds. Apply the same access and retention controls as for the ledger.

For FP2 with Witness screening and code handoff, select `rebase` or `port`. If the global best changed during the episode, verify the new seed, then use a disposable worker session before releasing worker/model admission. Compare the original submission and new parent with the same three-repetition local bench. Do not compare advisory guest seconds to Witness seconds. `--stale-patch-threshold 0.02` admits original submissions up to 2% slower than the parent (default 0, range 0..1).

* `rebase`: derive the seed-to-submission delta in a private Git index, apply it to the new best with `--3way`, and drop no-ops and conflicts.
* `port`: on conflict only, allow one budgeted completion with the delta, conflict hunks and affected parent files. Accept DROP or at most 32 literal, unique replacements in affected files. No tools or retry loop. Limits: 120 KB guest command, 128k characters of context and 24k characters of returned edits. Existing tracked text files only.

Both paths require a strictly faster local median after salvage. A changed parent at deferred replay drops the submission rather than reacquiring expired worker or gateway leases. Saved originals remain available for offline analysis. Salvage does not replace the normal patch gate, Witness screen or full verification. Each stale submission can cost one extra worker session and up to three bench calls. Guest timings are noisy and advisory.

Leg telemetry: `stale_patches_saved` counts archived original submissions, including non-stale ones. `stale_rebase_merged` counts nonempty mechanical merges before timing. `stale_port_attempted` counts model calls and `stale_port_succeeded` counts locally improving ports, not Witness wins. `stale_skipped_dominated` counts failures of either timing comparison.
