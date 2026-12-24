# `yukon-commit-golf` (External Frontier Adapter)

SwarmLab Phase 2 #1 external frontier problem pack for `eigenlabs/commit-golf` (`https://github.com/Layr-Labs/commit.golf`).

## Upstream Snapshot (Verified 2026-12-24, `CLAIMED_ONLY` Reference)

- Repository: `https://github.com/Layr-Labs/commit.golf` (`master`)
- Pinned base SHA: `2cd59c35e476e9280d63cc929d7e83a7658b3592`
- Lean toolchain: `leanprover/lean4:v4.35.0`
- Reward eligibility: `true` (6 open tracks)
- Default SwarmLab target track: `commit-golf-64-32-pareto` (untouched baseline headroom: `proverCycles = 3,959,471,682`, `proofBytes = 102,400`, product `405,449,900,236,800`; `commit-golf-96-32-pareto` is also untouched at `6,375,390,770` cycles / `102,400` bytes).

Leaderboard numbers imported from `api.yukon.org/api/challenges` are recorded strictly as `CLAIMED_ONLY` references. Only SwarmLab's jailed Witness replaying the pinned checkout produces verified receipts.

## Track Matrix

| Track | Mode | Editable Dir | Perm Cycles | Comp Input | API Baseline | API Current Best (2026-12-24) |
| --- | --- | --- | --- | --- | --- | --- |
| `commit-golf-64-32-pareto` | pareto | `submission-commit-golf-64-32-pareto` | 30 | 64 B | 3,959,471,682 cyc / 102,400 B | 3,959,471,682 cyc / 102,400 B (untouched) |
| `commit-golf-96-32-pareto` | pareto | `submission-commit-golf-96-32-pareto` | 30 | 96 B | 6,375,390,770 cyc / 102,400 B | 6,375,390,770 cyc / 102,400 B (untouched) |
| `pareto` | pareto | `submission-pareto` | 8 | 64 B | 3,959,471,682 cyc / 102,400 B | 3,959,471,682 cyc / 102,400 B (untouched) |
| `commit-golf-64-32-product` | scalar | `submission-commit-golf-64-32-product` | 30 | 64 B | 405,449,900,236,800 | 79,948,308,692,736 |
| `commit-golf-96-32-product` | scalar | `submission-commit-golf-96-32-product` | 30 | 96 B | 652,840,014,848,000 | 58,081,264,483,529 |
| `product` | scalar | `submission` | 8 | 64 B | 405,449,900,236,800 | 36,300,395,728,524 |

## PatchGuard & Anti-Goodhart Policy

- **Allowed paths:** Strictly `<submission_dir>/**` for the selected track (for example `submission-commit-golf-64-32-pareto/**`), further restricted to `Solution.lean`, `claim.json`, `programs.json`, `README.md`, and `CommitGolfCandidate/**/*.lean`.
- **Frozen paths:** `.yukon/**`, `.github/**`, `scripts/**`, `verifier/**`, `CommitGolf/**`, `CommitGolf.lean`, `CommitGolfBaseline/**`, `CommitGolfBaseline.lean`, `CommitGolfTests.lean`, `Cargo.toml`, `Cargo.lock`, `lakefile.*`, `lake-manifest.json`, `lean-toolchain`, `benchmark.json`, build files, and all sibling `submission*` directories.
- **Anti-Goodhart gates:**
  - **Soundness authority vs. defense-in-depth:** Upstream `comparator` (exporting the Lean kernel environment and checking `CommitGolf.Challenge.certificate` and `submission_matches_artifact` against `{propext, Classical.choice, Quot.sound}`) plus `#print axioms` is the authoritative soundness gate. SwarmLab's static Lean 4 scanner provides fast, fail-closed defense-in-depth prior to invoking the verifier.
  - The static scanner lexes nested block comments (`/- ... -/`, including 3-character `/--` and `/-!` doc-comment openers), line comments (`--`), character literals (`'a'`, `'"'`, `'\''`, `'\x41'`, `'\u0041'`), raw strings (`r"..."`, `r#"..."#`, arbitrary `#` counts), regular strings, expressions inside interpolated strings (`s!"...{expr}..."`, `m!"..."`, `f!"..."`), and bounded dual plain/interpolated readings for unprefixed and macro-prefixed strings containing `{`, and rejects `sorry`, `admit`, `sorryAx`, `lcProof`, custom `axiom`/`axioms`, `unsafe`, `implemented_by`, `extern`, `native_decide`, `decide +native`, `decide (config := { ... native := true ... })`, `bv_decide`, `trustCompiler`, `skipKernelTC`, `debug.byAsSorry`, `ofReduceBool`/`reduceBool`/`ofReduceNat`/`reduceNat`, `unsafeCast`, `csimp`, standalone `builtin_initialize`/`initialize` declarations, `run_cmd`, `run_tac`, `run_meta`, `run_elab`, `by_elab`, `addDecl`, `dbg_trace`, guillemet identifiers, alternate headers, and disallowed imports.
  - Baseline tests and audits use `#eval do` and `elab "#audit_c4"`. The scanner checks their bodies rather than banning those commands.
  - Permitted axioms strictly bounded to `propext`, `Classical.choice`, `Quot.sound` (verified in both `verifier/comparator.json` and reported axiom lists).
  - Security parameters verified >= 120 bits (`BINDING_SECURITY_BITS >= 120` and `HIDING_SECURITY_BITS >= 120`).
  - Score integrity verified fail-closed: exact arithmetic `proverCycles == commitCycles + openingCycles`, `score == proverCycles * proofBytes <= 2^53 - 1`, `verified == true`, exact `track`, `permutationCycles`, `compressionInputBytes`, `contractCommit`, and `artifactDigest` matching `programs.json` SHA-256.
  - Symlinks, mode changes (`120000`), path traversal, and build-script injection inside `submission-*` are rejected.
  - **Witness overlay execution:** Because SwarmLab's Witness rebuilds its workdir from committed blobs (without `.git`, `.lake`, or `verifier/.tools`), `verify_wrapper.py --repo . --baked-repo /srv/commit-benchmark --stage-root /srv/commit-benchmark-stage` validates the candidate submission in `.` first, then overlays only that editable submission directory onto a fresh writable staging copy under `--stage-root` (enforced outside `/tmp`, `/var/tmp`, `/dev/shm`, and `/home` because upstream `verifier/verify.py` uses `PrivateTmp=yes` and `TemporaryFileSystem=/dev/shm`, without mutating `/srv/commit-benchmark`) before running `scripts/run.py` with concurrent stream draining, strict allowlisted environment, `SIGTERM` cleanup, and process-group timeout enforcement (`14,640s` wrapper timeout inside a `14,940s` outer sandbox timeout, above upstream's `14,520s` deadline). When `--repo` is already a full checkout containing `.git`, `.lake`, and `verifier/.tools`, it runs directly in `--repo`.

## Canonical Verifier Output

`verify_wrapper.py` emits one deterministic JSON line (`direction: "minimize"`):

```json
{"artifact_digest":"...","binding_security_bits":120,"commit_cycles":3959423012,"compression_input_bytes":64,"contract_commit":"2cd59c35e476e9280d63cc929d7e83a7658b3592","direction":"minimize","hiding_security_bits":120,"ok":true,"opening_cycles":48670,"permutation_cycles":30,"proof_bytes":102400,"prover_cycles":3959471682,"score":405449900236800.0,"track":"commit-golf-64-32-pareto"}
```

For Pareto tracks, `score` is the strictly monotone cycle-byte product `(commitCycles + openingCycles) * proofBytes` (exact in IEEE-754 float64 because upstream caps `MAX_SCORE = 2^53 - 1`), while `prover_cycles` and `proof_bytes` are emitted alongside it for 2D frontier tracking.

## Human Submission Gate

SwarmLab optimizes and verifies candidates strictly offline inside its jailed Witness. Submitting any candidate externally (`yukon submit` or opening a PR against `Layr-Labs/commit.golf`) is forbidden inside automated loops and requires explicit human approval.

See `ROOTFS_BAKE.md` for the offline rootfs build recipe and preflight checklist.
