# Proximity Prize: offline Witness

Checks a submitted Lean claim with the pinned local Comparator and returns
spot-check bits, **not** a ranked Yukon result. No network or submission.
Lean was unavailable here: wrapper tests used stubs, not proofs or a real guest.

## Use

Verify `lock.json` with `verify_yukon_proximity_prize_pack`. In a fresh private
checkout use `validate_candidate_patch` before applying a diff, then
`validate_submission_tree`. Only flat Lean files and the two scalar files in
one submission root are eligible. The added-line filter accepts simple local
notation literals and nested comments within contiguous additions. It rejects
other strings, interpolation and comments crossing addition boundaries rather
than guessing. It is not a kernel or sandbox. From that checkout in
a disposable Witness guest, run the selected `ProblemSpec` command:

```sh
python3 -I -B /srv/swarmlab-verifier/verify_wrapper.py binary-irs-reduction-threshold-lower
```

The wrapper stages only the submission, removes stale output and runs the
frozen `benchmark.sh`. It renders the exact statement from score and claim.
Comparator's [verifyMatch](https://github.com/leanprover/comparator/blob/777e7f56119efc0fac34003db4efe831e0b53723/Main.lean)
checks statement equality and calls `Comparator.checkAxioms` with the pinned
config (`propext`, `Classical.choice`, `Quot.sound`). The upstream patch adds
sandboxed `leanchecker`. Setup's axiom audit covers protected contracts only;
the local score writer's static list is not a candidate audit. Only after
success does the wrapper cross-check fresh JSON and emit one `score` line.
The separate archive parser requires authenticated result and audit bytes;
never derive its expected digest from a submission.

## Guest requirements (not exercised here)

- Use a fresh, offline Linux VM per attempt with an unprivileged account,
  Landlock, a clean systemd user manager, user namespaces, `systemd-run`,
  `systemctl`, Bash, Python 3.12, Git and standard Unix utilities. The service
  gets a read-only filesystem except `.lake` and upstream landrun restrictions.
  **The stage is single-use.** Discard the VM on exit or interruption. Leftover
  `benchmark-results`, source `__pycache__` or submission directories fail preflight.
- Bake the locked wrapper at the path above. Prebuild Lean 4.36.0 in `/opt/lean`
  and follow pinned `setup.sh` in trusted provisioning: patched Comparator
  `777e7f56`, lean4export, landrun `811cfff5`, locked dependencies, protected
  targets and audits. Never prebuild submissions or run setup during scoring.
- Prepare `/srv/proximity-benchmark` as a disposable writable image overlay.
  Include pristine `.lake`, `.benchmark-tools` and exactly the 45 pinned files
  in `scripts/`, `benchmark/`, `ProximityPrize/Benchmark/` and at root:
  `ProximityPrize.lean`, `benchmark.json`, `benchmark.sh`, `challenges.json`,
  `lake-manifest.json`, `lakefile.toml`, `lean-toolchain`, `setup.sh`.
  The wrapper pins the aggregate SHA-256 of their path-to-SHA-256 map.
- Provision read-only `/srv/swarmlab-verifier/proximity-runtime.json` outside
  both trees with `sourceRef` (full SHA below) and `sha256` mapping absolute
  executable paths to lowercase build digests: `lean`, `lake`, `leanchecker`
  under `/opt/lean/bin` and the three `TOOLS` paths under the overlay. Use
  regular files, not shims or links. The trusted guest image must authenticate
  the binaries, inventory, system tools and complete dependency cache.

## Deadlines and failures

The wrapper allows 28,800 seconds, matching the eight-hour challenge window
in upstream `.github/workflows/benchmark.yml` (no service queue here). Witness
allows 29,400 seconds to include staging and cleanup. Exit 1 signals failed
validation or a nonzero benchmark. Exit 3 signals unavailable prerequisites,
output exhaustion or an internal timeout. Witness maps both to `FAIL` without
a metric; only a backend timeout becomes `TIMEOUT`. Check stderr before
interpreting a failure. A timeout is not evidence against the proof.

## Snapshot

[Upstream](https://github.com/proximity-prize/proximity-prize/tree/99fd12caf99385d85932f4c3e3d5b7f77000be69)
`99fd12caf99385d85932f4c3e3d5b7f77000be69` is the `sourceRef` for all four open
scalar tracks in the [Yukon API](https://api.yukon.org/api/challenges) at
2026-12-24 19:47:24 UTC. Scores are dated observations, never pass criteria.

| Track | Direction | Baseline bits | Best bits | Best / pinned version |
| --- | --- | ---: | ---: | --- |
| `binary-irs-reduction-threshold-lower` | maximize | 53 | 64.63 | v9 / v9 |
| `binary-irs-reduction-threshold-upper` | minimize | 128 | 106.24 | v3 / v9 |
| `irs-reduction-threshold-lower` | maximize | 53 | 71 | v32 / v32 |
| `irs-reduction-threshold-upper` | minimize | 128 | 116.13 | v1 / v26 |

The upstream README confirms the seeds. **128 as a universal ceiling is
unverified**: `scripts/benchmark_contract.py` allows 100000 centibits. Local
policy caps at 12800 (100 per bit). `challenges.json` pins versions, including
newer versions than both upper bests. Local score JSON has no version field;
the source digest binds versions, routes, statements, configs and writer.
