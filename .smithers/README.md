# SwarmLab Smithers Sidecar

Isolated TypeScript sidecar built on `@smthrs/targets` and `@smthrs/step-cache` (`smithersai/smithers`).

## Layout

- `package.json` / `pnpm-lock.yaml`: Pinned Node dependencies (`@smthrs/step-cache`, `@smthrs/targets`, `@smthrs/database`, `@effect/sql-sqlite-node`, `effect`).
- `tsconfig.json`: Strict TypeScript configuration matching Node 24 native type stripping (`erasableSyntaxOnly`).
- `WORKSPACE.ts`: Smithers `S.Workspace` declaration pointing caches to `.flows/` and pruning `.venv`, `.build`, `.runs`, `.flows`, and `.smithers/node_modules`.
- `PACKAGE.ts`: Narrowed read-set declarations for the 5 deterministic SwarmLab gates (`lint`, `types`, `test`, `arch`, `docs`).
- `child-env.ts`: Shared sanitized child-environment builder (`buildChildEnv`) and semantic env digest used by both `gate-runner.ts` and `workflows/research-loop.ts`. `scripts/gate.py` mirrors its allowlist constants for the `--no-smithers` python-fallback path.
- `gate-runner.ts`: Content-addressed gate executor backed by `@smthrs/step-cache` (`CacheStore` in `.flows/step-cache.sqlite`). Runs gate commands in the sanitized allowlisted environment, hashes execution-affecting env vars plus `uv`/`node`/Python versions into the cache key, terminates entire process groups on hard timeouts, and only writes exit-0 runs with a clean source tree to the cache. Failing gates are never cached.
- `workflows/research-loop.ts`: Durable research loop workflow (`propose -> guard -> witness -> record`) over JSON stdio step commands. Always hashes actual `patch_diff` bytes (failing closed on missing `patch_diff` or mismatched proposer-reported `patch_diff_sha256`), keys deterministic `guard` and `witness` caches on canonical verifier argv, local script digests, the child `env_digest`, and `environment_digest`, enforces both per-step (`--step-timeout-ms`) and overall (`--total-timeout-ms` / `totalTimeoutMs`) process-group deadlines, never caches stochastic `propose`, and returns `ok: false` on any hard failure or when zero proposed patches pass `guard`.

## Child environment

Gate commands (both orchestrators) and research-loop step commands never inherit the raw parent environment. Each key goes through the same rules, defined in `child-env.ts` and mirrored in `scripts/gate.py`:

1. `EXCLUDED_ENV_KEYS` (orchestration-only keys such as `SWARMLAB_FLOWS_DIR`, and outer-pytest metadata) are dropped.
2. Credential-looking names (`SENSITIVE_ENV_KEY_PATTERN`: `*_API_KEY`, `*_TOKEN`, `*_SECRET`, `*_PASSWORD`, `*_CREDENTIALS`, `*_AUTH`, and similar) are dropped even under an allowed prefix, so `SWARMLAB_FAKE_SECRET` or `NODE_AUTH_TOKEN` never reach a child.
3. Exact `ALLOWED_ENV_KEYS` (`PATH`, `HOME`, `USER`, locale, CA bundles, proxy vars, ...) and keys under `ALLOWED_ENV_PREFIXES` (`UV_`, `PYTHON`, `PYTEST_`, `RUFF_`, `NODE_`, `SWARMLAB_`, `XDG_`, ...) are forwarded. Everything else is dropped.

Research-loop step commands that need configuration should read non-credential `SWARMLAB_*` variables or the standard toolchain prefixes above. Secrets for a step must be fetched by the step itself, never through the orchestrator env. `tests/test_smithers_sidecar.py` asserts that the Python and TypeScript allowlists stay in parity and that a planted secret is stripped on every path.

## Cache key scope

- **`env_digest`** is a SHA-256 over the semantic subset of the exact child env (cache-dir and terminal-display keys excluded). It includes `PATH`, `HOME`, `USER`, and proxy vars, so cache entries are per-user and per-machine by design. Only the hash is stored in cache keys and metadata; env values never appear in plaintext. Rotating a secret does not change it (secrets are never in the child env).
- **`propose_output_sha256`** binds the witness cache to the full canonical proposal passed to the witness, so equal patches cannot reuse a different model's attribution. Guard caching remains patch-based.
- **`step_file_digests`** (research loop) hashes argv-level file paths only: every argv token, or `--flag=path` value, that resolves to an existing regular file. Each entry records `resolved_path`, which makes cache entries checkout-local and safe against stale hits from another checkout. It does NOT follow imports: helper modules imported by a verifier script, installed packages, containers, and other external verifier dependencies must be reflected through `--environment-digest`.
- The research-loop step cache schema is `swarmlab-research-step-v4`; v3 entries (keyed without `env_digest`) are never served.

## Research loop result semantics

The research loop JSON summary separates "the loop ran" from "the problem was solved":

- `ok: true` means the loop ran to completion without an infra or protocol failure and at least one patch passed `guard`. Exit code follows `ok`.
- `solution_found: true` only when a witness genuinely passed (`status: "PASSED"`, `witness_passed_count > 0`).
- `status: "GUARD_PASSED_NO_WITNESS_PASS"` is `ok: true`, `solution_found: false`: the loop worked, nothing solved the problem yet. Callers deciding whether to accept a patch must check `solution_found`, not `ok`.
- `NO_PATCH_PASSED_GUARD`, `FAILED`, and `INFRA_FAIL` (including total timeouts) are always `ok: false`, `solution_found: false`.

## Setup

Install sidecar dependencies once from `.smithers/`:

```bash
cd .smithers && pnpm install --frozen-lockfile
```

Typecheck the sidecar:

```bash
cd .smithers && pnpm run typecheck
```

## Usage

Run deterministic gates via `scripts/gate.py` from the repository root:

```bash
python3 -B scripts/gate.py all                # Uses Smithers sidecar when available
python3 -B scripts/gate.py all --no-smithers  # Pure-Python fallback
```

Override the SQLite cache directory with `SWARMLAB_FLOWS_DIR`:

```bash
SWARMLAB_FLOWS_DIR=/tmp/swarmlab-flows python3 -B scripts/gate.py all
```

Run the durable research loop sidecar with a configurable JSON stdio step command (defaults to `uv run swarmlab step {verb}`):

```bash
node .smithers/workflows/research-loop.ts \
  --problem-id demo-001 \
  --base-sha deadbeef \
  --verifier-spec '{"suite":"unit"}' \
  --sandbox-kind local \
  --environment-digest env-v1 \
  --iterations 2
```
