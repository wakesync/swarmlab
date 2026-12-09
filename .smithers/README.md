# SwarmLab Smithers Sidecar

Isolated TypeScript sidecar built on `@smthrs/targets` and `@smthrs/step-cache` (`smithersai/smithers`).

## Layout

- `package.json` / `pnpm-lock.yaml`: Pinned Node dependencies (`@smthrs/step-cache`, `@smthrs/targets`, `@smthrs/database`, `@effect/sql-sqlite-node`, `effect`).
- `tsconfig.json`: Strict TypeScript configuration matching Node 24 native type stripping (`erasableSyntaxOnly`).
- `WORKSPACE.ts`: Smithers `S.Workspace` declaration pointing caches to `.flows/` and pruning `.venv`, `.build`, `.runs`, `.flows`, and `.smithers/node_modules`.
- `PACKAGE.ts`: Narrowed read-set declarations for the 5 deterministic SwarmLab gates (`lint`, `types`, `test`, `arch`, `docs`).
- `gate-runner.ts`: Content-addressed gate executor backed by `@smthrs/step-cache` (`CacheStore` in `.flows/step-cache.sqlite`). Runs gate commands in a sanitized allowlisted environment, hashes execution-affecting env vars plus `uv`/`node`/Python versions into the cache key, terminates entire process groups on hard timeouts, and only writes exit-0 runs with a clean source tree to the cache. Failing gates are never cached.
- `workflows/research-loop.ts`: Durable research loop workflow (`propose -> guard -> witness -> record`) over JSON stdio step commands. Always hashes actual `patch_diff` bytes (failing closed on missing `patch_diff` or mismatched proposer-reported `patch_diff_sha256`), keys deterministic `guard` and `witness` caches on canonical verifier argv plus local script digests and `environment_digest` (which should cover external verifier dependencies), enforces both per-step (`--step-timeout-ms`) and overall (`--total-timeout-ms` / `totalTimeoutMs`) process-group deadlines, never caches stochastic `propose`, and returns `ok: false` on any hard failure or when zero proposed patches pass `guard`.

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
