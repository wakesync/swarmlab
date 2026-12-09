/**
 * Shared sanitized child-environment builder for the SwarmLab Smithers sidecar.
 *
 * Both `gate-runner.ts` and `workflows/research-loop.ts` spawn child commands
 * through `buildChildEnv`, so every child sees the same allowlisted environment
 * and every step cache key folds in the same semantic env digest.
 *
 * Rules, applied in order to each key of the parent environment:
 *
 *   1. `EXCLUDED_ENV_KEYS` (orchestration-only and outer-pytest metadata) are dropped.
 *   2. Credential-looking keys (`SENSITIVE_ENV_KEY_RE`, e.g. `*_API_KEY`,
 *      `*_TOKEN`, `*_SECRET`, `*_PASSWORD`) are dropped, even when they match an
 *      allowed prefix such as `SWARMLAB_` or `NPM_`.
 *   3. Keys in `ALLOWED_ENV_KEYS` or starting with one of `ALLOWED_ENV_PREFIXES`
 *      are forwarded. Everything else is dropped.
 *
 * `scripts/gate.py` mirrors these exact constants for the `--no-smithers`
 * python-fallback path, and `tests/test_smithers_sidecar.py` asserts parity.
 */

import { createHash } from "node:crypto";

export const ALLOWED_ENV_KEYS: ReadonlyArray<string> = [
  "PATH",
  "HOME",
  "USER",
  "LOGNAME",
  "SHELL",
  "LANG",
  "TZ",
  "TERM",
  "COLORTERM",
  "NO_COLOR",
  "FORCE_COLOR",
  "TMPDIR",
  "TEMP",
  "TMP",
  "VIRTUAL_ENV",
  "CI",
  "GITHUB_ACTIONS",
  "SSL_CERT_FILE",
  "SSL_CERT_DIR",
  "REQUESTS_CA_BUNDLE",
  "CURL_CA_BUNDLE",
  "HTTP_PROXY",
  "HTTPS_PROXY",
  "NO_PROXY",
  "http_proxy",
  "https_proxy",
  "no_proxy",
  "LD_LIBRARY_PATH",
  "DYLD_LIBRARY_PATH",
  "SYSTEMROOT",
  "COMSPEC",
  "PATHEXT",
];

export const ALLOWED_ENV_PREFIXES: ReadonlyArray<string> = [
  "LC_",
  "UV_",
  "PYTHON",
  "PYTEST_",
  "RUFF_",
  "PYRIGHT_",
  "NODE_",
  "NPM_",
  "PNPM_",
  "PIP_",
  "CONDA_",
  "MYPY_",
  "SWARMLAB_",
  "XDG_",
];

// Orchestration-only or outer-pytest metadata variables that must not leak into
// child processes or invalidate cache keys across unrelated invocations.
export const EXCLUDED_ENV_KEYS: ReadonlyArray<string> = [
  "SWARMLAB_FLOWS_DIR",
  "SWARMLAB_GATE_TIMEOUT_SECONDS",
  "PYTEST_CURRENT_TEST",
  "PYTEST_XDIST_WORKER",
  "PYTEST_VERSION",
];

// Credential-bearing key names are never forwarded, whatever their prefix.
// The same pattern source is mirrored in scripts/gate.py (re.IGNORECASE).
export const SENSITIVE_ENV_KEY_PATTERN =
  "(^|_)(API_?KEYS?|ACCESS_?KEYS?|PRIVATE_?KEYS?|SECRETS?|TOKENS?|PASSWORDS?|PASSWD|CREDENTIALS?|AUTH|COOKIES?)(_|$)";
const SENSITIVE_ENV_KEY_RE = new RegExp(SENSITIVE_ENV_KEY_PATTERN, "i");

// Cache-directory and terminal-display keys passed to child commands that do
// not alter pass/fail semantics, so they are left out of the env digest.
export const NON_SEMANTIC_ENV_KEYS: ReadonlyArray<string> = [
  "UV_CACHE_DIR",
  "RUFF_CACHE_DIR",
  "XDG_CACHE_HOME",
  "TERM",
  "COLORTERM",
  "NO_COLOR",
  "FORCE_COLOR",
  "TMPDIR",
  "TEMP",
  "TMP",
];

const ALLOWED_KEY_SET = new Set(ALLOWED_ENV_KEYS);
const EXCLUDED_KEY_SET = new Set(EXCLUDED_ENV_KEYS);
const NON_SEMANTIC_KEY_SET = new Set(NON_SEMANTIC_ENV_KEYS);

export interface ChildEnv {
  /** Exact environment handed to the child process. */
  readonly env: NodeJS.ProcessEnv;
  /** SHA-256 over the semantic subset of `env`. Values never appear in plaintext. */
  readonly envDigest: string;
}

export function compareCodeUnits(a: string, b: string): number {
  return a < b ? -1 : a > b ? 1 : 0;
}

/** Deterministic JSON: object keys sorted by UTF-16 code unit, no whitespace. */
export function canonicalStringify(value: unknown): string {
  if (value === null || typeof value !== "object") {
    return JSON.stringify(value) ?? "null";
  }
  if (Array.isArray(value)) {
    return `[${value.map((item) => canonicalStringify(item)).join(",")}]`;
  }
  const obj = value as Record<string, unknown>;
  const keys = Object.keys(obj).sort(compareCodeUnits);
  return `{${keys.map((key) => `${JSON.stringify(key)}:${canonicalStringify(obj[key])}`).join(",")}}`;
}

export function sha256Hex(text: string): string {
  return createHash("sha256").update(text, "utf8").digest("hex");
}

export function isSensitiveEnvKey(key: string): boolean {
  return SENSITIVE_ENV_KEY_RE.test(key);
}

export function isAllowedEnvKey(key: string): boolean {
  if (EXCLUDED_KEY_SET.has(key) || isSensitiveEnvKey(key)) {
    return false;
  }
  if (ALLOWED_KEY_SET.has(key)) {
    return true;
  }
  return ALLOWED_ENV_PREFIXES.some((prefix) => key.startsWith(prefix));
}

/**
 * Builds the sanitized child env from `source` plus fixed `overrides`, and
 * hashes every execution-affecting variable of that exact env into a canonical
 * SHA-256 digest for step cache keys.
 *
 * The digest covers `PATH`, `HOME`, `USER` and proxy variables, so cache entries
 * are per-user and per-machine by design. Only the hash is ever stored.
 */
export function buildChildEnv(
  source: NodeJS.ProcessEnv,
  overrides: Readonly<Record<string, string>> = {},
): ChildEnv {
  const env: NodeJS.ProcessEnv = {};
  for (const key of Object.keys(source).sort(compareCodeUnits)) {
    const value = source[key];
    if (value !== undefined && isAllowedEnvKey(key)) {
      env[key] = value;
    }
  }
  for (const [key, value] of Object.entries(overrides)) {
    env[key] = value;
  }

  const semanticEnv: Record<string, string> = {};
  for (const key of Object.keys(env).sort(compareCodeUnits)) {
    const value = env[key];
    if (value !== undefined && !NON_SEMANTIC_KEY_SET.has(key)) {
      semanticEnv[key] = value;
    }
  }
  return { env, envDigest: sha256Hex(canonicalStringify(semanticEnv)) };
}
