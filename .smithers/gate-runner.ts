#!/usr/bin/env node
/**
 * Content-addressed gate executor for SwarmLab.
 *
 * `scripts/gate.py` sends one JSON request on stdin naming the gates to run and
 * the commands each one executes. For every gate this runner:
 *
 *   1. checks source tree hygiene,
 *   2. digests the gate's narrowed read-set declared in `PACKAGE.ts`,
 *   3. serves a prior passing result from `@smthrs/step-cache` when the digest
 *      is unchanged, and otherwise executes the commands,
 *   4. stores the result only when every command exited 0 and the source tree
 *      is unchanged. A failing gate is never written to the cache.
 *
 * The cache is the SQLite `CacheStore` at `<flows dir>/step-cache.sqlite`.
 */

import { spawn, spawnSync } from "node:child_process";
import { createHash, randomUUID } from "node:crypto";
import { existsSync, mkdirSync, readdirSync, readFileSync, statSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import * as DurableWriter from "@smthrs/database/DurableWriter";
import * as NodeDatabase from "@smthrs/database/node/NodeDatabase";
import { CacheStore, Migrations } from "@smthrs/step-cache";
import { Smithers as S } from "@smthrs/targets";
import { Effect, Exit, Layer, Option } from "effect";

import { EXISTENCE_SENSITIVE_GATES, GATE_NAMES, Package, type GateName } from "./PACKAGE.ts";
import { Workspace } from "./WORKSPACE.ts";

// Mirrors the hygiene contract in scripts/gate.py.
const WATCHED_DIRS = ["src", "tests", "scripts"] as const;
const WATCHED_FILES = ["pyproject.toml", "AGENTS.md", "README.md"] as const;
const FORBIDDEN_ARTIFACTS = new Set(["__pycache__", ".pytest_cache", ".ruff_cache"]);

const CACHE_SCHEMA_VERSION = "swarmlab-gate-cache-v3";
const MAX_CACHED_STREAM_CHARS = 65_536;
const MAX_COMMAND_BUFFER_BYTES = 64 * 1024 * 1024;
const DEFAULT_COMMAND_TIMEOUT_MS = 600_000;
const KILL_GRACE_MS = 150;

// Sanitized child environment allowlist: only recognized base runtime keys and
// execution-affecting toolchain prefixes are forwarded to gate commands, and
// semantic variables from that exact child env are hashed into the cache key.
const ALLOWED_ENV_KEYS = new Set([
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
]);

const ALLOWED_ENV_PREFIXES = [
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
] as const;

// Orchestration-only or outer-pytest metadata variables that must not leak into
// gate child processes or invalidate cache keys across unrelated invocations.
const EXCLUDED_ENV_KEYS = new Set([
  "SWARMLAB_FLOWS_DIR",
  "SWARMLAB_GATE_TIMEOUT_SECONDS",
  "PYTEST_CURRENT_TEST",
  "PYTEST_XDIST_WORKER",
  "PYTEST_VERSION",
]);

// Cache-directory and terminal-display keys passed to child commands that do
// not alter gate pass/fail semantics.
const NON_SEMANTIC_ENV_KEYS = new Set([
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
]);

type GateVerdict = "PASSED" | "FAILED" | "INFRA_FAIL";

interface CommandResult {
  readonly cmd: ReadonlyArray<string>;
  readonly returncode: number;
  readonly timed_out?: boolean;
  readonly stdout: string;
  readonly stderr: string;
}

interface GateRequest {
  readonly name: string;
  readonly commands: ReadonlyArray<ReadonlyArray<string>>;
  readonly timeout_ms?: number;
}

interface RunnerRequest {
  readonly root: string;
  readonly flows_dir: string;
  readonly python_version: string;
  readonly timeout_ms?: number;
  readonly gates: ReadonlyArray<GateRequest>;
}

interface GateResult {
  readonly gate: string;
  readonly verdict: GateVerdict;
  readonly ok: boolean;
  readonly orchestrator: "smithers";
  readonly input_digest: string;
  readonly cache_hit: boolean;
  readonly read_set_file_count: number;
  readonly error?: string;
  readonly duration_seconds: number;
  readonly before_sha256: string;
  readonly after_sha256: string;
  readonly tree_clean: boolean;
  readonly artifact_violations: ReadonlyArray<string>;
  readonly commands: ReadonlyArray<CommandResult>;
  readonly timestamp_utc: string;
}

interface RunnerResponse {
  readonly ok: boolean;
  readonly orchestrator: "smithers";
  readonly expected_targets: ReadonlyArray<string>;
  readonly gates: ReadonlyArray<GateResult>;
}

interface ReadSetDigest {
  readonly digest: string;
  readonly fileCount: number;
  readonly declared: boolean;
}

function isGateName(value: string): value is GateName {
  return (GATE_NAMES as ReadonlyArray<string>).includes(value);
}

function compareCodeUnits(a: string, b: string): number {
  return a < b ? -1 : a > b ? 1 : 0;
}

/** Deterministic JSON: object keys sorted by UTF-16 code unit, no whitespace. */
function canonicalStringify(value: unknown): string {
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

function sha256Hex(text: string): string {
  return createHash("sha256").update(text, "utf8").digest("hex");
}

/** Bounds a captured stream for storage without splitting a surrogate pair. */
function truncateText(text: string, limit: number): string {
  const wellFormed = text.toWellFormed();
  if (wellFormed.length <= limit) {
    return wellFormed;
  }
  let cut = wellFormed.slice(0, limit);
  const last = cut.charCodeAt(cut.length - 1);
  if (last >= 0xd800 && last <= 0xdbff) {
    cut = cut.slice(0, -1);
  }
  return `${cut}\n...[truncated]`;
}

function elapsedSeconds(startNs: bigint): number {
  return Math.round((Number(process.hrtime.bigint() - startNs) / 1e9) * 1000) / 1000;
}

/** Hashes the watched trees and reports forbidden cache artifacts inside them. */
function computeTreeDigest(repoRoot: string): { sha256: string; violations: string[] } {
  const violations = new Set<string>();
  const entries: string[] = [];

  for (const fname of WATCHED_FILES) {
    const fullPath = path.join(repoRoot, fname);
    if (existsSync(fullPath) && statSync(fullPath).isFile()) {
      entries.push(fname);
    }
  }

  const walk = (absDir: string, relDir: string): void => {
    for (const item of readdirSync(absDir, { withFileTypes: true })) {
      const relPath = `${relDir}/${item.name}`;
      const absPath = path.join(absDir, item.name);
      if (FORBIDDEN_ARTIFACTS.has(item.name) || item.name.endsWith(".pyc")) {
        violations.add(relPath);
        continue;
      }
      if (item.isDirectory()) {
        walk(absPath, relPath);
      } else if (item.isFile()) {
        entries.push(relPath);
      }
    }
  };

  for (const dname of WATCHED_DIRS) {
    const base = path.join(repoRoot, dname);
    if (existsSync(base) && statSync(base).isDirectory()) {
      walk(base, dname);
    }
  }

  entries.sort(compareCodeUnits);
  const hasher = createHash("sha256");
  for (const relPath of entries) {
    hasher.update(Buffer.from(relPath, "utf8"));
    hasher.update(Buffer.from([0]));
    hasher.update(readFileSync(path.join(repoRoot, relPath)));
    hasher.update(Buffer.from([0]));
  }

  return {
    sha256: hasher.digest("hex"),
    violations: Array.from(violations).sort(compareCodeUnits),
  };
}

/** Workspace-relative cache directory for glob expansion to skip, when inside the repo. */
function cacheDirectoryFor(repoRoot: string, flowsDir: string): string {
  const rel = path.relative(repoRoot, flowsDir);
  if (rel && !rel.startsWith("..") && !path.isAbsolute(rel)) {
    return rel.split(path.sep).join("/");
  }
  return Workspace.cache.directory;
}

interface GateExecutionEnv {
  readonly env: NodeJS.ProcessEnv;
  readonly envDigest: string;
}

interface SpawnOutcome {
  readonly status: number | null;
  readonly signal: NodeJS.Signals | null;
  readonly stdout: string;
  readonly stderr: string;
  readonly timedOut: boolean;
  readonly error?: Error;
}

function isAllowedEnvKey(key: string): boolean {
  if (EXCLUDED_ENV_KEYS.has(key)) {
    return false;
  }
  if (ALLOWED_ENV_KEYS.has(key)) {
    return true;
  }
  return ALLOWED_ENV_PREFIXES.some((prefix) => key.startsWith(prefix));
}

/**
 * Builds the deterministic sanitized child env and hashes all execution-affecting
 * variables into a canonical SHA-256 digest for the step cache key.
 */
function buildGateEnv(repoRoot: string): GateExecutionEnv {
  const env: NodeJS.ProcessEnv = {};
  for (const key of Object.keys(process.env).sort(compareCodeUnits)) {
    const value = process.env[key];
    if (value !== undefined && isAllowedEnvKey(key)) {
      env[key] = value;
    }
  }
  env.PYTHONDONTWRITEBYTECODE = "1";
  env.RUFF_CACHE_DIR = path.join(repoRoot, ".build", "ruff");
  env.UV_CACHE_DIR = process.env.UV_CACHE_DIR || path.join(repoRoot, ".build", "uv");

  const semanticEnv: Record<string, string> = {};
  for (const key of Object.keys(env).sort(compareCodeUnits)) {
    const value = env[key];
    if (value !== undefined && !NON_SEMANTIC_ENV_KEYS.has(key)) {
      semanticEnv[key] = value;
    }
  }
  return {
    env,
    envDigest: sha256Hex(canonicalStringify(semanticEnv)),
  };
}

function detectUvVersion(repoRoot: string, env: NodeJS.ProcessEnv): string {
  const proc = spawnSync("uv", ["--version"], {
    cwd: repoRoot,
    env,
    encoding: "utf8",
    timeout: 5_000,
  });
  if (proc.status === 0 && typeof proc.stdout === "string" && proc.stdout.trim().length > 0) {
    return proc.stdout.trim();
  }
  return "unknown";
}

function isProcessGroupAlive(pid: number): boolean {
  if (pid <= 0 || process.platform === "win32") {
    return false;
  }
  try {
    process.kill(-pid, 0);
    return true;
  } catch (err: unknown) {
    const code = (err as NodeJS.ErrnoException | undefined)?.code;
    return code !== "ESRCH";
  }
}

function killProcessGroup(pid: number | undefined, signal: NodeJS.Signals): void {
  if (pid === undefined || pid <= 0) {
    return;
  }
  if (process.platform !== "win32") {
    try {
      process.kill(-pid, signal);
      return;
    } catch (err: unknown) {
      const code = (err as NodeJS.ErrnoException | undefined)?.code;
      if (code === "ESRCH") {
        return;
      }
    }
  }
  try {
    process.kill(pid, signal);
  } catch (err: unknown) {
    const code = (err as NodeJS.ErrnoException | undefined)?.code;
    if (code !== "ESRCH") {
      throw err;
    }
  }
}

async function ensureProcessGroupDead(pid: number | undefined): Promise<void> {
  if (pid === undefined || pid <= 0 || process.platform === "win32") {
    return;
  }
  if (!isProcessGroupAlive(pid)) {
    return;
  }
  killProcessGroup(pid, "SIGKILL");
  const deadline = Date.now() + 300;
  while (Date.now() < deadline && isProcessGroupAlive(pid)) {
    await new Promise<void>((resolve) => {
      setTimeout(resolve, 15);
    });
  }
}

/**
 * Spawns a command in its own POSIX process group so a hard timeout terminates
 * the entire descendant tree (SIGTERM then SIGKILL to -pid) without orphans.
 */
function spawnWithProcessGroupTimeout(
  exe: string,
  args: ReadonlyArray<string>,
  options: {
    readonly cwd: string;
    readonly env: NodeJS.ProcessEnv;
    readonly timeoutMs: number;
    readonly maxBufferBytes: number;
  },
): Promise<SpawnOutcome> {
  return new Promise((resolve) => {
    const child = spawn(exe, [...args], {
      cwd: options.cwd,
      env: options.env,
      stdio: ["pipe", "pipe", "pipe"],
      detached: process.platform !== "win32",
    });

    child.stdin?.on("error", () => {
      // Ignore EPIPE if child exits before reading stdin.
    });
    child.stdin?.end();

    const stdoutChunks: Buffer[] = [];
    const stderrChunks: Buffer[] = [];
    let stdoutBytes = 0;
    let stderrBytes = 0;
    let timedOut = false;
    let settled = false;
    let killTimer: NodeJS.Timeout | undefined;
    let forceFinishTimer: NodeJS.Timeout | undefined;

    const collect = (chunk: Buffer, chunks: Buffer[], currentBytes: number): number => {
      if (currentBytes >= options.maxBufferBytes) {
        return currentBytes;
      }
      const remaining = options.maxBufferBytes - currentBytes;
      if (chunk.length <= remaining) {
        chunks.push(chunk);
        return currentBytes + chunk.length;
      }
      chunks.push(chunk.subarray(0, remaining));
      return options.maxBufferBytes;
    };

    child.stdout?.on("data", (chunk: Buffer) => {
      stdoutBytes = collect(chunk, stdoutChunks, stdoutBytes);
    });
    child.stderr?.on("data", (chunk: Buffer) => {
      stderrBytes = collect(chunk, stderrChunks, stderrBytes);
    });

    const clearAllTimers = (): void => {
      clearTimeout(deadlineTimer);
      if (killTimer !== undefined) {
        clearTimeout(killTimer);
      }
      if (forceFinishTimer !== undefined) {
        clearTimeout(forceFinishTimer);
      }
    };

    const finish = (
      status: number | null,
      signal: NodeJS.Signals | null,
      error?: Error,
    ): void => {
      if (settled) {
        return;
      }
      settled = true;
      clearAllTimers();
      const finalize = (): void => {
        resolve({
          status,
          signal,
          stdout: Buffer.concat(stdoutChunks).toString("utf8"),
          stderr: Buffer.concat(stderrChunks).toString("utf8"),
          timedOut,
          ...(error ? { error } : {}),
        });
      };
      if (timedOut) {
        void ensureProcessGroupDead(child.pid).finally(finalize);
      } else {
        finalize();
      }
    };

    const deadlineTimer = setTimeout(() => {
      timedOut = true;
      killProcessGroup(child.pid, "SIGTERM");
      killTimer = setTimeout(() => {
        killProcessGroup(child.pid, "SIGKILL");
      }, KILL_GRACE_MS);
      forceFinishTimer = setTimeout(() => {
        killProcessGroup(child.pid, "SIGKILL");
        child.stdout?.destroy();
        child.stderr?.destroy();
        finish(null, "SIGKILL");
      }, KILL_GRACE_MS + 500);
    }, Math.max(1, options.timeoutMs));

    child.on("error", (err: Error) => {
      finish(null, null, err);
    });

    child.on("close", (code: number | null, signal: NodeJS.Signals | null) => {
      finish(code, signal);
    });
  });
}

/**
 * Digests one gate's declared read-set together with the toolchain identity
 * and sanitized execution environment.
 *
 * A gate with no declaration in `PACKAGE.ts` has no read-set, so it is reported
 * as undeclared and the caller never serves or stores a cached result for it.
 */
async function computeInputDigest(
  repoRoot: string,
  packageDir: string,
  cacheDirectory: string,
  gate: GateRequest,
  pythonVersion: string,
  uvVersion: string,
  envDigest: string,
): Promise<ReadSetDigest> {
  if (!isGateName(gate.name)) {
    const undeclared = { schema: CACHE_SCHEMA_VERSION, gate: gate.name, read_set: null };
    return { digest: sha256Hex(canonicalStringify(undeclared)), fileCount: 0, declared: false };
  }

  const pathSet = new Set<string>();
  for (const declared of S.Target.metadata(Package[gate.name]).inputs) {
    if (declared._tag === "Glob") {
      // PACKAGE.ts is a declaration file for the whole repository, so its
      // workspace-rooted globs are not bounded by the `.smithers` package.
      const matched = await S.Input.expandGlob(repoRoot, packageDir, declared, {
        cacheDirectory,
        packageScoped: false,
      });
      for (const matchedPath of matched) {
        pathSet.add(matchedPath);
      }
    } else if (declared._tag === "File") {
      pathSet.add(S.Input.resolvePath(packageDir, declared.path));
    } else {
      throw new Error(`Unsupported declared input ${declared._tag} for gate ${gate.name}`);
    }
  }

  const files = await S.Input.digestFiles(repoRoot, Array.from(pathSet).sort(compareCodeUnits));
  const uvLock = await S.Input.digestFile(path.join(repoRoot, "uv.lock"), {
    workspaceRoot: repoRoot,
  });

  let workspacePathsSha256: string | null = null;
  if (EXISTENCE_SENSITIVE_GATES.includes(gate.name)) {
    const allPaths = await S.Input.discoverFiles(repoRoot, { cacheDirectory });
    workspacePathsSha256 = sha256Hex(canonicalStringify(allPaths));
  }

  const key = {
    schema: CACHE_SCHEMA_VERSION,
    gate: gate.name,
    python_version: pythonVersion,
    uv_version: uvVersion,
    node_version: process.version,
    env_digest: envDigest,
    uv_lock_sha256: uvLock ?? null,
    commands: gate.commands,
    files: files.map((entry) => ({ path: entry.path, digest: entry.digest ?? null })),
    workspace_paths_sha256: workspacePathsSha256,
  };
  return { digest: sha256Hex(canonicalStringify(key)), fileCount: files.length, declared: true };
}

/** Accepts only a stored passing result of the expected shape. */
function parseCachedCommands(raw: unknown, gateName: string): CommandResult[] | null {
  if (typeof raw !== "object" || raw === null) {
    return null;
  }
  const obj = raw as Record<string, unknown>;
  if (obj.ok !== true || obj.gate !== gateName || !Array.isArray(obj.commands)) {
    return null;
  }
  const commands: CommandResult[] = [];
  for (const item of obj.commands) {
    if (typeof item !== "object" || item === null) {
      return null;
    }
    const entry = item as Record<string, unknown>;
    if (
      !Array.isArray(entry.cmd) ||
      entry.returncode !== 0 ||
      typeof entry.stdout !== "string" ||
      typeof entry.stderr !== "string"
    ) {
      return null;
    }
    commands.push({
      cmd: entry.cmd.map(String),
      returncode: 0,
      stdout: entry.stdout,
      stderr: entry.stderr,
    });
  }
  return commands;
}

async function runCommands(
  repoRoot: string,
  commands: ReadonlyArray<ReadonlyArray<string>>,
  timeoutMs: number,
  env: NodeJS.ProcessEnv,
): Promise<{ verdict: GateVerdict; error?: string; results: CommandResult[] }> {
  if (commands.length === 0) {
    return {
      verdict: "INFRA_FAIL",
      error: "Gate has no commands declared (fail-closed)",
      results: [],
    };
  }

  const deadlineMs = Date.now() + timeoutMs;
  const results: CommandResult[] = [];
  for (const cmd of commands) {
    const [exe, ...args] = cmd;
    if (exe === undefined) {
      results.push({ cmd, returncode: 1, stdout: "", stderr: "Empty command in gate request" });
      return { verdict: "INFRA_FAIL", error: "Empty command in gate request", results };
    }
    const remainingMs = deadlineMs - Date.now();
    if (remainingMs <= 0) {
      results.push({
        cmd,
        returncode: 124,
        timed_out: true,
        stdout: "",
        stderr: `Gate exceeded hard wall-clock deadline (${timeoutMs}ms)`,
      });
      return {
        verdict: "INFRA_FAIL",
        error: `Gate exceeded hard wall-clock deadline (${timeoutMs}ms)`,
        results,
      };
    }
    const proc = await spawnWithProcessGroupTimeout(exe, args, {
      cwd: repoRoot,
      env,
      timeoutMs: remainingMs,
      maxBufferBytes: MAX_COMMAND_BUFFER_BYTES,
    });
    const timedOut = proc.timedOut;
    const spawnFailed = proc.error !== undefined || proc.status === null;
    const returncode = proc.status ?? (timedOut ? 124 : proc.error ? 127 : 1);
    const stderr = proc.error
      ? `${proc.stderr}${proc.stderr ? "\n" : ""}${proc.error.message}`
      : proc.stderr;
    results.push({
      cmd,
      returncode,
      ...(timedOut ? { timed_out: true } : {}),
      stdout: proc.stdout,
      stderr,
    });
    if (timedOut) {
      return {
        verdict: "INFRA_FAIL",
        error: `Gate exceeded hard wall-clock deadline (${timeoutMs}ms)`,
        results,
      };
    }
    if (spawnFailed) {
      return {
        verdict: "INFRA_FAIL",
        error: proc.error
          ? proc.error.message
          : `Command terminated by signal ${proc.signal ?? "unknown"}`,
        results,
      };
    }
    if (returncode !== 0) {
      return { verdict: "FAILED", results };
    }
  }
  return { verdict: "PASSED", results };
}

function buildCacheLayer(dbPath: string) {
  const database = Layer.provideMerge(
    DurableWriter.layer(),
    NodeDatabase.layer({ filename: dbPath }),
  );
  return CacheStore.layer.pipe(Layer.provide(Layer.provideMerge(Migrations.layer, database)));
}

async function runGates(request: RunnerRequest): Promise<RunnerResponse> {
  const scriptDir = path.dirname(fileURLToPath(import.meta.url));
  const repoRoot = path.resolve(request.root);
  const packageDir = path.relative(repoRoot, scriptDir).split(path.sep).join("/");
  const flowsDir = path.resolve(request.flows_dir);
  const cacheDirectory = cacheDirectoryFor(repoRoot, flowsDir);
  mkdirSync(flowsDir, { recursive: true });
  const { env: gateEnv, envDigest } = buildGateEnv(repoRoot);
  const uvVersion = detectUvVersion(repoRoot, gateEnv);
  const runId = `gate-${randomUUID()}`;

  const program = Effect.gen(function* () {
    const store = yield* CacheStore.CacheStore;
    const results: GateResult[] = [];
    const expectedTargets = request.gates.map((g) => g.name);
    let eventSeq = 0;

    for (const gate of request.gates) {
      const startNs = process.hrtime.bigint();
      const before = computeTreeDigest(repoRoot);
      const input = yield* Effect.promise(() =>
        computeInputDigest(
          repoRoot,
          packageDir,
          cacheDirectory,
          gate,
          request.python_version,
          uvVersion,
          envDigest,
        ),
      );
      const base = {
        gate: gate.name,
        orchestrator: "smithers" as const,
        input_digest: input.digest,
        read_set_file_count: input.fileCount,
        before_sha256: before.sha256,
      };

      if (before.violations.length > 0) {
        results.push({
          ...base,
          verdict: "INFRA_FAIL",
          ok: false,
          cache_hit: false,
          error: `Forbidden cache artifacts present before run: ${JSON.stringify(before.violations.slice(0, 5))}`,
          duration_seconds: elapsedSeconds(startNs),
          after_sha256: before.sha256,
          tree_clean: false,
          artifact_violations: before.violations,
          commands: [],
          timestamp_utc: new Date().toISOString(),
        });
        continue;
      }

      if (input.declared) {
        const cached = yield* store.get(input.digest);
        const cachedCommands = Option.isSome(cached)
          ? parseCachedCommands(cached.value.result, gate.name)
          : null;
        if (cachedCommands !== null) {
          results.push({
            ...base,
            verdict: "PASSED",
            ok: true,
            cache_hit: true,
            duration_seconds: elapsedSeconds(startNs),
            after_sha256: before.sha256,
            tree_clean: true,
            artifact_violations: [],
            commands: cachedCommands,
            timestamp_utc: new Date().toISOString(),
          });
          continue;
        }
      }

      const gateTimeoutMs =
        gate.timeout_ms ?? request.timeout_ms ?? DEFAULT_COMMAND_TIMEOUT_MS;
      const executed = yield* Effect.promise(() =>
        runCommands(repoRoot, gate.commands, gateTimeoutMs, gateEnv),
      );
      const after = computeTreeDigest(repoRoot);
      const treeClean = before.sha256 === after.sha256 && after.violations.length === 0;
      const verdict: GateVerdict =
        executed.verdict === "INFRA_FAIL"
          ? "INFRA_FAIL"
          : !treeClean
            ? "INFRA_FAIL"
            : executed.verdict;
      const gateOk = verdict === "PASSED";

      // Only a PASSED gate over an unchanged tree is ever stored.
      if (gateOk && input.declared) {
        eventSeq += 1;
        const stored = yield* Effect.exit(
          store.put({
            keyDigest: input.digest,
            result: {
              ok: true,
              verdict: "PASSED",
              gate: gate.name,
              commands: executed.results.map((entry) => ({
                cmd: entry.cmd,
                returncode: entry.returncode,
                stdout: truncateText(entry.stdout, MAX_CACHED_STREAM_CHARS),
                stderr: truncateText(entry.stderr, MAX_CACHED_STREAM_CHARS),
              })),
            },
            meta: {
              schema: CACHE_SCHEMA_VERSION,
              gate: gate.name,
              python_version: request.python_version,
              uv_version: uvVersion,
              node_version: process.version,
              env_digest: envDigest,
              read_set_file_count: input.fileCount,
            },
            createdAtMs: Date.now(),
            recordedRunId: runId,
            recordedEventSeq: eventSeq,
          }),
        );
        if (Exit.isFailure(stored)) {
          // The gate result stands. A failed cache write only costs a re-run.
          process.stderr.write(`gate-runner: could not store ${gate.name} in the step cache\n`);
        }
      }

      results.push({
        ...base,
        verdict,
        ok: gateOk,
        cache_hit: false,
        ...(executed.error ? { error: executed.error } : {}),
        duration_seconds: elapsedSeconds(startNs),
        after_sha256: after.sha256,
        tree_clean: treeClean,
        artifact_violations: after.violations,
        commands: executed.results,
        timestamp_utc: new Date().toISOString(),
      });
    }

    // Fail-closed: non-empty expected_targets and every expected target explicitly PASSED.
    const byName = new Map(results.map((r) => [r.gate, r]));
    const allPassed =
      expectedTargets.length > 0 &&
      results.length === expectedTargets.length &&
      expectedTargets.every((name) => byName.get(name)?.verdict === "PASSED");

    return {
      ok: allPassed,
      orchestrator: "smithers" as const,
      expected_targets: expectedTargets,
      gates: results,
    };
  });

  const cacheLayer = buildCacheLayer(path.join(flowsDir, "step-cache.sqlite"));
  return Effect.runPromise(program.pipe(Effect.provide(cacheLayer)));
}

function parseRequest(raw: string): RunnerRequest {
  const parsed: unknown = JSON.parse(raw);
  if (typeof parsed !== "object" || parsed === null) {
    throw new Error("Gate request must be a JSON object");
  }
  const obj = parsed as Record<string, unknown>;
  if (
    typeof obj.root !== "string" ||
    typeof obj.flows_dir !== "string" ||
    typeof obj.python_version !== "string" ||
    !Array.isArray(obj.gates)
  ) {
    throw new Error("Gate request requires root, flows_dir, python_version, and gates");
  }
  if (obj.gates.length === 0) {
    throw new Error("Gate request must declare at least one expected gate target");
  }
  const requestTimeoutMs =
    typeof obj.timeout_ms === "number" && Number.isFinite(obj.timeout_ms) && obj.timeout_ms > 0
      ? obj.timeout_ms
      : undefined;
  const gates: GateRequest[] = obj.gates.map((item: unknown) => {
    const gate = item as Record<string, unknown> | null;
    if (
      gate === null ||
      typeof gate !== "object" ||
      typeof gate.name !== "string" ||
      !Array.isArray(gate.commands) ||
      !gate.commands.every(
        (cmd: unknown) => Array.isArray(cmd) && cmd.every((arg: unknown) => typeof arg === "string"),
      )
    ) {
      throw new Error("Each gate requires a name and a list of argv commands");
    }
    const gateTimeoutMs =
      typeof gate.timeout_ms === "number" && Number.isFinite(gate.timeout_ms) && gate.timeout_ms > 0
        ? gate.timeout_ms
        : undefined;
    return {
      name: gate.name,
      commands: gate.commands as string[][],
      ...(gateTimeoutMs !== undefined ? { timeout_ms: gateTimeoutMs } : {}),
    };
  });
  return {
    root: obj.root,
    flows_dir: obj.flows_dir,
    python_version: obj.python_version,
    ...(requestTimeoutMs !== undefined ? { timeout_ms: requestTimeoutMs } : {}),
    gates,
  };
}

async function main(): Promise<void> {
  const response = await runGates(parseRequest(readFileSync(0, "utf8")));
  process.stdout.write(`${JSON.stringify(response)}\n`);
  process.exitCode = response.ok ? 0 : 1;
}

main().catch((err: unknown) => {
  const message = err instanceof Error ? (err.stack ?? err.message) : String(err);
  process.stderr.write(`gate-runner error: ${message}\n`);
  // Exit 2 means the runner itself failed, as opposed to a gate failing (1).
  process.exitCode = 2;
});
