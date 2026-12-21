#!/usr/bin/env node
/**
 * Durable research loop workflow sidecar for SwarmLab.
 *
 * Chains `propose -> guard -> witness -> record` over JSON stdio commands and
 * memoizes deterministic `guard` and `witness` evaluations in `@smthrs/step-cache`
 * (`.flows/step-cache.sqlite`) keyed by:
 *   (problem_id, base_sha, patch_diff_sha256, canonical_verifier_spec,
 *    sandbox_kind, environment_digest, env_digest, step_argv, step_file_digests)
 *
 * Step children run in the same sanitized allowlisted environment as gate
 * commands (`../child-env.ts`), never the raw `process.env`, and `env_digest`
 * is the semantic hash of that exact child env.
 *
 * `ok` means the loop ran without an infra/protocol failure. `solution_found`
 * is true only when a witness genuinely passed (`status === "PASSED"`).
 *
 * Stochastic `propose` steps are never cached across `(iteration_index, repair_turn)`
 * invocations, self-reported proposer hashes are never trusted over computed SHA-256
 * of `patch_diff`, and non-zero step exits are never written to the cache.
 */

import { spawn } from "node:child_process";
import { createHash, randomUUID } from "node:crypto";
import { existsSync, mkdirSync, readFileSync, statSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import * as DurableWriter from "@smthrs/database/DurableWriter";
import * as NodeDatabase from "@smthrs/database/node/NodeDatabase";
import { CacheStore, Migrations } from "@smthrs/step-cache";
import { Effect, Layer, Option } from "effect";

import {
  buildChildEnv,
  canonicalStringify,
  sha256Hex,
  type ChildEnv,
} from "../child-env.ts";
import { Workspace } from "../WORKSPACE.ts";

const STEP_CACHE_SCHEMA_VERSION = "swarmlab-research-step-v4";
const DEFAULT_STEP_CMD = "uv run swarmlab step {verb}";
const DEFAULT_STEP_TIMEOUT_MS = 600_000;
const DEFAULT_TOTAL_TIMEOUT_MS = 1_800_000;
const MAX_STEP_BUFFER_BYTES = 32 * 1024 * 1024;
const KILL_GRACE_MS = 150;

type StepVerb = "propose" | "guard" | "witness" | "record";
type StepVerdict = "PASSED" | "FAILED" | "INFRA_FAIL";
type WorkflowStatus =
  | "PASSED"
  | "GUARD_PASSED_NO_WITNESS_PASS"
  | "NO_PATCH_PASSED_GUARD"
  | "FAILED"
  | "INFRA_FAIL";

interface WorkflowInput {
  readonly root?: string;
  readonly flows_dir?: string;
  readonly problem_id: string;
  readonly base_sha: string;
  readonly verifier_spec: unknown;
  readonly sandbox_kind: string;
  readonly environment_digest: string;
  readonly iterations: number;
  readonly repair_turns: number;
  readonly step_timeout_ms?: number;
  readonly total_timeout_ms?: number;
  readonly totalTimeoutMs?: number;
  readonly step_cmd?: string;
  readonly step_argv?: ReadonlyArray<string>;
}

interface StepCommandOutcome {
  readonly ok: boolean;
  readonly verdict: StepVerdict;
  readonly returncode: number;
  readonly timed_out?: boolean;
  readonly output: Record<string, unknown> | null;
  readonly stderr: string;
  readonly error?: string;
}

interface StepSummary {
  readonly verb: StepVerb;
  readonly verdict: StepVerdict;
  readonly ok: boolean;
  readonly cache_hit: boolean;
  readonly input_digest?: string;
  readonly duration_seconds: number;
  readonly output: Record<string, unknown> | null;
  readonly error?: string;
}

interface IterationSummary {
  readonly iteration_index: number;
  readonly repair_turn: number;
  readonly ok: boolean;
  readonly patch_diff_sha256: string | null;
  readonly propose: StepSummary;
  readonly guard: StepSummary | null;
  readonly witness: StepSummary | null;
  readonly record: StepSummary | null;
}

interface WorkflowSummary {
  /** True when the loop ran to completion without infra/protocol failure. */
  readonly ok: boolean;
  /** True only when at least one witness genuinely passed (status PASSED). */
  readonly solution_found: boolean;
  readonly status: WorkflowStatus;
  readonly orchestrator: "smithers";
  readonly problem_id: string;
  readonly base_sha: string;
  readonly sandbox_kind: string;
  readonly environment_digest: string;
  readonly env_digest: string;
  readonly cache_db: string;
  readonly guard_passed_count: number;
  readonly witness_passed_count: number;
  readonly total_timed_out: boolean;
  readonly error?: string;
  readonly iterations: ReadonlyArray<IterationSummary>;
}

interface StepFileDigest {
  readonly index: number;
  readonly arg: string;
  readonly resolved_path: string;
  readonly sha256: string;
}

interface DeterministicStepKey {
  readonly schema: string;
  readonly verb: "guard" | "witness";
  readonly problem_id: string;
  readonly base_sha: string;
  readonly patch_diff_sha256: string;
  readonly propose_output_sha256?: string;
  readonly canonical_verifier_spec: string;
  readonly sandbox_kind: string;
  readonly environment_digest: string;
  readonly env_digest: string;
  readonly step_argv: ReadonlyArray<string>;
  /**
   * Digests of argv tokens (or `--flag=path` values) that resolve to regular
   * files. Records `resolved_path`, so entries are checkout-local. Imported
   * helper modules and external verifier dependencies are NOT followed and
   * must be reflected through `environment_digest`.
   */
  readonly step_file_digests: ReadonlyArray<StepFileDigest>;
}

interface SpawnOutcome {
  readonly status: number | null;
  readonly signal: NodeJS.Signals | null;
  readonly stdout: string;
  readonly stderr: string;
  readonly timedOut: boolean;
  readonly error?: Error;
}

function roundDuration(startNs: bigint): number {
  const seconds = Number(process.hrtime.bigint() - startNs) / 1e9;
  return Math.round(seconds * 1000) / 1000;
}

function isPlainRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function resolveStepArgv(
  verb: StepVerb,
  stepArgv?: ReadonlyArray<string>,
  stepCmd?: string,
): string[] {
  const template =
    stepArgv && stepArgv.length > 0
      ? [...stepArgv]
      : (stepCmd ?? DEFAULT_STEP_CMD).trim().split(/\s+/).filter(Boolean);

  let replaced = false;
  const resolved = template.map((token) => {
    if (token.includes("{verb}")) {
      replaced = true;
      return token.replaceAll("{verb}", verb);
    }
    return token;
  });
  if (!replaced) {
    resolved.push(verb);
  }
  return resolved;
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

function spawnWithProcessGroupTimeout(
  exe: string,
  args: ReadonlyArray<string>,
  options: {
    readonly cwd: string;
    readonly env: NodeJS.ProcessEnv;
    readonly input: string;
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
      // Ignore EPIPE if child exits before consuming stdin.
    });
    child.stdin?.end(options.input, "utf8");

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

async function invokeJsonStep(
  repoRoot: string,
  argv: ReadonlyArray<string>,
  payload: Record<string, unknown>,
  timeoutMs: number,
  env: NodeJS.ProcessEnv,
): Promise<StepCommandOutcome> {
  const [exe, ...args] = argv;
  if (!exe) {
    return {
      ok: false,
      verdict: "INFRA_FAIL",
      returncode: 1,
      output: null,
      stderr: "",
      error: "Empty step command",
    };
  }
  const proc = await spawnWithProcessGroupTimeout(exe, args, {
    cwd: repoRoot,
    env,
    input: `${JSON.stringify(payload)}\n`,
    timeoutMs,
    maxBufferBytes: MAX_STEP_BUFFER_BYTES,
  });

  const timedOut = proc.timedOut;
  const spawnFailed = proc.error !== undefined || proc.status === null;
  const returncode = proc.status ?? (timedOut ? 124 : proc.error ? 127 : 1);
  const stderr = proc.error
    ? `${proc.stderr}${proc.stderr ? "\n" : ""}${proc.error.message}`
    : proc.stderr;
  const stdout = proc.stdout.trim();

  if (timedOut) {
    return {
      ok: false,
      verdict: "INFRA_FAIL",
      returncode,
      timed_out: true,
      output: null,
      stderr,
      error: `Step exceeded hard wall-clock deadline (${timeoutMs}ms)`,
    };
  }

  if (spawnFailed) {
    return {
      ok: false,
      verdict: "INFRA_FAIL",
      returncode,
      output: null,
      stderr,
      error: `Step command failed to execute: ${stderr.trim() || `signal ${proc.signal ?? "unknown"}`}`,
    };
  }

  if (returncode !== 0) {
    return {
      ok: false,
      verdict: "FAILED",
      returncode,
      output: null,
      stderr,
      error: `Step command exited with status ${returncode}${stderr ? `: ${stderr.trim()}` : ""}`,
    };
  }

  try {
    const parsed: unknown = stdout ? JSON.parse(stdout) : null;
    if (!isPlainRecord(parsed)) {
      return {
        ok: false,
        verdict: "INFRA_FAIL",
        returncode: 0,
        output: null,
        stderr,
        error: "Step command stdout must be a non-empty JSON object",
      };
    }
    return {
      ok: true,
      verdict: "PASSED",
      returncode: 0,
      output: parsed,
      stderr,
    };
  } catch (err: unknown) {
    const detail = err instanceof Error ? err.message : String(err);
    return {
      ok: false,
      verdict: "INFRA_FAIL",
      returncode: 0,
      output: null,
      stderr,
      error: `Failed to parse step stdout as JSON: ${detail}`,
    };
  }
}

function tryDigestLocalFile(repoRoot: string, candidate: string): {
  readonly resolvedPath: string;
  readonly sha256: string;
} | null {
  if (!candidate) {
    return null;
  }
  const resolved = path.isAbsolute(candidate)
    ? path.normalize(candidate)
    : path.resolve(repoRoot, candidate);
  try {
    if (!existsSync(resolved) || !statSync(resolved).isFile()) {
      return null;
    }
    const digest = createHash("sha256").update(readFileSync(resolved)).digest("hex");
    return { resolvedPath: resolved, sha256: digest };
  } catch {
    return null;
  }
}

/**
 * Extracts local file digests for any verifier argv token (or `--flag=path`
 * value) that resolves to an existing regular file so in-place script edits
 * invalidate guard/witness cache entries automatically.
 */
function digestStepArgvFiles(
  repoRoot: string,
  argv: ReadonlyArray<string>,
): ReadonlyArray<StepFileDigest> {
  const digests: StepFileDigest[] = [];
  for (let index = 0; index < argv.length; index += 1) {
    const token = argv[index];
    if (!token) {
      continue;
    }
    const direct = tryDigestLocalFile(repoRoot, token);
    if (direct !== null) {
      digests.push({
        index,
        arg: token,
        resolved_path: direct.resolvedPath,
        sha256: direct.sha256,
      });
      continue;
    }
    const eqIndex = token.indexOf("=");
    if (eqIndex > 0 && eqIndex < token.length - 1) {
      const valuePart = token.slice(eqIndex + 1);
      const fromFlag = tryDigestLocalFile(repoRoot, valuePart);
      if (fromFlag !== null) {
        digests.push({
          index,
          arg: token,
          resolved_path: fromFlag.resolvedPath,
          sha256: fromFlag.sha256,
        });
      }
    }
  }
  return digests;
}

function computeDeterministicStepDigest(
  repoRoot: string,
  verb: "guard" | "witness",
  input: WorkflowInput,
  patchDiffSha256: string,
  canonicalVerifierSpec: string,
  stepArgv: ReadonlyArray<string>,
  envDigest: string,
  proposeOutputSha256?: string,
): string {
  const key: DeterministicStepKey = {
    schema: STEP_CACHE_SCHEMA_VERSION,
    verb,
    problem_id: input.problem_id,
    base_sha: input.base_sha,
    patch_diff_sha256: patchDiffSha256,
    canonical_verifier_spec: canonicalVerifierSpec,
    sandbox_kind: input.sandbox_kind,
    environment_digest: input.environment_digest,
    env_digest: envDigest,
    step_argv: [...stepArgv],
    ...(proposeOutputSha256 ? { propose_output_sha256: proposeOutputSha256 } : {}),
    step_file_digests: digestStepArgvFiles(repoRoot, stepArgv),
  };
  return sha256Hex(canonicalStringify(key));
}

/**
 * Sanitized step child env: an explicit allowlist for research steps. Secrets such
 * as `*_API_KEY`, `*_TOKEN` or `*_SECRET` are never forwarded. Step commands
 * that need configuration should read `SWARMLAB_*` (non-credential) variables
 * or the standard toolchain prefixes listed in `child-env.ts`.
 */
function buildStepEnv(): ChildEnv {
  return buildChildEnv(process.env, { PYTHONDONTWRITEBYTECODE: "1" });
}

function buildCacheLayer(dbPath: string) {
  const dbLayer = Layer.provideMerge(
    DurableWriter.layer(),
    NodeDatabase.layer({ filename: dbPath }),
  );
  return CacheStore.layer.pipe(
    Layer.provide(Layer.provideMerge(Migrations.layer, dbLayer)),
  );
}

function toPlainObject(value: unknown): Record<string, unknown> | null {
  if (typeof value !== "object" || value === null || Array.isArray(value)) {
    return null;
  }
  return JSON.parse(JSON.stringify(value)) as Record<string, unknown>;
}

async function runWorkflow(input: WorkflowInput): Promise<WorkflowSummary> {
  const scriptDir = path.dirname(fileURLToPath(import.meta.url));
  const repoRoot = path.resolve(input.root ?? path.resolve(scriptDir, "..", ".."));
  const flowsDir = path.resolve(
    input.flows_dir ??
      process.env.SWARMLAB_FLOWS_DIR ??
      path.join(repoRoot, Workspace.cache.directory),
  );
  mkdirSync(flowsDir, { recursive: true });
  const dbPath = path.join(flowsDir, "step-cache.sqlite");
  const canonicalVerifierSpec = canonicalStringify(input.verifier_spec);
  const runId = `research-loop-${randomUUID()}`;
  const stepTimeoutMs = input.step_timeout_ms ?? DEFAULT_STEP_TIMEOUT_MS;
  const totalTimeoutMs =
    input.total_timeout_ms ?? input.totalTimeoutMs ?? DEFAULT_TOTAL_TIMEOUT_MS;
  const runDeadlineMs = Date.now() + totalTimeoutMs;
  const cacheLayer = buildCacheLayer(dbPath);
  const { env: stepEnv, envDigest }: ChildEnv = buildStepEnv();

  const computeEffectiveTimeoutMs = (): number | null => {
    const remaining = runDeadlineMs - Date.now();
    if (remaining <= 0) {
      return null;
    }
    return Math.min(stepTimeoutMs, remaining);
  };

  const isTotalDeadlineHit = (timedOut: boolean | undefined, budgetMs: number): boolean =>
    Boolean(timedOut && (budgetMs < stepTimeoutMs || Date.now() >= runDeadlineMs));

  const program = Effect.gen(function* () {
    const store = yield* CacheStore.CacheStore;
    const iterationSummaries: IterationSummary[] = [];
    let hardFailureVerdict: "FAILED" | "INFRA_FAIL" | null = null;
    let totalTimedOut = false;
    let workflowError: string | undefined;
    let guardPassedCount = 0;
    let witnessPassedCount = 0;
    let eventSeq = 0;

    const recordHardFailure = (verdict: StepVerdict, reason?: string): void => {
      if (verdict === "INFRA_FAIL") {
        hardFailureVerdict = "INFRA_FAIL";
      } else if (verdict === "FAILED" && hardFailureVerdict === null) {
        hardFailureVerdict = "FAILED";
      }
      if (reason && workflowError === undefined) {
        workflowError = reason;
      }
    };

    const markTotalDeadlineExceeded = (): void => {
      totalTimedOut = true;
      recordHardFailure(
        "INFRA_FAIL",
        `Workflow exceeded total wall-clock deadline (${totalTimeoutMs}ms)`,
      );
    };

    outerLoop: for (let iterationIndex = 0; iterationIndex < input.iterations; iterationIndex += 1) {
      let priorFeedback: Record<string, unknown> | null = null;
      const totalTurns = Math.max(1, input.repair_turns + 1);

      for (let repairTurn = 0; repairTurn < totalTurns; repairTurn += 1) {
        const proposeBudgetMs = computeEffectiveTimeoutMs();
        if (proposeBudgetMs === null) {
          markTotalDeadlineExceeded();
          break outerLoop;
        }

        // 1. PROPOSE (stochastic, NEVER cached across iteration_index / repair_turn)
        const proposeStart = process.hrtime.bigint();
        const proposeArgv = resolveStepArgv("propose", input.step_argv, input.step_cmd);
        const proposeExec = yield* Effect.promise(() =>
          invokeJsonStep(
            repoRoot,
            proposeArgv,
            {
              verb: "propose",
              problem_id: input.problem_id,
              base_sha: input.base_sha,
              iteration_index: iterationIndex,
              repair_turn: repairTurn,
              verifier_spec: input.verifier_spec,
              sandbox_kind: input.sandbox_kind,
              environment_digest: input.environment_digest,
              prior_feedback: priorFeedback,
            },
            proposeBudgetMs,
            stepEnv,
          ),
        );
        const proposeSummary: StepSummary = {
          verb: "propose",
          verdict: proposeExec.verdict,
          ok: proposeExec.ok,
          cache_hit: false,
          duration_seconds: roundDuration(proposeStart),
          output: proposeExec.output,
          ...(proposeExec.error ? { error: proposeExec.error } : {}),
        };

        if (!proposeExec.ok || !proposeExec.output) {
          if (isTotalDeadlineHit(proposeExec.timed_out, proposeBudgetMs)) {
            markTotalDeadlineExceeded();
          } else {
            recordHardFailure(proposeExec.verdict, proposeExec.error);
          }
          iterationSummaries.push({
            iteration_index: iterationIndex,
            repair_turn: repairTurn,
            ok: false,
            patch_diff_sha256: null,
            propose: proposeSummary,
            guard: null,
            witness: null,
            record: null,
          });
          if (totalTimedOut) {
            break outerLoop;
          }
          break;
        }

        // Never trust proposer-supplied hashes: require patch_diff and always
        // compute SHA-256 directly from patch_diff bytes, failing closed on any
        // missing patch_diff or mismatch with a self-reported hash.
        if (typeof proposeExec.output.patch_diff !== "string") {
          const err = "Propose output missing required string field 'patch_diff'";
          recordHardFailure("INFRA_FAIL", err);
          iterationSummaries.push({
            iteration_index: iterationIndex,
            repair_turn: repairTurn,
            ok: false,
            patch_diff_sha256: null,
            propose: {
              ...proposeSummary,
              verdict: "INFRA_FAIL",
              ok: false,
              error: err,
            },
            guard: null,
            witness: null,
            record: null,
          });
          break;
        }

        const patchDiff = proposeExec.output.patch_diff;
        const patchDiffSha256 = sha256Hex(patchDiff);
        const reportedHash = proposeExec.output.patch_diff_sha256;
        if (reportedHash !== undefined && reportedHash !== null) {
          if (typeof reportedHash !== "string" || reportedHash !== patchDiffSha256) {
            const err =
              `Propose self-reported patch_diff_sha256 (${String(reportedHash)}) ` +
              `disagrees with computed SHA-256 (${patchDiffSha256})`;
            recordHardFailure("INFRA_FAIL", err);
            iterationSummaries.push({
              iteration_index: iterationIndex,
              repair_turn: repairTurn,
              ok: false,
              patch_diff_sha256: patchDiffSha256,
              propose: {
                ...proposeSummary,
                verdict: "INFRA_FAIL",
                ok: false,
                error: err,
              },
              guard: null,
              witness: null,
              record: null,
            });
            break;
          }
        }

        // 2. GUARD (deterministic, content-addressed via @smthrs/step-cache)
        const guardStart = process.hrtime.bigint();
        const guardArgv = resolveStepArgv("guard", input.step_argv, input.step_cmd);
        const guardDigest = computeDeterministicStepDigest(
          repoRoot,
          "guard",
          input,
          patchDiffSha256,
          canonicalVerifierSpec,
          guardArgv,
          envDigest,
        );
        const cachedGuard = yield* store.get(guardDigest);
        let guardSummary: StepSummary;
        let guardAllowed = false;

        if (Option.isSome(cachedGuard)) {
          const cachedOutput = toPlainObject(cachedGuard.value.result);
          const isOk = cachedOutput !== null;
          // Fail-closed: require explicit boolean true for both allowed and ok.
          guardAllowed = isOk && cachedOutput.allowed === true && cachedOutput.ok === true;
          guardSummary = {
            verb: "guard",
            verdict: isOk ? "PASSED" : "INFRA_FAIL",
            ok: isOk,
            cache_hit: true,
            input_digest: guardDigest,
            duration_seconds: roundDuration(guardStart),
            output: cachedOutput,
          };
        } else {
          const guardBudgetMs = computeEffectiveTimeoutMs();
          if (guardBudgetMs === null) {
            markTotalDeadlineExceeded();
            iterationSummaries.push({
              iteration_index: iterationIndex,
              repair_turn: repairTurn,
              ok: false,
              patch_diff_sha256: patchDiffSha256,
              propose: proposeSummary,
              guard: {
                verb: "guard",
                verdict: "INFRA_FAIL",
                ok: false,
                cache_hit: false,
                input_digest: guardDigest,
                duration_seconds: roundDuration(guardStart),
                output: null,
                error: workflowError,
              },
              witness: null,
              record: null,
            });
            break outerLoop;
          }
          const guardExec = yield* Effect.promise(() =>
            invokeJsonStep(
              repoRoot,
              guardArgv,
              {
                verb: "guard",
                problem_id: input.problem_id,
                base_sha: input.base_sha,
                patch_diff: patchDiff,
                patch_diff_sha256: patchDiffSha256,
                verifier_spec: input.verifier_spec,
                sandbox_kind: input.sandbox_kind,
                environment_digest: input.environment_digest,
                propose_output: proposeExec.output,
              },
              guardBudgetMs,
              stepEnv,
            ),
          );
          if (isTotalDeadlineHit(guardExec.timed_out, guardBudgetMs)) {
            markTotalDeadlineExceeded();
          }
          if (guardExec.ok && guardExec.output) {
            eventSeq += 1;
            yield* store.put({
              keyDigest: guardDigest,
              result: guardExec.output,
              meta: {
                schema: STEP_CACHE_SCHEMA_VERSION,
                verb: "guard",
                problem_id: input.problem_id,
                patch_diff_sha256: patchDiffSha256,
                env_digest: envDigest,
                step_argv: guardArgv,
              },
              createdAtMs: Date.now(),
              recordedRunId: runId,
              recordedEventSeq: eventSeq,
            });
            // Fail-closed: require explicit boolean true for both allowed and ok.
            guardAllowed = guardExec.output.allowed === true && guardExec.output.ok === true;
          }
          guardSummary = {
            verb: "guard",
            verdict: guardExec.verdict,
            ok: guardExec.ok,
            cache_hit: false,
            input_digest: guardDigest,
            duration_seconds: roundDuration(guardStart),
            output: guardExec.output,
            ...(guardExec.error ? { error: guardExec.error } : {}),
          };
        }

        if (guardSummary.verdict === "PASSED" && guardAllowed) {
          guardPassedCount += 1;
        }

        // 3. WITNESS (deterministic, content-addressed via @smthrs/step-cache)
        let witnessSummary: StepSummary | null = null;
        if (!totalTimedOut && guardSummary.ok && guardAllowed) {
          const witnessStart = process.hrtime.bigint();
          const witnessArgv = resolveStepArgv("witness", input.step_argv, input.step_cmd);
          const witnessDigest = computeDeterministicStepDigest(
            repoRoot,
            "witness",
            input,
            patchDiffSha256,
            canonicalVerifierSpec,
            witnessArgv,
            envDigest,
            sha256Hex(canonicalStringify(proposeExec.output)),
          );
          const cachedWitness = yield* store.get(witnessDigest);

          if (Option.isSome(cachedWitness)) {
            const cachedOutput = toPlainObject(cachedWitness.value.result);
            const isOk = cachedOutput !== null;
            witnessSummary = {
              verb: "witness",
              verdict: isOk ? "PASSED" : "INFRA_FAIL",
              ok: isOk,
              cache_hit: true,
              input_digest: witnessDigest,
              duration_seconds: roundDuration(witnessStart),
              output: cachedOutput,
            };
          } else {
            const witnessBudgetMs = computeEffectiveTimeoutMs();
            if (witnessBudgetMs === null) {
              markTotalDeadlineExceeded();
              witnessSummary = {
                verb: "witness",
                verdict: "INFRA_FAIL",
                ok: false,
                cache_hit: false,
                input_digest: witnessDigest,
                duration_seconds: roundDuration(witnessStart),
                output: null,
                error: workflowError,
              };
            } else {
              const witnessExec = yield* Effect.promise(() =>
                invokeJsonStep(
                  repoRoot,
                  witnessArgv,
                  {
                    verb: "witness",
                    problem_id: input.problem_id,
                    base_sha: input.base_sha,
                    patch_diff: patchDiff,
                    patch_diff_sha256: patchDiffSha256,
                    verifier_spec: input.verifier_spec,
                    sandbox_kind: input.sandbox_kind,
                    environment_digest: input.environment_digest,
                    propose_output: proposeExec.output,
                    guard_output: guardSummary.output,
                  },
                  witnessBudgetMs,
                  stepEnv,
                ),
              );
              if (isTotalDeadlineHit(witnessExec.timed_out, witnessBudgetMs)) {
                markTotalDeadlineExceeded();
              }
              if (witnessExec.ok && witnessExec.output) {
                eventSeq += 1;
                yield* store.put({
                  keyDigest: witnessDigest,
                  result: witnessExec.output,
                  meta: {
                    schema: STEP_CACHE_SCHEMA_VERSION,
                    verb: "witness",
                    problem_id: input.problem_id,
                    patch_diff_sha256: patchDiffSha256,
                    env_digest: envDigest,
                    step_argv: witnessArgv,
                  },
                  createdAtMs: Date.now(),
                  recordedRunId: runId,
                  recordedEventSeq: eventSeq,
                });
              }
              witnessSummary = {
                verb: "witness",
                verdict: witnessExec.verdict,
                ok: witnessExec.ok,
                cache_hit: false,
                input_digest: witnessDigest,
                duration_seconds: roundDuration(witnessStart),
                output: witnessExec.output,
                ...(witnessExec.error ? { error: witnessExec.error } : {}),
              };
            }
          }
        }

        // 4. RECORD (side-effecting ledger append, never cached)
        let recordSummary: StepSummary | null = null;
        if (!totalTimedOut) {
          const recordStart = process.hrtime.bigint();
          const recordBudgetMs = computeEffectiveTimeoutMs();
          if (recordBudgetMs === null) {
            markTotalDeadlineExceeded();
            recordSummary = {
              verb: "record",
              verdict: "INFRA_FAIL",
              ok: false,
              cache_hit: false,
              duration_seconds: roundDuration(recordStart),
              output: null,
              error: workflowError,
            };
          } else {
            const recordArgv = resolveStepArgv("record", input.step_argv, input.step_cmd);
            const recordExec = yield* Effect.promise(() =>
              invokeJsonStep(
                repoRoot,
                recordArgv,
                {
                  verb: "record",
                  problem_id: input.problem_id,
                  base_sha: input.base_sha,
                  iteration_index: iterationIndex,
                  repair_turn: repairTurn,
                  patch_diff_sha256: patchDiffSha256,
                  propose_output: proposeSummary.output,
                  guard_output: guardSummary.output,
                  guard_cache_hit: guardSummary.cache_hit,
                  witness_output: witnessSummary?.output ?? null,
                  witness_cache_hit: witnessSummary?.cache_hit ?? false,
                },
                recordBudgetMs,
                stepEnv,
              ),
            );
            if (isTotalDeadlineHit(recordExec.timed_out, recordBudgetMs)) {
              markTotalDeadlineExceeded();
            }
            recordSummary = {
              verb: "record",
              verdict: recordExec.verdict,
              ok: recordExec.ok,
              cache_hit: false,
              duration_seconds: roundDuration(recordStart),
              output: recordExec.output,
              ...(recordExec.error ? { error: recordExec.error } : {}),
            };
          }
        }

        const stepVerdicts: StepVerdict[] = [proposeSummary.verdict, guardSummary.verdict];
        if (witnessSummary !== null) {
          stepVerdicts.push(witnessSummary.verdict);
        }
        if (recordSummary !== null) {
          stepVerdicts.push(recordSummary.verdict);
        }
        for (const v of stepVerdicts) {
          if (v !== "PASSED") {
            recordHardFailure(v);
          }
        }

        const turnOk =
          !totalTimedOut &&
          proposeSummary.verdict === "PASSED" &&
          guardSummary.verdict === "PASSED" &&
          (witnessSummary === null ? !guardAllowed : witnessSummary.verdict === "PASSED") &&
          recordSummary !== null &&
          recordSummary.verdict === "PASSED";

        iterationSummaries.push({
          iteration_index: iterationIndex,
          repair_turn: repairTurn,
          ok: turnOk,
          patch_diff_sha256: patchDiffSha256,
          propose: proposeSummary,
          guard: guardSummary,
          witness: witnessSummary,
          record: recordSummary,
        });

        if (totalTimedOut) {
          break outerLoop;
        }

        // Fail-closed: require explicit boolean true for both passed and ok.
        const witnessPassed =
          witnessSummary !== null &&
          witnessSummary.verdict === "PASSED" &&
          witnessSummary.output !== null &&
          witnessSummary.output.passed === true &&
          witnessSummary.output.ok === true;

        if (witnessPassed) {
          witnessPassedCount += 1;
          break;
        }
        priorFeedback = {
          guard: guardSummary.output,
          witness: witnessSummary?.output ?? null,
        };
      }
    }

    let status: WorkflowStatus;
    let ok: boolean;
    if (hardFailureVerdict === "INFRA_FAIL") {
      status = "INFRA_FAIL";
      ok = false;
    } else if (hardFailureVerdict === "FAILED") {
      status = "FAILED";
      ok = false;
    } else if (guardPassedCount === 0) {
      status = "NO_PATCH_PASSED_GUARD";
      ok = false;
      workflowError = workflowError ?? "No proposed patch passed guard";
    } else if (witnessPassedCount > 0) {
      status = "PASSED";
      ok = true;
    } else {
      status = "GUARD_PASSED_NO_WITNESS_PASS";
      ok = true;
    }

    // `ok` answers "did the loop run cleanly"; `solution_found` answers "did a
    // witness genuinely pass". GUARD_PASSED_NO_WITNESS_PASS is ok=true but
    // solution_found=false.
    const solutionFound = status === "PASSED" && witnessPassedCount > 0;

    return {
      ok,
      solution_found: solutionFound,
      status,
      orchestrator: "smithers" as const,
      problem_id: input.problem_id,
      base_sha: input.base_sha,
      sandbox_kind: input.sandbox_kind,
      environment_digest: input.environment_digest,
      env_digest: envDigest,
      cache_db: dbPath,
      guard_passed_count: guardPassedCount,
      witness_passed_count: witnessPassedCount,
      total_timed_out: totalTimedOut,
      ...(workflowError ? { error: workflowError } : {}),
      iterations: iterationSummaries,
    };
  });

  return Effect.runPromise(program.pipe(Effect.provide(cacheLayer)));
}

function parseJsonOrString(raw: string): unknown {
  try {
    return JSON.parse(raw);
  } catch {
    return raw;
  }
}

function parseCliArgs(argv: ReadonlyArray<string>): WorkflowInput {
  let fileInput: Partial<WorkflowInput> = {};
  const cli: Partial<WorkflowInput> = {};

  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i];
    if (arg === "--input" && argv[i + 1]) {
      const inputPath = argv[++i];
      fileInput = JSON.parse(readFileSync(inputPath, "utf8")) as Partial<WorkflowInput>;
    } else if (arg === "--root" && argv[i + 1]) {
      (cli as Record<string, unknown>).root = argv[++i];
    } else if (arg === "--flows-dir" && argv[i + 1]) {
      (cli as Record<string, unknown>).flows_dir = argv[++i];
    } else if (arg === "--problem-id" && argv[i + 1]) {
      (cli as Record<string, unknown>).problem_id = argv[++i];
    } else if (arg === "--base-sha" && argv[i + 1]) {
      (cli as Record<string, unknown>).base_sha = argv[++i];
    } else if (arg === "--verifier-spec" && argv[i + 1]) {
      (cli as Record<string, unknown>).verifier_spec = parseJsonOrString(argv[++i]);
    } else if (arg === "--sandbox-kind" && argv[i + 1]) {
      (cli as Record<string, unknown>).sandbox_kind = argv[++i];
    } else if (arg === "--environment-digest" && argv[i + 1]) {
      (cli as Record<string, unknown>).environment_digest = argv[++i];
    } else if (arg === "--iterations" && argv[i + 1]) {
      (cli as Record<string, unknown>).iterations = Number.parseInt(argv[++i], 10);
    } else if (arg === "--repair-turns" && argv[i + 1]) {
      (cli as Record<string, unknown>).repair_turns = Number.parseInt(argv[++i], 10);
    } else if (arg === "--step-timeout-ms" && argv[i + 1]) {
      (cli as Record<string, unknown>).step_timeout_ms = Number.parseInt(argv[++i], 10);
    } else if (arg === "--total-timeout-ms" && argv[i + 1]) {
      (cli as Record<string, unknown>).total_timeout_ms = Number.parseInt(argv[++i], 10);
    } else if (arg === "--step-cmd" && argv[i + 1]) {
      (cli as Record<string, unknown>).step_cmd = argv[++i];
    } else if (arg === "--step-argv-json" && argv[i + 1]) {
      (cli as Record<string, unknown>).step_argv = JSON.parse(argv[++i]) as string[];
    }
  }

  const merged: Partial<WorkflowInput> = { ...fileInput, ...cli };
  if (!merged.problem_id || !merged.base_sha) {
    throw new Error("Both --problem-id and --base-sha (or JSON --input fields) are required");
  }

  const rawTotalTimeoutMs = merged.total_timeout_ms ?? merged.totalTimeoutMs;

  return {
    root: merged.root,
    flows_dir: merged.flows_dir,
    problem_id: merged.problem_id,
    base_sha: merged.base_sha,
    verifier_spec: merged.verifier_spec ?? {},
    sandbox_kind: merged.sandbox_kind ?? "local",
    environment_digest: merged.environment_digest ?? "default",
    iterations: Number.isFinite(merged.iterations) && (merged.iterations ?? 0) > 0 ? merged.iterations! : 1,
    repair_turns:
      Number.isFinite(merged.repair_turns) && (merged.repair_turns ?? 0) >= 0
        ? merged.repair_turns!
        : 0,
    step_timeout_ms:
      Number.isFinite(merged.step_timeout_ms) && (merged.step_timeout_ms ?? 0) > 0
        ? merged.step_timeout_ms!
        : DEFAULT_STEP_TIMEOUT_MS,
    total_timeout_ms:
      Number.isFinite(rawTotalTimeoutMs) && (rawTotalTimeoutMs ?? 0) > 0
        ? rawTotalTimeoutMs!
        : DEFAULT_TOTAL_TIMEOUT_MS,
    step_cmd: merged.step_cmd,
    step_argv: merged.step_argv,
  };
}

async function main(): Promise<void> {
  const input = parseCliArgs(process.argv.slice(2));
  const summary = await runWorkflow(input);
  process.stdout.write(`${JSON.stringify(summary)}\n`);
  process.exitCode = summary.ok ? 0 : 1;
}

main().catch((err: unknown) => {
  const message = err instanceof Error ? err.stack ?? err.message : String(err);
  process.stderr.write(`research-loop error: ${message}\n`);
  process.exitCode = 1;
});
