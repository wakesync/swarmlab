#!/usr/bin/env node
/**
 * Durable research loop workflow sidecar for SwarmLab.
 *
 * Chains `propose -> guard -> witness -> record` over JSON stdio commands and
 * memoizes deterministic `guard` and `witness` evaluations in `@smthrs/step-cache`
 * (`.flows/step-cache.sqlite`) keyed by:
 *   (problem_id, base_sha, patch_diff_sha256, canonical_verifier_spec,
 *    sandbox_kind, environment_digest)
 *
 * Stochastic `propose` steps are never cached across `(iteration_index, repair_turn)`
 * invocations, and non-zero step exits are never written to the cache.
 */

import { spawnSync } from "node:child_process";
import { createHash, randomUUID } from "node:crypto";
import { mkdirSync, readFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import * as DurableWriter from "@smthrs/database/DurableWriter";
import * as NodeDatabase from "@smthrs/database/node/NodeDatabase";
import { CacheStore, Migrations } from "@smthrs/step-cache";
import { Effect, Layer, Option } from "effect";

import { Workspace } from "../WORKSPACE.ts";

const STEP_CACHE_SCHEMA_VERSION = "swarmlab-research-step-v2";
const DEFAULT_STEP_CMD = "uv run swarmlab step {verb}";
const DEFAULT_STEP_TIMEOUT_MS = 600_000;

type StepVerb = "propose" | "guard" | "witness" | "record";
type StepVerdict = "PASSED" | "FAILED" | "INFRA_FAIL";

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
  readonly ok: boolean;
  readonly orchestrator: "smithers";
  readonly problem_id: string;
  readonly base_sha: string;
  readonly sandbox_kind: string;
  readonly environment_digest: string;
  readonly cache_db: string;
  readonly iterations: ReadonlyArray<IterationSummary>;
}

interface DeterministicStepKey {
  readonly schema: string;
  readonly verb: "guard" | "witness";
  readonly problem_id: string;
  readonly base_sha: string;
  readonly patch_diff_sha256: string;
  readonly canonical_verifier_spec: string;
  readonly sandbox_kind: string;
  readonly environment_digest: string;
}

function compareCodeUnits(a: string, b: string): number {
  return a < b ? -1 : a > b ? 1 : 0;
}

function canonicalStringify(value: unknown): string {
  if (value === null || typeof value !== "object") {
    return JSON.stringify(value);
  }
  if (Array.isArray(value)) {
    return `[${value.map((item) => canonicalStringify(item)).join(",")}]`;
  }
  const obj = value as Record<string, unknown>;
  const keys = Object.keys(obj).sort(compareCodeUnits);
  const parts = keys.map((key) => `${JSON.stringify(key)}:${canonicalStringify(obj[key])}`);
  return `{${parts.join(",")}}`;
}

function sha256Hex(text: string): string {
  return createHash("sha256").update(text, "utf8").digest("hex");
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

function invokeJsonStep(
  repoRoot: string,
  argv: ReadonlyArray<string>,
  payload: Record<string, unknown>,
  timeoutMs: number,
): StepCommandOutcome {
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
  const proc = spawnSync(exe, args, {
    cwd: repoRoot,
    env: {
      ...process.env,
      PYTHONDONTWRITEBYTECODE: "1",
    },
    input: `${JSON.stringify(payload)}\n`,
    encoding: "utf8",
    maxBuffer: 32 * 1024 * 1024,
    timeout: timeoutMs,
    killSignal: "SIGKILL",
  });

  const errCode = (proc.error as NodeJS.ErrnoException | undefined)?.code;
  const timedOut = errCode === "ETIMEDOUT";
  const spawnFailed = proc.error !== undefined || proc.status === null;
  const returncode = proc.status ?? (timedOut ? 124 : proc.error ? 127 : 1);
  const stderr = proc.error
    ? `${proc.stderr ?? ""}${proc.stderr ? "\n" : ""}${proc.error.message}`
    : (proc.stderr ?? "");
  const stdout = (proc.stdout ?? "").trim();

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

function computeDeterministicStepDigest(
  verb: "guard" | "witness",
  input: WorkflowInput,
  patchDiffSha256: string,
  canonicalVerifierSpec: string,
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
  };
  return sha256Hex(canonicalStringify(key));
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
  const cacheLayer = buildCacheLayer(dbPath);

  const program = Effect.gen(function* () {
    const store = yield* CacheStore.CacheStore;
    const iterationSummaries: IterationSummary[] = [];
    let allOk = true;
    let eventSeq = 0;

    for (let iterationIndex = 0; iterationIndex < input.iterations; iterationIndex += 1) {
      let priorFeedback: Record<string, unknown> | null = null;
      const totalTurns = Math.max(1, input.repair_turns + 1);

      for (let repairTurn = 0; repairTurn < totalTurns; repairTurn += 1) {
        // 1. PROPOSE (stochastic, NEVER cached across iteration_index / repair_turn)
        const proposeStart = process.hrtime.bigint();
        const proposeArgv = resolveStepArgv("propose", input.step_argv, input.step_cmd);
        const proposeExec = invokeJsonStep(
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
          stepTimeoutMs,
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
          allOk = false;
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
          break;
        }

        const patchDiff =
          typeof proposeExec.output.patch_diff === "string"
            ? proposeExec.output.patch_diff
            : "";
        const patchDiffSha256 =
          typeof proposeExec.output.patch_diff_sha256 === "string" &&
          proposeExec.output.patch_diff_sha256.length > 0
            ? proposeExec.output.patch_diff_sha256
            : sha256Hex(patchDiff);

        // 2. GUARD (deterministic, content-addressed via @smthrs/step-cache)
        const guardStart = process.hrtime.bigint();
        const guardDigest = computeDeterministicStepDigest(
          "guard",
          input,
          patchDiffSha256,
          canonicalVerifierSpec,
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
          const guardArgv = resolveStepArgv("guard", input.step_argv, input.step_cmd);
          const guardExec = invokeJsonStep(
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
            stepTimeoutMs,
          );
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

        // 3. WITNESS (deterministic, content-addressed via @smthrs/step-cache)
        let witnessSummary: StepSummary | null = null;
        if (guardSummary.ok && guardAllowed) {
          const witnessStart = process.hrtime.bigint();
          const witnessDigest = computeDeterministicStepDigest(
            "witness",
            input,
            patchDiffSha256,
            canonicalVerifierSpec,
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
            const witnessArgv = resolveStepArgv("witness", input.step_argv, input.step_cmd);
            const witnessExec = invokeJsonStep(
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
                guard_output: guardSummary.output,
              },
              stepTimeoutMs,
            );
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

        // 4. RECORD (side-effecting ledger append, never cached)
        const recordStart = process.hrtime.bigint();
        const recordArgv = resolveStepArgv("record", input.step_argv, input.step_cmd);
        const recordExec = invokeJsonStep(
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
          stepTimeoutMs,
        );
        const recordSummary: StepSummary = {
          verb: "record",
          verdict: recordExec.verdict,
          ok: recordExec.ok,
          cache_hit: false,
          duration_seconds: roundDuration(recordStart),
          output: recordExec.output,
          ...(recordExec.error ? { error: recordExec.error } : {}),
        };

        const turnOk =
          proposeSummary.verdict === "PASSED" &&
          guardSummary.verdict === "PASSED" &&
          (witnessSummary === null ? !guardAllowed : witnessSummary.verdict === "PASSED") &&
          recordSummary.verdict === "PASSED";

        if (!turnOk) {
          allOk = false;
        }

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

        // Fail-closed: require explicit boolean true for both passed and ok.
        const witnessPassed =
          witnessSummary !== null &&
          witnessSummary.verdict === "PASSED" &&
          witnessSummary.output !== null &&
          witnessSummary.output.passed === true &&
          witnessSummary.output.ok === true;

        if (witnessPassed) {
          break;
        }
        priorFeedback = {
          guard: guardSummary.output,
          witness: witnessSummary?.output ?? null,
        };
      }
    }

    return {
      ok: allOk,
      orchestrator: "smithers" as const,
      problem_id: input.problem_id,
      base_sha: input.base_sha,
      sandbox_kind: input.sandbox_kind,
      environment_digest: input.environment_digest,
      cache_db: dbPath,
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
