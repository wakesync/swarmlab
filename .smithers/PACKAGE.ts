import { Smithers as S } from "@smthrs/targets";

/**
 * Narrowed read-set declarations for the five SwarmLab gates.
 *
 * Each gate is a Smithers `Filegroup`: a named set of declared files and globs.
 * `gate-runner.ts` reads the declared inputs back through `S.Target.metadata`,
 * expands and digests them with `S.Input`, and keys the step cache on the
 * result. The commands themselves stay in `scripts/gate.py`, which is the
 * single source of truth for what a gate executes.
 *
 * Every pattern is workspace-rooted (`//`), because this file lives in
 * `.smithers/` and a bare pattern would resolve against that directory.
 *
 * A read-set must cover everything the gate reads. An entry missing here is a
 * stale cached PASS, so widen a set whenever a gate starts reading more.
 */
export const GATE_NAMES = ["lint", "types", "test", "arch", "docs", "locks"] as const;
export type GateName = (typeof GATE_NAMES)[number];

/**
 * Gates whose verdict depends on whether files exist, not only on the contents
 * of the declared read-set. `scripts/docs_check.py` resolves every relative
 * link target (for example a link from a doc page into `src/`), so the docs
 * key also covers the sorted list of workspace file paths. Adding, removing,
 * or renaming a file invalidates these gates. Editing a file outside the
 * declared read-set does not.
 */
export const EXISTENCE_SENSITIVE_GATES: ReadonlyArray<GateName> = ["docs"];

/** `scripts/docs_check.py`: root, docs, and board Markdown pages. */
const docs = S.Filegroup({
  srcs: [
    S.glob("//*.md"),
    S.glob("//docs/**"),
    S.glob("//board/**"),
    S.file("//scripts/docs_check.py"),
  ],
});

/**
 * `scripts/arch_lint.py`: layer imports under `src/` plus the public hygiene
 * scan. The hygiene scan walks all of `scripts/`, so the whole directory is
 * declared, not only `scripts/arch_lint.py`.
 */
const arch = S.Filegroup({
  srcs: [
    S.glob("//*.md"),
    S.glob("//*.markdown"),
    S.file("//pyproject.toml"),
    S.glob("//src/**"),
    S.glob("//scripts/**"),
    S.glob("//tests/**"),
    S.glob("//docs/**"),
    S.glob("//board/**"),
    S.glob("//.github/**"),
  ],
});

/** `ruff check` and `ruff format --check` over the Python trees. */
const lint = S.Filegroup({
  srcs: [
    S.glob("//src/**"),
    S.glob("//tests/**"),
    S.glob("//scripts/**"),
    S.file("//pyproject.toml"),
    S.file("//uv.lock"),
  ],
});

/** `pyright` strict over the Python trees. */
const types = S.Filegroup({
  srcs: [
    S.glob("//src/**"),
    S.glob("//tests/**"),
    S.glob("//scripts/**"),
    S.file("//pyproject.toml"),
    S.file("//uv.lock"),
  ],
});

/** `scripts/spec_lock.py`: problem lock files and adapter definitions. */
const locks = S.Filegroup({
  srcs: [
    S.glob("//problems/**"),
    S.glob("//src/swarmlab/adapters/**"),
    S.glob("//src/swarmlab/contracts/**"),
    S.file("//scripts/spec_lock.py"),
    S.file("//pyproject.toml"),
    S.file("//uv.lock"),
  ],
});

/**
 * `pytest`. Beyond the Python trees, the suite runs the hygiene scan against
 * the real repository (root Markdown and `.github/`) and exercises this
 * sidecar (`.smithers/` and the root `.gitignore`), so those are declared too.
 */
const test = S.Filegroup({
  srcs: [
    S.glob("//src/**"),
    S.glob("//tests/**"),
    S.glob("//scripts/**"),
    S.glob("//problems/**"),
    S.glob("//board/**"),
    S.glob("//docs/**"),
    S.glob("//*.md"),
    S.glob("//.github/**"),
    S.glob("//.smithers/**"),
    S.file("//.gitignore"),
    S.file("//pyproject.toml"),
    S.file("//uv.lock"),
  ],
});

export const Package = S.Package({
  targets: { docs, arch, lint, types, test, locks },
});
