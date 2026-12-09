# Playbook: Research Attempt

Use this playbook when running research iterations, multi-model `arena` fan-outs, or verifier-in-the-loop repair episodes against a frozen `ProblemSpec`.

Read [AGENTS.md](../../AGENTS.md) first for trust invariants and layer boundaries.

## 1. Anchor to the Current Frontier

1. Inspect the verified frontier before proposing anything:
   ```bash
   uv run swarmlab frontier --ledger ledger --problem-id <problem_id>
   ```
2. Pin your working tree to the exact `base_sha` declared in the `ProblemSpec`.
3. Never treat self-reported numbers in PRs, comments, or imported baselines as Witness receipts.

## 2. Outer Hypothesis vs. Inner Repair Loop

- **Outer iteration:** Form one falsifiable hypothesis targeting `allowed_paths` only. Never edit `frozen_paths`, test harnesses, or verifier scripts.
- **Inner verifier-in-the-loop repair (`K = 3` to `5` turns):** When the Witness returns `FAIL` or `REJECTED_VACUOUS`, feed the scrubbed, byte-bounded Witness diagnostic back into the proposer to repair the proof or implementation rather than discarding the attempt.
- Stop the inner repair loop immediately on the first `PASS`.
- Retain every failed, timed-out, or vacuous turn in `LedgerStore` so RLVR/GRPO training learns from real failure-to-repair trajectories.

## 3. Multi-Model `arena` Fan-Out

When exploring high-uncertainty optimizations or proof strategies:

1. Fan out `N` independent model adapters in isolated worktrees against the exact same `ProblemSpec` and `base_sha`.
2. Use the independent Witness (not LLM opinion) as the mechanical judge across all three verification surfaces:
   - **Surface A:** Frozen verifier exits `0` and emits a finite metric.
   - **Surface B:** Static AST / spec-binding gate confirms intact postconditions and zero proof cheats (`assume false`, `{:axiom}`, `{:verify false}`, `decreases *`).
   - **Surface C:** Hostile-mutant suite fails as expected, proving the oracle is non-vacuous.
3. Graft winning ideas from non-winning candidates into a fresh follow-up attempt, then re-verify from scratch through the Witness.

## 4. Persist and Replay

1. Persist every attempt, receipt, and scrubbed trajectory via `swarmlab step record` or `ResearchLoop(..., ledger=store)`.
   - Trust boundary note: `swarmlab step record` enforces fail-closed bindings (patch digest equality against `propose_output`, `guard_output.allowed == true` and `ok == true`, matching `problem_id` and `base_sha`, content-ID verification, and `verify_receipt_integrity`), but still trusts that its caller actually executed the Witness rather than synthesizing a self-consistent receipt. Any external ledger PR must pass `swarmlab replay` and independent Witness spot re-verification before earning frontier credit.
2. Audit the ledger after the run:
   ```bash
   uv run swarmlab replay --ledger ledger --problem-id <problem_id>
   ```
3. Export scrubbed datasets only after `replay` exits `0`:
   ```bash
   uv run swarmlab export-trajectories --ledger ledger --problem-id <problem_id> --format grpo --out .runs/grpo.jsonl
   ```
