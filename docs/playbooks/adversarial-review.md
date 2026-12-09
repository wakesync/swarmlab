# Playbook: Adversarial Review (`interrogate`)

Use this playbook when reviewing a SwarmLab PR across model families or auditing a claimed frontier improvement.

Read [AGENTS.md](../../AGENTS.md) and [docs/SECURITY_MODEL.md](../SECURITY_MODEL.md) first.

## 1. Cross-Family Independence

- Every PR authored by one model family must be independently reviewed by a different model family before merge.
- Read the actual diff and target files directly in the branch worktree. Never review from a PR summary alone.

## 2. The `interrogate` Standard (Command-Verified Findings Only)

Every blocking or non-blocking finding you report must satisfy two rules:

1. **Concrete location and failure mechanism:** Cite exact file paths, line numbers, and the exact invariant or security boundary violated.
2. **Reproducible proof:** For behavioral bugs, bypasses, or test gaps, either run a reproduction command against the branch (quoting the exact command and observed output) or cite the exact failing assertion / code path directly verified from disk. Drop speculative style complaints that have no concrete failure mode.

## 3. Mandatory Audit Checklist

Verify every item below on every PR:

- **Trust invariants:** Does untrusted input pass through `patch_guard` / schema validation before execution? Does `local` backend fail closed without `allow_unsandboxed_reason`? Is `VERIFIED_ORACLE` strictly gated behind Firecracker `security_acceptance=True`?
- **Anti-vacuity & fail-closed parsing:** Are duplicate JSON keys rejected? Are unterminated literals, comments, or missing targets handled fail-closed? Could a hostile patch bypass Surface B/C?
- **Content addressing & lineage:** Do `Attempt`, `VerificationReceipt`, and `TrajectoryRecord` preserve Layer 0 canonical SHA-256 IDs under `LedgerStore(verify_content_ids=True)`?
- **Resource & wall-clock bounds:** Are stdout/stderr diagnostics scrubbed of secrets and UTF-8 byte-bounded? Are timeouts enforced fail-closed?
- **Hygiene & CI:** Zero `# noqa`, `# type: ignore`, `# pyright: ignore`, em dashes, or local home paths. GitHub CI `gates` check must be green on the exact `HEAD` commit reviewed.

## 4. Verdict Format

Post one structured review comment with:
- Exact reviewed `HEAD` SHA.
- Clear verdict: `APPROVE` or `REQUEST_CHANGES`.
- Blocking findings (numbered, with file:line and repro/mechanism) and non-blocking follow-ups separated clearly.
