## Summary

<!-- What changed and why, in 2-4 bullets. -->

## Verification Evidence

Gate subprocesses default to `CI=true` even locally, so `patch_guard` requires `SHADOW_STACK_PATCH_GUARD_BASE`. Use `origin/main` for branch changes or `HEAD` for working tree changes only (`just check` defaults to `HEAD`).

- Exact commands executed:
  - `SHADOW_STACK_PATCH_GUARD_BASE=origin/main uv run --locked shadow-stack gate all`
- Gate results (lint / types / arch / docs / test):
- Receipt path or summary:

## Trust & Hygiene Checklist

- [ ] Respects layer boundaries (`contracts` -> `sandbox`/`harness` -> `adapters` -> `cli`)
- [ ] No private credentials, local machine paths, or internal proxy identifiers introduced
- [ ] New invariants covered by unit, property, or hostile tests
