## Summary

<!-- What changed and why, in 2-4 bullets. -->

## Verification Evidence

- Exact commands executed:
  - `uv run --locked shadow-stack gate all`
- Gate results (lint / types / arch / docs / test):
- Receipt path or summary:

## Trust & Hygiene Checklist

- [ ] Respects layer boundaries (`contracts` -> `sandbox`/`harness` -> `adapters` -> `cli`)
- [ ] No private credentials, local machine paths, or internal proxy identifiers introduced
- [ ] New invariants covered by unit, property, or hostile tests
