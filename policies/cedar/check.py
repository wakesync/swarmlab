#!/usr/bin/env python3
# ruff: noqa: T201  (CLI report script)
"""Validate the v2 Cedar skeleton against its schema and run tests/cases.json.

Run via pytest in the gate or uv run --frozen python -B policies/cedar/check.py.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

import cedarpy  # type: ignore[import-not-found]

HERE = Path(__file__).resolve().parent
NS = "SwarmLab"


def _uid(kind: str, ident: str) -> str:
    return f'{NS}::{kind}::"{ident}"'


def _context(ctx: dict[str, Any]) -> dict[str, Any]:
    out = dict(ctx)
    if "dst_ip" in out:
        out["dst_ip"] = {"__extn": {"fn": "ip", "arg": out["dst_ip"]}}
    return out


def main() -> int:
    schema = cedarpy.Schema.from_str((HERE / "swarmlab.cedarschema").read_text())
    policies = "\n".join(p.read_text() for p in sorted(HERE.glob("*.cedar")))

    validation = cedarpy.validate_policies(policies, schema)
    print(f"validate: passed={validation.validation_passed}")
    if not validation.validation_passed:
        for err in getattr(validation, "errors", []):
            print(f"  {err}")
        return 1
    # cedarpy names policies policy0..N in source order; every policy carries
    # an @id annotation, so map positional names back to those ids for output.
    ids = {f"policy{i}": pid for i, pid in enumerate(re.findall(r'@id\("([^"]+)"\)', policies))}

    spec = json.loads((HERE / "tests" / "cases.json").read_text())
    entities = spec["entities"]
    failures = 0
    witnesses: dict[str, list[dict[str, Any]]] = {f"G{i}": [] for i in range(1, 10)}
    for case in spec["cases"]:
        kind, ident = case["resource"]
        request = {
            "principal": _uid("Sandbox", case["principal"]),
            "action": f'{NS}::Action::"{case["action"]}"',
            "resource": _uid(kind, ident),
            "context": _context(case["context"]),
        }
        result = cedarpy.is_authorized(request, policies, entities, schema)
        got = result.decision.value if hasattr(result.decision, "value") else str(result.decision)
        errors = list(result.diagnostics.errors)
        failed = bool(errors) or got == "NoDecision"
        if failed:
            got = "Deny"
        ok = got == case["expect"] and failed == case.get("fail_closed", False)
        if case.get("invariant"):
            ok = ok and got == "Deny" and not failed and bool(case["invariants"])
            for label in case["invariants"]:
                witnesses[label].append(request)
        failures += 0 if ok else 1
        reasons = ",".join(sorted(ids.get(r, r) for r in result.diagnostics.reasons))
        status = "ok  " if ok else "FAIL"
        print(f"{status} {case['expect']:5} got={got:5} [{reasons}] {case['name']}")
        for err in errors:
            print(f"       error: {err}")
    print(f"{len(spec['cases']) - failures}/{len(spec['cases'])} cases passed")
    # Require every tagged witness to flip, not just one per forbid.
    broad = policies + "\npermit(principal, action, resource);"
    for label, requests in witnesses.items():
        mutant, count = re.subn(rf'@id\("{label}-[^"]+"\)\s*forbid[^;]*;', "", broad)
        if count != 1 or not requests:
            print(f"FAIL {label}: {count} forbids, {len(requests)} witnesses")
            return 1
        for request in requests:
            for source, expected in [(broad, "Deny"), (mutant, "Allow")]:
                result = cedarpy.is_authorized(request, source, entities, schema)
                if result.diagnostics.errors or result.decision.value != expected:
                    print(f"FAIL {label}: expected {expected}, got {result.decision}: {request}")
                    return 1
        print(f"{label}: {len(requests)} permit-all Deny -> Allow without forbid")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
