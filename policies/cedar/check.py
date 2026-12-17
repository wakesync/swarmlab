#!/usr/bin/env python3
# ruff: noqa: T201  (CLI report script)
"""Validate the v2 Cedar skeleton against its schema and run tests/cases.json.

Not wired into scripts/gate.py yet (cedarpy is not a locked dependency).
Run it in a throwaway venv:

    uv venv /tmp/cedarvenv && uv pip install --python /tmp/cedarvenv/bin/python cedarpy
    /tmp/cedarvenv/bin/python policies/cedar/check.py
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
        ok = got == case["expect"] and not errors
        failures += 0 if ok else 1
        reasons = ",".join(sorted(ids.get(r, r) for r in result.diagnostics.reasons))
        status = "ok  " if ok else "FAIL"
        print(f"{status} {case['expect']:5} got={got:5} [{reasons}] {case['name']}")
        for err in errors:
            print(f"       error: {err}")
    print(f"{len(spec['cases']) - failures}/{len(spec['cases'])} cases passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
