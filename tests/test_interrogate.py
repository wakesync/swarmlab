"""Tests for scripts/interrogate.py adversarial PR audit runner."""

from __future__ import annotations

import importlib.util
import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Protocol, cast

import pytest

ROOT = Path(__file__).resolve().parents[1]


class _InterrogateModule(Protocol):
    main: Callable[[list[str] | None], int]


def _load_interrogate_module() -> _InterrogateModule:
    name = "swarmlab_test_interrogate"
    existing = sys.modules.get(name)
    if existing is not None:
        return cast(_InterrogateModule, existing)
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / "interrogate.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return cast(_InterrogateModule, mod)


def test_interrogate_drops_unproven_and_keeps_proven_claims(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    mod = _load_interrogate_module()

    manifest: dict[str, object] = {
        "claims": [
            {
                "claim_id": "C1-no-repro",
                "title": "Speculative style complaint with no command",
                "severity": "blocking",
                "file_path": "src/example.py",
                "line": 10,
                "repro_command": [],
            },
            {
                "claim_id": "C2-exits-zero",
                "title": "Claimed crash does not actually fail",
                "severity": "blocking",
                "repro_command": [sys.executable, "-c", "print('all good')"],
            },
            {
                "claim_id": "C3-wrong-pattern",
                "title": "Fails for a different reason than claimed",
                "severity": "blocking",
                "repro_command": [sys.executable, "-c", "import sys; sys.exit('other error')"],
                "expected_failure_pattern": "ExpectedSpecificBug",
            },
            {
                "claim_id": "C4-proven-bug",
                "title": "Reproducible assertion failure",
                "severity": "blocking",
                "file_path": "src/example.py",
                "line": 42,
                "repro_command": [
                    sys.executable,
                    "-c",
                    "import sys; sys.stderr.write('AssertionError: bypass succeeded\\n'); sys.exit(1)",
                ],
                "expected_failure_pattern": "bypass succeeded",
            },
            {
                "claim_id": "C5-timeout",
                "title": "Hung repro command exceeds timeout",
                "severity": "non_blocking",
                "repro_command": [sys.executable, "-c", "import time; time.sleep(5)"],
            },
        ]
    }
    claims_path = tmp_path / "claims.json"
    claims_path.write_text(json.dumps(manifest), encoding="utf-8")

    # With --fail-on-proven-blocking, returns 1 because C4 is proven & blocking.
    rc = mod.main(
        [
            "--claims",
            str(claims_path),
            "--cwd",
            str(tmp_path),
            "--timeout",
            "0.2",
            "--fail-on-proven-blocking",
        ]
    )
    assert rc == 1
    report = cast(dict[str, object], json.loads(capsys.readouterr().out))
    assert report["proven_count"] == 1
    assert report["dropped_count"] == 4
    assert report["has_proven_blocking"] is True

    proven = cast(list[dict[str, object]], report["proven"])
    assert [item["claim_id"] for item in proven] == ["C4-proven-bug"]
    sha = proven[0]["evidence_sha256"]
    assert isinstance(sha, str)
    assert len(sha) == 64

    dropped = cast(list[dict[str, object]], report["dropped"])
    assert {item["claim_id"] for item in dropped} == {
        "C1-no-repro",
        "C2-exits-zero",
        "C3-wrong-pattern",
        "C5-timeout",
    }


def test_interrogate_strips_sensitive_env_and_rejects_malformed_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    mod = _load_interrogate_module()

    monkeypatch.setenv("OPENAI_API_KEY", "secret-should-not-leak")
    monkeypatch.setenv("GITHUB_TOKEN", "token-should-not-leak")

    # Claim tries to prove a secret is exposed; sanitized env prevents it so repro exits 0 -> DROPPED.
    manifest: dict[str, object] = {
        "claims": [
            {
                "claim_id": "ENV-1",
                "title": "Check whether secrets leak into repro env",
                "severity": "blocking",
                "repro_command": [
                    sys.executable,
                    "-c",
                    (
                        "import os, sys; "
                        "leaked = bool(os.environ.get('OPENAI_API_KEY') or os.environ.get('GITHUB_TOKEN')); "
                        "sys.exit(1 if leaked else 0)"
                    ),
                ],
            }
        ]
    }
    claims_path = tmp_path / "env_claims.json"
    claims_path.write_text(json.dumps(manifest), encoding="utf-8")
    assert (
        mod.main(
            ["--claims", str(claims_path), "--cwd", str(tmp_path), "--fail-on-proven-blocking"]
        )
        == 0
    )
    report = cast(dict[str, object], json.loads(capsys.readouterr().out))
    assert report["proven_count"] == 0
    assert report["dropped_count"] == 1

    # Duplicate JSON keys fail closed with exit 2.
    bad_path = tmp_path / "dup.json"
    bad_path.write_text('{"claims": [], "claims": []}', encoding="utf-8")
    assert mod.main(["--claims", str(bad_path)]) == 2
    _ = capsys.readouterr()
