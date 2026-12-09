"""Tests for scripts/interrogate.py adversarial PR audit runner."""

from __future__ import annotations

import importlib.util
import json
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Protocol, cast

import pytest

ROOT = Path(__file__).resolve().parents[1]


class _InterrogateModule(Protocol):
    MAX_STREAM_BYTES: int
    main: Callable[[list[str] | None], int]


def _load_interrogate_module() -> _InterrogateModule:
    name = "swarmlab_test_interrogate"
    existing = sys.modules.get(name)
    if existing is not None:
        return cast(_InterrogateModule, existing)
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / "interrogate.py")
    assert spec is not None and spec.loader is not None
    prev = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    finally:
        sys.dont_write_bytecode = prev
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


def test_interrogate_hardening_oom_redos_empty_pattern_env_and_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    mod = _load_interrogate_module()

    # N6: secrets + UV_INDEX_URL + PYTHONPATH + NODE_OPTIONS are stripped.
    monkeypatch.setenv("OPENAI_API_KEY", "secret-should-not-leak")
    monkeypatch.setenv("GITHUB_TOKEN", "token-should-not-leak")
    monkeypatch.setenv("UV_INDEX_URL", "https://user:pass@private.invalid/simple")
    monkeypatch.setenv("PYTHONPATH", "/tmp/injected")
    monkeypatch.setenv("NODE_OPTIONS", "--require=/tmp/evil.js")

    manifest: dict[str, object] = {
        "claims": [
            {
                "claim_id": "ENV-1",
                "title": "Verify sensitive and code-injection env vars are stripped",
                "severity": "blocking",
                "repro_command": [
                    sys.executable,
                    "-c",
                    (
                        "import os, sys; "
                        "keys = ('OPENAI_API_KEY', 'GITHUB_TOKEN', 'UV_INDEX_URL', 'PYTHONPATH', 'NODE_OPTIONS'); "
                        "leaked = any(os.environ.get(k) for k in keys); "
                        "sys.exit(1 if leaked else 0)"
                    ),
                ],
            },
            {
                # B4: stdout flood (2 MB) stays bounded to MAX_STREAM_BYTES.
                "claim_id": "FLOOD-1",
                "title": "Large stdout output is bounded incrementally",
                "severity": "non_blocking",
                "repro_command": [
                    sys.executable,
                    "-c",
                    "import sys; sys.stdout.write('A' * (2 * 1024 * 1024)); sys.exit(1)",
                ],
            },
            {
                # B6: classic catastrophic backtracking regex treated as literal substring (no hang).
                "claim_id": "REDOS-1",
                "title": "Catastrophic regex input does not hang",
                "severity": "non_blocking",
                "repro_command": [
                    sys.executable,
                    "-c",
                    "import sys; print('a' * 40 + '!'); sys.exit(1)",
                ],
                "expected_failure_pattern": "^(a+)+$",
            },
        ]
    }
    claims_path = tmp_path / "hardening.json"
    claims_path.write_text(json.dumps(manifest), encoding="utf-8")

    t0 = time.monotonic()
    rc = mod.main(
        [
            "--claims",
            str(claims_path),
            "--cwd",
            str(tmp_path),
            "--timeout",
            "5",
            "--fail-on-proven-blocking",
        ]
    )
    elapsed = time.monotonic() - t0
    assert rc == 0
    assert elapsed < 4.0
    report = cast(dict[str, object], json.loads(capsys.readouterr().out))
    assert report["proven_count"] == 1
    assert report["dropped_count"] == 2

    proven = cast(list[dict[str, object]], report["proven"])
    assert proven[0]["claim_id"] == "FLOOD-1"
    flood_out = cast(str, proven[0]["stdout"])
    assert len(flood_out.encode("utf-8")) <= mod.MAX_STREAM_BYTES
    assert flood_out.endswith("...[truncated]")

    # B5: empty expected_failure_pattern rejected fail-closed (exit 2).
    empty_pat = tmp_path / "empty_pat.json"
    empty_pat.write_text(
        json.dumps(
            {
                "claims": [
                    {
                        "claim_id": "E1",
                        "title": "Empty pattern bypass attempt",
                        "repro_command": [sys.executable, "-c", "pass"],
                        "expect_nonzero_exit": False,
                        "expected_failure_pattern": "",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    assert mod.main(["--claims", str(empty_pat)]) == 2
    _ = capsys.readouterr()

    # N3: --timeout inf and --timeout nan exit 2 cleanly.
    assert mod.main(["--claims", str(claims_path), "--timeout", "inf"]) == 2
    assert mod.main(["--claims", str(claims_path), "--timeout", "nan"]) == 2
    _ = capsys.readouterr()

    # N4: duplicate JSON keys, whitespace-colliding claim_ids, and deep nesting exit 2.
    dup_path = tmp_path / "dup.json"
    dup_path.write_text('{"claims": [], "claims": []}', encoding="utf-8")
    assert mod.main(["--claims", str(dup_path)]) == 2

    ws_dup = tmp_path / "ws_dup.json"
    ws_dup.write_text(
        json.dumps(
            {
                "claims": [
                    {"claim_id": "a", "title": "first"},
                    {"claim_id": " a ", "title": "second"},
                ]
            }
        ),
        encoding="utf-8",
    )
    assert mod.main(["--claims", str(ws_dup)]) == 2

    nested = tmp_path / "nested.json"
    nested.write_text("[" * 2000 + "]" * 2000, encoding="utf-8")
    assert mod.main(["--claims", str(nested)]) == 2
    _ = capsys.readouterr()
