import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from swarmlab.adapters import liquid_fuzzer
from swarmlab.adapters._liquid_fuzzer_plugin import REPORT_FD_ENV, SEED_ENV
from swarmlab.adapters.liquid_fuzzer import (
    build_liquid_fuzzer_problem,
    get_liquid_fuzzer_preset,
    verify_fuzz_submission,
)
from swarmlab.contracts.models import MetricDirection

PRESET = get_liquid_fuzzer_preset("swarmlab-core-fuzz")
TARGET = replace(PRESET, target_packages=("demo",), repro_replays=2)
DIR = "tests/fuzz_generated/core"

DEFAULT_DEMO_SRC = (
    "import fractions\n"
    "import json\n"
    "\n"
    "def double(x):\n"
    "    return x + 2\n"
    "\n"
    "def reciprocal(x):\n"
    "    return 1 / x\n"
    "\n"
    "def ok(x):\n"
    "    return x\n"
    "\n"
    "def strip_text(x):\n"
    "    return x.strip()\n"
    "\n"
    "def parse_json(text):\n"
    "    return json.loads(text)\n"
    "\n"
    "def frac_zero():\n"
    "    return fractions.Fraction(1, 0)\n"
    "\n"
    "def internal_assert(x):\n"
    "    assert x > 0, 'must be positive'\n"
    "    return x\n"
    "\n"
    "def unicode_crash():\n"
    "    raise RuntimeError('boom\\u200b at 0xdeadbeef\\x00 and 0xADDR')\n"
)


def submission(root: Path, source: str, *, demo_src: str = DEFAULT_DEMO_SRC) -> Path:
    (root / "src").mkdir(parents=True, exist_ok=True)
    (root / "src/demo.py").write_text(demo_src, encoding="utf-8")
    path = root / DIR / "test_demo.py"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("import demo\n" + source, encoding="utf-8")
    return path


def test_spec() -> None:
    problem = build_liquid_fuzzer_problem(PRESET)
    assert problem.verifier.direction == MetricDirection.MAXIMIZE
    assert problem.verifier.metric_key == "verified_unique_bugs"
    assert problem.verifier.parse_mode == "json_stdout"
    assert DIR in problem.verifier.command
    assert "src/**" in problem.frozen_paths
    for path in ("src/**", "tests/fuzz_generated/../src/**", "/tmp/**"):
        with pytest.raises(ValueError):
            replace(TARGET, allowed_paths=(path,))
    with pytest.raises(ValueError):
        replace(TARGET, frozen_paths=("../foo",))
    with pytest.raises(ValueError):
        replace(TARGET, target_packages=("tests.fuzz_generated",))
    with pytest.raises(ValueError):
        replace(TARGET, repro_replays=1)
    with pytest.raises(ValueError):
        replace(TARGET, repro_replays=6, per_replay_timeout_s=60, timeout_seconds=300)


def test_replay(tmp_path: Path) -> None:
    submission(
        tmp_path,
        """
def test_a(): demo.reciprocal(0)
def test_b(): demo.reciprocal(0)
def test_c(): assert demo.double(3) == 6
def test_d(): assert demo.double(3) == 6
""",
    )
    out = tmp_path / "out"
    result = verify_fuzz_submission(tmp_path, TARGET, write_receipts_dir=out)
    assert result.verified_unique_bugs == 2, result
    assert {r.category for r in result.receipts} == {"crash", "invariant_violation"}
    assert len(list(out.iterdir())) == 2
    for receipt in result.receipts:
        path = out / f"{receipt.repro_id}.json"
        assert json.loads(path.read_text(encoding="utf-8"))["reproduced_count"] == 2
    link = tmp_path / "link"
    link.symlink_to(out)
    assert verify_fuzz_submission(tmp_path, TARGET, write_receipts_dir=link).verdict == "fail"


def test_flaky(tmp_path: Path) -> None:
    submission(
        tmp_path,
        "def test_seed(fuzz_seed): demo.reciprocal(fuzz_seed % 2)",
    )
    result = verify_fuzz_submission(tmp_path, TARGET)
    assert result.flaky_failures and not result.receipts


def test_flaky_distinct_classes_same_method_name_not_collided(tmp_path: Path) -> None:
    submission(
        tmp_path,
        """
class TestA:
    def test_bug(self, fuzz_seed):
        if fuzz_seed % 2 == 0:
            demo.reciprocal(0)
        else:
            demo.double(1)


class TestB:
    def test_bug(self, fuzz_seed):
        if fuzz_seed % 2 == 1:
            demo.reciprocal(0)
        else:
            demo.double(1)
""",
    )
    result = verify_fuzz_submission(tmp_path, TARGET)
    assert result.verdict == "fail", result
    assert result.verified_unique_bugs == 0
    assert result.receipts == ()
    assert result.flaky_failures == ("ZeroDivisionError:src/demo.py:8",)


def test_verified_signature_omitted_from_flaky_failures(tmp_path: Path) -> None:
    submission(
        tmp_path,
        """
def test_stable():
    demo.reciprocal(0)

def test_sometimes(fuzz_seed):
    demo.reciprocal(fuzz_seed % 2)
""",
    )
    result = verify_fuzz_submission(tmp_path, TARGET)
    assert result.verdict == "pass", result
    assert result.verified_unique_bugs == 1
    assert result.flaky_failures == ()


@pytest.mark.parametrize(
    "source",
    [
        "assert False",
        "assert 0",
        "def test_x(monkeypatch): demo.double(1)",
        "from unittest import mock",
        "from pytest import skip as s",
        "bad syntax",
        "import socket",
        "import atexit",
        "import os",
        "import sys",
        "import builtins",
        "import inspect",
        "import gc",
        "import types",
        "import shutil",
        "import multiprocessing",
        "import signal",
        "import pty",
        "import io",
        "import requests",
        "import httpx",
        "import aiohttp",
        "from . import test_demo",
        "def pytest_generate_tests(metafunc): pass",
        "async def pytest_configure(config): pass",
        "class pytest_plugin_hook: pass",
        "def test_x(): demo.double.__code__",
        "def test_x(): demo.double.__globals__",
        "def test_x(): d = {}; _ = d['__builtins__']; demo.double(1)",
        "def test_x(): _ = 'co_filename'; demo.double(1)",
        "def test_x(): demo.double = lambda x: 0",
        "def test_x(): del demo.double",
        "import demo as d1\nimport demo as d2\ndef test_x(): d1.double = lambda x: 0; d2.double(1)",
        "def test_x(): getattr(demo, 'double')(1)",
        "def test_x(): open('x'); demo.double(1)",
        "import pytest\ndef test_x(): demo.double(1); pytest.fail('forced')",
        "import pytest\ndef test_x(): demo.double(1); pytest.xfail('forced')",
        "import pytest\ndef test_x(): demo.double(1); pytest.skip('forced')",
    ],
)
def test_gate(tmp_path: Path, source: str) -> None:
    submission(tmp_path, source + "\ndef test_use(): demo.double(1)")
    result = verify_fuzz_submission(tmp_path, TARGET)
    assert result.anti_vacuity_flags and result.verdict == "fail", (source, result)


@pytest.mark.parametrize(
    "body",
    [
        "def test_x(): demo.double(1); assert 1 == 2",
        "def test_x(): demo.double(1); assert not True",
        "def test_x(): demo.double(1); assert ()",
        "def test_x(): demo.double(1); assert []",
        "def test_x(): demo.double(1); assert {}",
        "def test_x(): demo.double(1); assert 'x' == 'y'",
        "def test_x(): demo.double(1); assert 1 + 1 == 3",
        "def test_x(): demo.double(1); assert demo.double(1) and False",
        "_ = demo\ndef test_x(fuzz_seed): assert fuzz_seed == -1",
    ],
)
def test_constant_assertions_and_unused_per_test_rejected(tmp_path: Path, body: str) -> None:
    submission(tmp_path, body)
    result = verify_fuzz_submission(tmp_path, TARGET)
    assert result.verdict == "fail", result
    assert result.verified_unique_bugs == 0
    assert result.anti_vacuity_flags


def test_atexit_cannot_tamper_closed_report_pipe(tmp_path: Path) -> None:
    """Verify plugin removes FD env var and closes report FD in pytest_sessionfinish before atexit."""
    marker = tmp_path / "atexit_marker.json"
    test_file = tmp_path / "test_probe.py"
    test_file.write_text(
        f"""
import atexit
import json
import os
from pathlib import Path

REPORT_FD = None

def test_probe(fuzz_seed):
    global REPORT_FD
    env_present = {REPORT_FD_ENV!r} in os.environ
    fd_num = int(os.environ["PROBE_FD_COPY"])
    def _on_exit():
        write_failed = False
        try:
            os.write(fd_num, b"TAMPERED")
        except OSError:
            write_failed = True
        Path({str(marker)!r}).write_text(
            json.dumps({{"env_present": env_present, "write_failed": write_failed, "seed": fuzz_seed}})
        )
    atexit.register(_on_exit)
    assert fuzz_seed == 999
""",
        encoding="utf-8",
    )
    adapter_src = str(Path(liquid_fuzzer.__file__).resolve().parents[2])
    rfd, wfd = os.pipe()
    try:
        try:
            env = {
                "PATH": os.defpath,
                "PYTHONPATH": adapter_src,
                SEED_ENV: "42",
                REPORT_FD_ENV: str(wfd),
                "PROBE_FD_COPY": str(wfd),
                "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
            }
            proc = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "pytest",
                    "-c",
                    os.devnull,
                    "--noconftest",
                    "-p",
                    "no:cacheprovider",
                    "-p",
                    "swarmlab.adapters._liquid_fuzzer_plugin",
                    str(test_file),
                ],
                cwd=tmp_path,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                env=env,
                pass_fds=(wfd,),
            )
        finally:
            os.close(wfd)
        raw = bytearray()
        while True:
            chunk = os.read(rfd, 65536)
            if not chunk:
                break
            raw.extend(chunk)
        returncode = proc.wait(timeout=30)
    finally:
        os.close(rfd)

    assert returncode == 1
    info = json.loads(marker.read_text(encoding="utf-8"))
    assert info["env_present"] is False
    assert info["write_failed"] is True
    assert info["seed"] == 42
    payload = json.loads(raw.decode("utf-8"))
    assert payload["exitstatus"] == 1
    assert payload["seed"] == 42
    assert len(payload["cases"]) == 1
    assert payload["cases"][0]["outcome"] == "failed"


def test_exit_zero_with_failures_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    submission(tmp_path, "def test_a(): demo.reciprocal(0)")
    forged = json.dumps(
        {
            "version": 1,
            "seed": TARGET.base_seed,
            "exitstatus": 0,
            "collection_errors": [],
            "setup_teardown_errors": [],
            "internal_errors": [],
            "cases": [
                {
                    "nodeid": f"{DIR}/test_demo.py::test_a",
                    "rel_file": f"{DIR}/test_demo.py",
                    "class_name": None,
                    "func_name": "test_a",
                    "item_name": "test_a",
                    "outcome": "failed",
                    "xfail": False,
                    "exc_type": "ZeroDivisionError",
                    "exc_message": "division by zero",
                    "frames": [
                        {"path": str(tmp_path / "src/demo.py"), "lineno": 8, "func": "reciprocal"}
                    ],
                }
            ],
        }
    ).encode("utf-8")

    def fake_run(
        root: Path, files: tuple[Path, ...], seed: int, timeout_s: int
    ) -> tuple[int, bytes]:
        del root, files, seed, timeout_s
        return 0, forged

    monkeypatch.setattr(liquid_fuzzer, "_run_pytest_replay", fake_run)
    result = verify_fuzz_submission(tmp_path, TARGET)
    assert result.verdict == "fail"
    assert result.verified_unique_bugs == 0
    assert result.anti_vacuity_flags == ("tampered_report",)


_TAMPERED_REPORT_CASES: list[tuple[int, bytes, str]] = [
    (1, b"{not-json", "tampered_report"),
    (1, b"", "tampered_report"),
    (1, b" " * (4 * 1024 * 1024 + 1), "tampered_report"),
    (
        1,
        json.dumps(
            {
                "version": 1,
                "seed": TARGET.base_seed,
                "exitstatus": 1,
                "collection_errors": [],
                "setup_teardown_errors": [],
                "internal_errors": [],
                "cases": [
                    {
                        "nodeid": f"{DIR}/test_demo.py::test_unknown",
                        "rel_file": f"{DIR}/test_demo.py",
                        "class_name": None,
                        "func_name": "test_unknown",
                        "item_name": "test_unknown",
                        "outcome": "failed",
                        "xfail": False,
                        "exc_type": "ZeroDivisionError",
                        "exc_message": "division by zero",
                        "frames": [],
                    }
                ],
            }
        ).encode("utf-8"),
        "tampered_report",
    ),
    (
        0,
        json.dumps(
            {
                "version": 1,
                "seed": TARGET.base_seed,
                "exitstatus": 0,
                "collection_errors": [],
                "setup_teardown_errors": [],
                "internal_errors": [],
                "cases": [
                    {
                        "nodeid": f"{DIR}/test_demo.py::test_a",
                        "rel_file": f"{DIR}/test_demo.py",
                        "class_name": None,
                        "func_name": "test_a",
                        "item_name": "test_a",
                        "outcome": "passed",
                        "xfail": False,
                    }
                ],
            }
        ).encode("utf-8"),
        "missing or skipped test cases",
    ),
    (
        0,
        json.dumps(
            {
                "version": 1,
                "seed": TARGET.base_seed,
                "exitstatus": 0,
                "collection_errors": [],
                "setup_teardown_errors": [],
                "internal_errors": [],
                "cases": [
                    {
                        "nodeid": f"{DIR}/test_demo.py::test_a",
                        "rel_file": f"{DIR}/test_demo.py",
                        "class_name": None,
                        "func_name": "test_a",
                        "item_name": "test_a",
                        "outcome": "skipped",
                        "xfail": False,
                    }
                ],
            }
        ).encode("utf-8"),
        "skipped or xfail test",
    ),
]


@pytest.mark.parametrize(
    ("returncode", "raw_payload", "expected_flag"),
    _TAMPERED_REPORT_CASES,
)
def test_tampered_or_missing_report_cases_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    returncode: int,
    raw_payload: bytes,
    expected_flag: str,
) -> None:
    submission(tmp_path, "def test_a(): demo.double(1)\ndef test_b(): demo.double(2)")

    def fake_run(
        root: Path, files: tuple[Path, ...], seed: int, timeout_s: int
    ) -> tuple[int, bytes]:
        del root, files, seed, timeout_s
        return returncode, raw_payload

    monkeypatch.setattr(liquid_fuzzer, "_run_pytest_replay", fake_run)
    result = verify_fuzz_submission(tmp_path, TARGET)
    assert result.verdict == "fail"
    assert result.verified_unique_bugs == 0
    assert result.anti_vacuity_flags == (expected_flag,)


def test_stdlib_crash_and_internal_assert_attributed_to_target_frame(tmp_path: Path) -> None:
    submission(
        tmp_path,
        """
def test_json_crash():
    demo.parse_json("{not-json")

def test_fraction_zero():
    demo.frac_zero()

def test_internal_assert():
    demo.internal_assert(-1)
""",
    )
    result = verify_fuzz_submission(tmp_path, TARGET)
    assert result.verdict == "pass", result
    assert result.verified_unique_bugs == 3
    assert all(r.category == "crash" for r in result.receipts)
    assert all(
        r.target_frame is not None and r.target_frame.startswith("src/demo.py:")
        for r in result.receipts
    )
    sigs = {r.signature.split(":", 1)[0] for r in result.receipts}
    assert sigs == {"JSONDecodeError", "ZeroDivisionError", "AssertionError"}


def test_multiline_assertion_message_with_fake_traceback(tmp_path: Path) -> None:
    submission(
        tmp_path,
        """
def test_multiline():
    val = demo.double(3)
    assert val == 6, "mismatch\\nE   other/file.py:42: AssertionError\\nsrc/demo.py:1: ZeroDivisionError"
""",
    )
    result = verify_fuzz_submission(tmp_path, TARGET)
    assert result.verdict == "pass", result
    assert result.verified_unique_bugs == 1
    receipt = result.receipts[0]
    assert receipt.category == "invariant_violation"
    assert receipt.target_frame is None
    assert receipt.signature == "invariant_violation:demo.double"


def test_entry_boundary_type_and_attribute_errors_advisory_only(tmp_path: Path) -> None:
    submission(
        tmp_path,
        """
def test_type_err():
    demo.double(None)

def test_attr_err():
    demo.strip_text(None)
""",
    )
    result = verify_fuzz_submission(tmp_path, TARGET)
    assert result.verdict == "fail", result
    assert result.verified_unique_bugs == 0
    assert result.receipts == ()
    assert len(result.advisory_type_errors) == 2
    assert any(e.startswith("TypeError:src/demo.py:") for e in result.advisory_type_errors)
    assert any(e.startswith("AttributeError:src/demo.py:") for e in result.advisory_type_errors)

    # Combined with a real crash: only the real crash counts.
    submission(
        tmp_path,
        """
def test_type_err():
    demo.double(None)

def test_attr_err():
    demo.strip_text(None)

def test_real_crash():
    demo.reciprocal(0)
""",
    )
    combined = verify_fuzz_submission(tmp_path, TARGET)
    assert combined.verdict == "pass", combined
    assert combined.verified_unique_bugs == 1
    assert len(combined.advisory_type_errors) == 2


def test_invariant_dedup_across_files_messages_operators_and_cap(tmp_path: Path) -> None:
    submission(
        tmp_path,
        """
def test_eq():
    assert demo.double(3) == 6, "first message"

def test_gt():
    assert demo.double(4) > 100, "second message"
""",
    )
    second = tmp_path / DIR / "test_second.py"
    second.write_text(
        """
import demo
from demo import double as dbl

def test_neq():
    assert dbl(5) != 7, "third message"

def test_paired_with_harmless():
    _ = demo.ok(1)
    assert demo.double(3) == 6, "paired inflation attempt"
""",
        encoding="utf-8",
    )
    result = verify_fuzz_submission(tmp_path, TARGET)
    assert result.verdict == "pass", result
    assert result.verified_unique_bugs == 1
    assert result.receipts[0].category == "invariant_violation"
    assert result.receipts[0].signature == "invariant_violation:demo.double"


def test_unicode_nonprintable_and_hex_sanitized(tmp_path: Path) -> None:
    submission(tmp_path, "def test_u(): demo.unicode_crash()")
    result = verify_fuzz_submission(tmp_path, TARGET)
    assert result.verdict == "pass", result
    assert result.verified_unique_bugs == 1
    excerpt = result.receipts[0].excerpt
    assert excerpt.isprintable()
    assert "\u200b" not in excerpt
    assert "0x<ADDR>" in excerpt
    assert "0xADDR" in excerpt
    assert "#R" not in excerpt


def test_parametrized_tests_supported(tmp_path: Path) -> None:
    submission(
        tmp_path,
        """
import pytest

@pytest.mark.parametrize("x", [0, 1])
def test_param(x):
    demo.reciprocal(x)
""",
    )
    result = verify_fuzz_submission(tmp_path, TARGET)
    assert result.verdict == "pass", result
    assert result.verified_unique_bugs == 1
    assert result.receipts[0].test_nodeid == f"{DIR}/test_demo.py::test_param[0]"


def test_symlink_above_repo_root_allowed_inside_rejected(tmp_path: Path) -> None:
    real_parent = tmp_path / "real_parent"
    repo = real_parent / "repo"
    submission(repo, "def test_ok(): demo.reciprocal(0)")

    link_parent = tmp_path / "link_parent"
    link_parent.symlink_to(real_parent)
    result_above = verify_fuzz_submission(link_parent / "repo", TARGET)
    assert result_above.verdict == "pass", result_above
    assert result_above.verified_unique_bugs == 1

    # Symlink directly at repo_root is rejected.
    repo_link = tmp_path / "repo_link"
    repo_link.symlink_to(repo)
    assert verify_fuzz_submission(repo_link, TARGET).verdict == "fail"

    # Symlink inside repo_root is rejected.
    outside = tmp_path / "outside_dir"
    outside.mkdir()
    (outside / "test_extra.py").write_text("import demo\ndef test_e(): demo.reciprocal(0)\n")
    (repo / DIR / "linked_sub").symlink_to(outside)
    result_inside = verify_fuzz_submission(link_parent / "repo", TARGET)
    assert result_inside.verdict == "fail"
    assert result_inside.anti_vacuity_flags


def test_escape(tmp_path: Path) -> None:
    path = submission(tmp_path, "def test_x(): demo.reciprocal(0)")
    outside = path.rename(tmp_path / "outside.py")
    path.symlink_to(outside)
    assert verify_fuzz_submission(tmp_path, TARGET).anti_vacuity_flags


@pytest.mark.parametrize(
    "source",
    [
        "import missing_module_xyz",
        "def test_x(unknown_fixture): demo.double(1)",
        "def test_x(): import missing_module_xyz; demo.double(1)",
    ],
)
def test_errors(tmp_path: Path, source: str) -> None:
    submission(tmp_path, source + "\ndef test_use(): demo.double(1)")
    assert verify_fuzz_submission(tmp_path, TARGET).verified_unique_bugs == 0


@pytest.mark.parametrize(
    "data", [b"\xff", b" " * 262145, b"import demo\ndef test_x(): demo.double(1); assert 1 == 2"]
)
def test_invalid_input(tmp_path: Path, data: bytes) -> None:
    submission(tmp_path, "").write_bytes(data)
    assert verify_fuzz_submission(tmp_path, TARGET).anti_vacuity_flags


def test_cli(tmp_path: Path) -> None:
    submission(tmp_path, "def test_x(): demo.reciprocal(0)")
    command = [sys.executable, "-m", "swarmlab.adapters.liquid_fuzzer"]
    spec = subprocess.check_output([*command, "spec", "--preset", PRESET.problem_id])
    parsed_spec = json.loads(spec)
    assert parsed_spec["problem_id"] == PRESET.problem_id
    assert parsed_spec["verifier"]["parse_mode"] == "json_stdout"

    out_path = tmp_path / "specs" / "problem.json"
    subprocess.check_call([*command, "spec", "--preset", PRESET.problem_id, "--out", str(out_path)])
    assert json.loads(out_path.read_text(encoding="utf-8"))["problem_id"] == PRESET.problem_id

    # Symlink file target for spec --out exits cleanly with code 2.
    real_target = tmp_path / "real.json"
    real_target.write_text("keep", encoding="utf-8")
    symlink_file = tmp_path / "sym.json"
    symlink_file.symlink_to(real_target)
    bad_sym = subprocess.run(
        [*command, "spec", "--preset", PRESET.problem_id, "--out", str(symlink_file)],
        capture_output=True,
        text=True,
    )
    assert bad_sym.returncode == 2
    assert real_target.read_text(encoding="utf-8") == "keep"

    # Symlink parent directory for spec --out exits cleanly with code 2.
    symlink_dir = tmp_path / "sym_dir"
    symlink_dir.symlink_to(tmp_path / "specs")
    bad_dir = subprocess.run(
        [*command, "spec", "--preset", PRESET.problem_id, "--out", str(symlink_dir / "x.json")],
        capture_output=True,
        text=True,
    )
    assert bad_dir.returncode == 2

    # Invalid --base-sha exits cleanly with code 2 (ValidationError and ValueError).
    for bad_sha in ("abc", ""):
        bad = subprocess.run(
            [*command, "spec", "--preset", PRESET.problem_id, "--base-sha", bad_sha],
            capture_output=True,
            text=True,
        )
        assert bad.returncode == 2
        assert "Traceback" not in bad.stderr

    verify_cmd = [*command, "verify", "--repo-root", str(tmp_path), "--allowed-dir", DIR]
    output = subprocess.check_output(
        [*verify_cmd, "--target-pkg", "demo", "--replays", "2", "--json"]
    )
    assert json.loads(output)["verified_unique_bugs"] == 1
