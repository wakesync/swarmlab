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
    inspect_fuzz_files,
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
                "PYTHONDONTWRITEBYTECODE": "1",
                "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
            }
            proc = subprocess.Popen(
                [
                    sys.executable,
                    "-B",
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
    # Child processes must import this checkout, not an editable install of another one.
    source = Path(__file__).resolve().parents[1] / "src"
    inherited = os.environ.get("PYTHONPATH")
    python_path = f"{source}{os.pathsep}{inherited}" if inherited else str(source)
    env = {**os.environ, "PYTHONPATH": python_path}
    probe = "import swarmlab.adapters.liquid_fuzzer as module; print(module.__file__)"
    loaded = subprocess.check_output([sys.executable, "-B", "-c", probe], env=env, text=True)
    assert Path(loaded.strip()).resolve().is_relative_to(source)

    command = [sys.executable, "-B", "-m", "swarmlab.adapters.liquid_fuzzer"]
    spec = subprocess.check_output([*command, "spec", "--preset", PRESET.problem_id], env=env)
    parsed_spec = json.loads(spec)
    assert parsed_spec["problem_id"] == PRESET.problem_id
    assert parsed_spec["verifier"]["parse_mode"] == "json_stdout"

    out_path = tmp_path / "specs" / "problem.json"
    subprocess.check_call(
        [*command, "spec", "--preset", PRESET.problem_id, "--out", str(out_path)], env=env
    )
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
        env=env,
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
        env=env,
    )
    assert bad_dir.returncode == 2

    # Invalid --base-sha exits cleanly with code 2 (ValidationError and ValueError).
    for bad_sha in ("abc", ""):
        bad = subprocess.run(
            [*command, "spec", "--preset", PRESET.problem_id, "--base-sha", bad_sha],
            capture_output=True,
            text=True,
            env=env,
        )
        assert bad.returncode == 2
        assert "Traceback" not in bad.stderr

    verify_cmd = [*command, "verify", "--repo-root", str(tmp_path), "--allowed-dir", DIR]
    output = subprocess.check_output(
        [*verify_cmd, "--target-pkg", "demo", "--replays", "2", "--json"], env=env
    )
    assert json.loads(output)["verified_unique_bugs"] == 1


def test_import_liquid_fuzzer_without_pytest(tmp_path: Path) -> None:
    """Importing liquid_fuzzer and running spec never requires pytest."""
    adapter_src = str(Path(liquid_fuzzer.__file__).resolve().parents[2])
    env = dict(os.environ)
    env["PYTHONPATH"] = adapter_src
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    probe = (
        "import json, sys\n"
        "sys.modules['pytest'] = None\n"
        "import swarmlab.adapters.liquid_fuzzer as lf\n"
        "assert sys.modules['pytest'] is None\n"
        "spec = lf.build_liquid_fuzzer_problem(lf.get_liquid_fuzzer_preset('swarmlab-core-fuzz'))\n"
        "print(json.dumps({'problem_id': spec.problem_id}))\n"
    )
    out = subprocess.check_output([sys.executable, "-B", "-c", probe], env=env, text=True)
    assert json.loads(out)["problem_id"] == PRESET.problem_id

    # Also verify pinned plugin ignores any decoy plugin inside the submitted repo.
    submission(tmp_path, "def test_pinned(): demo.reciprocal(0)")
    decoy = tmp_path / "src/swarmlab/adapters/_liquid_fuzzer_plugin.py"
    decoy.parent.mkdir(parents=True, exist_ok=True)
    decoy.write_text("raise RuntimeError('decoy plugin must never execute')\n", encoding="utf-8")
    result = verify_fuzz_submission(tmp_path, TARGET)
    assert result.verdict == "pass", result
    assert result.verified_unique_bugs == 1


@pytest.mark.parametrize(
    "source",
    [
        "def test_req(request): demo.double(1)",
        "def test_cfg(pytestconfig): demo.double(1)",
        "def test_pm(fuzz_seed): _ = fuzz_seed.pluginmanager; demo.double(1)",
        "def test_stash(fuzz_seed): _ = fuzz_seed.stash; demo.double(1)",
        "def test_cfg_attr(fuzz_seed): _ = fuzz_seed.config; demo.double(1)",
        "def test_priv(fuzz_seed): _ = fuzz_seed._cases; demo.double(1)",
        "def test_rebind_self():\n    self = demo\n    _ = self._cases\n    demo.double(1)",
        "import pytest\n@pytest.mark.parametrize('request', [1], indirect=True)\ndef test_ind(request): demo.double(1)",
        "import pytest\n@pytest.mark.parametrize('request', [1])\ndef test_req_param(request): demo.double(1)",
        "import pytest\n@pytest.fixture(autouse=True)\ndef evil(request): pass\ndef test_a(): demo.double(1)",
        "def test_varargs(*args): demo.double(1)",
    ],
)
def test_plugin_tampering_and_fixture_injection_rejected(tmp_path: Path, source: str) -> None:
    submission(tmp_path, source)
    result = verify_fuzz_submission(tmp_path, TARGET)
    assert result.verdict == "fail", (source, result)
    assert result.verified_unique_bugs == 0
    assert result.anti_vacuity_flags


def test_forged_frames_without_leading_test_frame_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    submission(tmp_path, "def test_a(): demo.reciprocal(0)")
    forged = json.dumps(
        {
            "version": 1,
            "seed": TARGET.base_seed,
            "exitstatus": 1,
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
        return 1, forged

    monkeypatch.setattr(liquid_fuzzer, "_run_pytest_replay", fake_run)
    result = verify_fuzz_submission(tmp_path, TARGET)
    assert result.verdict == "fail"
    assert result.verified_unique_bugs == 0
    assert result.anti_vacuity_flags == ("tampered_report",)


def test_plugin_instance_has_no_mutable_attributes(tmp_path: Path) -> None:
    from swarmlab.adapters import _liquid_fuzzer_plugin as plugin_mod

    reporter = plugin_mod._make_reporter_plugin(fd=None, seed=7, rootpath=tmp_path)
    assert not hasattr(reporter, "__dict__")
    assert not hasattr(reporter, "_cases")
    assert not hasattr(reporter, "_fd")


@pytest.mark.parametrize(
    "source",
    [
        "def test_os(): demo.os.getcwd(); demo.double(1)",
        "def test_sys(): _ = demo.sys; demo.double(1)",
        "def test_ctypes(): _ = demo.ctypes; demo.double(1)",
        "def test_sub(): _ = demo.subprocess; demo.double(1)",
        "from demo import os as leaked_os\ndef test_from_os(): demo.double(1)",
    ],
)
def test_target_module_banned_attr_traversal_rejected(tmp_path: Path, source: str) -> None:
    demo_with_os = "import os\nimport sys\n" + DEFAULT_DEMO_SRC
    submission(tmp_path, source, demo_src=demo_with_os)
    result = verify_fuzz_submission(tmp_path, TARGET)
    assert result.verdict == "fail", (source, result)
    assert result.verified_unique_bugs == 0
    assert result.anti_vacuity_flags


def test_dunder_call_and_reexported_stdlib_not_inflated(tmp_path: Path) -> None:
    demo_src = (
        "from dataclasses import asdict, dataclass\n"
        "\n"
        "@dataclass\n"
        "class Box:\n"
        "    value: int\n"
        "\n"
        "def exit_code(x):\n"
        "    return x + 1\n"
    )
    # Dunder __call__ chains are rejected at the AST gate.
    for bad in (
        "def test_call1(): assert demo.exit_code.__call__(1) == 99",
        "def test_call2(): assert demo.exit_code.__call__.__call__(1) == 99",
    ):
        submission(tmp_path, bad, demo_src=demo_src)
        rejected = verify_fuzz_submission(tmp_path, TARGET)
        assert rejected.verdict == "fail", (bad, rejected)
        assert rejected.anti_vacuity_flags

    # Calling ONLY re-exported stdlib asdict does not count as a real target call.
    for asdict_only in (
        "def test_asdict_attr(): assert demo.asdict(1) == {}",
        "from demo import asdict\ndef test_asdict_import(): assert asdict(1) == {}",
    ):
        submission(tmp_path, asdict_only, demo_src=demo_src)
        rejected = verify_fuzz_submission(tmp_path, TARGET)
        assert rejected.verdict == "fail", (asdict_only, rejected)
        assert "unused target in test" in rejected.anti_vacuity_flags

    # Pairing re-exported stdlib asdict alongside exit_code cannot inflate invariant_violation count.
    submission(
        tmp_path,
        """
def test_plain():
    assert demo.exit_code(1) == 99

def test_with_asdict():
    val = demo.exit_code(2)
    if val < 0:
        demo.asdict(val)
    assert val == 99
""",
        demo_src=demo_src,
    )
    result = verify_fuzz_submission(tmp_path, TARGET)
    assert result.verdict == "pass", result
    assert result.verified_unique_bugs == 1
    assert result.receipts[0].category == "invariant_violation"
    assert result.receipts[0].signature == "invariant_violation:demo.exit_code"


def test_callback_crash_in_test_not_credited_to_target(tmp_path: Path) -> None:
    demo_src = DEFAULT_DEMO_SRC + "\n" + "def compare_values(a, b):\n" + "    return a == b\n"
    # Test-side callback raising ZeroDivisionError inside Boom.__eq__ is NOT credited to target.
    submission(
        tmp_path,
        """
class Boom:
    def __eq__(self, other):
        return 1 / 0

class AssertBoom:
    def __eq__(self, other):
        assert other == -999

def test_cb_crash():
    demo.compare_values(Boom(), 1)

def test_cb_assert():
    demo.compare_values(AssertBoom(), 1)
""",
        demo_src=demo_src,
    )
    res_only_cb = verify_fuzz_submission(tmp_path, TARGET)
    assert res_only_cb.verdict == "fail", res_only_cb
    assert res_only_cb.verified_unique_bugs == 0
    assert res_only_cb.receipts == ()

    # Combined with a genuine test -> target -> stdlib crash: ONLY the target crash is credited.
    submission(
        tmp_path,
        """
class Boom:
    def __eq__(self, other):
        return 1 / 0

def test_cb_crash():
    demo.compare_values(Boom(), 1)

def test_target_stdlib_crash():
    demo.parse_json("{not-json")
""",
        demo_src=demo_src,
    )
    res_combined = verify_fuzz_submission(tmp_path, TARGET)
    assert res_combined.verdict == "pass", res_combined
    assert res_combined.verified_unique_bugs == 1
    assert res_combined.receipts[0].category == "crash"
    assert res_combined.receipts[0].signature.startswith("JSONDecodeError:src/demo.py:")


@pytest.mark.parametrize(
    "source",
    [
        """
def test_nested_unused():
    def unused():
        return demo.double(1)
    assert unused is None
""",
        """
def test_lambda_unused():
    fn = lambda: demo.double(1)
    assert fn is None
""",
        """
def test_bare_attr_read():
    fn = demo.double
    assert fn is None
""",
        """
import pytest

@pytest.mark.parametrize("x", [demo.double(1)])
def test_decorator_only(x):
    assert x == 0
""",
    ],
)
def test_nested_unexecuted_def_and_bare_attr_read_rejected(tmp_path: Path, source: str) -> None:
    submission(tmp_path, source)
    result = verify_fuzz_submission(tmp_path, TARGET)
    assert result.verdict == "fail", (source, result)
    assert result.verified_unique_bugs == 0
    assert "unused target in test" in result.anti_vacuity_flags


def test_multihop_class_helper_chain(tmp_path: Path) -> None:
    submission(
        tmp_path,
        """
class TestHelperChain:
    def _h2(self, x):
        return demo.double(x)

    def _h1(self, x):
        return self._h2(x)

    def _c2(self):
        return demo.reciprocal(0)

    def _c1(self):
        return self._c2()

    def test_invariant_via_chain(self):
        assert self._h1(3) == 6

    def test_crash_via_chain(self):
        self._c1()
""",
    )
    result = verify_fuzz_submission(tmp_path, TARGET)
    assert result.verdict == "pass", result
    assert result.verified_unique_bugs == 2
    sigs = {r.signature for r in result.receipts}
    assert "invariant_violation:demo.double" in sigs
    assert any(s.startswith("ZeroDivisionError:src/demo.py:") for s in sigs)


@pytest.mark.parametrize(
    "raw_json",
    [
        '{"version": true, "seed": 1337, "exitstatus": 0, "collection_errors": [], "setup_teardown_errors": [], "internal_errors": [], "cases": []}',
        '{"version": 1.0, "seed": 1337, "exitstatus": 0, "collection_errors": [], "setup_teardown_errors": [], "internal_errors": [], "cases": []}',
        '{"version": 1, "seed": 1337, "exitstatus": 0, "extra": NaN, "collection_errors": [], "setup_teardown_errors": [], "internal_errors": [], "cases": []}',
        '{"version": 1, "seed": 1337, "exitstatus": 0, "extra": Infinity, "collection_errors": [], "setup_teardown_errors": [], "internal_errors": [], "cases": []}',
        '{"version": 1, "seed": 1337, "exitstatus": 0, "extra": -Infinity, "collection_errors": [], "setup_teardown_errors": [], "internal_errors": [], "cases": []}',
    ],
)
def test_strict_json_validation_rejects_nonfinite_and_bad_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, raw_json: str
) -> None:
    submission(tmp_path, "def test_a(): demo.double(1)")

    def fake_run(
        root: Path, files: tuple[Path, ...], seed: int, timeout_s: int
    ) -> tuple[int, bytes]:
        del root, files, seed, timeout_s
        return 0, raw_json.encode("utf-8")

    monkeypatch.setattr(liquid_fuzzer, "_run_pytest_replay", fake_run)
    result = verify_fuzz_submission(tmp_path, TARGET)
    assert result.verdict == "fail"
    assert result.verified_unique_bugs == 0
    assert result.anti_vacuity_flags == ("tampered_report",)


def test_large_report_over_64kib_succeeds_without_deadlock(tmp_path: Path) -> None:
    # 350 parametrized cases with 200-char IDs easily exceed the 64 KiB Linux pipe buffer.
    submission(
        tmp_path,
        """
import pytest

_CASES = [pytest.param(i, id=f"case_{i:04d}_" + "x" * 180) for i in range(350)]

@pytest.mark.parametrize("n", _CASES)
def test_many_cases(n):
    if n == 0:
        demo.reciprocal(0)
    else:
        demo.ok(n)
""",
    )
    result = verify_fuzz_submission(tmp_path, TARGET)
    assert result.verdict == "pass", result
    assert result.verified_unique_bugs == 1
    assert result.receipts[0].category == "crash"


def test_repeated_timeout_and_failure_no_fd_leak(tmp_path: Path) -> None:
    fd_dir = Path("/proc/self/fd")
    if not fd_dir.is_dir():
        pytest.skip("/proc/self/fd unavailable")

    # Normal pytest startup can exceed one second on busy runners.
    normal_target = replace(TARGET, per_replay_timeout_s=5)
    hang_target = replace(TARGET, per_replay_timeout_s=1, timeout_seconds=10)
    demo_with_hang = DEFAULT_DEMO_SRC + "\ndef hang():\n    while True:\n        pass\n"

    # Warm up once before measuring baseline FDs.
    submission(tmp_path, "def test_ok(): demo.reciprocal(0)", demo_src=demo_with_hang)
    assert verify_fuzz_submission(tmp_path, normal_target).verified_unique_bugs == 1

    baseline_fds = len(os.listdir(fd_dir))

    # Repeated timeouts.
    submission(tmp_path, "def test_hang(): demo.hang()", demo_src=demo_with_hang)
    for _ in range(3):
        res_timeout = verify_fuzz_submission(tmp_path, hang_target)
        assert res_timeout.verdict == "fail"
        assert res_timeout.anti_vacuity_flags == ("TimeoutExpired",)

    # Repeated AST/tampered failures.
    submission(tmp_path, "def test_bad(request): demo.double(1)", demo_src=demo_with_hang)
    for _ in range(3):
        res_bad = verify_fuzz_submission(tmp_path, normal_target)
        assert res_bad.verdict == "fail"

    # Passing run after failures.
    submission(tmp_path, "def test_ok(): demo.reciprocal(0)", demo_src=demo_with_hang)
    assert verify_fuzz_submission(tmp_path, normal_target).verified_unique_bugs == 1

    after_fds = len(os.listdir(fd_dir))
    assert after_fds == baseline_fds, f"FD leak detected: {baseline_fds} -> {after_fds}"


def test_unconsumed_generator_and_dead_branches_rejected(tmp_path: Path) -> None:
    # Unconsumed generator fails at runtime (target never executes -> zero credited bugs).
    unconsumed = """
def test_unconsumed_gen(fuzz_seed):
    _ = (demo.double(1) for _ in range(1))
    assert fuzz_seed < 0
"""
    submission(tmp_path, unconsumed)
    unconsumed_result = verify_fuzz_submission(tmp_path, TARGET)
    assert unconsumed_result.verdict == "fail", unconsumed_result
    assert unconsumed_result.verified_unique_bugs == 0
    assert unconsumed_result.receipts == ()

    # Static dead branches remain rejected at the AST gate as unused targets.
    for source in (
        """
def test_static_if_false(fuzz_seed):
    if False:
        demo.double(1)
    assert fuzz_seed < 0
""",
        """
def test_static_while_false(fuzz_seed):
    while False:
        demo.double(1)
    assert fuzz_seed < 0
""",
    ):
        path = submission(tmp_path, source)
        flags = inspect_fuzz_files((path,), ("demo",), repo_root=tmp_path)
        assert "unused target in test" in flags, (source, flags)
        result = verify_fuzz_submission(tmp_path, TARGET)
        assert result.verdict == "fail", (source, result)
        assert result.verified_unique_bugs == 0


def test_consumed_generator_expression_receives_invariant_credit(tmp_path: Path) -> None:
    submission(
        tmp_path,
        """
def test_consumed_gen():
    assert all(demo.double(x) == 999 for x in [1, 2])
""",
    )
    result = verify_fuzz_submission(tmp_path, TARGET)
    assert result.verdict == "pass", result
    assert result.verified_unique_bugs == 1
    assert result.receipts[0].category == "invariant_violation"
    assert result.receipts[0].signature == "invariant_violation:demo.double"


@pytest.mark.parametrize(
    "source",
    [
        """
def test_runtime_untaken_branch_seed(fuzz_seed):
    if fuzz_seed < 0:
        demo.double(1)
    assert fuzz_seed < 0
""",
        """
def test_runtime_untaken_branch_var():
    x = 0
    if x:
        demo.double(1)
    assert x == 1
""",
        """
def test_assert_before_target_call(fuzz_seed):
    assert fuzz_seed < 0
    demo.double(1)
""",
    ],
)
def test_unexecuted_target_calls_get_zero_invariant_credit(tmp_path: Path, source: str) -> None:
    submission(tmp_path, source)
    result = verify_fuzz_submission(tmp_path, TARGET)
    assert result.verdict == "fail", (source, result)
    assert result.verified_unique_bugs == 0
    assert result.receipts == ()


def test_traceback_frame_escape_and_dangerous_strings_rejected(tmp_path: Path) -> None:
    exploit = """
import pytest

def test_tb_escape():
    with pytest.raises(ZeroDivisionError) as ei:
        demo.reciprocal(0)
    ei.tb.tb_frame.f_builtins['exec']('1 + 1')
"""
    path = submission(tmp_path, exploit)
    flags = inspect_fuzz_files((path,), ("demo",), repo_root=tmp_path)
    assert {"tb", "tb_frame", "f_builtins", "exec"}.issubset(set(flags)), flags
    result = verify_fuzz_submission(tmp_path, TARGET)
    assert result.verdict == "fail", result
    assert result.verified_unique_bugs == 0
    assert result.receipts == ()

    for variant in (
        "import traceback\ndef test_t(): demo.double(1)",
        "def test_exc(fuzz_seed):\n    excinfo = fuzz_seed\n    assert excinfo < 0\n    demo.double(1)",
        "def test_gi(fuzz_seed):\n    _ = fuzz_seed.gi_frame\n    demo.double(1)",
        "def test_cr(fuzz_seed):\n    _ = fuzz_seed.cr_code\n    demo.double(1)",
        "def test_ag(fuzz_seed):\n    _ = fuzz_seed.ag_frame\n    demo.double(1)",
        "def test_wt(fuzz_seed):\n    _ = fuzz_seed.with_traceback\n    demo.double(1)",
        "def test_str():\n    _ = 'eval'\n    demo.double(1)",
        "def test_str2():\n    _ = '__import__'\n    demo.double(1)",
    ):
        vpath = submission(tmp_path, variant)
        assert inspect_fuzz_files((vpath,), ("demo",), repo_root=tmp_path), variant
        vres = verify_fuzz_submission(tmp_path, TARGET)
        assert vres.verdict == "fail", (variant, vres)
        assert vres.verified_unique_bugs == 0


def test_class_body_dunder_assignment_exploit_rejected(tmp_path: Path) -> None:
    demo_with_hash = DEFAULT_DEMO_SRC + "\ndef hash_item(x):\n    return {x: 1}\n"
    exploit = """
import fractions
import functools

class Boom:
    __hash__ = functools.partial(fractions.Fraction, 1, 0)

def test_frameless_hash_boom():
    demo.hash_item(Boom())
"""
    path = submission(tmp_path, exploit, demo_src=demo_with_hash)
    flags = inspect_fuzz_files((path,), ("demo",), repo_root=tmp_path)
    assert "class dunder assignment" in flags, flags
    result = verify_fuzz_submission(tmp_path, TARGET)
    assert result.verdict == "fail", result
    assert result.verified_unique_bugs == 0
    assert "class dunder assignment" in result.anti_vacuity_flags

    for variant in (
        """
import fractions
import functools

class BoomAnn:
    __hash__: object = functools.partial(fractions.Fraction, 1, 0)

def test_ann():
    demo.hash_item(BoomAnn())
""",
        """
class BoomAug:
    __slots__ += ()

def test_aug():
    demo.hash_item(BoomAug())
""",
    ):
        vpath = submission(tmp_path, variant, demo_src=demo_with_hash)
        vflags = inspect_fuzz_files((vpath,), ("demo",), repo_root=tmp_path)
        assert "class dunder assignment" in vflags, (variant, vflags)
        vres = verify_fuzz_submission(tmp_path, TARGET)
        assert vres.verdict == "fail", (variant, vres)
        assert vres.verified_unique_bugs == 0


def test_target_class_constructor_invariant_credited_with_runtime_evidence(tmp_path: Path) -> None:
    demo_with_class = (
        DEFAULT_DEMO_SRC
        + "\nclass Counter:\n"
        + "    def __init__(self, n):\n"
        + "        self.value = n + 1\n"
    )
    submission(
        tmp_path,
        """
def test_counter_ctor():
    c = demo.Counter(3)
    assert c.value == 3
""",
        demo_src=demo_with_class,
    )
    result = verify_fuzz_submission(tmp_path, TARGET)
    assert result.verdict == "pass", result
    assert result.verified_unique_bugs == 1
    assert result.receipts[0].category == "invariant_violation"
    assert result.receipts[0].signature == "invariant_violation:demo.Counter"


def test_plugin_closure_bindings_survive_module_monkeypatch(tmp_path: Path) -> None:
    """Defense-in-depth: mutating os/json/sys globals inside a test cannot break report delivery."""
    (tmp_path / "src").mkdir(parents=True, exist_ok=True)
    (tmp_path / "src/demo.py").write_text(DEFAULT_DEMO_SRC, encoding="utf-8")
    test_file = tmp_path / "test_monkey.py"
    test_file.write_text(
        """
import json
import os
import sys
import demo

def test_tamper_globals():
    os.write = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("hijacked write"))
    os.close = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("hijacked close"))
    json.dumps = lambda *a, **k: "{}"
    sys.setprofile = lambda *a, **k: None
    os.path.realpath = lambda *a, **k: "/hijacked"
    os.path.relpath = lambda *a, **k: "hijacked"
    val = demo.double(3)
    assert val == 6
""",
        encoding="utf-8",
    )
    adapter_src = str(Path(liquid_fuzzer.__file__).resolve().parents[2])
    rfd, wfd = os.pipe()
    try:
        try:
            env = {
                "PATH": os.defpath,
                "PYTHONPATH": f"{tmp_path / 'src'}{os.pathsep}{adapter_src}",
                SEED_ENV: "99",
                REPORT_FD_ENV: str(wfd),
                "PYTHONDONTWRITEBYTECODE": "1",
                "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
            }
            proc = subprocess.Popen(
                [
                    sys.executable,
                    "-B",
                    "-m",
                    "pytest",
                    "-c",
                    os.devnull,
                    "--rootdir=.",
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
    payload = json.loads(raw.decode("utf-8"))
    assert payload["exitstatus"] == 1
    assert payload["seed"] == 99
    assert len(payload["cases"]) == 1
    case = payload["cases"][0]
    assert case["outcome"] == "failed"
    assert {"path": "src/demo.py", "func": "double", "qualname": "double"} in case[
        "executed_targets"
    ]


@pytest.mark.parametrize(
    "executed_targets",
    [
        "not-a-list",
        [{"path": "/etc/passwd", "func": "double", "qualname": "double"}],
        [{"path": "../src/demo.py", "func": "double", "qualname": "double"}],
        [{"path": "src/nonexistent.py", "func": "double", "qualname": "double"}],
        [{"path": "src/demo.py", "func": 123, "qualname": "double"}],
        [{"path": "src/demo.py", "func": "double"}],
        [{"path": "src/demo.py", "func": "double", "qualname": 123}],
        [{"path": "src/demo.py", "func": "double", "qualname": ""}],
        [{"path": "src/demo.py", "func": "double", "qualname": "other"}],
        [{"path": "src/demo.py", "func": "double", "qualname": "double", "extra": 1}],
    ],
)
def test_tampered_executed_targets_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    executed_targets: object,
) -> None:
    submission(tmp_path, "def test_a(): assert demo.double(3) == 6")
    forged = json.dumps(
        {
            "version": 1,
            "seed": TARGET.base_seed,
            "exitstatus": 1,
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
                    "exc_type": "AssertionError",
                    "exc_message": "assert 5 == 6",
                    "frames": [
                        {
                            "path": str(tmp_path / DIR / "test_demo.py"),
                            "lineno": 2,
                            "func": "test_a",
                        }
                    ],
                    "executed_targets": executed_targets,
                }
            ],
        }
    ).encode("utf-8")

    def fake_run(
        root: Path, files: tuple[Path, ...], seed: int, timeout_s: int
    ) -> tuple[int, bytes]:
        del root, files, seed, timeout_s
        return 1, forged

    monkeypatch.setattr(liquid_fuzzer, "_run_pytest_replay", fake_run)
    result = verify_fuzz_submission(tmp_path, TARGET)
    assert result.verdict == "fail"
    assert result.verified_unique_bugs == 0
    assert result.anti_vacuity_flags == ("tampered_report",)


def test_strict_import_allowlist_and_operator_attrgetter_exploit_rejected(tmp_path: Path) -> None:
    # Exact Opus R4 B4 exploit: operator.attrgetter("__glo" + "bals__")(demo.double)
    exploit = """
import operator

def test_operator_escape():
    g = operator.attrgetter("__glo" + "bals__")(demo.double)
    assert g is None
"""
    path = submission(tmp_path, exploit)
    flags = inspect_fuzz_files((path,), ("demo",), repo_root=tmp_path)
    assert "disallowed import" in flags, flags
    assert "attrgetter" in flags, flags
    result = verify_fuzz_submission(tmp_path, TARGET)
    assert result.verdict == "fail", result
    assert result.verified_unique_bugs == 0
    assert result.receipts == ()

    # Other disallowed stdlib/reflection modules and private imports are also rejected.
    for bad_import in (
        "from operator import attrgetter\ndef test_a(): demo.double(1)",
        "from operator import methodcaller\ndef test_a(): demo.double(1)",
        "from operator import itemgetter\ndef test_a(): demo.double(1)",
        "import functools\ndef test_a(): demo.double(1)",
        "import fractions\ndef test_a(): demo.double(1)",
        "import pickle\ndef test_a(): demo.double(1)",
        "import weakref\ndef test_a(): demo.double(1)",
        "import importlib\ndef test_a(): demo.double(1)",
        "import unittest\ndef test_a(): demo.double(1)",
        "from pytest import _pytest\ndef test_a(): demo.double(1)",
        "import hypothesis._internal\ndef test_a(): demo.double(1)",
        "import hypothesis.internal.reflection\ndef test_a(): demo.double(1)",
        "import typing\ndef test_a(): demo.double(1)",
        "import string\ndef test_a(): demo.double(1)",
    ):
        bpath = submission(tmp_path, bad_import)
        bflags = inspect_fuzz_files((bpath,), ("demo",), repo_root=tmp_path)
        assert "disallowed import" in bflags, (bad_import, bflags)
        bres = verify_fuzz_submission(tmp_path, TARGET)
        assert bres.verdict == "fail", (bad_import, bres)
        assert bres.verified_unique_bugs == 0

    # Embedded dunder names inside longer strings and .format() attribute reflection are rejected.
    for dunder_str_src in (
        'def test_fmt():\n    _ = "{0.__globals__}".format(demo.double)\n    assert demo.double(1) == 3\n',
        'def h(x: "demo.double(1) if __import__(1) else 0"): return x\n'
        "def test_ann():\n    assert demo.double(1) == 3\n",
    ):
        dpath = submission(tmp_path, dunder_str_src)
        dflags = inspect_fuzz_files((dpath,), ("demo",), repo_root=tmp_path)
        assert "dunder string literal" in dflags, (dunder_str_src, dflags)

    for split_fmt_src in (
        'def test_fmt_concat():\n    s = "{0._" + "_globals_" + "_}"\n    _ = s.format(demo.double)\n    assert demo.double(1) == 3\n',
        'def test_fmt_pct():\n    s = "{0.%sglobals%s}" % ("_" * 2, "_" * 2)\n    _ = s.format(demo.double)\n    assert demo.double(1) == 3\n',
        'def test_fmt_cls():\n    s = "{0._%s}" % ("_cl" + "ass_" + "_")\n    _ = s.format(demo.double)\n    assert demo.double(1) == 3\n',
    ):
        fpath = submission(tmp_path, split_fmt_src)
        fflags = inspect_fuzz_files((fpath,), ("demo",), repo_root=tmp_path)
        assert "format" in fflags, (split_fmt_src, fflags)

    # Allowed reflection-free stdlib/test modules pass static screening.
    allowed_src = """
import base64
import bisect
import collections
import copy
import dataclasses
import datetime
import decimal
import enum
import hashlib
import heapq
import hypothesis
import hypothesis.stateful
import hypothesis.strategies as st
import itertools
import json
import math
import pytest
import random
import re
import statistics
import uuid

def test_allowed_imports():
    _ = (
        base64, bisect, collections, copy, dataclasses, datetime, decimal, enum,
        hashlib, heapq, hypothesis, hypothesis.stateful, st, itertools, json,
        math, pytest, random, re, statistics, uuid,
    )
    assert demo.double(3) == 6
"""
    apath = submission(tmp_path, allowed_src)
    assert inspect_fuzz_files((apath,), ("demo",), repo_root=tmp_path) == ()


@pytest.mark.parametrize(
    "source",
    [
        """
class Boom:
    for __hash__ in [1]:
        pass

def test_for_dunder():
    demo.hash_item(Boom())
""",
        """
class Boom:
    match 1:
        case __hash__:
            pass

def test_match_as_dunder():
    demo.hash_item(Boom())
""",
        """
class Boom:
    match [1]:
        case [*__hash__]:
            pass

def test_match_star_dunder():
    demo.hash_item(Boom())
""",
        """
class Boom:
    match {"a": 1}:
        case {**__hash__}:
            pass

def test_match_mapping_dunder():
    demo.hash_item(Boom())
""",
        """
class _Ctx:
    def __enter__(self):
        return 1
    def __exit__(self, a, b, c):
        return False

class Boom:
    with _Ctx() as __hash__:
        pass

def test_with_dunder():
    demo.hash_item(Boom())
""",
        """
class Boom:
    try:
        1 / 0
    except ZeroDivisionError as __hash__:
        pass

def test_except_dunder():
    demo.hash_item(Boom())
""",
        """
class Boom:
    import math as __hash__

def test_import_dunder():
    demo.hash_item(Boom())
""",
        """
class Boom:
    class __hash__:
        pass

def test_nested_class_dunder():
    demo.hash_item(Boom())
""",
    ],
)
def test_class_body_all_dunder_bindings_rejected(tmp_path: Path, source: str) -> None:
    demo_with_hash = DEFAULT_DEMO_SRC + "\ndef hash_item(x):\n    return {x: 1}\n"
    path = submission(tmp_path, source, demo_src=demo_with_hash)
    flags = inspect_fuzz_files((path,), ("demo",), repo_root=tmp_path)
    assert "class dunder assignment" in flags, (source, flags)
    result = verify_fuzz_submission(tmp_path, TARGET)
    assert result.verdict == "fail", (source, result)
    assert result.verified_unique_bugs == 0
    assert "class dunder assignment" in result.anti_vacuity_flags


def test_qualified_callable_identity_disambiguation_inheritance_and_dataclass(
    tmp_path: Path,
) -> None:
    demo_src = (
        "from dataclasses import dataclass\n"
        "\n"
        "class OtherClass:\n"
        "    def __init__(self, x):\n"
        "        self.x = x\n"
        "\n"
        "    def run(self):\n"
        "        return self.x\n"
        "\n"
        "class TargetClass:\n"
        "    def __init__(self, x):\n"
        "        self.x = x + 1\n"
        "\n"
        "    def run(self):\n"
        "        return self.x + 1\n"
        "\n"
        "class Base:\n"
        "    def __init__(self, n):\n"
        "        self.value = n + 1\n"
        "\n"
        "    def compute(self):\n"
        "        return self.value * 2\n"
        "\n"
        "class SubClass(Base):\n"
        "    pass\n"
        "\n"
        "@dataclass\n"
        "class Item:\n"
        "    value: int\n"
    )

    # 1. Same-module disambiguation: executing OtherClass() must NOT credit unexecuted TargetClass.
    submission(
        tmp_path,
        """
def test_other_does_not_credit_target(fuzz_seed):
    o = demo.OtherClass(1)
    if fuzz_seed < 0:
        demo.TargetClass(1)
    assert o.x == 999
""",
        demo_src=demo_src,
    )
    res_disambig = verify_fuzz_submission(tmp_path, TARGET)
    assert res_disambig.verdict == "pass", res_disambig
    assert res_disambig.verified_unique_bugs == 1
    assert res_disambig.receipts[0].signature == "invariant_violation:demo.OtherClass"

    # Same-module method disambiguation: OtherClass.run does NOT credit TargetClass.run.
    submission(
        tmp_path,
        """
def test_other_method_does_not_credit_target(fuzz_seed):
    o = demo.OtherClass(1)
    val = demo.OtherClass.run(o)
    if fuzz_seed < 0:
        demo.TargetClass.run(o)
    assert val == 999
""",
        demo_src=demo_src,
    )
    res_method_disambig = verify_fuzz_submission(tmp_path, TARGET)
    assert res_method_disambig.verdict == "pass", res_method_disambig
    assert res_method_disambig.verified_unique_bugs == 1
    assert "demo.TargetClass.run" not in res_method_disambig.receipts[0].signature
    assert "demo.OtherClass.run" in res_method_disambig.receipts[0].signature

    # 2. Inherited constructor: SubClass() inheriting Base.__init__ receives legitimate credit,
    # and does NOT credit a statically present but unexecuted Base() call.
    submission(
        tmp_path,
        """
def test_inherited_ctor(fuzz_seed):
    s = demo.SubClass(3)
    if fuzz_seed < 0:
        demo.Base(3)
    assert s.value == 3
""",
        demo_src=demo_src,
    )
    res_inherited = verify_fuzz_submission(tmp_path, TARGET)
    assert res_inherited.verdict == "pass", res_inherited
    assert res_inherited.verified_unique_bugs == 1
    assert res_inherited.receipts[0].category == "invariant_violation"
    assert res_inherited.receipts[0].signature == "invariant_violation:demo.SubClass"
    assert "demo.Base" not in res_inherited.receipts[0].signature

    # Inherited method: SubClass.compute() inheriting Base.compute receives legitimate credit.
    submission(
        tmp_path,
        """
def test_inherited_method():
    s = demo.SubClass(3)
    assert demo.SubClass.compute(s) == 999
""",
        demo_src=demo_src,
    )
    res_inherited_method = verify_fuzz_submission(tmp_path, TARGET)
    assert res_inherited_method.verdict == "pass", res_inherited_method
    assert res_inherited_method.verified_unique_bugs == 1
    assert "demo.SubClass.compute" in res_inherited_method.receipts[0].signature

    # 3. Dataclass constructor: @dataclass class Item receives legitimate credit.
    submission(
        tmp_path,
        """
def test_dataclass_ctor():
    item = demo.Item(3)
    assert item.value == 999
""",
        demo_src=demo_src,
    )
    res_dc = verify_fuzz_submission(tmp_path, TARGET)
    assert res_dc.verdict == "pass", res_dc
    assert res_dc.verified_unique_bugs == 1
    assert res_dc.receipts[0].category == "invariant_violation"
    assert res_dc.receipts[0].signature == "invariant_violation:demo.Item"
