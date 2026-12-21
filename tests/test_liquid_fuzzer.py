import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from swarmlab.adapters.liquid_fuzzer import (
    build_liquid_fuzzer_problem,
    get_liquid_fuzzer_preset,
    verify_fuzz_submission,
)
from swarmlab.contracts.models import MetricDirection

PRESET = get_liquid_fuzzer_preset("swarmlab-core-fuzz")
TARGET = replace(PRESET, target_packages=("demo",), repro_replays=2)
DIR = "tests/fuzz_generated/core"


def submission(root: Path, source: str) -> Path:
    (root / "src").mkdir()
    (root / "src/demo.py").write_text(
        "def double(x):\n    return x + 2\n\ndef reciprocal(x):\n    return 1 / x\n"
    )
    path = root / DIR / "test_demo.py"
    path.parent.mkdir(parents=True)
    path.write_text("import demo\n" + source)
    return path


def test_spec() -> None:
    problem = build_liquid_fuzzer_problem(PRESET)
    assert problem.verifier.direction == MetricDirection.MAXIMIZE
    assert problem.verifier.metric_key == "verified_unique_bugs"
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
        assert json.loads(path.read_text())["reproduced_count"] == 2
    link = tmp_path / "link"
    link.symlink_to(out)
    assert verify_fuzz_submission(tmp_path, TARGET, write_receipts_dir=link).verdict == "fail"


def test_flaky(tmp_path: Path) -> None:
    submission(
        tmp_path,
        "import os\ndef test_seed(): demo.reciprocal(int(os.environ['SWARMLAB_FUZZ_SEED']) % 2)",
    )
    result = verify_fuzz_submission(tmp_path, TARGET)
    assert result.flaky_failures and not result.receipts


@pytest.mark.parametrize(
    "source",
    [
        "assert False",
        "assert 0",
        "def test_x(monkeypatch): pass",
        "from unittest import mock",
        "from pytest import skip as s",
        "bad syntax",
        "import socket",
    ],
)
def test_gate(tmp_path: Path, source: str) -> None:
    submission(tmp_path, source + "\ndef test_use(): demo.double(1)")
    result = verify_fuzz_submission(tmp_path, TARGET)
    assert result.anti_vacuity_flags and result.verdict == "fail"


def test_escape(tmp_path: Path) -> None:
    path = submission(tmp_path, "def test_x(): demo.reciprocal(0)")
    outside = path.rename(tmp_path / "outside.py")
    path.symlink_to(outside)
    assert verify_fuzz_submission(tmp_path, TARGET).anti_vacuity_flags


@pytest.mark.parametrize(
    "source",
    [
        "import missing_module_xyz",
        "def test_x(unknown_fixture): pass",
        "def test_x(): import missing_module_xyz",
    ],
)
def test_errors(tmp_path: Path, source: str) -> None:
    submission(tmp_path, source + "\ndef test_use(): demo.double(1)")
    assert verify_fuzz_submission(tmp_path, TARGET).verified_unique_bugs == 0


@pytest.mark.parametrize(
    "data", [b"\xff", b" " * 262145, b"import demo\ndef test_x(): assert 1 == 2"]
)
def test_invalid_input(tmp_path: Path, data: bytes) -> None:
    submission(tmp_path, "").write_bytes(data)
    assert verify_fuzz_submission(tmp_path, TARGET).anti_vacuity_flags


def test_cli(tmp_path: Path) -> None:
    submission(tmp_path, "def test_x(): demo.reciprocal(0)")
    command = [sys.executable, "-m", "swarmlab.adapters.liquid_fuzzer"]
    spec = subprocess.check_output([*command, "spec", "--preset", PRESET.problem_id])
    assert json.loads(spec)["problem_id"] == PRESET.problem_id
    command.extend(["verify", "--repo-root", str(tmp_path), "--allowed-dir", DIR])
    output = subprocess.check_output([*command, "--target-pkg", "demo", "--replays", "2", "--json"])
    assert json.loads(output)["verified_unique_bugs"] == 1
