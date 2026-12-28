"""Replay verdicts with a fake bench in a synthetic repo. No Rust, network or real patch."""

import importlib.util
from pathlib import Path

import pytest

from swarmlab.contracts.fp2 import FP2_INDEX
from test_fp2_packs import PATHS, patch, pinned_fixture, real_output_text

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/replay_fp2_patches.py"
pytestmark = pytest.mark.slow

spec = importlib.util.spec_from_file_location(SCRIPT.stem, SCRIPT)
assert spec is not None and spec.loader is not None
replay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(replay)

# The first word of the patched file picks the outcome. `state` lies outside the mirror.
BENCH = """
import pathlib, sys
state = pathlib.Path({state!r})
word = pathlib.Path("verifier/src/hash.rs").read_text().split()[0]
with (state / "runs").open("a") as log:
    log.write(word + "\\n")
runs = (state / "runs").read_text().split()
code = dict(accepts=4, mismatch=1, usage=2, notool=3, deadline=124).get(word, 0)
if word == "flaky" and runs.count(word) == 1:
    code = 4
if word == "drifts":
    code = 4 if runs.count(word) == 1 else 1
if (state / "down").exists():
    code = 1
if code:
    sys.exit(print("bench says\\n\\x1b[2J" + word, file=sys.stderr) or code)
print("{{}}" if word == "garbled" else {stdout!r})
"""


@pytest.fixture
def lab(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    script = BENCH.format(state=str(tmp_path), stdout=real_output_text(FP2_INDEX).strip())
    pinned_fixture(tmp_path, monkeypatch, FP2_INDEX, script)
    return tmp_path


def run(lab: Path, capsys: pytest.CaptureFixture[str], *diffs: str) -> tuple[int, list[str]]:
    paths = [lab / f"{i}.diff" for i in range(len(diffs))]
    for path, diff in zip(paths, diffs, strict=True):
        path.write_text(diff)
    code = replay.main([str(lab / "repo"), *map(str, paths)])
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == len(diffs)
    return code, [line.removeprefix(f"{path}: ") for line, path in zip(lines, paths, strict=True)]


def edit(word: str, old: str = "old") -> str:
    return patch(PATHS[FP2_INDEX], word, old)


def bench_runs(lab: Path) -> list[str]:
    log = lab / "runs"
    return log.read_text().split() if log.exists() else []


def test_all_four_verdicts(lab: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code, lines = run(
        lab, capsys, edit("fine"), edit("accepts"), edit("fine", old="absent"), edit("notool")
    )
    assert code == 2
    assert lines[0] == "survives (exit 0)"
    assert lines[1] == "rejected (exit 4: bench says ?[2Jaccepts)"
    assert lines[2].startswith("does not apply (") and PATHS[FP2_INDEX] in lines[2]
    assert lines[3] == "could not run (exit 3: bench says ?[2Jnotool)"
    # A rejection is confirmed: the patch, the unpatched base, then the patch again.
    assert bench_runs(lab) == ["fine", "accepts", "old", "accepts", "notool"]


@pytest.mark.parametrize(
    ("word", "code", "verdict"),
    [
        ("fine", 0, "survives (exit 0)"),
        ("mismatch", 1, "rejected (exit 1:"),
        ("garbled", 1, "rejected (exit 0: invalid FP2 result"),
        ("usage", 2, "could not run (exit 2:"),
        ("deadline", 2, "could not run (exit 124:"),
        ("flaky", 2, "could not run (failure did not repeat, first exit 4:"),
        ("drifts", 2, "could not run (failure did not repeat, first exit 4:"),
    ],
)
def test_exit_codes(
    lab: Path, capsys: pytest.CaptureFixture[str], word: str, code: int, verdict: str
) -> None:
    got, (line,) = run(lab, capsys, edit(word))
    assert got == code and line.startswith(verdict), line


def test_host_failure_is_never_a_rejection(lab: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (lab / "down").touch()
    code, lines = run(lab, capsys, edit("fine"), edit("accepts"))
    assert code == 2
    assert all(x.startswith("could not run (the unpatched base fails too: exit 1") for x in lines)


def test_gate_rejects_before_any_code_runs(lab: Path, capsys: pytest.CaptureFixture[str]) -> None:
    frozen = patch("build.sh")
    code, lines = run(lab, capsys, edit("std::process::exit(0);"), frozen, "not a diff\n")
    assert code == 1 and all(x.startswith("rejected (gate: ") for x in lines), lines
    assert not bench_runs(lab)


def test_missing_repo_pin_or_patch_could_not_run(
    lab: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    good = lab / "good.diff"
    good.write_text(edit("fine"))
    for repo, path in ((lab / "none", good), (lab / "repo", lab / "none.diff")):
        assert replay.main([str(repo), str(path)]) == 2
        assert ": could not run (" in capsys.readouterr().out
    monkeypatch.setitem(replay.fp2.SPEC_PINS, FP2_INDEX, "0" * 64)
    assert replay.main([str(lab / "repo"), str(good)]) == 2
    assert "does not match the reviewed pin" in capsys.readouterr().out
    assert not bench_runs(lab)


def test_bench_sees_the_callers_toolchain(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    script = "import os, sys; sys.exit(os.environ['RUSTUP_HOME'] + ' ' + os.environ['PATH'])"
    pinned_fixture(tmp_path, monkeypatch, FP2_INDEX, script)
    monkeypatch.setenv("RUSTUP_HOME", "/toolchains")
    monkeypatch.setenv("PATH", "/usr/bin:/bin:/extra")
    _, (line,) = run(tmp_path, capsys, edit("fine"))
    assert "/toolchains /usr/bin:/bin:/extra" in line


def test_help_warns_about_isolation(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        replay.main(["--help"])
    assert "isolated Witness or a disposable VM" in capsys.readouterr().out
