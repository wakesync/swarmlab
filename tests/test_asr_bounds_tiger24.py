"""Input bounds and fail-closed behavior of the ASR pack and its standalone export.

Git tests use recorded answers or local fake executables.
"""

import os
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import pytest

from swarmlab.adapters import asr_standalone as standalone
from swarmlab.adapters import asr_turn_taking_pack as pack
from swarmlab.contracts import ProblemSpec
from swarmlab.sandbox.patch_guard import OVERSIZED_PATCH

SHA = "a" * 40


def _spec(**changes: Any) -> ProblemSpec:
    return pack.build_asr_turn_taking_problem(include_baseline_metric=False, **changes)


def _standalone_spec() -> ProblemSpec:
    return standalone.build_problem(
        task_id=pack.DEFAULT_TASK_ID,
        base_sha=SHA,
        repo_url="https://git.example.org/asr.git",
        replay_seeds=(31, 32),
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"base_sha": "a" * 39},
        {"base_sha": "A" * 40},
        {"base_sha": SHA + "\n"},
        {"base_sha": None},
        {"repo_url": ""},
        {"repo_url": "x" * (pack.MAX_REPO_URL_CHARS + 1)},
        {"repo_url": "/srv/a\0b"},
        {"repo_url": "/srv/\ud800"},
        {"repo_url": Path("/srv/asr.git")},
        {"timeout_seconds": True},
        {"timeout_seconds": "120"},
        {"timeout_seconds": 0},
        {"timeout_seconds": pack.MAX_TIMEOUT_SECONDS + 1},
        {"include_baseline_metric": 1},
        {"patch_paths": "target.py"},
        {"patch_paths": ()},
        {"patch_paths": ("target.py",) * (pack.MAX_PATCH_PATHS + 1)},
        {"patch_paths": ("",)},
        {"patch_paths": ("a\nb",)},
        {"patch_paths": (1,)},
        {"patch_paths": ("a" * (pack.MAX_PATH_CHARS + 1),)},
    ],
    ids=lambda changes: next(iter(changes)),
)
def test_problem_inputs_refused_before_baseline(
    changes: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    def unexpected(*_args: object, **_kwargs: object) -> float:
        raise AssertionError("baseline measured for refused input")

    monkeypatch.setattr(pack, "baseline_metric_for_task", unexpected)
    with pytest.raises(ValueError):
        pack.build_asr_turn_taking_problem(**changes)


def test_problem_input_limits_are_inclusive() -> None:
    spec = _spec(
        base_sha="b" * 64,
        repo_url="x" * pack.MAX_REPO_URL_CHARS,
        timeout_seconds=pack.MAX_TIMEOUT_SECONDS,
        patch_paths=["target.py"] * pack.MAX_PATCH_PATHS,
    )
    assert spec.verifier.timeout_seconds == pack.MAX_TIMEOUT_SECONDS
    assert len(spec.allowed_paths) == pack.MAX_PATCH_PATHS


@pytest.mark.parametrize("delay", [True, 0, -1, 65536, 20.0, "20 or True"])
def test_control_delay(delay: object) -> None:
    with pytest.raises(ValueError, match="delay_ms"):
        pack.control("streaming_vad", delay_ms=cast(int, delay))


def test_patch_bounds() -> None:
    spec = _spec()
    # The second text fits in characters but not in UTF-8 bytes.
    for text in ("x" * (pack.MAX_PATCH_BYTES + 1), "\u00e9" * (pack.MAX_PATCH_BYTES // 2 + 1)):
        result = pack.validate_candidate_patch(text, problem=spec)
        assert not result.ok and result.reason == OVERSIZED_PATCH
    for bad in (None, b"diff", "\ud800"):
        assert not pack.validate_candidate_patch(cast(str, bad), problem=spec).ok
    assert not pack.validate_candidate_patch("x", problem=cast(ProblemSpec, {})).ok


def test_read_pack_file(tmp_path: Path) -> None:
    file = tmp_path / "file"
    file.write_bytes(b"abc")
    assert pack.read_pack_file(file, 3) == b"abc"
    link, fifo = tmp_path / "link", tmp_path / "fifo"
    link.symlink_to(file)
    os.mkfifo(fifo)
    for path in (link, fifo, tmp_path, tmp_path / "missing"):
        with pytest.raises(pack.AsrTurnTakingPackError):
            pack.read_pack_file(path)
    for limit in (2, -1, True, pack.MAX_PACK_FILE_BYTES + 1):
        with pytest.raises(pack.AsrTurnTakingPackError):
            pack.read_pack_file(file, limit)


def test_directory_names(tmp_path: Path) -> None:
    for i in range(10):
        (tmp_path / str(i)).touch()
    assert len(pack.directory_names(tmp_path, 3)) == 4
    assert pack.directory_names(tmp_path, 10) == set(map(str, range(10)))
    with pytest.raises(pack.AsrTurnTakingPackError):
        pack.directory_names(tmp_path / "missing", 1)


@pytest.mark.parametrize("name", ["bench.py", "target.py"])
def test_export_sources_match_lock(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(pack.FILE_SHA256, name, "0" * 64)
    with pytest.raises(ValueError, match="differs from lock"):
        standalone.bench()


@pytest.mark.parametrize("sha", ["a" * 39, "A" * 40, "a" * 64, SHA + "\n", "--all", None])
def test_bad_sha_never_reaches_git(
    sha: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unexpected(*_args: object) -> bytes:
        raise AssertionError("git started")

    monkeypatch.setattr(standalone, "_git", unexpected)
    with pytest.raises(ValueError, match="full standalone commit SHA"):
        standalone.verify_standalone(tmp_path, sha)
    with pytest.raises(ValueError, match="full standalone commit SHA"):
        standalone.build_problem(
            task_id=pack.DEFAULT_TASK_ID,
            base_sha=sha,
            repo_url="/srv/asr.git",
            replay_seeds=pack.DEFAULT_REPLAY_SEEDS,
        )


def _fake_git(repo: Path, *, size: int, refs: int) -> Callable[..., bytes]:
    def git(_repo: Path, *args: str) -> bytes:
        match args:
            case ("rev-parse", "--is-bare-repository"):
                return b"false\n"
            case ("rev-parse", "--show-toplevel"):
                return os.fsencode(repo) + b"\n"
            case ("rev-parse", "--verify", "HEAD"):
                return SHA.encode() + b"\n"
            case ("cat-file", "-t", _):
                return b"commit\n"
            case ("cat-file", "-s", _):
                return b"%d\n" % size
            case ("cat-file", "commit", _):
                assert size <= standalone.MAX_COMMIT_BYTES
                return b"tree " + b"b" * 40 + b"\n\nmessage\n"
            case ("for-each-ref", count, _):
                assert count == f"--count={standalone.MAX_REFS + 1}"
                return (b"commit " + SHA.encode() + b"\n") * refs
            case _:
                raise AssertionError(args)

    return git


@pytest.mark.parametrize(
    "size,refs,message",
    [
        (standalone.MAX_COMMIT_BYTES + 1, 1, "commit is too large"),
        (100, standalone.MAX_REFS + 1, "too many refs"),
    ],
)
def test_repository_metadata_bounds(
    size: int, refs: int, message: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(standalone, "_git", _fake_git(tmp_path, size=size, refs=refs))
    with pytest.raises(ValueError, match=message):
        standalone.verify_standalone(tmp_path, SHA)


def test_git_output_and_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    git = tmp_path / "git"
    git.write_text("#!/bin/sh\nprintf 12345\n")
    git.chmod(0o700)
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setattr(standalone, "MAX_GIT_OUTPUT_BYTES", 5)
    assert standalone._git(tmp_path, "status") == b"12345"
    git.write_text("#!/bin/sh\nwhile :; do printf 123456; done\n")
    with pytest.raises(ValueError, match="output exceeds"):
        standalone._git(tmp_path, "status")
    monkeypatch.delenv("PATH")
    with pytest.raises(ValueError, match="PATH"):
        standalone._git(tmp_path, "status")


def test_git_memory_limit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    git = tmp_path / "git"
    git.write_text(
        f"#!{sys.executable} -I\nimport resource\nprint(resource.getrlimit(resource.RLIMIT_AS)[1])\n"
    )
    git.chmod(0o700)
    monkeypatch.setenv("PATH", str(tmp_path))
    assert int(standalone._git(tmp_path, "status")) == standalone.MAX_GIT_ADDRESS_BYTES


@pytest.mark.parametrize("script", ["(sleep 0.6; touch escaped) & exit 0", "exec 1>&-; sleep 5"])
def test_timeout_with_open_or_closed_pipe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, script: str
) -> None:
    monkeypatch.setattr(pack, "DEFAULT_TIMEOUT_SECONDS", 0.2)
    start = time.monotonic()
    with pytest.raises(ValueError, match="timed out"):
        standalone._bounded_output(
            ["/bin/sh", "-c", script], tmp_path, {"PATH": os.defpath}, 8, "test"
        )
    assert time.monotonic() - start < 2
    time.sleep(0.7)
    assert not (tmp_path / "escaped").exists()


def test_worktree_bounds(tmp_path: Path) -> None:
    (tmp_path / ".git").mkdir()
    file = tmp_path / "file"
    file.write_bytes(b"data")
    standalone._check_worktree(tmp_path, {"file": b"data"})
    file.write_bytes(b"atad")
    with pytest.raises(ValueError, match="checkout differs"):
        standalone._check_worktree(tmp_path, {"file": b"data"})
    for i in range(5):
        (tmp_path / f"extra{i}").touch()
    with pytest.raises(ValueError, match="unexpected or missing"):
        standalone._check_worktree(tmp_path, {"file": b"data"})


def test_hostile_command_shape() -> None:
    spec = _standalone_spec()
    assert "31 32" in standalone.hostile_command(spec)
    command = spec.verifier.command
    for bad in (
        command[:-1],
        (*command[:6], pack.load_task(command[6]).canonical_id, *command[7:]),
        (*command, "--allow-held-out"),
        (*command[:-1], "-1"),
        (*command[:-1], "\u0663"),
        (*command[:-1], command[-2]),
        (*command[:-1], str(2**63)),
        (*command[:6], "held_out_joint_turn_policy_0", *command[7:]),
        (*command[:6], "train_streaming_vad_0", *command[7:]),
    ):
        verifier = spec.verifier.model_copy(update={"command": bad})
        with pytest.raises(ValueError):
            standalone.hostile_command(spec.model_copy(update={"verifier": verifier}))
    with pytest.raises(ValueError, match="not a standalone"):
        standalone.hostile_command(_spec())
