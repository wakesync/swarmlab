"""Explicit bounds and fail-closed guards of the eval, corpus, differential and pack adapters."""

from __future__ import annotations

import io
import json
import math
import os
import selectors
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from difflib import unified_diff
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.request import Request

import pytest
from pydantic import ValidationError

from swarmlab.adapters import cpu_perf_regression as cpu
from swarmlab.adapters import eval_client as client
from swarmlab.adapters import oss_ticket_pack as oss
from swarmlab.adapters import real_corpora as corpora
from swarmlab.adapters._eval_expression import MAX_ASSERTIONS, run_assertions
from swarmlab.adapters.differential import (
    MAX_CASES,
    MAX_OUTPUT_BYTES,
    MAX_REPLICATES,
    MAX_SHRINK_EVALS,
    MAX_STDIN_BYTES,
    DifferentialCase,
    DifferentialOracle,
)
from swarmlab.adapters.eval_client import (
    EvalClientError,
    EvalEndpointConfig,
    call_chat_completion,
    strict_json_loads,
)
from swarmlab.adapters.eval_scorecard import EvalScorecard, build_eval_scorecard
from swarmlab.adapters.eval_suite import (
    CohortEvalResult,
    EvalSuite,
    EvalTask,
    EvalTaskOutcome,
    PairedABEvalResult,
    PairedABRunConfig,
    build_builtin_eval_suite,
)

HINTS = (
    "method Abs(x: int) returns (y: int)\n  ensures y >= 0\n{\n  y := if x < 0 then -x else x;\n}\n"
)
PACKS = pytest.mark.parametrize("pack", [oss, cpu], ids=["oss", "cpu"])
WIRE = (
    b'{"choices":[{"finish_reason":"stop","message":{"content":"42"}}],'
    b'"usage":{"prompt_tokens":5,"completion_tokens":1,"total_tokens":6,"cost":0.1}}'
)


def _open_fds() -> int:
    return len(os.listdir("/dev/fd"))


def _variants(*items: dict[str, Any]) -> tuple[dict[str, Any], ...]:
    return items


def _row(**extra: object) -> str:
    return json.dumps({"id": "one", "hints_removed": HINTS, **extra})


# ---------------------------------------------------------------------------
# eval_client
# ---------------------------------------------------------------------------


@pytest.fixture
def server() -> Iterator[str]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            pass

        def do_POST(self) -> None:
            self.send_response(200)
            if self.path == "/declared":
                self.send_header("Content-Length", str(1 << 40))
            elif self.path == "/truncated":
                self.send_header("Content-Length", "60")
            elif self.path == "/ok":
                self.send_header("Content-Length", "64")
            self.end_headers()
            sizes = {"/declared": 0, "/truncated": 10, "/ok": 64, "/close": 64}
            self.wfile.write(b"x" * sizes.get(self.path, 4096))

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as httpd:
        thread = threading.Thread(target=httpd.serve_forever)
        thread.start()
        try:
            yield f"http://127.0.0.1:{httpd.server_port}"
        finally:
            httpd.shutdown()
            thread.join()


@pytest.mark.parametrize(
    ("path", "reason"),
    [("/declared", "oversize"), ("/undeclared", "oversize"), ("/truncated", "truncated")],
)
def test_http_response_over_cap_or_truncated_is_refused(
    server: str, path: str, reason: str
) -> None:
    with pytest.raises(ValueError, match=reason):
        client._exchange(Request(server + path, data=b"{}"), 5, 64, True)


@pytest.mark.parametrize("path", ["/ok", "/close"])
def test_http_response_at_cap_is_returned(server: str, path: str) -> None:
    body = client._exchange(Request(server + path, data=b"{}"), 5, 64, True)
    assert body == b"x" * 64


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        ('{"a": NaN}', "non-finite"),
        ('{"a": Infinity}', "non-finite"),
        ('{"a": -Infinity}', "non-finite"),
        ('{"a": 1e999}', "non-finite"),
        ('{"a": 1, "a": 2}', "duplicate"),
        ("[" * 200_000, "nesting|Expecting"),
        ('"' + "x" * 300_000 + '"', "oversize"),
        ('{"a": ', "Expecting"),
    ],
)
def test_strict_json_refusals(text: str, reason: str) -> None:
    with pytest.raises(ValueError, match=reason):
        strict_json_loads(text, max_bytes=250_000)


def test_strict_json_counts_bytes_not_characters() -> None:
    assert strict_json_loads('"é"', max_bytes=4) == "é"
    with pytest.raises(ValueError, match="oversize"):
        strict_json_loads('"é"', max_bytes=3)
    with pytest.raises(ValueError):
        strict_json_loads(b'"\xff"', max_bytes=100)


def _complete(cfg: EvalEndpointConfig, body: bytes | None = WIRE, **changes: Any) -> int:
    def transport(_req: Request, _timeout: float, _limit: int) -> bytes:
        if body is None:
            pytest.fail("invalid request was dispatched")
        return body

    args: dict[str, Any] = {"prompt": "?", "system_prompt": "", "max_tokens": 8, "seed": 1}
    return call_chat_completion(cfg, transport=transport, **{**args, **changes}).total_tokens


@pytest.mark.parametrize(
    "changes",
    [
        {"max_tokens": True},
        {"max_tokens": 0},
        {"max_tokens": client.MAX_COMPLETION_TOKENS + 1},
        {"seed": True},
        {"seed": 1 << 63},
        {"timeout_s": True},
        {"temperature": True},
        {"prompt": "x" * client.MAX_REQUEST_BYTES},
    ],
    ids=lambda changes: "-".join(changes),
)
def test_completion_arguments_are_bounded_before_dispatch(changes: dict[str, Any]) -> None:
    cfg = EvalEndpointConfig(base_url="https://example.com", model="m")
    assert _complete(cfg) == 6
    with pytest.raises(EvalClientError):
        _complete(cfg, None, **changes)


@pytest.mark.parametrize("limit", [True, 0, client.MAX_RESPONSE_BYTES + 1])
def test_response_bound_survives_model_copy(limit: int) -> None:
    cfg = EvalEndpointConfig(base_url="https://example.com", model="m")
    with pytest.raises(EvalClientError):
        _complete(cfg.model_copy(update={"max_response_bytes": limit}), None)


def test_usage_counts_are_bounded() -> None:
    cfg = EvalEndpointConfig(base_url="https://example.com", model="m")
    huge = str(1 << 60).encode()
    body = WIRE.replace(b'"prompt_tokens":5', b'"prompt_tokens":' + huge)
    body = body.replace(b'"total_tokens":6', b'"total_tokens":' + str((1 << 60) + 1).encode())
    with pytest.raises(EvalClientError):
        _complete(cfg, body)


def test_endpoint_config_bounds_and_strict_loader() -> None:
    for changes in _variants(
        {"model": "m" * 257},
        {"api_key": "k" * 16385},
        {"base_url": "https://example.com/" + "a" * 2048},
        {"max_response_bytes": True},
    ):
        with pytest.raises(ValidationError):
            EvalEndpointConfig.model_validate(
                {"base_url": "https://example.com", "model": "m", **changes}
            )
    text = '{"base_url": "https://example.com", "model": "a", "model": "b"}'
    with pytest.raises(ValueError, match="duplicate"):
        EvalEndpointConfig.model_validate_json(text)


# ---------------------------------------------------------------------------
# eval_suite and eval_scorecard
# ---------------------------------------------------------------------------


def _outcome(**changes: Any) -> EvalTaskOutcome:
    fields: dict[str, Any] = {
        "task_id": "t",
        "category": "c",
        "seed": 1,
        "cohort_id": "primary",
        "model_id": "m",
        "passed": True,
        "latency_ms": 1.0,
    }
    return EvalTaskOutcome(**{**fields, **changes})


def _run(outcome: EvalTaskOutcome) -> PairedABEvalResult:
    group = CohortEvalResult(cohort_id="primary", model_id="m", outcomes=(_outcome(),))
    return PairedABEvalResult(
        suite_id="s",
        suite_sha256="a" * 64,
        base_seed=1,
        primary=group.model_copy(update={"outcomes": (outcome,)}),
    )


def test_suite_loader_refuses_ambiguous_or_oversize_json(monkeypatch: pytest.MonkeyPatch) -> None:
    suite = build_builtin_eval_suite()
    text = suite.model_dump_json()
    assert EvalSuite.model_validate_json(text) == suite
    with pytest.raises(ValueError, match="duplicate"):
        EvalSuite.model_validate_json(text[:-1] + ',"suite_id":"builtin-v1"}')
    with pytest.raises(ValueError):
        EvalSuite.model_validate_json(text[:-1])
    monkeypatch.setattr(client, "MAX_RECORD_JSON_BYTES", len(text) - 1)
    with pytest.raises(ValueError, match="oversize"):
        EvalSuite.model_validate_json(text)


def test_task_and_run_config_bounds() -> None:
    task: dict[str, Any] = {"category": "c", "prompt": "?", "verifier_kind": "regex_match"}
    assert EvalTask(**task, expected="a" * 4096)
    for bad in _variants(
        {**task, "expected": "a" * 4097},
        {**task, "expected": "a", "category": "c" * 257},
        {**task, "expected": "a", "prompt": "p" * (1024 * 1024 + 1)},
        {
            **task,
            "verifier_kind": "ast_expression",
            "assertions": ("assert f(1) == 1",) * (MAX_ASSERTIONS + 1),
        },
        {**task, "verifier_kind": "json_schema", "expected": '{"const": NaN}'},
    ):
        with pytest.raises(ValidationError):
            EvalTask(**bad)
    config: dict[str, Any] = {
        "suite": build_builtin_eval_suite(),
        "primary": EvalEndpointConfig(base_url="https://example.com", model="m"),
    }
    assert PairedABRunConfig(**config)
    for changes in _variants(
        {"max_tokens": client.MAX_COMPLETION_TOKENS + 1},
        {"max_tokens": True},
        {"max_workers": True},
        {"max_workers": 129},
    ):
        with pytest.raises(ValidationError):
            PairedABRunConfig(**config, **changes)


@pytest.mark.parametrize(
    "changes",
    [
        {"refused": True},
        {"anti_vacuity_failed": True},
        {"error_kind": "exchange"},
        {"latency_ms": math.nan},
        {"latency_ms": -1.0},
        {"prompt_tokens": -1},
        {"prompt_tokens": True},
    ],
    ids=str,
)
def test_invalid_outcomes_never_reach_a_scorecard(changes: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        _outcome(**changes)
    # model_copy skips validation, so the scorecard has to check again.
    forged = _run(_outcome().model_copy(update=changes))
    with pytest.raises(ValidationError):
        build_eval_scorecard(forged)


def test_scorecard_loader_is_strict() -> None:
    card = build_eval_scorecard(_run(_outcome()))
    text = card.model_dump_json()
    assert EvalScorecard.model_validate_json(text) == card
    with pytest.raises(ValueError, match="duplicate"):
        EvalScorecard.model_validate_json(
            text.replace('"pass_rate":1.0', '"pass_rate":0.0,"pass_rate":1.0')
        )
    for old, new in (
        ('"pass_rate":1.0', '"pass_rate":NaN'),
        ('"pass_rate":1.0', '"pass_rate":1e999'),
        ('"pass_rate":1.0', '"pass_rate":1.5'),
        ('"task_count":1', '"task_count":true'),
        ('"task_count":1', '"task_count":0'),
    ):
        assert old in text
        with pytest.raises(ValueError):
            EvalScorecard.model_validate_json(text.replace(old, new))
    with pytest.raises(ValueError):
        build_eval_scorecard(_run(_outcome()), replay_url="https://example.com/" + "a" * 2048)


# ---------------------------------------------------------------------------
# _eval_expression
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "value", "accepted"),
    [
        ("-" * 28 + "x", 1, True),
        ("-" * 30 + "x", 1, False),  # 63 nodes, 33 levels
        ("+".join("x" * 16), 16, True),
        ("+".join("x" * 17), 17, False),  # 67 nodes, 19 levels
        ("x" + " " * 511, 1, True),
        ("x" + " " * 512, 1, False),
    ],
    ids=["depth-ok", "depth", "nodes-ok", "nodes", "size-ok", "size"],
)
def test_expression_caps(text: str, value: int, accepted: bool) -> None:
    # The value is right in every case, so only a cap can refuse it.
    assert run_assertions(text, (f"assert f(1) == {value}",)) is accepted


def test_expression_refuses_bool_and_too_many_assertions() -> None:
    check = ("assert f(1) == 1",)
    assert run_assertions("x", check * MAX_ASSERTIONS)
    assert not run_assertions("x", check * (MAX_ASSERTIONS + 1))
    assert not run_assertions("True", check)


# ---------------------------------------------------------------------------
# differential
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "changes",
    [
        {"timeout": 0},
        {"timeout": math.nan},
        {"timeout": math.inf},
        {"timeout": True},
        {"timeout": 3601},
        {"output_limit": True},
        {"output_limit": 0},
        {"output_limit": MAX_OUTPUT_BYTES + 1},
        {"replicates": True},
        {"replicates": MAX_REPLICATES + 1},
        {"spread_limit": True},
        {"max_shrink_evals": True},
        {"max_shrink_evals": MAX_SHRINK_EVALS + 1},
        {"max_shrink_wall_s": math.nan},
        {"max_shrink_wall_s": True},
        {"reference": ()},
        {"candidate": ()},
    ],
    ids=str,
)
def test_differential_configuration_bounds(changes: dict[str, Any]) -> None:
    fields: dict[str, Any] = {"reference": ("/bin/true",), "candidate": ("/bin/true",)}
    with pytest.raises(ValueError):
        DifferentialOracle(**{**fields, **changes})


def test_differential_corpus_bounds() -> None:
    with pytest.raises(ValueError, match="oversize"):
        DifferentialCase("big", bytes(MAX_STDIN_BYTES + 1))
    with pytest.raises(ValueError, match="exit code"):
        DifferentialCase("bool", expected_exit_code=False)
    oracle = DifferentialOracle(("/bin/true",), ("/bin/true",))
    case = DifferentialCase("one", expected_exit_code=0)
    assert oracle.run([case]).passed
    for cases in ([], [case] * (MAX_CASES + 1)):
        with pytest.raises(ValueError, match="corpus"):
            oracle.run(cases)


# ---------------------------------------------------------------------------
# real_corpora
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("bad", "reason"),
    [
        (_row(score=1)[:-1] + ', "score": 2}', "duplicate"),
        (_row(score=math.nan), "non-finite"),
        (_row(score=math.inf), "non-finite"),
        (_row()[:-1] + ', "score": 1e999}', "non-finite"),
        (_row()[: len(_row()) // 2], "invalid JSON"),
        ("[1]", "not an object"),
    ],
    ids=["duplicate", "nan", "infinity", "overflow", "truncated", "not-object"],
)
def test_corrupt_rows_are_never_skipped(tmp_path: Path, bad: str, reason: str) -> None:
    good = json.dumps({"id": "good", "hints_removed": HINTS})
    path = tmp_path / "rows.jsonl"
    path.write_text(good + "\n")
    assert len(corpora.load_dafnybench_jsonl(path)) == 1
    path.write_text(good + "\n" + bad)
    with pytest.raises(corpora.RealCorpusError, match=reason):
        corpora.load_dafnybench_jsonl(path)
    array = tmp_path / "rows.json"
    array.write_text(f"[{good}, {bad}]")
    with pytest.raises(corpora.RealCorpusError):
        corpora.load_dafnybench_jsonl(array)


def test_dataset_must_be_a_bounded_regular_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "rows.jsonl"
    path.write_text(_row())
    link = tmp_path / "link.jsonl"
    link.symlink_to(path)
    fifo = tmp_path / "fifo"
    os.mkfifo(fifo)
    before = _open_fds()
    for target in (tmp_path, link, fifo):
        with pytest.raises(corpora.RealCorpusError, match="regular file"):
            next(corpora._iter_json_rows(target))
    monkeypatch.setattr(corpora, "_MAX_DATASET_BYTES", 64)
    with pytest.raises(corpora.RealCorpusError, match="exceeds 64 bytes"):
        corpora.load_dafnybench_jsonl(path)
    assert _open_fds() == before
    # A file that grows after fstat meets the same cap while streaming.
    with pytest.raises(corpora.RealCorpusError, match="exceeds 64 bytes"):
        list(corpora._iter_jsonl(io.BytesIO(b" " * 65), b"", "grown"))


def test_early_stop_closes_every_descriptor(tmp_path: Path) -> None:
    rows = tmp_path / "rows.jsonl"
    rows.write_text("\n".join(_row(id=str(i)) for i in range(3)))
    data = tmp_path / "data"
    for folder in ("hints_removed", "ground_truth"):
        (data / folder).mkdir(parents=True)
        for name in ("A.dfy", "B.dfy"):
            (data / folder / name).write_text(HINTS)
    before = _open_fds()
    for source in (rows, data):
        assert len(corpora.load_dafnybench_jsonl(source, limit=1)) == 1
        assert _open_fds() == before


def test_dataset_directory_scan_is_bounded_and_visible(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "A.dfy").write_text(HINTS)
    (tmp_path / "bad name.dfy").write_text(HINTS)
    with pytest.warns(UserWarning, match="Skipped 1 Dafny file"):
        assert len(corpora.load_dafnybench_jsonl(tmp_path)) == 1
    (tmp_path / "bad name.dfy").unlink()
    # Entries of every kind count, not only Dafny files.
    monkeypatch.setattr(corpora, "_MAX_DIRECTORY_FILES", 3)
    for index in range(3):
        (tmp_path / f"{index}.txt").touch()
    with pytest.raises(corpora.RealCorpusError, match="too many files"):
        corpora.load_dafnybench_jsonl(tmp_path)


def test_dataset_sources_must_be_valid_and_bounded(tmp_path: Path) -> None:
    (tmp_path / "A.dfy").write_bytes(HINTS.encode() + b"// \xff\n")
    with pytest.raises(corpora.RealCorpusError, match="UTF-8"):
        corpora.load_dafnybench_jsonl(tmp_path)
    path = tmp_path / "rows.jsonl"
    path.write_text(_row(ground_truth="x" * (1024 * 1024 + 1)))
    with pytest.raises(corpora.RealCorpusError, match="exceeds"):
        corpora.load_dafnybench_jsonl(path)
    path.write_text(_row(ground_truth="\ud800"))
    with pytest.raises(corpora.RealCorpusError, match="Unicode"):
        corpora.load_dafnybench_jsonl(path)


@pytest.mark.parametrize("value", [True, 0, 1.0])
def test_corpus_counts_must_be_integers(tmp_path: Path, value: Any) -> None:
    path = tmp_path / "rows.jsonl"
    path.write_text(_row())
    for name in ("limit", "timeout_seconds"):
        with pytest.raises(corpora.RealCorpusError, match=name):
            corpora.load_dafnybench_jsonl(path, **{name: value})


def test_git_task_numbers_and_git_output_are_bounded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "rows.jsonl"
    path.write_text(_row())
    entry = corpora.load_dafnybench_jsonl(path)[0]
    repo = tmp_path / "repo"
    pinned = corpora.materialize_dafnybench_repo(entry, repo)
    with pytest.raises(corpora.RealCorpusError, match="empty directory"):
        corpora.materialize_dafnybench_repo(entry, repo)
    fields: dict[str, Any] = {
        "problem_id": "p",
        "repo": repo,
        "base_sha": None,
        "verify_command": "true",
        "allowed_paths": ["src/"],
    }
    assert corpora.load_git_repo_task(**fields).base_sha == pinned.problem.base_sha
    for changes in _variants(
        {"baseline_metric": math.nan},
        {"baseline_metric": math.inf},
        {"baseline_metric": True},
        {"baseline_metric": "1.0"},
        {"baseline_metric": [1.0]},
        {"baseline_metric": 1j},
        {"baseline_metric": 10**400},
        {"timeout_seconds": True},
    ):
        with pytest.raises(corpora.RealCorpusError, match=next(iter(changes))):
            corpora.load_git_repo_task(**fields, **changes)
    missing: dict[str, Any] = {**fields, "base_sha": "missing"}
    with pytest.raises(corpora.RealCorpusError, match="git rev-parse failed"):
        corpora.load_git_repo_task(**missing)
    monkeypatch.setattr(corpora, "_MAX_GIT_OUTPUT_BYTES", 8)
    with pytest.raises(corpora.RealCorpusError, match="output_limit"):
        corpora.load_git_repo_task(**fields)


# ---------------------------------------------------------------------------
# oss_ticket_pack and cpu_perf_regression
# ---------------------------------------------------------------------------


@PACKS
def test_pack_reader_refuses_links_special_and_oversize_files(pack: Any, tmp_path: Path) -> None:
    path = tmp_path / "file"
    path.write_bytes(b"x" * 64)
    link = tmp_path / "link"
    link.symlink_to(path)
    fifo = tmp_path / "fifo"
    os.mkfifo(fifo)
    before = _open_fds()
    assert pack._read_regular(path, 64) == b"x" * 64
    with pytest.raises(ValueError, match="oversize"):
        pack._read_regular(path, 63)
    with pytest.raises(OSError):
        pack._read_regular(link)
    for target in (tmp_path, fifo):
        with pytest.raises(ValueError, match="regular file"):
            pack._read_regular(target)
    assert _open_fds() == before


@PACKS
@pytest.mark.parametrize("text", ['{"a":1,"a":2}', "[NaN]", "[-Infinity]", "[1e999]", "[1"])
def test_pack_json_is_strict(pack: Any, text: str) -> None:
    assert pack._strict_json(b'{"a": [1.5]}') == {"a": [1.5]}
    with pytest.raises(ValueError):
        pack._strict_json(text)


@PACKS
def test_child_output_time_and_status_are_bounded(pack: Any) -> None:
    def run(code: str, data: bytes = b"", timeout: float = 10, limit: int = 1 << 20) -> bytes:
        return pack._run_bounded([sys.executable, "-c", code], data, timeout, limit)

    before = _open_fds()
    data = bytes(1 << 20)
    # More than one pipe buffer in both directions at once.
    assert run("import sys; sys.stdout.buffer.write(sys.stdin.buffer.read())", data) == data
    assert run("pass", data) == b""
    with pytest.raises(pack._OutputLimit):
        run("while True: print('x' * 4096)", limit=10_000)
    start = time.monotonic()
    for hang in ("import time; time.sleep(60)", "import os, time; os.close(1); time.sleep(60)"):
        with pytest.raises(subprocess.TimeoutExpired):
            run(hang, timeout=0.5)
    assert time.monotonic() - start < 10
    with pytest.raises(subprocess.CalledProcessError):
        run("raise SystemExit(3)")
    assert _open_fds() == before


@PACKS
def test_child_descendants_do_not_survive(pack: Any) -> None:
    code = (
        "import subprocess, sys\n"
        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'],"
        " stdout=subprocess.DEVNULL)\n"
        "print(child.pid)\n"
    )
    pid = int(pack._run_bounded([sys.executable, "-c", code], b"", 10, 100))
    deadline = time.monotonic() + 5
    while True:
        try:
            state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
        except (FileNotFoundError, ProcessLookupError):
            break
        if state == "Z":
            break
        assert time.monotonic() < deadline, "the descendant is still running"
        time.sleep(0.05)


def _record_children(monkeypatch: pytest.MonkeyPatch) -> list[subprocess.Popen[Any]]:
    children: list[subprocess.Popen[Any]] = []
    spawn = subprocess.Popen

    def recording(*args: Any, **kwargs: Any) -> subprocess.Popen[Any]:
        children.append(spawn(*args, **kwargs))
        return children[-1]

    monkeypatch.setattr(subprocess, "Popen", recording)
    return children


@PACKS
def test_selector_failure_leaves_no_child(pack: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    class BrokenRegister(selectors.DefaultSelector):
        def register(self, *_args: Any, **_kwargs: Any) -> Any:
            raise OSError("cannot register")

    def no_selector() -> None:
        raise OSError("no selector left")

    children = _record_children(monkeypatch)
    command = [sys.executable, "-c", "import time; time.sleep(60)"]
    before = _open_fds()
    start = time.monotonic()
    monkeypatch.setattr(selectors, "DefaultSelector", no_selector)
    with pytest.raises(OSError, match="no selector left"):
        pack._run_bounded(command, b"", 30, 100)
    assert not children
    # A failure right after the spawn kills and reaps the child at once.
    monkeypatch.setattr(selectors, "DefaultSelector", BrokenRegister)
    with pytest.raises(OSError, match="cannot register"):
        pack._run_bounded(command, b"", 30, 100)
    assert [child.returncode for child in children] == [-signal.SIGKILL]
    assert time.monotonic() - start < 10
    assert _open_fds() == before


def _record_unreaped_kills(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Fail with ChildProcessError if a group is signalled after its leader was reaped."""
    killed: list[int] = []
    kill = os.killpg

    def checked(pgid: int, sig: int) -> None:
        os.waitid(os.P_PID, pgid, os.WEXITED | os.WNOWAIT | os.WNOHANG)
        killed.append(pgid)
        kill(pgid, sig)

    monkeypatch.setattr(os, "killpg", checked)
    return killed


@PACKS
def test_group_is_killed_before_its_leader_is_reaped(
    pack: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    killed = _record_unreaped_kills(monkeypatch)
    assert pack._run_bounded([sys.executable, "-c", "print(1)"], b"", 10, 100) == b"1\n"
    with pytest.raises(subprocess.TimeoutExpired):
        pack._run_bounded([sys.executable, "-c", "import time; time.sleep(60)"], b"", 0.5, 100)
    assert len(killed) == 2


def test_ticket_case_kills_the_group_before_reaping(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    killed = _record_unreaped_kills(monkeypatch)
    base = (oss.PACK / "query/query.py.txt").read_text()
    case = json.loads((oss.PACK / "query/cases.json").read_text())["public"][0]
    # Printed output is discarded without a cap, and never decides the result.
    noisy = base + "\nprint('x' * 3_000_000)\n"
    for source, accepted in ((base, True), (noisy, True), ("def group(", False)):
        (tmp_path / "query.py").write_text(source)
        assert oss._matches(tmp_path, "query", case) is accepted
    assert len(killed) == 3


@PACKS
def test_spurious_readiness_is_retried(pack: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    refused: list[str] = []
    real = {"read": os.read, "write": os.write}

    def flaky(name: str) -> Any:
        def call(fd: int, arg: Any) -> Any:
            # Only the parent's pipe ends are non-blocking. Popen's own error pipe is not.
            if refused.count(name) < 2 and not os.get_blocking(fd):
                refused.append(name)
                raise BlockingIOError
            return real[name](fd, arg)

        return call

    for name in real:
        monkeypatch.setattr(os, name, flaky(name))
    code = "import sys; sys.stdout.buffer.write(sys.stdin.buffer.read())"
    data = b"x" * 200_000
    assert pack._run_bounded([sys.executable, "-c", code], data, 10, len(data)) == data
    assert sorted(refused) == ["read", "read", "write", "write"]


def _at_byte_limit(char: str) -> str:
    count, rest = divmod(1024 * 1024, len(char.encode()))
    text = char * count + "x" * rest
    assert len(text) < len(text.encode()) == 1024 * 1024
    return text


MULTIBYTE = pytest.mark.parametrize("char", ["é", "漢", "😀"], ids=["2", "3", "4"])


@MULTIBYTE
def test_ticket_submission_limit_counts_utf8_bytes(
    monkeypatch: pytest.MonkeyPatch, char: str
) -> None:
    def reached(_ticket: str) -> None:
        raise OSError("reached the pack")

    monkeypatch.setattr(oss, "_load", reached)
    text = _at_byte_limit(char)
    for verify in (oss.verify_ticket_patch, oss.verify_visible_cases):
        assert "reached the pack" in (verify("query", text).infra_error or "")
        for bad in (text + "x", char * (1024 * 1024), "\ud800"):
            result = verify("query", bad)
            assert not result and result.infra_error is None


@MULTIBYTE
def test_cpu_submission_limit_counts_utf8_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, char: str
) -> None:
    root = cpu.materialize_task("rolling", tmp_path)
    dispatched: list[str] = []

    def bench(_root: Path, source: str, _reps: int) -> cpu.Result:
        dispatched.append(source)
        return cpu.Result(verdict="pass")

    monkeypatch.setattr(cpu, "_bench", bench)
    text = _at_byte_limit(char)
    assert cpu.verify_candidate(root, text).verdict == "pass"
    for bad in (text + "x", char * (1024 * 1024), "\ud800"):
        result = cpu.verify_candidate(root, bad)
        assert result.verdict == "fail" and result.error and result.infra_error is None
    assert dispatched == [text]


def _query_patch(new: str) -> str:
    base = (oss.PACK / "query/query.py.txt").read_text()
    changed = base.replace("parse_qs(raw)", new)
    return "".join(
        unified_diff(base.splitlines(True), changed.splitlines(True), "a/query.py", "b/query.py")
    )


def test_ticket_submission_and_blob_are_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    good = "parse_qs(raw, keep_blank_values=True)"
    assert oss.verify_ticket_patch("query", _query_patch(good))
    big = "x" * (1024 * 1024 + 1)
    for result in (
        oss.verify_ticket_patch("query", big),
        oss.verify_visible_cases("query", big),
    ):
        assert not result and result.infra_error is None
    # The candidate blob is larger than what git may return. That is not an outage.
    monkeypatch.setattr(oss, "_MAX_GIT_OUTPUT_BYTES", 2000)
    result = oss.verify_ticket_patch("query", _query_patch(good + "  # " + "x" * 4000))
    assert not result and result.infra_error is None


def test_cpu_task_directory_and_submission_are_bounded(tmp_path: Path) -> None:
    root = cpu.materialize_task("rolling", tmp_path / "task")
    base = (root / "target.py").read_text()
    result = cpu.verify_candidate(root, "x" * (1024 * 1024 + 1))
    assert result.verdict == "fail" and result.error and result.infra_error is None
    with pytest.raises(ValueError, match="empty destination"):
        cpu.materialize_task("rolling", root)
    public = root / "test_public.py"
    original = public.read_bytes()
    public.write_bytes(original + b"\n")
    assert cpu.verify_candidate(root, base).verdict == "fail"
    public.unlink()
    assert not cpu._has_only_task_files(root)
    outside = tmp_path / "outside.py"
    outside.write_bytes(original)
    public.symlink_to(outside)
    assert not cpu._has_only_task_files(root)
    public.unlink()
    public.write_bytes(original)
    assert cpu._has_only_task_files(root)
    (root / "extra").touch()
    assert not cpu._has_only_task_files(root)


@pytest.mark.parametrize("value", ["NaN", "1e999", '1.0, "speedup": 2.0'])
def test_cpu_report_with_ambiguous_numbers_is_no_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    root = cpu.materialize_task("rolling", tmp_path)
    report = (
        '{"verdict": "pass", "public_passed": true, "hidden_passed": true, "improved": true,'
        f' "abba_ns": [[200000, 1, 1, 200000]], "error": "", "speedup": {value}}}'
    )

    def worker(*_args: object) -> str:
        return report

    monkeypatch.setattr(cpu, "_run_worker", worker)
    result = cpu.verify_candidate(root, "pass", reps=1)
    assert result.verdict == "fail" and not result.improved and result.infra_error
