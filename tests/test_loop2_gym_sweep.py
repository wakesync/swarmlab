"""Offline tests for the Loop 2 Gym sweep. The router is always a fake."""

import difflib
import http.client
import importlib.util
import json
import socket
import sys
import threading
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from swarmlab.adapters import cpu_perf_regression as cpu
from swarmlab.adapters import oss_ticket_pack as oss
from swarmlab.harness._secret_guard import detect_in_object
from swarmlab.rlvr import distill as d

ROOT = Path(__file__).resolve().parents[1]
TEACHER = "deepseek-v4.1-flash"
URL = "http://127.0.0.1:9"
Row = dict[str, Any]


def _load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "run_loop2_gym_sweep", ROOT / "scripts/run_loop2_gym_sweep.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


s = _load_script()


@pytest.fixture(autouse=True)
def offline(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("network used")

    def no_sleep(_seconds: float) -> None:
        return None

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(s.time, "sleep", no_sleep)
    monkeypatch.setenv("SWARMLAB_ROUTER_TOKEN", "test-router")


def _all_tasks() -> list[Any]:
    held = s.load_tasks(list(s.PACKS), "held_out", allow_held_out=True)
    return s.load_tasks(list(s.PACKS)) + held


def _patch(filename: str, base: str, line: str = "# faster") -> str:
    old = base.splitlines(keepends=True)
    new = [*old, line + "\n"]
    return "".join(difflib.unified_diff(old, new, f"a/{filename}", f"b/{filename}"))


class Router:
    """Answers every prompt with a valid patch. ``change`` edits a reply before it is sent."""

    def __init__(self, change: Callable[[int, Row, dict[str, str]], int | None] | None = None):
        self.tasks = {task.prompt: task for task in _all_tasks()}
        self.change = change
        self.requests: list[Row] = []
        self.events: list[Row] = []
        self.lock = threading.Lock()

    def __call__(self, url: str, headers: dict[str, str], body: bytes, timeout: float) -> Any:
        assert url == URL + "/v1/chat/completions" and timeout > 0
        request = json.loads(body)
        with self.lock:
            self.requests.append(request)
            number = len(self.requests)
        (message,) = request["messages"]
        task = self.tasks[message["content"]]
        diff = _patch(task.filename, task.base, f"# attempt {number}")
        meta = dict(
            served_model=TEACHER,
            provider_model=TEACHER,
            rights_class="open_weight_oss",
            provider_model_verified=True,
        )
        reply: Row = dict(
            id=f"swr-{id(self)}-{number}",
            model=request["model"],
            swarmlab_meta=meta,
            choices=[
                dict(
                    finish_reason="stop",
                    message=dict(
                        role="assistant",
                        content=f"```diff\n{diff}```",
                        reasoning_content=f"plan {number}",
                    ),
                )
            ],
            usage=dict(prompt_tokens=500, completion_tokens=200, cost=1e-9),
        )
        sent: dict[str, str] = {}
        status = self.change(number, reply, sent) if self.change else None
        sent.setdefault("x-swarmlab-request-id", reply["id"])
        self.events.append(
            dict(
                reply["swarmlab_meta"] or {},
                http=status or 200,
                request_id=reply["id"],
                attempt_id=headers["X-Swarmlab-Attempt-Id"],
                episode_id=headers["X-Swarmlab-Episode-Id"],
            )
        )
        return status or 200, sent, json.dumps(reply).encode()


def _args(out: Path, *extra: str, budget: str = "5", episodes: str = "100") -> list[str]:
    return [
        *("--teacher", TEACHER, "--out-dir", str(out), "--router-url", URL),
        *("--max-budget-usd", budget, "--max-episodes", episodes, *extra),
    ]


def _rows(out: Path) -> list[Row]:
    path = out / "corpus/attempts.jsonl"
    return d.read_rows(path) if path.exists() else []


def _manifest(out: Path) -> Row:
    return json.loads((out / "manifest.json").read_text())


def _refused(argv: list[str], capsys: pytest.CaptureFixture[str]) -> str:
    router = Router()
    with pytest.raises(SystemExit) as error:
        s.main(argv, router)
    assert error.value.code == 2
    assert not router.requests
    return capsys.readouterr().err


def test_dry_run_plan(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "out"
    router = Router()
    assert s.main(_args(out, "--dry-run-plan", "--samples-per-task", "2"), router) == 0
    plan = json.loads(capsys.readouterr().out)
    assert not router.requests
    assert not list(tmp_path.iterdir())
    names = {task["problem_id"] for task in plan["tasks"]}
    assert names == {f"cpu-perf-regression-v1:{t.task_id}" for t in cpu.list_tasks()} | {
        f"oss-ticket-pack-v1:{name}" for name in oss.TRAIN
    }
    assert all(t["split"] == "train" and t["episodes"] == 2 for t in plan["tasks"])
    assert plan["episodes"] == 32
    assert plan["max_tokens"] == 8192
    assert plan["teacher"]["rights_lane"] == "green"
    assert plan["witness_verified"] is False
    # 32 answers at the output cap alone cost this much.
    assert plan["budget"]["ceiling_without_retries_usd"] > 32 * 8192 * 4 / 1e6
    commands = " ".join(step["command"] for step in plan["next_commands"])
    for script in ("witness_verify_pack.py", "run_distill_ablation.py", "eval_gym_student.py"):
        assert script in commands


def test_dry_run_plan_respects_the_episode_cap(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert s.main(_args(tmp_path / "out", "--dry-run-plan", episodes="3"), Router()) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["episodes"] == sum(task["episodes"] for task in plan["tasks"]) == 3


@pytest.mark.parametrize(
    "teacher",
    ["claude-opus-5-6", "gpt-6.3-astra", "gemini-4-neon", "qwen3-max", "mystery-7b", "unknown"],
)
@pytest.mark.parametrize("dry", [True, False])
def test_closed_or_unknown_teacher_is_refused_at_startup(
    teacher: str, dry: bool, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    argv = _args(tmp_path / "out", "--teacher", teacher, *(["--dry-run-plan"] if dry else []))
    assert "refusing" in _refused(argv, capsys)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "route", ["tier:oss-fast", "tier:frontier", "pool-claude-opus-5-6", "oss:claude-opus-5-6"]
)
def test_route_that_can_reach_a_closed_model_is_refused(
    route: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _refused(_args(tmp_path / "out", "--route", route), capsys)


@pytest.mark.parametrize(
    "change",
    [
        dict(served_model="claude-opus-5-6"),
        dict(provider_model="claude-opus-5-6"),
        dict(served_model="qwen3-32b", provider_model="qwen3-32b"),
        dict(served_model="unknown"),
        dict(rights_class="closed_frontier_quarantined"),
        dict(rights_class="unverified_quarantined"),
        dict(provider_model_verified=False),
        dict(provider_model_verified="true"),
        None,
    ],
)
def test_reply_from_another_model_stops_the_sweep(
    change: Row | None, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def edit(number: int, reply: Row, _headers: dict[str, str]) -> None:
        if number == 2:
            reply["swarmlab_meta"] = change and {**reply["swarmlab_meta"], **change}
            reply["choices"][0]["message"]["reasoning_content"] = "FOREIGN TEXT"

    router = Router(edit)
    assert s.main(_args(tmp_path, "--concurrency", "1"), router) == 1
    assert "refused reply" in json.loads(capsys.readouterr().out)["stop_reason"]
    assert len(router.requests) == 2
    assert len(_rows(tmp_path)) == 1
    stored = "".join(p.read_text() for p in tmp_path.rglob("*") if p.is_file())
    assert "FOREIGN TEXT" not in stored


@pytest.mark.parametrize("fault", ["header", "id", "reused"])
def test_unattestable_reply_stops_the_sweep(fault: str, tmp_path: Path) -> None:
    def edit(_number: int, reply: Row, headers: dict[str, str]) -> None:
        if fault == "header":
            headers["x-swarmlab-served-model"] = "claude-opus-5-6"
        elif fault == "id":
            reply["id"] = "chatcmpl-1"
        else:
            reply["id"] = "swr-same"

    assert s.main(_args(tmp_path, "--concurrency", "1"), Router(edit)) == 1
    assert len(_rows(tmp_path)) == (fault == "reused")


def test_only_train_tasks_are_loaded_by_default(tmp_path: Path) -> None:
    router = Router()
    assert s.main(_args(tmp_path), router) == 0
    rows = _rows(tmp_path)
    assert len(rows) == len(router.requests) == 16
    assert all(row["split"] == "train" and row["never_train"] is False for row in rows)
    assert {router.tasks[r["messages"][0]["content"]].split for r in router.requests} == {"train"}
    with pytest.raises(ValueError, match="allow_held_out"):
        s.load_tasks(list(s.PACKS), "held_out")


@pytest.mark.parametrize("held", [None, "out", "out/held", "."])
def test_held_out_needs_its_own_directory(
    held: str | None, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    extra = [] if held is None else ["--held-out-out-dir", str(tmp_path / held)]
    _refused(_args(tmp_path / "out", "--include-held-out", *extra), capsys)
    assert not list(tmp_path.iterdir())


def test_held_out_directory_needs_the_flag(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _refused(_args(tmp_path / "out", "--held-out-out-dir", str(tmp_path / "held")), capsys)


def test_rows_pass_distill_and_stay_split(tmp_path: Path) -> None:
    out, held = tmp_path / "out", tmp_path / "held"
    router = Router()
    argv = _args(out, "--include-held-out", "--held-out-out-dir", str(held))
    assert s.main(argv, router) == 0
    train, never = _rows(out), _rows(held)
    assert (len(train), len(never)) == (16, 8)
    assert all(row["never_train"] is True and row["split"] == "held_out" for row in never)
    assert _manifest(held)["never_train"] is True
    assert _manifest(out)["never_train"] is False
    for row in train + never:
        assert d.classify_data_rights(row) is d.DataRightsLane.GREEN
        assert d.canonical_problem_id(row) == row["problem_id"]
        assert row["problem_id"].startswith(row["pack_id"] + ":")
        assert row["witness_verified"] is False
        assert row["token_count"] is None
        assert row["root_attempt_id"] == row["attempt_id"] == row["episode_id"]
        user, assistant = row["messages"]
        assert (user["role"], assistant["role"]) == ("user", "assistant")
        assert assistant["reasoning_content"]
        assert assistant["content"] == f"```diff\n{row['diff']}```"
    repo = [row for row in never if row["pack_id"] == "cpu-perf-regression-v1"]
    harness = [row for row in never if row["pack_id"] == "oss-ticket-pack-v1"]
    d.validate_splits(train, repo, harness)
    # The router's own events must be able to attest every row.
    enriched = d.enrich_provenance_from_router_events(train + never, router.events)
    assert all(row["provider_model_verified"] is True for row in enriched)


def _build_ablation(tmp_path: Path, arms: dict[str, list[Row]], events: list[Row]) -> Row:
    source = tmp_path / "source"
    source.mkdir()
    for name, rows in arms.items():
        (source / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    log = tmp_path / "events"
    log.write_text("".join(json.dumps(e) + "\n" for e in events))
    return d.build_ablation(source, log, tmp_path / "built", "Qwen/Qwen3.5-4B")


def test_rows_build_an_ablation_once_a_witness_attests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def counter(_path: Path) -> Callable[[str], int]:
        return lambda _text: 10

    monkeypatch.setattr(s, "load_token_counter", counter)
    tokenizer = tmp_path / "tokenizer.json"
    tokenizer.write_text("{}")
    arms: dict[str, list[Row]] = {}
    events: list[Row] = []
    for name in ("openfrontier", "unverified", "sft_train"):
        router = Router()
        router.requests = [{}] * (100 * len(arms))
        extra = ["--student-tokenizer", str(tokenizer)]
        if name == "sft_train":
            extra += ["--include-held-out", "--held-out-out-dir", str(tmp_path / "held")]
        assert s.main(_args(tmp_path / name, *extra), router) == 0
        arms[name] = _rows(tmp_path / name)
        events += router.events
    held = _rows(tmp_path / "held")
    arms["held_out_repo"] = [r for r in held if r["pack_id"].startswith("cpu")]
    arms["held_out_harness"] = [r for r in held if r["pack_id"].startswith("oss")]
    assert {row["token_count"] for row in arms["sft_train"]} == {30}
    with pytest.raises(d.AblationInputError) as error:
        _build_ablation(tmp_path, arms, events)
    assert {(p["file"], p["field"]) for p in error.value.problems} == {
        ("sft_train.jsonl", "witness_verified")
    }
    for row in arms["sft_train"]:
        row["witness_verified"] = True
    second = tmp_path / "second"
    second.mkdir()
    assert _build_ablation(second, arms, events)["training_budget"] == 16 * 30


def test_budget_cap_stops_before_the_call_that_could_exceed_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def no_usage(_number: int, reply: Row, _headers: dict[str, str]) -> None:
        del reply["usage"]

    # A reservation is about $0.034 and missing usage is charged in full.
    router = Router(no_usage)
    assert s.main(_args(tmp_path, budget="0.08"), router) == 3
    report = json.loads(capsys.readouterr().out)
    assert report["stop_reason"] == "budget"
    assert len(router.requests) == len(_rows(tmp_path)) == 2
    assert 0.06 < report["run_spent_usd"] <= 0.08
    # The cap covers the directory, so running again cannot spend more.
    again = Router()
    assert s.main(_args(tmp_path, budget="0.08"), again) == 3
    assert not again.requests


def test_settled_cost_frees_the_reservation(tmp_path: Path) -> None:
    router = Router()
    assert s.main(_args(tmp_path, budget="0.08", episodes="16"), router) == 0
    assert abs(_manifest(tmp_path)["run_spent_usd"] - 16 * 1300 / 1e6) < 1e-7


@pytest.mark.parametrize("flag", ["--max-budget-usd", "--max-episodes", "--max-tokens"])
@pytest.mark.parametrize("value", ["0", "-1", "nan", "inf"])
def test_caps_must_be_finite_and_positive(
    flag: str, value: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _refused([*_args(tmp_path / "out"), f"{flag}={value}"], capsys)


def test_resume_is_idempotent_and_can_grow(tmp_path: Path) -> None:
    first = Router()
    assert s.main(_args(tmp_path, episodes="5"), first) == 0
    assert len(first.requests) == 5
    before = (tmp_path / "corpus/attempts.jsonl").read_bytes()
    same = Router()
    assert s.main(_args(tmp_path, episodes="5"), same) == 0
    assert not same.requests
    assert (tmp_path / "corpus/attempts.jsonl").read_bytes() == before
    assert s.main(_args(tmp_path), Router()) == 0
    after = (tmp_path / "corpus/attempts.jsonl").read_bytes()
    assert after.startswith(before)
    rows = _rows(tmp_path)
    assert len({row["episode_id"] for row in rows}) == len(rows) == 16
    assert len({row["problem_id"] for row in rows}) == 16
    assert _manifest(tmp_path)["attempts"] == 16


def test_resume_after_a_crash_repairs_the_tail_and_keeps_the_spend(tmp_path: Path) -> None:
    assert s.main(_args(tmp_path, "--concurrency", "1", episodes="2"), Router()) == 0
    spent = _manifest(tmp_path)["run_spent_usd"]
    journal = tmp_path / "journal.jsonl"
    # The process died after storing the row and before settling the call.
    lines = journal.read_text().splitlines(keepends=True)
    journal.write_text("".join(lines[:-1]) + lines[-1][:9])
    attempts = tmp_path / "corpus/attempts.jsonl"
    with attempts.open("a") as stream:
        stream.write('{"torn":')
    router = Router()
    assert s.main(_args(tmp_path, episodes="2"), router) == 0
    assert not router.requests
    assert len(_rows(tmp_path)) == 2
    assert _manifest(tmp_path)["run_spent_usd"] > spent + 0.03


def test_resume_refuses_changed_settings_and_missing_rows(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert s.main(_args(tmp_path), Router()) == 0
    assert "other settings" in _refused(_args(tmp_path, "--max-tokens", "4096"), capsys)
    (tmp_path / "corpus/attempts.jsonl").unlink()
    assert "missing" in _refused(_args(tmp_path), capsys)


def test_resume_refuses_an_edited_witness_label(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert s.main(_args(tmp_path), Router()) == 0
    path = tmp_path / "corpus/attempts.jsonl"
    path.write_text(path.read_text().replace('"witness_verified":false', '"witness_verified":true'))
    assert "cannot have written" in _refused(_args(tmp_path), capsys)


def test_two_sweeps_cannot_share_a_directory(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with (tmp_path / ".lock").open("a") as lock:
        s.fcntl.flock(lock, s.fcntl.LOCK_EX)
        assert "another sweep" in _refused(_args(tmp_path), capsys)


@pytest.mark.parametrize(
    ("message", "finish", "reason"),
    [
        (dict(content="no patch", reasoning_content="r"), "stop", "one diff block"),
        (dict(content="", reasoning_content="r"), "length", "max_tokens"),
        (dict(content="x"), "stop", "reasoning"),
        (dict(content="AK" + "IA" + "A" * 16, reasoning_content="r"), "stop", "unsafe text"),
        (dict(content="\ud800", reasoning_content="r"), "stop", "unsafe text"),
    ],
)
def test_unusable_answers_are_kept_apart_and_not_retried(
    message: Row, finish: str, reason: str, tmp_path: Path
) -> None:
    def edit(_number: int, reply: Row, _headers: dict[str, str]) -> None:
        reply["choices"] = [dict(finish_reason=finish, message=message)]

    assert s.main(_args(tmp_path, episodes="1"), Router(edit)) == 0
    assert not _rows(tmp_path)
    (row,) = d.read_rows(tmp_path / "rejected.jsonl")
    assert reason in row["rejection_reason"]
    assert detect_in_object(row) is None
    again = Router()
    assert s.main(_args(tmp_path, episodes="1"), again) == 0
    assert not again.requests


def test_transient_failures_retry_and_a_refusal_stops(tmp_path: Path) -> None:
    router = Router(lambda number, _reply, _headers: 503 if number == 1 else None)
    assert s.main(_args(tmp_path / "a", episodes="1"), router) == 0
    assert len(router.requests) == 2
    assert _manifest(tmp_path / "a")["run_spent_usd"] > 0.03  # The 503 may have been billed.
    router = Router(lambda _number, _reply, _headers: 403)
    assert s.main(_args(tmp_path / "b", "--concurrency", "1"), router) == 1
    assert len(router.requests) == 1
    assert _manifest(tmp_path / "b")["run_spent_usd"] == 0


def test_lost_replies_are_charged_and_a_dead_router_ends_the_run(tmp_path: Path) -> None:
    calls: list[int] = []

    def dead(*_args: object) -> Any:
        calls.append(1)
        raise http.client.RemoteDisconnected("gone")

    assert s.main(_args(tmp_path, "--concurrency", "1", "--retries", "0"), dead) == 1
    assert len(calls) == s.MAX_FAILED_EPISODES
    assert _manifest(tmp_path)["run_spent_usd"] > 0.03 * len(calls)


BASE = "a\nb\nc\nb\n"


def _answer(body: str) -> str:
    return f"Here:\n```diff\n--- a/t.py\n+++ b/t.py\n{body}```\n"


def test_canonical_diff_repairs_header_counts() -> None:
    expected = "--- a/t.py\n+++ b/t.py\n@@ -1,4 +1,4 @@\n a\n b\n-c\n+d\n b\n"
    assert s.canonical_diff(_answer("@@ -9,9 +9,9 @@\n b\n-c\n+d\n\n"), "t.py", BASE) == expected


@pytest.mark.parametrize(
    "answer",
    [
        _answer("@@ -9 +9 @@\n-b\n+x\n"),  # Two places match and the line number fits neither.
        _answer("@@ -1 +1 @@\n-z\n+x\n"),
        _answer("@@ -1 +1 @@\n-a\n+a\n"),
        _answer("@@ -1 +1 @@\n-a\n+x\n--- a/u.py\n+++ b/u.py\n@@ -1 +1 @@\n-a\n+x\n"),
        _answer("@@ -1 +1 @@\n-a\n+x\n") * 2,
        _answer("@@ -1 +1 @@\n-a\n+x\n").replace("t.py", "../t.py"),
        "```diff\n--- a/t.py\n```",
        "```diff\n```",
    ],
)
def test_canonical_diff_refuses(answer: str) -> None:
    with pytest.raises(s.AnswerError):
        s.canonical_diff(answer, "t.py", BASE)


def test_prompts_hold_only_public_files() -> None:
    for task in _all_tasks():
        assert detect_in_object(task.prompt) is None
        if task.pack == "cpu-perf-regression-v1":
            hidden = (cpu.PACK / task.task_id / "hidden_tests.py").read_text()
            assert hidden not in task.prompt
        else:
            cases = json.loads((oss.PACK / task.task_id / "cases.json").read_text())
            assert all(json.dumps(case["inputs"]) not in task.prompt for case in cases["hidden"])


def test_diffs_are_accepted_by_the_pack_verifiers(tmp_path: Path) -> None:
    tasks = {task.problem_id: task for task in _all_tasks()}
    task = tasks["oss-ticket-pack-v1:query"]
    fix = task.base.replace("parse_qs(raw)", "parse_qs(raw, keep_blank_values=True)")
    old, new = (text.splitlines(keepends=True) for text in (task.base, fix))
    loose = "".join(difflib.unified_diff(old, new, "a/query.py", "b/query.py", n=0))
    diff = s.canonical_diff(f"```diff\n{loose}```", task.filename, task.base)
    assert oss.verify_ticket_patch("query", diff)
    task = tasks["cpu-perf-regression-v1:postings"]
    fix = task.base.replace(
        "    return [x for x in left if x in right]",
        "    keep = set(right)\n    return [x for x in left if x in keep]",
    )
    old, new = (text.splitlines(keepends=True) for text in (task.base, fix))
    loose = "".join(difflib.unified_diff(old, new, "a/target.py", "b/target.py", n=0))
    diff = s.canonical_diff(f"```diff\n{loose}```", task.filename, task.base)
    repo = cpu.materialize_task("postings", tmp_path / "repo")
    assert cpu.verify_candidate(repo, diff, reps=1).verdict == "pass"


@pytest.mark.parametrize(
    "url", ["http://router.example", "https://u:p@router.example", "https://r.example/?a=1", "x"]
)
def test_router_url_is_checked(url: str) -> None:
    with pytest.raises(ValueError, match="router-url"):
        s.completions_url(url)


def test_router_url_forms() -> None:
    for url in (URL, URL + "/", URL + "/v1", URL + "/v1/chat/completions"):
        assert s.completions_url(url) == URL + "/v1/chat/completions"
