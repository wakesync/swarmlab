"""Offline tests for the Loop 2 Gym sweep. The router is always a fake."""

import difflib
import hashlib
import http.client
import importlib.util
import json
import socket
import sys
import threading
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, Mock, call

import pytest

from swarmlab.adapters import algo_opt_pack as algo
from swarmlab.adapters import cpu_perf_regression as cpu
from swarmlab.adapters import oss_ticket_pack as oss
from swarmlab.harness._secret_guard import detect_in_object
from swarmlab.rlvr import distill as d
from swarmlab.rlvr import gym_chat

ROOT = Path(__file__).resolve().parents[1]
TEACHER = "deepseek-v4.1-flash"
URL = "http://127.0.0.1:9"
Row = dict[str, Any]


def _load_script(name: str = "run_loop2_gym_sweep") -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, ROOT / f"scripts/{name}.py")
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
        return status or 200, list(sent.items()), json.dumps(reply).encode()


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


def _reseal(out: Path) -> None:
    """Make the manifest digest match edited rows, so that only later checks can object."""
    data = (out / "corpus/attempts.jsonl").read_bytes()
    manifest = _manifest(out)
    manifest.update(attempts=data.count(b"\n"), attempts_sha256=hashlib.sha256(data).hexdigest())
    (out / "manifest.json").write_text(json.dumps(manifest))


def _write_rows(path: Path, rows: list[Row]) -> None:
    path.write_text("".join(s.canonical(row) + "\n" for row in rows))


def _reject_all(_number: int, reply: Row, _headers: dict[str, str]) -> None:
    reply["choices"][0]["message"]["content"] = "no patch"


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


def test_all_packs_give_44_train_families(tmp_path: Path) -> None:
    out, held = tmp_path / "out", tmp_path / "held"
    packs = [arg for pack in s.PACKS for arg in ("--pack", pack)]
    argv = _args(out, *packs, "--include-held-out", "--held-out-out-dir", str(held))
    assert s.main(argv, Router()) == 0
    rows, never = _rows(out), _rows(held)
    train = Counter(row["pack_id"] for row in rows)
    assert train == {
        "cpu-perf-regression-v1": 8,
        "oss-ticket-pack-v1": 8,
        "algo-opt-pack-v1": 16,
        "rust-perf-pack-v1": 12,
    }
    assert len({row["problem_family"] for row in rows}) == 44
    assert all(row["never_train"] is False for row in rows)
    assert all(row["never_train"] is True for row in never)
    assert not {r["problem_id"] for r in rows} & {r["problem_id"] for r in never}
    d.validate_splits(rows, never, [])


def test_new_packs_are_opt_in(tmp_path: Path) -> None:
    """A sweep that began before they were added must still resume with the same command."""
    old = ("--pack", "cpu-perf-regression-v1", "--pack", "oss-ticket-pack-v1")
    # One router for both runs: a freed one can pass its id(), and so its request IDs, to the next.
    router = Router()
    assert s.main(_args(tmp_path, *old, episodes="1"), router) == 0
    assert s.main(_args(tmp_path), router) == 0
    assert len(_rows(tmp_path)) == 16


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


def test_task_filter_sweeps_only_the_named_train_tasks(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    first, second = (task.problem_id for task in s.load_tasks(list(s.PACKS))[:2])
    only = ("--task", second, "--task", first, "--task", second)
    assert s.main(_args(tmp_path, *only), Router()) == 0
    assert sorted(row["problem_id"] for row in _rows(tmp_path)) == sorted([first, second])
    # The task list is part of the run identity, so a resume may not change it.
    assert "other settings" in _refused(_args(tmp_path), capsys)


@pytest.mark.parametrize("kind", ["held_out", "unknown", "empty", "other_pack"])
def test_task_filter_refuses_anything_but_a_train_task_of_the_packs(
    kind: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    train = s.load_tasks(list(s.PACKS))
    held = s.load_tasks(list(s.PACKS), "held_out", allow_held_out=True)
    pack = train[0].problem_id.split(":")[0]
    other = next(t.problem_id for t in train if not t.problem_id.startswith(pack + ":"))
    name = dict(held_out=held[0].problem_id, unknown="no:task", empty="", other_pack=other)[kind]
    argv = _args(tmp_path / "out", "--pack", pack, "--task", train[0].problem_id, "--task", name)
    assert "--task names no train task" in _refused(argv, capsys)
    assert not list(tmp_path.iterdir())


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
        assert row["attempt_id"] == row["episode_id"] != row["root_attempt_id"]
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
    def counter(_path: Path) -> tuple[Callable[[Row], int], str]:
        return (lambda _row: 30), gym_chat.tokenizer_digest(_path)

    monkeypatch.setattr(s, "load_token_counter", counter)
    tokenizer = tmp_path / "student"
    tokenizer.mkdir()
    (tokenizer / "tokenizer.json").write_text("{}")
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
    _reseal(tmp_path)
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
        elif task.pack == "algo-opt-pack-v1":
            hidden = (algo.PACK / task.task_id / "hidden_tests.py").read_text()
            assert hidden not in task.prompt
        elif task.pack == "rust-perf-pack-v1":
            folder = ROOT / "problems" / task.pack
            assert (folder / task.task_id / "reference.rs").read_text() not in task.prompt
            assert (folder / "bench.rs").read_text() not in task.prompt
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


@pytest.mark.parametrize(
    "url",
    [
        *(f"https://router.example/a{c}b" for c in " \t\r\n\0\x1f\x7f\x85\u2003\\"),
        " https://router.example",
        "https://router.example\n",
        "https://router.example:0",
        "https://router.example:65536",
        "https://router.example:-1",
        "https://router.example:port",
        "https://[::1",
    ],
)
def test_malformed_router_url_is_refused_before_any_write(
    url: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert "--router-url" in _refused([*_args(tmp_path / "out"), "--router-url", url], capsys)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    ("fault", "reason"),
    [
        ("duplicate settle", "duplicate settlement"),
        ("orphan settle", "settlement without reservation"),
        ("unknown event", "unknown event"),
        ("missing event", "unknown event"),
        ("duplicate reserve", "duplicate reservation"),
        ("reused attempt", "duplicate reservation"),
        ("duplicate commit", "duplicate commit"),
        ("orphan commit", "commit without reservation"),
        ("late commit", "commit after settlement"),
        ("no commit", "does not match its commit"),
        ("other outcome", "does not match its commit"),
        ("failed after commit", "does not match its commit"),
        ("no outcome", "invalid settlement"),
        ("commit without hash", "invalid commit"),
        ("commit with a bad hash", "invalid commit"),
        ("commit with a bad outcome", "invalid commit"),
    ],
)
def test_resume_refuses_a_corrupt_journal(
    fault: str, reason: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert s.main(_args(tmp_path, episodes="1"), Router()) == 0
    journal, manifest = tmp_path / "journal.jsonl", (tmp_path / "manifest.json").read_bytes()
    good = reserve, commit, settle = d.read_rows(journal)
    assert [row["event"] for row in good] == ["reserve", "commit", "settle"]
    entries = {
        "duplicate settle": [*good, settle],
        "orphan settle": [*good, {**settle, "call": 7}],
        "unknown event": [*good, {**settle, "event": "refund"}],
        "missing event": [*good, {k: v for k, v in settle.items() if k != "event"}],
        "duplicate reserve": [*good, reserve],
        "reused attempt": [*good, {**reserve, "call": 7}],
        "duplicate commit": [reserve, commit, commit, settle],
        "orphan commit": [commit, reserve, settle],
        "late commit": [reserve, {**settle, "outcome": "HTTP 503"}, commit],
        "no commit": [reserve, settle],
        "other outcome": [reserve, commit, {**settle, "outcome": "rejected"}],
        "failed after commit": [reserve, commit, {**settle, "outcome": "HTTP 503"}],
        "no outcome": [reserve, commit, {k: v for k, v in settle.items() if k != "outcome"}],
        "commit without hash": [reserve, {**commit, "row_sha256": None}, settle],
        "commit with a bad hash": [reserve, {**commit, "row_sha256": "0" * 63}, settle],
        "commit with a bad outcome": [reserve, {**commit, "outcome": "HTTP 503"}, settle],
    }[fault]
    _write_rows(journal, entries)
    assert reason in _refused(_args(tmp_path), capsys)
    assert (tmp_path / "manifest.json").read_bytes() == manifest


@pytest.mark.parametrize("crash", [False, True])
def test_retry_after_a_lost_200_can_still_be_attested(crash: bool, tmp_path: Path) -> None:
    router = Router()
    owners: list[str] = []

    def lossy(url: str, headers: dict[str, str], body: bytes, timeout: float) -> Any:
        owners.append(headers["X-Swarmlab-Attempt-Id"])
        reply = router(url, headers, body, timeout)
        if len(owners) == 1:
            # The router has logged its 200, but the client never sees it.
            raise KeyboardInterrupt if crash else http.client.RemoteDisconnected("lost")
        return reply

    argv = _args(tmp_path, "--concurrency", "1", episodes="1")
    if crash:
        with pytest.raises(KeyboardInterrupt):
            s.main(argv, lossy)
    assert s.main(argv, lossy) == 0
    assert len(set(owners)) == len(router.events) == 2
    assert [event["http"] for event in router.events] == [200, 200]
    assert len({event["request_id"] for event in router.events}) == 2
    (row,) = _rows(tmp_path)
    assert row["attempt_id"] == row["episode_id"] == owners[1]
    reservations = [r for r in d.read_rows(tmp_path / "journal.jsonl") if r["event"] == "reserve"]
    assert {r["root_attempt_id"] for r in reservations} == {row["root_attempt_id"]}
    (enriched,) = d.enrich_provenance_from_router_events([row], router.events)
    assert enriched["provider_model_verified"] is True


@pytest.mark.parametrize("resume", [False, True])
def test_held_out_corpus_cannot_link_into_the_train_corpus(
    resume: bool, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out, held = tmp_path / "out", tmp_path / "held"
    argv = _args(out, "--include-held-out", "--held-out-out-dir", str(held))
    if resume:
        assert s.main(argv, Router()) == 0
        (held / "corpus").rename(tmp_path / "moved")
    else:
        assert s.main(_args(out), Router()) == 0
        held.mkdir()
    before = (out / "corpus/attempts.jsonl").read_bytes()
    (held / "corpus").symlink_to(out / "corpus", target_is_directory=True)
    assert "symlink" in _refused(argv, capsys)
    assert (out / "corpus/attempts.jsonl").read_bytes() == before


@pytest.mark.parametrize("name", s._STATE_FILES)
@pytest.mark.parametrize("exists", [False, True])
def test_fresh_run_never_writes_through_a_symlink(
    name: str, exists: bool, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out, victim = tmp_path / "out", tmp_path / "victim"
    (out / name).parent.mkdir(parents=True)
    if exists:
        victim.write_text("precious")
    (out / name).symlink_to(victim)
    assert "symlink" in _refused(_args(out), capsys)
    assert victim.exists() is exists
    assert not exists or victim.read_text() == "precious"


@pytest.mark.parametrize("name", ["journal.jsonl", "rejected.jsonl", "corpus/attempts.jsonl"])
def test_resume_never_truncates_through_a_link(
    name: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out, victim = tmp_path / "out", tmp_path / "victim"
    assert s.main(_args(out, episodes="1"), Router()) == 0
    victim.write_text("no newline, so tail repair would empty this")
    before = victim.read_bytes()
    (out / name).unlink(missing_ok=True)
    (out / name).symlink_to(victim)
    assert "symlink" in _refused(_args(out), capsys)
    # The loader must refuse by itself as well, for links made after the startup check.
    with pytest.raises(ValueError, match="symlink"):
        s._load(out / name)
    (out / name).unlink()
    (out / name).hardlink_to(victim)
    assert "linked" in _refused(_args(out), capsys)
    assert victim.read_bytes() == before


def test_stale_manifest_temporary_file_is_replaced(tmp_path: Path) -> None:
    (tmp_path / "manifest.json.tmp").write_text("cut sho")
    assert s.main(_args(tmp_path, episodes="1"), Router()) == 0
    assert _manifest(tmp_path)["status"] == "done"
    assert not (tmp_path / "manifest.json.tmp").exists()


@pytest.mark.parametrize("flag", ["--prompt-usd-per-mtok", "--completion-usd-per-mtok"])
def test_resume_refuses_changed_prices(
    flag: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert s.main(_args(tmp_path, episodes="1"), Router()) == 0
    config = _manifest(tmp_path)["config"]
    assert (config["prompt_usd_per_mtok"], config["completion_usd_per_mtok"]) == (1.0, 4.0)
    assert "other settings" in _refused(_args(tmp_path, flag, "0.5"), capsys)


def test_resume_refuses_corpus_bytes_that_differ_from_the_manifest(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert s.main(_args(tmp_path, episodes="2"), Router()) == 0
    path, manifest = tmp_path / "corpus/attempts.jsonl", tmp_path / "manifest.json"
    sealed = manifest.read_bytes()
    tampered = path.read_bytes().replace(b"plan 1", b"plan X") + b'{"torn":'
    path.write_bytes(tampered)
    assert "manifest digest" in _refused(_args(tmp_path), capsys)
    # Refusing must leave the evidence alone.
    assert path.read_bytes() == tampered
    assert manifest.read_bytes() == sealed


def test_resume_accepts_rows_newer_than_the_manifest_unless_edited(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    argv = _args(tmp_path, "--concurrency", "1", episodes="2")
    assert s.main(_args(tmp_path, episodes="1"), Router()) == 0
    older = (tmp_path / "manifest.json").read_bytes()
    router = Router()
    router.requests = [{}]
    assert s.main(argv, router) == 0
    # The process died after the second row and before the next manifest write.
    (tmp_path / "manifest.json").write_bytes(older)
    path = tmp_path / "corpus/attempts.jsonl"
    good = path.read_bytes()
    path.write_bytes(good.replace(b"plan 2", b"plan X"))
    assert "does not match the journal" in _refused(argv, capsys)
    path.write_bytes(good)
    again = Router()
    assert s.main(argv, again) == 0
    assert not again.requests
    assert path.read_bytes() == good
    assert _manifest(tmp_path)["attempts"] == 2
    assert _manifest(tmp_path)["attempts_sha256"] == hashlib.sha256(good).hexdigest()


def _crashed(out: Path, rejected: bool, *, events: int, stored: bool) -> Path:
    """Leave ``out`` as a kill during the first episode would. Return the file for its row."""
    running: list[bytes] = []

    def edit(number: int, reply: Row, headers: dict[str, str]) -> None:
        running.append((out / "manifest.json").read_bytes())
        if rejected:
            _reject_all(number, reply, headers)

    assert s.main(_args(out, episodes="1"), Router(edit)) == 0
    (out / "manifest.json").write_bytes(running[0])
    assert _manifest(out)["attempts"] == 0
    journal = out / "journal.jsonl"
    _write_rows(journal, d.read_rows(journal)[:events])
    path = out / ("rejected.jsonl" if rejected else "corpus/attempts.jsonl")
    if not stored:
        path.unlink()
    return path


@pytest.mark.parametrize("rejected", [False, True])
def test_row_hash_is_journaled_before_the_row_is_stored(
    rejected: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    append = s._append
    seen: list[tuple[str, bool]] = []

    def spy(path: Path, row: Row) -> bytes:
        if path.name != "journal.jsonl":
            last = d.read_rows(tmp_path / "journal.jsonl")[-1]
            seen.append((last["event"], last["row_sha256"] == s.digest(s.canonical(row))))
        return append(path, row)

    monkeypatch.setattr(s, "_append", spy)
    router = Router(_reject_all if rejected else None)
    assert s.main(_args(tmp_path, "--concurrency", "1", episodes="2"), router) == 0
    assert seen == [("commit", True)] * 2


@pytest.mark.parametrize("rejected", [False, True])
@pytest.mark.parametrize("edited", [False, True])
def test_resume_refuses_a_stored_row_without_a_journaled_hash(
    rejected: bool, edited: bool, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = _crashed(tmp_path, rejected, events=1, stored=True)
    if edited:
        path.write_bytes(path.read_bytes().replace(b"plan 1", b"plan X"))
    before = path.read_bytes(), (tmp_path / "manifest.json").read_bytes()
    assert "no hash in the journal" in _refused(_args(tmp_path, episodes="1"), capsys)
    assert (path.read_bytes(), (tmp_path / "manifest.json").read_bytes()) == before


@pytest.mark.parametrize("rejected", [False, True])
def test_crash_between_row_and_settlement_recovers_only_the_committed_row(
    rejected: bool, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = _crashed(tmp_path, rejected, events=2, stored=True)
    argv, good = _args(tmp_path, episodes="1"), path.read_bytes()
    manifest = (tmp_path / "manifest.json").read_bytes()
    edited = good.replace(b"plan 1", b"plan X")
    assert edited != good
    path.write_bytes(edited)
    assert "does not match the journal" in _refused(argv, capsys)
    assert (tmp_path / "manifest.json").read_bytes() == manifest
    path.write_bytes(good)
    for _ in range(2):
        router = Router()
        assert s.main(argv, router) == 0
        assert not router.requests
        assert path.read_bytes() == good
        assert _manifest(tmp_path)["rejected" if rejected else "attempts"] == 1
        # Without a settlement the call still counts at its full reservation.
        assert _manifest(tmp_path)["run_spent_usd"] > 0.03


@pytest.mark.parametrize("rejected", [False, True])
def test_crash_between_commit_and_row_retries_the_episode(rejected: bool, tmp_path: Path) -> None:
    _crashed(tmp_path, rejected, events=2, stored=False)
    argv = _args(tmp_path, episodes="1")
    router = Router()
    assert s.main(argv, router) == 0
    assert len(router.requests) == len(_rows(tmp_path)) == 1
    journal = d.read_rows(tmp_path / "journal.jsonl")
    assert [(row["event"], row["call"]) for row in journal] == [
        ("reserve", 0),
        ("commit", 0),
        ("reserve", 1),
        ("commit", 1),
        ("settle", 1),
    ]
    assert _manifest(tmp_path)["run_spent_usd"] > 0.03
    again = Router()
    assert s.main(argv, again) == 0
    assert not again.requests


def test_attempted_now_counts_calls_of_this_invocation(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def attempted() -> int:
        return json.loads(capsys.readouterr().out)["attempted_now"]

    router = Router()
    assert s.main(_args(tmp_path / "a", budget="0.001"), router) == 3
    assert attempted() == len(router.requests) == 0
    router = Router(lambda number, _reply, _headers: 503 if number == 1 else None)
    assert s.main(_args(tmp_path / "b", episodes="1"), router) == 0
    assert attempted() == len(router.requests) == 2
    router = Router()
    router.requests = [{}] * 2
    assert s.main(_args(tmp_path / "b", episodes="2"), router) == 0
    assert attempted() == 1


def test_request_id_must_agree_between_header_and_body(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def edit(_number: int, _reply: Row, headers: dict[str, str]) -> None:
        headers["x-swarmlab-request-id"] = "swr-other"

    assert s.main(_args(tmp_path, "--concurrency", "1"), Router(edit)) == 1
    assert "request ID differs" in json.loads(capsys.readouterr().out)["stop_reason"]
    assert not _rows(tmp_path)


@pytest.mark.parametrize(
    ("name", "good", "bad"),
    [
        ("Served-Model", TEACHER, "claude-opus-5-6"),
        ("Request-Id", "swr-1", "swr-2"),
        ("Future-Field", "a", "b"),
    ],
)
@pytest.mark.parametrize("bad_first", [False, True])
def test_conflicting_duplicate_headers_are_refused(
    name: str, good: str, bad: str, bad_first: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    pairs = [("X-SwarmLab-" + name, good), ("x-swarmlab-" + name.lower(), bad)]
    if bad_first:
        pairs.reverse()

    class Response:
        status = 200

        def read(self, _limit: int) -> bytes:
            return b"{}"

        def getheaders(self) -> list[tuple[str, str]]:
            return pairs

    class Connection:
        def __init__(self, *_args: object, **_kwargs: object) -> None:
            pass

        def request(self, *_args: object) -> None:
            pass

        def getresponse(self) -> Response:
            return Response()

        def close(self) -> None:
            pass

    monkeypatch.setattr(s.http.client, "HTTPConnection", Connection)
    _status, headers, _data = s.http_transport(URL, {}, b"", 1.0)
    assert list(headers) == pairs
    meta = dict(
        served_model=TEACHER,
        provider_model=TEACHER,
        rights_class="open_weight_oss",
        provider_model_verified=True,
    )
    obj = dict(id="swr-1", swarmlab_meta=meta)
    with pytest.raises(s.ProvenanceError, match="conflicting duplicate"):
        s.checked_provenance(obj, headers, TEACHER)
    same = [(key, good) for key, _ in pairs]
    assert s.checked_provenance(obj, same, TEACHER)["request_id"] == "swr-1"


@pytest.mark.parametrize("name", ["corpus/attempts.jsonl", "rejected.jsonl"])
@pytest.mark.parametrize(
    "change",
    [
        dict(served_model="qwen3-32b", provider_model="qwen3-32b"),
        dict(served_model="claude-opus-5-6"),
        dict(rights_class="unverified_quarantined"),
        dict(provider_model_verified=False),
        dict(request_id="chatcmpl-1"),
        dict(request_id=None),
        dict(split="held_out"),
        dict(never_train=True),
        dict(witness_verified=True),
        dict(episode_id="l2-other"),
    ],
)
def test_resume_checks_every_stored_row(
    name: str, change: Row, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    router = Router(_reject_all if name == "rejected.jsonl" else None)
    assert s.main(_args(tmp_path, episodes="1"), router) == 0
    path = tmp_path / name
    (row,) = d.read_rows(path)
    _write_rows(path, [{**row, **change}])
    if name != "rejected.jsonl":
        _reseal(tmp_path)
    assert "cannot have written" in _refused(_args(tmp_path), capsys)


def test_resume_refuses_a_request_id_shared_by_both_files(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def edit(number: int, reply: Row, headers: dict[str, str]) -> None:
        if number == 2:
            _reject_all(number, reply, headers)

    assert s.main(_args(tmp_path, "--concurrency", "1", episodes="2"), Router(edit)) == 0
    (attempt,) = _rows(tmp_path)
    path = tmp_path / "rejected.jsonl"
    (rejected,) = d.read_rows(path)
    _write_rows(path, [{**rejected, "request_id": attempt["request_id"]}])
    assert "share a request ID" in _refused(_args(tmp_path), capsys)


class Student:
    chat_template = "stub"

    def __init__(self, fault: str = "", *, every_row: bool = False) -> None:
        self.fault = fault
        self.every_row = every_row

    def apply_chat_template(
        self,
        turns: list[Row],
        *,
        tokenize: bool,
        return_dict: bool = False,
        add_generation_prompt: bool = False,
    ) -> list[int] | str:
        assert not return_dict
        prompt = turns if add_generation_prompt else turns[:-1]
        assert all(set(m) == {"role", "content"} for m in prompt)
        text = "".join(f"<{m['role']}>{m['content']}" for m in prompt) + "<assistant>"
        if not add_generation_prompt:
            final = turns[-1]
            assert set(final) == {"role", "content", "reasoning_content"}
            why = final["reasoning_content"]
            if self.every_row or why == "plan 1":
                if self.fault == "error":
                    raise RuntimeError("private template error")
                if self.fault == "drop":
                    why = ""
                if self.fault == "prefix":
                    text = "!" + text
            text += f"<think>{why}</think>{final['content']}<end>"
        return list(text.encode()) if tokenize else text


def _student(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tok: Student, *, allow_model: bool = False
) -> Path:
    path = tmp_path / "student"
    path.mkdir()
    (path / "tokenizer.json").write_text("{}")
    (path / "chat_template.jinja").write_text(tok.chat_template)

    class AutoTokenizer:
        @staticmethod
        def from_pretrained(
            directory: str | Path, *, local_files_only: bool, trust_remote_code: bool
        ) -> Student:
            assert local_files_only is True and trust_remote_code is False
            assert Path(directory) == path or (allow_model and directory == s.STUDENT)
            return tok

    library = ModuleType("transformers")
    monkeypatch.setattr(library, "AutoTokenizer", AutoTokenizer, raising=False)
    monkeypatch.setitem(sys.modules, "transformers", library)
    return path


def test_student_template_roundtrip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    tok = Student()
    path = _student(tmp_path, monkeypatch, tok)
    out = tmp_path / "out"
    args = _args(out, "--student-tokenizer", str(path))

    def edit(_n: int, reply: Row, _headers: dict[str, str]) -> None:
        reply["choices"][0]["message"]["content"] += "\n"

    assert s.main(args, Router(edit)) == 0
    row = _rows(out)[0]
    assert row["answer_canonicalized"]
    trainer = _load_script("train_gym_lora")
    user, final = row["messages"]
    raw = len((user["content"] + final["content"] + final["reasoning_content"]).encode())
    expected = tok.apply_chat_template(row["messages"], tokenize=True, return_dict=False)
    user["extra"] = final["extra"] = "discard"
    ids, labels = trainer.encode(tok, row)
    assert ids == expected
    assert len(ids) == len(labels) == row["token_count"] > raw
    assert labels[0] == -100 and labels[-1] == ids[-1]
    with pytest.raises(
        ValueError, match=f"token count mismatch: row has {raw}, template gives {len(ids)}$"
    ):
        trainer.encode(tok, dict(row, token_count=raw))
    with pytest.raises(ValueError, match=r"^expected an integer token count$"):
        trainer.encode(tok, dict(row, token_count="private text"))
    assert s.main(args, Router()) == 0
    (path / "chat_template.jinja").write_text("changed")
    assert "other settings" in _refused(args, capsys)
    manifest = _manifest(out)
    manifest["config"].pop("token_contract")
    manifest["config"]["student_tokenizer_sha256"] = hashlib.sha256(b"{}").hexdigest()
    (out / "manifest.json").write_text(json.dumps(manifest))
    assert "other settings" in _refused(args, capsys)


@pytest.mark.parametrize("fault", ["drop", "error", "prefix"])
def test_student_template_rejects_one_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    path = _student(tmp_path, monkeypatch, Student(fault))
    out = tmp_path / "out"
    assert s.main(_args(out, "--student-tokenizer", str(path)), Router()) == 0
    assert len(_rows(out)) == 15
    (bad,) = d.read_rows(out / "rejected.jsonl")
    assert bad["token_count"] is None
    assert (
        bad["rejection_reason"]
        == {
            "prefix": "chat template prefix mismatch",
            "drop": "chat template dropped reasoning",
            "error": "student chat template failed",
        }[fault]
    )
    assert "private" not in bad["rejection_reason"]


def test_student_template_preflight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    tok = Student()
    tok.chat_template = ""
    path = _student(tmp_path, monkeypatch, tok)
    args = _args(tmp_path / "out", "--student-tokenizer")
    assert "directory" in _refused([*args, str(path / "tokenizer.json")], capsys)
    assert "chat template" in _refused([*args, str(path)], capsys)
    monkeypatch.setitem(sys.modules, "transformers", None)
    assert "transformers" in _refused([*args, str(path)], capsys)


@pytest.mark.parametrize("fault", ["drop", "error", "prefix"])
def test_a_template_that_fails_on_every_row_is_refused_before_a_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], fault: str
) -> None:
    path = _student(tmp_path, monkeypatch, Student(fault, every_row=True))
    args = _args(tmp_path / "out", "--student-tokenizer", str(path))
    error = _refused(args, capsys)
    cause = {
        "prefix": "chat template prefix mismatch",
        "drop": "chat template dropped reasoning",
        "error": "RuntimeError",
    }[fault]
    for hint in (f"sample row ({cause})", "jinja2", "reasoning", "think block"):
        assert hint in error


@pytest.mark.parametrize("asset", ["additional_chat_templates/tool.jinja", "student.tiktoken"])
def test_tokenizer_asset_digest(tmp_path: Path, asset: str) -> None:
    file = tmp_path / asset
    file.parent.mkdir(exist_ok=True)
    file.write_text("first")
    before = gym_chat.tokenizer_digest(tmp_path)
    file.write_text("second")
    assert gym_chat.tokenizer_digest(tmp_path) != before


def test_template_without_default(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    tok = Student()
    path = _student(tmp_path, monkeypatch, tok)
    monkeypatch.setattr(tok, "chat_template", {"tools": "stub"})
    with pytest.raises(ValueError, match="chat template"):
        s.load_token_counter(path)


def test_no_completion() -> None:
    class PromptOnly(Student):
        def apply_chat_template(self, turns: list[Row], **options: Any) -> list[int] | str:
            return [1, 2, 3] if options["tokenize"] else "prompt"

    messages = [dict(role="user", content="Question"), dict(role="assistant", content="Answer")]
    with pytest.raises(ValueError, match="chat template adds no completion tokens"):
        s.encode_chat(PromptOnly(), dict(messages=messages))


def test_repeated_reasoning() -> None:
    messages = [
        dict(role="user", content="Check plan 1"),
        dict(role="assistant", content="Done", reasoning_content="plan 1"),
    ]
    with pytest.raises(ValueError, match="dropped reasoning"):
        s.encode_chat(Student("drop"), dict(messages=messages))


class QwenMerge(Student):
    """The prompt ends in one newline, but a pair is a single different token."""

    def apply_chat_template(
        self,
        turns: list[Row],
        *,
        tokenize: bool,
        return_dict: bool = False,
        add_generation_prompt: bool = False,
    ) -> list[int] | str:
        assert not return_dict
        text = turns[0]["content"] + "<assistant><think>\n"
        if not add_generation_prompt:
            final = turns[-1]
            text += final["reasoning_content"].strip() + "\n</think>\n\n" + final["content"]
        return list(map(ord, text.replace("\n\n", chr(271)))) if tokenize else text


EMPTY_PREFIX = "chat template prefix mismatch: the reasoning is empty"


@pytest.mark.parametrize("reasoning", ["why", "", None, " \n "])
def test_qwen_merge_training(reasoning: str | None) -> None:
    tok = QwenMerge()
    trainer = _load_script("train_gym_lora")
    user = dict(role="user", content="q")
    final = dict(role="assistant", content="a")
    if reasoning is not None:
        final["reasoning_content"] = reasoning
    messages = [user, dict(final, reasoning_content=reasoning or "")]
    prefix = tok.apply_chat_template([user], tokenize=False, add_generation_prompt=True)
    full = tok.apply_chat_template(messages, tokenize=False)
    assert isinstance(prefix, str) and isinstance(full, str) and full.startswith(prefix)
    ids = tok.apply_chat_template(messages, tokenize=True)
    row = dict(messages=[user, final], token_count=len(ids))
    if reasoning and reasoning.strip():
        assert trainer.encode(tok, row)[0] == ids
    else:
        with pytest.raises(ValueError, match=EMPTY_PREFIX):
            trainer.encode(tok, row)


def test_qwen_merge_whitespace_reply(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def edit(n: int, reply: Row, _headers: dict[str, str]) -> None:
        if n == 1:
            reply["choices"][0]["message"]["reasoning_content"] = " \n "

    path = _student(tmp_path, monkeypatch, QwenMerge())
    out = tmp_path / "out"
    assert s.main(_args(out, "--student-tokenizer", str(path)), Router(edit)) == 0
    assert len(_rows(out)) == 15
    (bad,) = d.read_rows(out / "rejected.jsonl")
    assert bad["token_count"] is None
    assert bad["rejection_reason"] == EMPTY_PREFIX


def test_empty_reasoning_is_never_admitted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """``Student`` accepts empty reasoning, so only the sweep itself can refuse these rows."""

    def edit(n: int, reply: Row, _headers: dict[str, str]) -> None:
        if n == 1 or n > 16:
            reply["choices"][0]["message"]["reasoning_content"] = " \n "
        if n == 2:
            reply["choices"][0]["message"]["reasoning_content"] = s.REDACTED
        if n == 3:
            reply["choices"][0]["message"].update(reasoning_content="", content="")

    seen: list[Row] = []

    def load(_path: Path) -> tuple[Callable[[Row], int], str]:
        def count(row: Row) -> int:
            seen.append(row)
            return s.encode_chat(Student(), row).token_count

        return count, gym_chat.tokenizer_digest(_path)

    monkeypatch.setattr(s, "load_token_counter", load)
    path = _student(tmp_path, monkeypatch, Student())
    out, held = tmp_path / "out", tmp_path / "held"
    args = _args(out, "--student-tokenizer", str(path), "--concurrency", "1")
    router = Router(edit)
    assert s.main([*args, "--include-held-out", "--held-out-out-dir", str(held)], router) == 0
    bad = d.read_rows(out / "rejected.jsonl")
    never = d.read_rows(held / "rejected.jsonl")
    assert (len(_rows(out)), len(bad), len(_rows(held)), len(never)) == (13, 3, 0, 8)
    assert {row["rejection_reason"] for row in bad + never} == {"missing or redacted reasoning"}
    assert all(row["token_count"] is None for row in bad + never)
    # Thirteen good rows and the two empty train replies. Never a redacted or held-out one.
    assert len(seen) == 15 and all(row["split"] == "train" for row in seen)


class DropsAnswer(Student):
    def apply_chat_template(self, turns: list[Row], **options: Any) -> list[int] | str:
        if turns[-1]["role"] == "assistant":
            turns = [*turns[:-1], dict(turns[-1], content="")]
        return super().apply_chat_template(turns, **options)


@pytest.mark.parametrize(("question", "why"), [("q", ""), ("answer", "why"), ("q", "answer")])
def test_dropped_answer(question: str, why: str) -> None:
    messages = [
        dict(role="user", content=question),
        dict(role="assistant", content="answer", reasoning_content=why),
    ]
    with pytest.raises(ValueError, match="chat template dropped answer"):
        s.encode_chat(DropsAnswer(), dict(messages=messages))


def test_dropped_answer_before_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    path = _student(tmp_path, monkeypatch, DropsAnswer())
    assert "dropped answer" in _refused(
        _args(tmp_path / "out", "--student-tokenizer", str(path)), capsys
    )


def test_counter_lock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    lock = threading.Lock()

    class Checked(Student):
        def apply_chat_template(self, turns: list[Row], **options: Any) -> list[int] | str:
            assert lock.locked()
            return super().apply_chat_template(turns, **options)

    path = _student(tmp_path, monkeypatch, Checked())
    monkeypatch.setattr(s, "threading", SimpleNamespace(Lock=lambda: lock))
    count, _ = s.load_token_counter(path)
    assert (
        count(dict(messages=[dict(role="user", content="q"), dict(role="assistant", content="a")]))
        > 0
    )
    assert not lock.locked()


def test_loader_digest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = _student(tmp_path, monkeypatch, Student())
    # The exact v1 algorithm. A second walk after loading could bind a different tokenizer.
    sha = s.digest(
        s.canonical({p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in path.iterdir()})
    )
    out = tmp_path / "out"
    args = _args(out, "--student-tokenizer", str(path))
    assert s.main(args, Router()) == 0
    assert _manifest(out)["config"]["student_tokenizer_sha256"] == sha
    original = s.load_token_counter

    def load(directory: Path) -> tuple[Callable[[Row], int], str]:
        result = original(directory)
        (path / "chat_template.jinja").write_text("edited after load")
        return result

    monkeypatch.setattr(s, "load_token_counter", load)
    again = Router()
    assert s.main(args, again) == 0 and not again.requests


def test_tokenizer_changes_while_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    path = _student(tmp_path, monkeypatch, Student())

    def mutate(directory: Path, *, local_files_only: bool, trust_remote_code: bool) -> Student:
        assert local_files_only is True and trust_remote_code is False
        (directory / "tokenizer.json").write_text("changed")
        return Student()

    monkeypatch.setattr(sys.modules["transformers"].AutoTokenizer, "from_pretrained", mutate)
    assert "changed" in _refused(_args(tmp_path / "out", "--student-tokenizer", str(path)), capsys)


def test_tokenizer_binding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from test_gym_eval import MODELS, _build_custom_manifest, export, g, predictions

    class FixedWidth(Student):
        """Match the synthetic manifest's 32 tokens; only one ID or the mask can differ."""

        calls = 0

        def apply_chat_template(self, turns: list[Row], **options: Any) -> list[int] | str:
            if not options["tokenize"]:
                return super().apply_chat_template(turns, **options)
            ids = list(range(32))
            if self.fault == "prompt_id":
                ids[1] += 1  # Both prefix and full encoding change. Labels stay identical.
            if options.get("add_generation_prompt"):
                return ids[:4] if self.fault == "mask" else ids[:3]
            self.calls += 1
            if self.fault == "id" and turns[-1]["content"] == "unverified-0":
                ids[-1] += 1
            return ids

    tok = FixedWidth()
    path = _student(tmp_path, monkeypatch, tok, allow_model=True)
    out = tmp_path / "sweep"
    directory = ["--student-tokenizer", str(path)]
    assert s.main(_args(out, *directory), Router()) == 0
    sha = _manifest(out)["config"]["student_tokenizer_sha256"]
    digest = "--student-tokenizer-sha256"
    manifest = _build_custom_manifest(tmp_path / "built", MODELS, per_family=1)
    base = tmp_path / "base"
    export(base, [r for r in predictions(g.preflight(manifest)) if r["arm"] == "A"])
    trainer = _load_script("train_gym_lora")
    dest = tmp_path / "training"
    argv = [
        "train_gym_lora.py",
        "--manifest",
        str(manifest),
        "--base-predictions",
        str(base),
        "--max-steps",
        "8640",
        "--max-budget-usd",
        "25",
        "--usd-per-hour",
        "2",
        "--out",
        str(dest),
    ]

    def noop(*_args: object) -> None:
        pass

    monkeypatch.setattr(
        trainer,
        "signal",
        SimpleNamespace(SIGALRM=1, SIG_DFL=0, ITIMER_REAL=0, signal=noop, setitimer=noop),
    )
    trained: list[Any] = []

    def train(_gym: object, _config: Row, _out: Path, data: object) -> None:
        trained.append(data)

    monkeypatch.setattr(trainer, "train", train)
    capsys.readouterr()

    def run(*extra: str, error: str = "") -> None:
        monkeypatch.setattr(sys, "argv", [*argv, *extra])
        if error:
            with pytest.raises(SystemExit) as exc:
                trainer.main()
            err = capsys.readouterr().err
            assert exc.value.code == 2 and error in err
            assert "private tokenizer details" not in err and "Traceback" not in err
            assert not dest.exists() and not trained
        else:
            trainer.main()
            assert json.loads(capsys.readouterr().out)["student_tokenizer_sha256"] == sha

    with monkeypatch.context() as offline:
        offline.setitem(sys.modules, "transformers", None)
        run("--dry-run-plan", *directory, digest, sha)
        run("--dry-run-plan", *directory)
        run(digest, sha, error="requires --student-tokenizer")
        for invalid in ("F" * 64, "a" * 63, "z" * 64):
            run(*directory, digest, invalid, error="64 lowercase hex")
        run(*directory, digest, "0" * 64, error="digest mismatch")
        (path / "chat_template.jinja").write_text("new")
        run("--dry-run-plan", *directory, digest, sha, error="digest mismatch")
        (path / "chat_template.jinja").write_text(tok.chat_template)
    with monkeypatch.context() as loading:

        def mutate(directory: Path, *, local_files_only: bool, trust_remote_code: bool) -> Student:
            assert local_files_only is True and trust_remote_code is False
            (directory / "chat_template.jinja").write_text("new")
            return tok

        loading.setattr(sys.modules["transformers"].AutoTokenizer, "from_pretrained", mutate)
        run(*directory, digest, sha, error="changed")
        (path / "chat_template.jinja").write_text(tok.chat_template)
    with monkeypatch.context() as foreign:
        own = FixedWidth()

        def by_name(
            source: str | Path, *, local_files_only: bool, trust_remote_code: bool
        ) -> Student:
            assert local_files_only is True and trust_remote_code is False
            if str(source) == s.STUDENT and own.fault == "load":
                raise ImportError("private tokenizer details")
            return own if str(source) == s.STUDENT else tok

        foreign.setattr(sys.modules["transformers"].AutoTokenizer, "from_pretrained", by_name)
        for own.fault in ("id", "mask", "prompt_id"):
            run(*directory, digest, sha, error="unlike the student model")
        own.fault = "load"
        run(
            *directory,
            digest,
            sha,
            error="student model's own tokenizer: package missing or too old",
        )
        own.fault = ""
        own.calls = tok.calls = 0
        run(*directory, digest, sha)
        assert own.calls == tok.calls == 48
    pair = (list(range(32)), [-100] * 3 + list(range(3, 32)))
    assert trained == [{arm: [pair] * 16 for arm in "BCD"}]
    assert json.loads((dest / "plan.json").read_text())["student_tokenizer_sha256"] == sha


def test_train_uses_verified_data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    trainer = _load_script("train_gym_lora")
    torch = MagicMock()
    torch.randperm.return_value.tolist.return_value = [0]
    monkeypatch.setitem(sys.modules, "torch", torch)
    for name in ("peft", "transformers"):
        monkeypatch.setitem(sys.modules, name, MagicMock())
    ids, labels = [10, 11, 12], [-100, -100, 12]
    trainer.train(
        SimpleNamespace(), dict(runs=[dict(arm="C", seed=1)]), tmp_path, {"C": [(ids, labels)]}
    )
    assert (
        torch.tensor.call_args_list
        == [call([ids], device="cuda"), call([labels], device="cuda")] * trainer.EPOCHS
    )


@pytest.mark.parametrize("field", ["content", "reasoning_content"])
def test_escaping_template(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], field: str
) -> None:
    from html import escape

    class Escaping(Student):
        def apply_chat_template(self, turns: list[Row], **options: Any) -> list[int] | str:
            if turns[-1]["role"] == "assistant":
                turns = [*turns[:-1], {**turns[-1], field: escape(turns[-1][field])}]
            return super().apply_chat_template(turns, **options)

    path = _student(tmp_path, monkeypatch, Escaping())
    args = _args(tmp_path / "out", "--student-tokenizer", str(path))
    assert "chat template dropped" in _refused(args, capsys)


@pytest.mark.parametrize(
    ("error", "message"),
    [
        (ImportError, "missing or too old"),
        (RuntimeError, "RuntimeError"),
        (ValueError, "ValueError"),
    ],
)
@pytest.mark.parametrize("directory", [False, True])
def test_trainer_render_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    error: type[Exception],
    message: str,
    directory: bool,
) -> None:
    from test_gym_eval import MODELS, _build_custom_manifest, export, g, predictions

    class Broken(Student):
        def apply_chat_template(self, turns: list[Row], **options: Any) -> list[int] | str:
            raise error("private row text")

    path = _student(tmp_path, monkeypatch, Broken(), allow_model=True)
    if directory:

        def by_name(
            source: str | Path, *, local_files_only: bool, trust_remote_code: bool
        ) -> Student:
            assert local_files_only is True and trust_remote_code is False
            return Student() if str(source) == s.STUDENT else Broken()

        monkeypatch.setattr(sys.modules["transformers"].AutoTokenizer, "from_pretrained", by_name)
    trainer = _load_script("train_gym_lora")
    manifest = _build_custom_manifest(tmp_path / "built", MODELS, per_family=1)
    base = tmp_path / "base"
    export(base, [r for r in predictions(g.preflight(manifest)) if r["arm"] == "A"])
    for name in ("torch", "peft"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    monkeypatch.setattr(trainer, "signal", Mock())
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_gym_lora.py",
            "--manifest",
            str(manifest),
            "--base-predictions",
            str(base),
            "--max-steps",
            "8640",
            "--max-budget-usd",
            "25",
            "--usd-per-hour",
            "2",
            "--out",
            str(tmp_path / "training"),
            *(["--student-tokenizer", str(path)] if directory else []),
        ],
    )
    with pytest.raises(SystemExit) as exc:
        trainer.main()
    err = capsys.readouterr().err
    assert exc.value.code == 2 and message in err
    assert "private row text" not in err and "Traceback" not in err
    assert ("given directory" if directory else "student model's own tokenizer") in err
    if error is ImportError:
        assert "jinja2" in err


@pytest.mark.parametrize(
    ("field", "change"),
    [
        ("content", "fences"),
        ("content", "join"),
        ("content", "crlf"),
        ("content", "drop"),
        ("content", "double"),
        ("content", "indent"),
        ("reasoning_content", "join"),
        ("reasoning_content", "fences"),
        ("reasoning_content", "line ends"),
        ("reasoning_content", "drop"),
        ("reasoning_content", "double"),
        ("both", "trim"),
    ],
)
def test_multiline_template(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    field: str,
    change: str,
) -> None:
    class Rewriting(Student):
        def apply_chat_template(self, turns: list[Row], **options: Any) -> list[int] | str:
            if turns[-1]["role"] == "assistant":
                final = turns[-1].copy()
                for key in ("content", "reasoning_content") if field == "both" else (field,):
                    text: str = final[key]
                    final[key] = {
                        "fences": text.replace("```", ""),
                        "line ends": "\n".join(line.rstrip() for line in text.split("\n")),
                        "join": text.replace("\n", " "),
                        "crlf": text.replace("\n", "\r\n"),
                        "drop": text.replace("\\", ""),
                        "double": text.replace("\\", "\\\\"),
                        "indent": text.replace("    ", " "),
                        "trim": text.strip(),
                    }[change]
                turns = [*turns[:-1], final]
            return super().apply_chat_template(turns, **options)

    path = _student(tmp_path, monkeypatch, Rewriting())
    out = tmp_path / "out"
    args = _args(out, "--student-tokenizer", str(path))
    if change == "trim":
        assert s.main(args, Router()) == 0
        assert len(_rows(out)) == 16
    else:
        assert "chat template dropped" in _refused(args, capsys)


@pytest.mark.parametrize("role", ["system", "user"])
@pytest.mark.parametrize("answer", ["Answer", "Rules and Question"])
def test_dropped_prompt(role: str, answer: str) -> None:
    class DropsPrompt(Student):
        def apply_chat_template(self, turns: list[Row], **options: Any) -> list[int] | str:
            turns = [{**m, "content": ""} if m["role"] == role else m for m in turns]
            return super().apply_chat_template(turns, **options)

    messages = [
        dict(role="system", content="Rules"),
        dict(role="user", content="Question"),
        dict(role="assistant", content=answer, reasoning_content="why"),
    ]
    assert s.encode_chat(Student(), dict(messages=messages)).token_count > 0
    with pytest.raises(ValueError, match="chat template dropped prompt"):
        s.encode_chat(DropsPrompt(), dict(messages=messages))


@pytest.mark.parametrize("change", ["drop", "join", "escape", "truncate"])
def test_altered_sample_prompt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], change: str
) -> None:
    class RewritesUser(Student):
        def apply_chat_template(self, turns: list[Row], **options: Any) -> list[int] | str:
            text: str = turns[0]["content"]
            altered = {
                "drop": "",
                "join": text.replace("\n", " "),
                "escape": text.replace(">", "&gt;"),
                "truncate": text[:500],
            }[change]
            return super().apply_chat_template(
                [dict(turns[0], content=altered), *turns[1:]], **options
            )

    path = _student(tmp_path, monkeypatch, RewritesUser())
    args = _args(tmp_path / "out", "--student-tokenizer", str(path))
    assert "chat template dropped prompt" in _refused(args, capsys)


def test_blank_context(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    class DropsBlankContext(Student):
        def apply_chat_template(self, turns: list[Row], **options: Any) -> list[int] | str:
            if turns[-1]["role"] == "assistant":
                content = turns[-1]["content"].replace("\n \n", "\n")
                turns = [*turns[:-1], dict(turns[-1], content=content)]
            return super().apply_chat_template(turns, **options)

    path = _student(tmp_path, monkeypatch, DropsBlankContext())
    args = _args(tmp_path / "out", "--student-tokenizer", str(path))
    assert "chat template dropped answer" in _refused(args, capsys)
