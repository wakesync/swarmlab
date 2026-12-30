"""Bounds, descriptor ownership and fail-closed parsing in the unfrozen contract modules."""

from __future__ import annotations

import gc
import json
import os
import stat
from collections.abc import Callable, Generator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, cast

import pytest
from pydantic import ValidationError

from swarmlab.contracts import (
    Attempt,
    CohortRunPlan,
    CohortSpec,
    EvidenceLevel,
    LedgerIntegrityError,
    LedgerStore,
    MetricDirection,
    ModelInfo,
    ProblemSpec,
    SandboxKind,
    ToolStep,
    TrajectoryRecord,
    Verdict,
    VerificationReceipt,
    VerifierSpec,
    _bounded,
    compute_attempt_id,
    compute_frontier,
    compute_marginal_delta,
    compute_receipt_id,
    frontier,
    harness_policy,
    ledger_import,
    make_red_blue_plan,
    open_weight,
    preferences,
    replay_frontier,
    sha256_text,
    verify_frontier_determinism,
)
from swarmlab.contracts.harness_policy import (
    HarnessPolicy,
    load_harness_policy,
    loads_strict_json,
    read_regular_file,
    save_harness_policy_atomic,
    write_file_atomic,
)
from swarmlab.contracts.ledger_db import DB_NAME, append_batch, save_niche, transaction
from swarmlab.contracts.ledger_import import ensure_ledger, export_ledger, file_view
from swarmlab.contracts.pack_spec import PackSpecError, load_pack_spec, parse_pack_spec
from swarmlab.contracts.preferences import preference_lines

T0 = datetime(2026, 1, 1, tzinfo=UTC)
SHA = "a" * 40
MODEL = ModelInfo(family="toy", model_name="toy-1")


def _open_fds() -> int:
    return len(os.listdir("/proc/self/fd"))


@pytest.fixture(autouse=True)
def no_descriptor_leak() -> Generator[None]:
    gc.collect()
    before = _open_fds()
    yield
    assert _open_fds() <= before


def _fail(*_args: object, **_kwargs: object) -> None:
    raise OSError("injected")


def _problem(baseline: float | None = 10.0) -> ProblemSpec:
    return ProblemSpec(
        problem_id="toy",
        title="Toy",
        description="Toy problem.",
        repo_url="https://example.com/toy.git",
        base_sha=SHA,
        verifier=VerifierSpec(
            command=("python3", "verify.py"), metric_key="m", direction=MetricDirection.MINIMIZE
        ),
        baseline_metric=baseline,
    )


def _attempt(name: str) -> Attempt:
    draft = Attempt(
        attempt_id="0" * 64,
        problem_id="toy",
        base_sha=SHA,
        contributor_id="alice",
        model=MODEL,
        hypothesis=name,
        patch_diff=f"patch {name}",
        created_at=T0,
    )
    return draft.model_copy(update={"attempt_id": compute_attempt_id(draft)})


def _receipt(attempt: Attempt, metric: float, seconds: int) -> VerificationReceipt:
    draft = VerificationReceipt(
        receipt_id="0" * 64,
        attempt_id=attempt.attempt_id,
        problem_id="toy",
        verdict=Verdict.PASS,
        metric_value=metric,
        evidence_level=EvidenceLevel.REPLICATED,
        sandbox_kind=SandboxKind.DOCKER,
        security_acceptance=False,
        stdout_sha256=sha256_text(f"out {seconds}"),
        stderr_sha256=sha256_text("err"),
        duration_seconds=1.0,
        environment_digest=sha256_text("env"),
        replayed_from_base_sha=SHA,
        verified_at=T0 + timedelta(seconds=seconds),
    )
    return draft.model_copy(update={"receipt_id": compute_receipt_id(draft)})


def _trajectory(index: int, verdict: Verdict, metric: float | None) -> TrajectoryRecord:
    return TrajectoryRecord(
        trajectory_id=f"{index:064x}",
        attempt_id=f"{index:064x}",
        problem_id="toy",
        base_sha=SHA,
        prompt_sha256="b" * 64,
        model=MODEL,
        patch_diff=f"patch {index}",
        verdict=verdict,
        metric_value=metric,
        recorded_at=T0,
    )


def _file_ledger(root: Path) -> Path:
    """Two attempts and receipts in the one-file-per-record layout, with an artifact."""
    store = LedgerStore(root)
    store.save_problem(_problem())
    for seconds, (name, metric) in enumerate((("a", 8.0), ("b", 6.0)), 1):
        attempt = _attempt(name)
        store.save_attempt(attempt)
        store.save_receipt(_receipt(attempt, metric, seconds))
    (root / "trajectories").mkdir()
    (root / "trajectories" / "t.jsonl").write_text("{}\n")
    return root


def _db_ledger(root: Path) -> Path:
    ensure_ledger(_file_ledger(root), audit=True)
    return root


def _pack() -> dict[str, Any]:
    return {
        "kind": "swarmlab.pack_spec.v1",
        "problem_id": "video-eval-v1",
        "repo_pin": {
            "repo_url": "https://github.com/example/video-eval",
            "base_sha": SHA,
            "allowed_paths": ["pipeline/**"],
        },
        "verify": {
            "command": ["python3", "-B", "eval/verify.py"],
            "metric_key": "score",
            "direction": "maximize",
        },
        "baseline_metric": 0.75,
        "tags": ["video"],
    }


# _bounded --------------------------------------------------------------------


def test_read_accepts_the_exact_limit_and_a_symlinked_parent(tmp_path: Path) -> None:
    (tmp_path / "real").mkdir()
    (tmp_path / "real" / "data").write_bytes(b"1234")
    (tmp_path / "alias").symlink_to(tmp_path / "real", target_is_directory=True)
    assert _bounded.read_exact(tmp_path / "alias" / "data", 4) == b"1234"
    with pytest.raises(ValueError, match="exceeds 3 bytes"):
        _bounded.read_exact(tmp_path / "alias" / "data", 3)


def test_read_refuses_everything_but_a_regular_file(tmp_path: Path) -> None:
    (tmp_path / "data").write_bytes(b"x")
    (tmp_path / "link").symlink_to(tmp_path / "data")
    os.mkfifo(tmp_path / "fifo")
    before = _open_fds()
    with pytest.raises(OSError):
        _bounded.read_exact(tmp_path / "link", 8)
    for path in (tmp_path / "fifo", tmp_path):
        with pytest.raises(ValueError, match="not a regular file"):
            _bounded.read_exact(path, 8)
    assert _open_fds() == before


@pytest.mark.parametrize("limit", [True, 0, -1, 1.0, _bounded.MAX_FILE_BYTES + 1])
def test_read_refuses_an_invalid_limit(tmp_path: Path, limit: Any) -> None:
    (tmp_path / "data").write_bytes(b"x")
    with pytest.raises(ValueError, match="max_bytes"):
        _bounded.read_exact(tmp_path / "data", limit)


@pytest.mark.parametrize("name", ["fstat", "fdopen"])
def test_read_closes_the_descriptor_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    (tmp_path / "data").write_bytes(b"x")
    before = _open_fds()
    with monkeypatch.context() as patch:
        patch.setattr(os, name, _fail)
        with pytest.raises(OSError, match="injected"):
            _bounded.read_exact(tmp_path / "data", 8)
    assert _open_fds() == before


def test_read_refuses_a_file_that_grows(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "data"
    path.write_bytes(b"1")
    real = cast(Callable[..., Any], os.fdopen)

    def grow(*args: Any, **kwargs: Any) -> Any:
        with path.open("ab") as handle:
            handle.write(b"2")
        return real(*args, **kwargs)

    monkeypatch.setattr(os, "fdopen", grow)
    with pytest.raises(ValueError, match="changed"):
        _bounded.read_exact(path, 8)


def test_scan_counts_every_entry_and_sorts(tmp_path: Path) -> None:
    for name in ("b", "a", ".hidden"):
        (tmp_path / name).touch()
    assert [entry.name for entry in _bounded.scan(tmp_path, 3)] == [".hidden", "a", "b"]
    with pytest.raises(ValueError, match="exceeds 2 entries"):
        _bounded.scan(tmp_path, 2)


def test_scan_refuses_everything_but_a_real_directory(tmp_path: Path) -> None:
    real = tmp_path / "real"
    (real / "sub").mkdir(parents=True)
    (real / "sub" / "file").touch()
    (tmp_path / "link").symlink_to(real, target_is_directory=True)
    (tmp_path / "dangling").symlink_to(tmp_path / "absent")
    (tmp_path / "file").touch()
    os.mkfifo(tmp_path / "fifo")
    before = _open_fds()
    for name in ("link", "dangling", "file", "fifo"):
        with pytest.raises(OSError):
            _bounded.scan(tmp_path / name, 8)
    # Only the last component is refused, and entries stay usable after the close.
    (entry,) = _bounded.scan(tmp_path / "link" / "sub", 8)
    assert entry.name == "file" and entry.is_file(follow_symlinks=False)
    with pytest.raises(ValueError, match="exceeds 0 entries"):
        _bounded.scan(real, 0)
    assert _open_fds() == before


@pytest.mark.parametrize("name", ["fdopen", "fchmod", "fsync"])
def test_failed_write_new_removes_only_its_own_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    (tmp_path / "kept").write_bytes(b"old")
    with monkeypatch.context() as patch:
        patch.setattr(os, name, _fail)
        with pytest.raises(OSError, match="injected"):
            _bounded.write_new(tmp_path / "data", b"new", durable=True)
        with pytest.raises(FileExistsError):
            _bounded.write_new(tmp_path / "kept", b"new", durable=True)
    assert os.listdir(tmp_path) == ["kept"] and (tmp_path / "kept").read_bytes() == b"old"


def test_write_new_is_exclusive_and_ignores_the_umask(tmp_path: Path) -> None:
    path, link = tmp_path / "data", tmp_path / "link"
    link.symlink_to(tmp_path / "target")
    old = os.umask(0o077)
    try:
        _bounded.write_new(path, b"one", durable=True)
    finally:
        os.umask(old)
    assert stat.S_IMODE(path.stat().st_mode) == 0o644
    for target in (path, link):
        with pytest.raises(FileExistsError):
            _bounded.write_new(target, b"two", durable=False)
    assert path.read_bytes() == b"one" and not (tmp_path / "target").exists()


# harness_policy --------------------------------------------------------------


@pytest.mark.parametrize(
    "raw",
    [
        '{"x": NaN}',
        '{"x": Infinity}',
        '{"x": -Infinity}',
        '{"x": 1e999}',
        '{"x": [-1e999]}',
        '{"a": {"x": 1, "x": 2}}',
        '{"x": 1',
        "[" * 200_000,
    ],
)
def test_strict_json_refuses(raw: str) -> None:
    with pytest.raises(ValueError):
        loads_strict_json(raw, finite=True)
    if "1e999" not in raw:
        with pytest.raises(ValueError):
            loads_strict_json(raw)


def test_policy_file_refuses_an_overflowing_number(tmp_path: Path) -> None:
    path = tmp_path / "policy.json"
    path.write_text('{"temperature": 1e999}')
    with pytest.raises(ValueError, match="overflows"):
        load_harness_policy(path)
    path.write_text('{"temperature": 2e-1}')
    assert load_harness_policy(path).temperature == 0.2


def test_strict_json_keeps_scientific_notation(monkeypatch: pytest.MonkeyPatch) -> None:
    assert loads_strict_json('{"a": 1e-5, "b": 1e6, "c": -2.5E+3}', finite=True) == {
        "a": 1e-5,
        "b": 1e6,
        "c": -2500.0,
    }
    monkeypatch.setattr(harness_policy, "MAX_FILE_BYTES", 4)
    assert loads_strict_json("1234") == 1234
    with pytest.raises(ValueError, match="exceeds"):
        loads_strict_json("12345")


@pytest.mark.parametrize(
    "fields",
    [
        {"max_turns": True},
        {"max_turns": "6"},
        {"max_turns": 6.0},
        {"temperature": True},
        {"temperature": float("nan")},
        {"turn0_brief_enabled": 1},
        {"turn0_brief_enabled": "no"},
    ],
)
def test_policy_does_not_coerce(fields: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        HarnessPolicy(**fields)


def test_policy_round_trip_is_0644(tmp_path: Path) -> None:
    path = tmp_path / "policy.json"
    policy = HarnessPolicy(temperature=1, max_turns=9)
    save_harness_policy_atomic(path, HarnessPolicy())
    backup = save_harness_policy_atomic(path, policy)
    assert load_harness_policy(path) == policy and backup is not None
    assert {stat.S_IMODE(p.stat().st_mode) for p in (path, backup)} == {0o644}


@pytest.mark.parametrize("name", ["fdopen", "fchmod", "fsync", "replace"])
def test_failed_atomic_write_keeps_the_committed_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    path = tmp_path / "status.json"
    write_file_atomic(path, b"old")
    before = _open_fds()
    with monkeypatch.context() as patch:
        patch.setattr(os, name, _fail)
        with pytest.raises(OSError, match="injected"):
            write_file_atomic(path, b"new")
    assert _open_fds() == before
    assert path.read_bytes() == b"old" and os.listdir(tmp_path) == ["status.json"]


def test_atomic_write_refuses_unsafe_targets_and_oversize(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    os.mkfifo(tmp_path / "fifo")
    (tmp_path / "link").symlink_to(tmp_path / "absent")
    for name in ("fifo", "link"):
        with pytest.raises(ValueError):
            write_file_atomic(tmp_path / name, b"x")
    monkeypatch.setattr(harness_policy, "_MAX_WRITE_BYTES", 2)
    write_file_atomic(tmp_path / "ok", b"12")
    with pytest.raises(ValueError, match="exceeds"):
        write_file_atomic(tmp_path / "ok", b"123")
    assert (tmp_path / "ok").read_bytes() == b"12"


def test_policy_reader_limits(tmp_path: Path) -> None:
    path = tmp_path / "data"
    path.write_bytes(b"1234")
    assert read_regular_file(path, max_bytes=4) == b"1234"
    for limit in (3, True, 0):
        with pytest.raises(ValueError):
            read_regular_file(path, max_bytes=limit)
    with pytest.raises(ValueError, match="regular file"):
        read_regular_file(tmp_path, max_bytes=4)


# cohort ----------------------------------------------------------------------


def test_cohort_seeds_and_counts_are_bounded() -> None:
    plan = make_red_blue_plan("run", "arena", "m1", "m2", "local", shared_seed=2**63 - 1)
    assert CohortRunPlan.model_validate_json(plan.model_dump_json()) == plan
    with pytest.raises(ValidationError):
        CohortRunPlan.model_validate({**plan.model_dump(), "shared_seed": 2**63})
    with pytest.raises(ValidationError):
        CohortSpec.model_validate({**plan.cohorts[0].model_dump(), "seed_offset": 2**63})
    cohort = {**plan.cohorts[0].model_dump(), "agent_count": 1}
    many = [{**cohort, "cohort_id": f"c{i}"} for i in range(2001)]
    with pytest.raises(ValidationError, match="at most 2000"):
        CohortRunPlan.model_validate({**plan.model_dump(), "cohorts": many, "total_agents": 2000})


# frontier --------------------------------------------------------------------


def test_marginal_delta_refuses_wrong_types() -> None:
    assert compute_marginal_delta(MetricDirection.MINIMIZE, 10, 8) == 2
    cases = (
        ("minimize", 1.0, 2.0),
        (MetricDirection.MAXIMIZE, True, 2.0),
        (MetricDirection.MAXIMIZE, 1.0, True),
        (MetricDirection.MAXIMIZE, 1.0, "2"),
        (MetricDirection.MAXIMIZE, 1.0, 10**400),
        (MetricDirection.MAXIMIZE, float("nan"), 1.0),
    )
    for direction, best, candidate in cases:
        with pytest.raises(ValueError):
            compute_marginal_delta(cast(Any, direction), best, cast(Any, candidate))


def test_marginal_delta_refuses_an_integer_overflow() -> None:
    big = 10**308
    for direction, best, candidate in (
        (MetricDirection.MINIMIZE, big, -big),
        (MetricDirection.MAXIMIZE, -big, big),
    ):
        with pytest.raises(ValueError, match="marginal delta overflowed"):
            compute_marginal_delta(direction, best, candidate)
        assert compute_marginal_delta(direction, candidate, best) == 0.0


def test_frontier_bounds_records_and_permutations(monkeypatch: pytest.MonkeyPatch) -> None:
    attempts = [_attempt("a"), _attempt("b")]
    receipts = [_receipt(attempts[0], 8.0, 1), _receipt(attempts[1], 6.0, 2)]
    monkeypatch.setattr(frontier, "MAX_FRONTIER_RECORDS", 2)
    snapshot = verify_frontier_determinism(_problem(), attempts, receipts, permutations=3)
    assert snapshot.best_metric == 6.0
    for a, r in (([*attempts, _attempt("c")], receipts), (attempts, [*receipts, receipts[0]])):
        with pytest.raises(ValueError, match="exceeds 2 entries"):
            compute_frontier(_problem(), a, r)
    invalid: tuple[Any, ...] = (True, 1.5, -1, frontier.MAX_PERMUTATIONS + 1)
    for bad in invalid:
        with pytest.raises(ValueError, match="permutations"):
            verify_frontier_determinism(_problem(), attempts, receipts, permutations=bad)
    for seed in (2**63, -(2**200), 2**1024 - 1):
        assert verify_frontier_determinism(_problem(), attempts, receipts, seed=seed) == snapshot
    bad_seeds: tuple[Any, ...] = (True, 1.0, 2**1024)
    for bad in bad_seeds:
        with pytest.raises(ValueError, match="seed"):
            verify_frontier_determinism(_problem(), attempts, receipts, seed=bad)


def test_replay_checks_its_bounds_before_it_reads(tmp_path: Path) -> None:
    root = _file_ledger(tmp_path / "ledger")
    assert replay_frontier(LedgerStore(root), "toy").best_metric == 6.0
    with pytest.raises(ValueError, match="permutations"):
        replay_frontier(LedgerStore(tmp_path / "absent"), "toy", permutations=-1)


def test_total_credit_overflow_fails_closed() -> None:
    attempts = [_attempt("a"), _attempt("b")]
    receipts = [_receipt(attempts[0], 0.0, 1), _receipt(attempts[1], -1.7e308, 2)]
    with pytest.raises(ValueError, match="overflow"):
        compute_frontier(_problem(1.7e308), attempts, receipts)


# open_weight -----------------------------------------------------------------


def test_text_too_large_to_screen_counts_as_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(open_weight, "_MAX_SCREEN_CHARS", 8)
    assert not open_weight.is_closed_model("qwen3-8b")
    assert open_weight.is_closed_model("qwen3-32b")
    assert open_weight.is_closed_model("gpt-5")
    assert open_weight.open_identity("qwen/" + "q" * 300) is None


# pack_spec -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("section", "field", "good", "bad"),
    [
        ("repo_pin", "allowed_paths", [f"p{i}" for i in range(4096)], ["p"] * 4097),
        ("repo_pin", "frozen_paths", [f"f{i}" for i in range(4096)], ["f"] * 4097),
        ("verify", "command", ["x"] * 4096, ["x"] * 4097),
        ("verify", "command", ["x" * 131_071], ["x" * 131_072]),
        ("verify", "command", ["\u00e9" * 65_535], ["\u00e9" * 65_536]),
        ("verify", "command", ["x" * 131_071] * 8, ["x" * 131_071] * 9),
        ("verify", "required_schema_keys", [f"k{i}" for i in range(1024)], ["k"] * 1025),
        ("verify", "required_schema_keys", ["k" * 1024], ["k" * 1025]),
        (None, "tags", [f"t{i}" for i in range(1024)], ["t"] * 1025),
        (None, "tags", ["t" * 1024], ["t" * 1025]),
    ],
    ids=range(10),
)
def test_pack_collections_are_bounded(
    section: str | None, field: str, good: list[str], bad: list[str]
) -> None:
    payload = _pack()
    target = payload if section is None else payload[section]
    target[field] = good
    parse_pack_spec(payload)
    target[field] = bad
    with pytest.raises(PackSpecError, match="exceeds"):
        parse_pack_spec(payload)


def test_pack_text_is_bounded_and_strict(tmp_path: Path) -> None:
    text = json.dumps(_pack())
    padded = text + " " * (256 * 1024 - len(text))
    assert parse_pack_spec(padded) == parse_pack_spec(_pack())
    with pytest.raises(PackSpecError, match="exceeds"):
        parse_pack_spec(padded + " ")
    # An explicit larger file limit still works.
    path = tmp_path / "pack.json"
    path.write_text(padded + " ")
    assert load_pack_spec(path, max_bytes=1 << 20) == parse_pack_spec(text)
    with pytest.raises(PackSpecError, match="exceeds"):
        load_pack_spec(path)
    for bad in (True, 0, _bounded.MAX_FILE_BYTES + 1):
        with pytest.raises(PackSpecError, match="max_bytes"):
            load_pack_spec(path, max_bytes=bad)
    assert parse_pack_spec(text.replace("0.75", "7.5e-1")).baseline_metric == 0.75
    for number in ("1e999", "NaN", "true"):
        with pytest.raises(PackSpecError):
            parse_pack_spec(text.replace("0.75", number))
    with pytest.raises(PackSpecError, match="fields"):
        parse_pack_spec({**_pack(), **{f"x{i}": 0 for i in range(64)}})


# preferences -----------------------------------------------------------------


def test_preference_bounds(monkeypatch: pytest.MonkeyPatch) -> None:
    rows = [
        _trajectory(1, Verdict.PASS, 1.0),
        _trajectory(2, Verdict.PASS, 2.0),
        _trajectory(3, Verdict.FAIL, None),
    ]
    lines = preference_lines(rows, MetricDirection.MINIMIZE)
    assert len(lines) == 3 and json.loads(lines[2])["metric_margin"] == 1.0
    for name, limit in (
        ("MAX_PREFERENCE_RECORDS", 3),
        ("MAX_PREFERENCE_PAIRS", 3),
        ("MAX_PREFERENCE_CHARS", sum(map(len, lines))),
    ):
        with monkeypatch.context() as patch:
            patch.setattr(preferences, name, limit)
            assert preference_lines(rows, MetricDirection.MINIMIZE) == lines
            patch.setattr(preferences, name, limit - 1)
            with pytest.raises(ValueError, match="exceed"):
                preference_lines(rows, MetricDirection.MINIMIZE)


def test_preference_output_is_refused_before_every_pair_is_built(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = [_trajectory(1, Verdict.PASS, 1.0)]
    turn = ToolStep(
        step_index=0,
        tool_name="llm.turn",
        input_summary="",
        output_summary="",
        reasoning_content="because",
    )
    rows += [
        _trajectory(index, Verdict.FAIL, None).model_copy(update={"steps": (turn,)})
        for index in range(2, 52)
    ]
    sizes = [len(line) for line in preference_lines(rows, MetricDirection.MINIMIZE)]
    assert len(sizes) == 50
    # Building a payload screens the loser's one turn, so this counts payloads built.
    built: list[str] = []

    def screen(text: str) -> bool:
        built.append(text)
        return False

    monkeypatch.setattr(preferences, "has_credential_marker", screen)
    monkeypatch.setattr(preferences, "MAX_PREFERENCE_CHARS", sum(sizes[:2]))
    with pytest.raises(ValueError, match="preference output exceeds"):
        preference_lines(rows, MetricDirection.MINIMIZE)
    assert len(built) == 3


def test_preferences_refuse_bad_directions_and_numbers() -> None:
    good, other = _trajectory(1, Verdict.PASS, 1e308), _trajectory(2, Verdict.PASS, -1e308)
    with pytest.raises(ValueError, match="direction"):
        preference_lines([good], cast(Any, {"toy": "maximize"}))
    with pytest.raises(ValueError, match="overflow"):
        preference_lines([good, other], MetricDirection.MAXIMIZE)
    with pytest.raises(ValueError):
        preference_lines(
            [good, _trajectory(3, Verdict.FAIL, float("nan"))], MetricDirection.MAXIMIZE
        )


# ledger_import ---------------------------------------------------------------


def test_import_and_export_round_trip(tmp_path: Path) -> None:
    root = _db_ledger(tmp_path / "ledger")
    (tmp_path / "real").mkdir()
    (tmp_path / "alias").symlink_to(tmp_path / "real", target_is_directory=True)
    out = tmp_path / "alias" / "out"
    out.mkdir(mode=0o700)
    assert stat.S_IMODE(out.stat().st_mode) == 0o700
    export_ledger(root, out)
    assert stat.S_IMODE(out.stat().st_mode) == 0o700
    for kind in ("problems", "attempts", "receipts", "trajectories"):
        assert {p.name: p.read_bytes() for p in (out / kind).iterdir()} == {
            p.name: p.read_bytes() for p in (root / kind).iterdir()
        }
    assert os.listdir(tmp_path / "real") == ["out"]
    assert {stat.S_IMODE(p.stat().st_mode) for p in (out / "receipts").iterdir()} == {0o644}
    assert replay_frontier(LedgerStore(out), "toy") == replay_frontier(LedgerStore(root), "toy")
    with file_view(root) as view:
        assert len(list((view / "receipts").iterdir())) == 2


def _link(path: Path) -> None:
    path.symlink_to(path.parent / "elsewhere")


def _directory(path: Path) -> None:
    path.mkdir()


@pytest.mark.parametrize("make", [_link, os.mkfifo, _directory])
@pytest.mark.parametrize("kind", ["problems", "attempts", "receipts", "relay"])
def test_import_refuses_a_record_that_is_not_a_file(
    tmp_path: Path, kind: str, make: Callable[[Path], None]
) -> None:
    root = _file_ledger(tmp_path / "ledger")
    (root / kind).mkdir(exist_ok=True)
    make(root / kind / "odd.json")
    with pytest.raises(LedgerIntegrityError, match="not a regular file"):
        ensure_ledger(root)
    assert not (root / DB_NAME).exists()


def _file(path: Path) -> None:
    path.write_bytes(b"x")


def _link_to_directory(path: Path) -> None:
    target = path.parent.parent / "outside"
    target.mkdir()
    (target / "secret.json").write_text("{}")
    path.symlink_to(target, target_is_directory=True)


@pytest.mark.parametrize("make", [_link_to_directory, _link, _file, os.mkfifo])
@pytest.mark.parametrize("kind", ["problems", "attempts", "receipts", "relay"])
def test_import_refuses_a_record_directory_that_is_not_one(
    tmp_path: Path, kind: str, make: Callable[[Path], None]
) -> None:
    root = _file_ledger(tmp_path / "ledger")
    if kind != "relay":
        (root / kind).rename(tmp_path / "moved")
    make(root / kind)
    with pytest.raises(LedgerIntegrityError, match="not a directory"):
        ledger_import._old_files(root)
    with pytest.raises(LedgerIntegrityError, match="not a directory"):
        ensure_ledger(root)
    assert not (root / DB_NAME).exists()


def test_import_accepts_absent_directories_and_a_symlinked_root(tmp_path: Path) -> None:
    (tmp_path / "empty").mkdir()
    assert ledger_import._old_files(tmp_path / "empty") == {}
    root = _file_ledger(tmp_path / "ledger")
    (tmp_path / "alias").symlink_to(root, target_is_directory=True)
    ensure_ledger(tmp_path / "alias", audit=True)
    assert (root / DB_NAME).exists()


@pytest.mark.parametrize("name", ["MAX_ENTRIES", "MAX_RECORD_BYTES", "MAX_LEDGER_BYTES"])
def test_import_bounds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    root = _file_ledger(tmp_path / "ledger")
    with monkeypatch.context() as patch:
        patch.setattr(ledger_import, name, 1)
        with pytest.raises(LedgerIntegrityError, match="exceed"):
            ensure_ledger(root)
    assert not (root / DB_NAME).exists()
    ensure_ledger(root, audit=True)


def test_import_refuses_a_truncated_record_or_relay(tmp_path: Path) -> None:
    root = _file_ledger(tmp_path / "ledger")
    record = next((root / "receipts").iterdir())
    raw = record.read_bytes()
    record.write_bytes(raw[:-10])
    with pytest.raises(LedgerIntegrityError):
        ensure_ledger(root)
    record.write_bytes(raw)
    (root / "relay").mkdir()
    (root / "relay" / "toy.json").write_text('[["x"')
    with pytest.raises(ValueError, match="relay"):
        ensure_ledger(root)


@pytest.mark.parametrize("timeout", [float("nan"), float("inf"), -1.0, True, 10**400, "5", None])
def test_import_refuses_an_unbounded_wait(tmp_path: Path, timeout: Any) -> None:
    with pytest.raises(ValueError, match="timeout"):
        ensure_ledger(tmp_path, timeout=timeout)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("name", ["MAX_ENTRIES", "MAX_LEDGER_BYTES"])
def test_export_bounds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    root = _db_ledger(tmp_path / "ledger")
    monkeypatch.setattr(ledger_import, name, 1)
    with pytest.raises(ValueError, match="exceeds"):
        export_ledger(root, tmp_path / "out")
    assert os.listdir(tmp_path) == ["ledger"]


@pytest.mark.parametrize("table", ["records", "batches", "niches"])
@pytest.mark.parametrize("stored", ["zeroblob(8193)", "CAST(zeroblob(8193) AS TEXT)"])
def test_export_refuses_an_oversized_row_before_it_loads_any(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, table: str, stored: str
) -> None:
    root = _db_ledger(tmp_path / "ledger")
    monkeypatch.setattr(ledger_import, "MAX_RECORD_BYTES", 8192)
    export_ledger(root, tmp_path / "fits")
    column = "receipt_ids" if table == "batches" else "body"
    with transaction(root, write=True) as db:
        save_niche(db, "niche.json", b"{}")
        # One row only, so the total stays far below the ledger limit.
        db.execute(
            f"UPDATE {table} SET {column}={stored} WHERE rowid=(SELECT min(rowid) FROM {table})"
        )
    with pytest.raises(ValueError, match=f"row in {table} exceeds 8192 bytes"):
        export_ledger(root, tmp_path / "out")
    assert sorted(os.listdir(tmp_path)) == ["fits", "ledger"]


def test_export_refuses_a_relay_file_its_importer_would_refuse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _db_ledger(tmp_path / "ledger")
    attempt = _attempt("a")
    receipt_id = _receipt(attempt, 8.0, 1).receipt_id
    with transaction(root, write=True) as db:
        for index in range(100):
            append_batch(db, f"extra:{index}", "toy", attempt.attempt_id, [receipt_id])
    export_ledger(root, tmp_path / "full")
    relay = (tmp_path / "full" / "relay" / "toy.json").read_bytes()
    batches = json.loads(relay)
    assert len(batches) == 102 and relay == json.dumps(batches).encode()
    # Every row fits, and so does the relay file at exactly the limit.
    monkeypatch.setattr(ledger_import, "MAX_RECORD_BYTES", len(relay))
    export_ledger(root, tmp_path / "exact")
    ensure_ledger(tmp_path / "exact", audit=True)
    monkeypatch.setattr(ledger_import, "MAX_RECORD_BYTES", len(relay) - 1)
    with pytest.raises(ValueError, match=r"relay file relay/toy\.json exceeds"):
        export_ledger(root, tmp_path / "out")
    assert sorted(os.listdir(tmp_path)) == ["exact", "full", "ledger"]


def test_export_total_counts_records_relay_and_niches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _db_ledger(tmp_path / "ledger")
    niche = b"n" * 200
    with transaction(root, write=True) as db:
        save_niche(db, "niche.json", niche)
    export_ledger(root, tmp_path / "full")
    kinds = ("problems", "attempts", "receipts", "relay")
    files = [path for kind in kinds for path in (tmp_path / "full" / kind).iterdir()]
    assert len(files) == 6
    total = sum(path.stat().st_size for path in files) + len(niche)
    monkeypatch.setattr(ledger_import, "MAX_LEDGER_BYTES", total)
    export_ledger(root, tmp_path / "exact")
    assert (tmp_path / "exact" / "niche.json").read_bytes() == niche
    ensure_ledger(tmp_path / "exact", audit=True)
    assert replay_frontier(LedgerStore(tmp_path / "exact"), "toy").best_metric == 6.0
    # The stored rows still fit, so only the check of the assembled files can refuse.
    monkeypatch.setattr(ledger_import, "MAX_LEDGER_BYTES", total - 1)
    with transaction(root) as db:
        ledger_import._check_table_sizes(db)
    with pytest.raises(LedgerIntegrityError, match="exported ledger files exceed"):
        export_ledger(root, tmp_path / "out")
    assert sorted(os.listdir(tmp_path)) == ["exact", "full", "ledger"]


@pytest.mark.parametrize(
    "sql",
    [
        "UPDATE records SET body=1000000 WHERE kind='receipts'",
        "UPDATE records SET id='../../escape' WHERE kind='problems'",
        "UPDATE records SET kind='../escape' WHERE kind='problems'",
        "UPDATE batches SET problem_id='../../escape'",
        "UPDATE batches SET receipt_ids='[1]'",
        "UPDATE batches SET receipt_ids='[\"a\"'",
        "UPDATE niches SET body=1000000",
    ],
)
def test_export_refuses_corrupt_rows_before_it_writes(tmp_path: Path, sql: str) -> None:
    root = _db_ledger(tmp_path / "ledger")
    with transaction(root, write=True) as db:
        save_niche(db, "niche.json", b"{}")
        db.execute(sql)
    with pytest.raises((LedgerIntegrityError, ValueError)):
        export_ledger(root, tmp_path / "deep" / "out")
    assert os.listdir(tmp_path) == ["ledger"]


@pytest.mark.parametrize("name", ["fsync", "rename"])
def test_failed_export_leaves_no_partial_ledger(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    root = _db_ledger(tmp_path / "ledger")
    with monkeypatch.context() as patch:
        patch.setattr(os, name, _fail)
        with pytest.raises(OSError, match="injected"):
            export_ledger(root, tmp_path / "out")
    assert os.listdir(tmp_path) == ["ledger"]
    export_ledger(root, tmp_path / "out")


def test_export_refuses_the_current_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _db_ledger(tmp_path / "ledger")
    (tmp_path / "out").mkdir()
    monkeypatch.chdir(tmp_path / "out")
    with pytest.raises(ValueError, match="current directory"):
        export_ledger(root, Path())


@pytest.mark.parametrize("make", [_link, os.mkfifo])
def test_export_refuses_special_artifacts(tmp_path: Path, make: Callable[[Path], None]) -> None:
    root = _db_ledger(tmp_path / "ledger")
    make(root / "trajectories" / "odd.jsonl")
    with pytest.raises(ValueError, match="not a regular file"):
        export_ledger(root, tmp_path / "out")
    assert os.listdir(tmp_path) == ["ledger"]


@pytest.mark.parametrize("make", [_link_to_directory, _link, _file, os.mkfifo])
@pytest.mark.parametrize("kind", ["trajectories", "transcripts"])
def test_export_refuses_an_artifact_directory_that_is_not_one(
    tmp_path: Path, kind: str, make: Callable[[Path], None]
) -> None:
    root = _db_ledger(tmp_path / "ledger")
    if kind == "trajectories":
        (root / kind).rename(root / "moved")
    make(root / kind)
    before = sorted(os.listdir(tmp_path))
    with pytest.raises(LedgerIntegrityError, match="not a directory"):
        export_ledger(root, tmp_path / "out")
    assert sorted(os.listdir(tmp_path)) == before


def test_artifact_tree_is_bounded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = tmp_path / "source"
    (source / "a" / "b").mkdir(parents=True)
    (source / "a" / "b" / "file").write_bytes(b"x")
    ledger_import._share_tree(source, tmp_path / "ok", durable=False)
    assert (tmp_path / "ok" / "a" / "b" / "file").read_bytes() == b"x"
    for name in ("MAX_ARTIFACT_DEPTH", "MAX_ENTRIES"):
        with monkeypatch.context() as patch:
            patch.setattr(ledger_import, name, 2)
            with pytest.raises(ValueError):
                ledger_import._share_tree(source, tmp_path / name, durable=False)


def test_artifacts_are_copied_when_they_cannot_be_linked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _db_ledger(tmp_path / "ledger")
    monkeypatch.setattr(os, "link", _fail)
    export_ledger(root, tmp_path / "out")
    source, copy = (tmp_path / d / "trajectories" / "t.jsonl" for d in ("ledger", "out"))
    assert copy.read_bytes() == source.read_bytes() and not copy.samefile(source)


def test_policy_private_create_and_replace(tmp_path: Path) -> None:
    path = tmp_path / "private"
    old = os.umask(0o077)
    try:
        write_file_atomic(path, b"old")
    finally:
        os.umask(old)
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    write_file_atomic(path, b"new")
    assert stat.S_IMODE(path.stat().st_mode) == 0o600


def test_private_policy_backup(tmp_path: Path) -> None:
    path = tmp_path / "policy.json"
    save_harness_policy_atomic(path, HarnessPolicy())
    path.chmod(0o600)
    old = os.umask(0o022)
    try:
        backup = save_harness_policy_atomic(path, HarnessPolicy(max_turns=9))
    finally:
        os.umask(old)
    assert backup is not None
    assert backup == tmp_path / "policy.json.bak"
    assert {stat.S_IMODE(p.stat().st_mode) for p in (path, backup)} == {0o600}


def test_export_special_bits(tmp_path: Path) -> None:
    out = tmp_path / "out"
    out.mkdir()
    out.chmod(0o3770)
    with ledger_import._staged(out, durable=False):
        pass
    assert stat.S_IMODE(out.stat().st_mode) == 0o3770


def test_readonly_export_cleanup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    out = tmp_path / "out"
    out.mkdir(mode=0o500)

    def fail(src: Path, dst: Path) -> None:
        assert stat.S_IMODE(src.stat().st_mode) == 0o500
        raise OSError("rename failed")

    monkeypatch.setattr(os, "rename", fail)
    with (
        pytest.raises(OSError, match="rename failed"),
        ledger_import._staged(out, durable=False) as stage,
    ):
        (stage / "file").touch()
    assert list(tmp_path.iterdir()) == [out]
