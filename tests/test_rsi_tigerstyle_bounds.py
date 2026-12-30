"""Regression tests for RSI artifact ownership, bounds and fail-closed parsing."""

import json
import os
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml

from swarmlab.rsi import _bounded, bakeoff, controlled_ab
from swarmlab.rsi.ab_report_verifier import _jsonl
from swarmlab.rsi.bakeoff import _files, _json, _lines
from swarmlab.rsi.cluster_eval import WorkerFault, parse_cpu_verdict, parse_ticket_outputs
from swarmlab.rsi.hard_eval_suite import (
    BoxTask,
    FsmTask,
    PipelineTask,
    build_hard_eval_suite,
    paired_lower_bound,
)
from swarmlab.rsi.policy_archive import PolicyArchive


@pytest.mark.parametrize(
    "raw",
    [
        b'{"x":NaN}',
        b'{"x":Infinity}',
        b'{"x":-Infinity}',
        b'{"x":1e400}',
        b'{"o":{"x":1,"x":2}}',
        b"{",
        b"[]",
        b"\xff",
        b"",
    ],
)
def test_bad_artifacts(tmp_path: Path, raw: bytes) -> None:
    path = tmp_path / "artifact"
    path.write_bytes(raw)
    with pytest.raises(ValueError):
        _json(path)
    path.write_bytes(b"{}\n" + raw + b"\n{}\n")
    with pytest.raises(ValueError):
        list(_lines(path, sealed=True))


def test_log_bounds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "events"
    monkeypatch.setattr(bakeoff, "MAX_ROWS", 2)
    monkeypatch.setattr(bakeoff, "MAX_LINE", 3)
    path.write_bytes(b"{}\n{}\n")
    assert list(_lines(path, sealed=True)) == [{}, {}]
    for data in (b"{}\n" * 3, b"{} \n", b"{}\n{}"):
        path.write_bytes(data)
        with pytest.raises(ValueError):
            list(_lines(path, sealed=True))
    with pytest.raises(ValueError):
        list(_jsonl(b'{"kind":"a","ts_ms":1}'))


def test_scans_count_unrelated_entries(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(bakeoff, "MAX_ENTRIES", 2)
    target = tmp_path / "a.json"
    target.touch()
    (tmp_path / "ignore").touch()
    assert list(_files(tmp_path)) == [target]
    (tmp_path / "other").touch()
    with pytest.raises(ValueError):
        list(_files(tmp_path))


def test_target_only(tmp_path: Path) -> None:
    folder = tmp_path / "parent"
    folder.symlink_to(tmp_path, target_is_directory=True)
    path = folder / "data"
    _bounded.publish(path, "{}")
    assert _bounded.read(path, 2) == b"{}"
    for limit in (True, 0, 1, 257 << 20):
        with pytest.raises(ValueError):
            _bounded.read(path, limit)
    link = tmp_path / "link"
    link.symlink_to(path)
    with pytest.raises(OSError):
        _bounded.read(link, 2)
    with pytest.raises(ValueError):
        _bounded.publish(link, "bad")
    assert path.read_bytes() == b"{}"


@pytest.mark.parametrize("failure", ["fdopen", "fstat", "fifo"])
def test_fd_closes(tmp_path: Path, failure: str) -> None:
    path = tmp_path / "file"
    if failure == "fifo":
        os.mkfifo(path)
    else:
        path.touch()
    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
    with patch.object(
        os, "fdopen" if failure == "fifo" else failure, side_effect=OSError
    ) as mocked:
        with (
            pytest.raises(ValueError if failure == "fifo" else OSError),
            _bounded.regular(fd, "rb"),
        ):
            pytest.fail("bad descriptor accepted")
        if failure == "fifo":
            mocked.assert_not_called()
    with pytest.raises(OSError):
        os.fstat(fd)


@pytest.mark.parametrize("failure", ["fdopen", "fstat", "replace", "fsync"])
def test_atomic_failures(tmp_path: Path, failure: str) -> None:
    path = tmp_path / "committed"
    _bounded.publish(path, "old", exclusive=True)
    with pytest.raises(FileExistsError):
        _bounded.publish(path, "bad", exclusive=True)
    with patch.object(os, failure, side_effect=OSError), pytest.raises(OSError):
        _bounded.publish(path, "new")
    assert list(tmp_path.iterdir()) == [path]
    assert path.read_bytes() == b"old"
    assert path.stat().st_mode & 0o777 == 0o644


def test_stat_error_preserves_old(tmp_path: Path) -> None:
    path = tmp_path / "report"
    path.write_bytes(b"old")
    with patch.object(Path, "lstat", side_effect=PermissionError), pytest.raises(PermissionError):
        _bounded.publish(path, "new")
    assert path.read_bytes() == b"old"


def test_sparse_file(tmp_path: Path) -> None:
    path = tmp_path / "archive"
    with path.open("wb") as stream:
        stream.truncate(17 << 20)
    with pytest.raises(ValueError, match="size limit"):
        PolicyArchive.load(path)
    with pytest.raises(ValueError, match="byte limit"):
        _json(path)


@pytest.mark.parametrize("n", [True, 0, 4097])
def test_count_bounds(n: int) -> None:
    with pytest.raises(ValueError):
        bakeoff.Arm(name="A", model="a", max_turns=n)
    with pytest.raises(ValueError):
        bakeoff.paired_test([1.0], min_nonzero_pairs=n)
    with pytest.raises(ValueError):
        build_hard_eval_suite(replicates=n)
    with pytest.raises(ValueError):
        controlled_ab.sign_test([n] if n else [1] * 4097)


def test_numeric_work() -> None:
    for samples in (True, 1_000_001):
        with pytest.raises(ValueError):
            paired_lower_bound([[1.0]], confidence=0.95, samples=samples, seed=0)
    with pytest.raises(ValueError):
        paired_lower_bound([[1.0] * 101], confidence=0.95, samples=1_000_000, seed=0)
    for value in (True, float("inf"), float("nan")):
        with pytest.raises(ValueError):
            bakeoff.paired_test([value])
        with pytest.raises(ValueError):
            bakeoff.Pack(name="a", problem="a", baseline=value)
    assert paired_lower_bound([[1.0]], confidence=0.95, samples=1, seed=0) == 1


def test_task_limits() -> None:
    with pytest.raises(ValueError, match="grid size"):
        BoxTask(shape=(65537,), low=(0,), high=(1,), offset=1, failing=((0,),))
    with pytest.raises(ValueError, match="pipeline size"):
        PipelineTask(
            modulus=3,
            reference=((1, 1),) * 2,
            initial=((1, 0),) * 2,
            samples=(0, 1),
            row_padding=1 << 20,
        )
    with pytest.raises(ValueError, match="automaton size"):
        FsmTask(symbols=1, reference=(1, 0), initial=(0, 0), words=((0,) * 65537,))


def test_cluster_reports() -> None:
    for n in (True, 50001):
        with pytest.raises(WorkerFault):
            parse_ticket_outputs("[null]", n, 0)
        with pytest.raises(WorkerFault, match="repetition"):
            parse_cpu_verdict("{}", n)
    for value in ('{"value":1,"value":2}', '{"value":1e400}'):
        with pytest.raises(WorkerFault):
            parse_ticket_outputs(f"[{value}]", 1, 1)


def test_run_directory_alias_and_outputs(tmp_path: Path) -> None:
    alias = tmp_path / "alias"
    alias.symlink_to(tmp_path, target_is_directory=True)
    bakeoff.write_report({"arms": {}}, alias)
    assert _json(tmp_path / "report.json") == {"arms": {}}
    from swarmlab.rsi.rsi_report import build_rsi_report

    (tmp_path / "status.json").write_text("{}")
    assert build_rsi_report(alias).sources[0].state == "read"


def test_sqlite_limits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import sqlite3
    from contextlib import closing

    job = bakeoff.Job(
        run_id="trial",
        arm="a",
        pack="p",
        seed=1,
        budget=1,
        directory=tmp_path,
        models=("a",),
        argv=(),
    )
    with closing(sqlite3.connect(tmp_path / "telemetry.sqlite")) as db:
        db.execute("CREATE TABLE events(seq INTEGER PRIMARY KEY,event_json TEXT,event_sha256 TEXT)")
        db.executemany(
            "INSERT INTO events VALUES(?,?,?)",
            [(1, '{"event_sha256":"a"}', "a"), (2, '{"event_sha256":"b"}', "b")],
        )
        db.commit()
    assert len(list(bakeoff.pool_events(job))) == 2
    exported, stored = tmp_path / "events.jsonl", tmp_path / "telemetry.sqlite"
    exported.write_bytes(b"{}\n" * 50_001)
    assert len(list(bakeoff.pool_events(job))) == 2  # The database decides.
    stored.rename(tmp_path / "kept")
    assert sum(1 for _ in bakeoff.pool_events(job)) == 50_001
    exported.unlink()
    (tmp_path / "kept").rename(stored)
    for suffix in ("wal", "shm", "journal"):
        sidecar = tmp_path / f"telemetry.sqlite-{suffix}"
        sidecar.touch()
        with pytest.raises(ValueError, match="uncheckpointed"):
            list(bakeoff.pool_events(job))
        sidecar.unlink()
    monkeypatch.setattr(bakeoff, "MAX_ROWS", 1)
    with pytest.raises(ValueError, match="limit"):
        list(bakeoff.pool_events(job))
    stored.unlink()
    exported.write_bytes(b'{}\n{"torn":')
    with pytest.raises(ValueError):
        list(bakeoff.pool_events(job))


def test_job_and_rotation_limits() -> None:
    arms = (bakeoff.Arm(name="a", model="a"), bakeoff.Arm(name="b", model="b"))
    packs = (bakeoff.Pack(name="one", problem="one", baseline=1),)
    with pytest.raises(ValueError, match="job limit"):
        bakeoff.Spec(arms=arms, packs=packs, pools_per_arm=2049, budget_per_arm_equiv_usd=1)
    with pytest.raises(ValueError, match="rotation"):
        bakeoff.Arm(name="a", mix={"a": 512, "b": 1}).rotation(1)
    with pytest.raises(ValueError):
        bakeoff.Spec(
            arms=arms, packs=packs, pools_per_arm=1, seeds=(True,), budget_per_arm_equiv_usd=1
        )
    with pytest.raises(ValueError):
        bakeoff.Pack(name="one", problem="one", baseline=1, min_delta=True)


def test_event_stream_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    from itertools import repeat

    pack = controlled_ab.Pack(problem="p", witness="w", content_sha256="a" * 64)
    digest = controlled_ab.digest(pack.model_dump())
    design = controlled_ab.Design(
        arm_x="x",
        arm_y="y",
        problem_pack=pack,
        pack_lock_sha256=digest,
        seeds=(1,),
        max_cost_usd=1,
        max_tokens=1,
        max_wall_seconds=1,
        max_witness_calls=1,
        baseline=0,
    )
    event = controlled_ab.Event(
        seed=1,
        arm="x",
        pack_lock_sha256=digest,
        step=0,
        cost_usd=0,
        tokens=0,
        witness_calls=0,
        wall_seconds=0,
        verified_score=None,
        verified=False,
        receipt_id="id",
    )
    monkeypatch.setattr(controlled_ab, "MAX_EVENTS", 1)
    with pytest.raises(ValueError, match="event limit"):
        controlled_ab.run(design, lambda _design, _seed, _arm: repeat(event, 2))


def test_config_strict_counts() -> None:
    from swarmlab.rsi.cluster_eval import FirecrackerEvaluator, WorkerClient
    from swarmlab.rsi.hard_eval_suite import HardEvalConfig

    with pytest.raises(ValueError):
        HardEvalConfig(bootstrap_seed=True)
    client = WorkerClient("http://127.0.0.1:1", "a" * 32)
    with pytest.raises(ValueError):
        FirecrackerEvaluator([client], attempts=True)
    with pytest.raises(ValueError):
        FirecrackerEvaluator([client], per_node=4097)
    with pytest.raises(ValueError):
        FirecrackerEvaluator([client], busy_wait_s=float("nan"))


def _spec() -> bakeoff.Spec:
    return bakeoff.Spec.model_validate(
        yaml.safe_load("""
arms: [{name: a, model: a}, {name: b, model: b}]
packs: [{name: p, problem: p, baseline: 1e6, min_delta: 1e-3, noise_floor_ratio: 1e-4}]
alpha: 1e-2
budget_per_arm_equiv_usd: 1e2
""")
    )


def test_scientific_numbers() -> None:
    spec = _spec()
    pack = spec.packs[0]
    assert (
        pack.baseline,
        pack.min_delta,
        pack.noise_floor_ratio,
        spec.alpha,
        spec.budget_per_arm_equiv_usd,
    ) == (1e6, 1e-3, 1e-4, 0.01, 100)
    data = spec.model_dump(by_alias=True)
    data["alpha"] = 0.00001
    assert bakeoff.Spec.model_validate(yaml.safe_load(json.dumps(data))).alpha == 0.00001
    for bad in (True, False, "nan", "inf", "junk", float("nan"), float("inf"), "1e999"):
        with pytest.raises(ValueError):
            bakeoff.Pack.model_validate(dict(pack.model_dump(), baseline=bad))
        with pytest.raises(ValueError):
            bakeoff.Spec.model_validate(dict(data, alpha=bad))


def test_parent_alias(tmp_path: Path) -> None:
    alias = tmp_path / "alias"
    alias.symlink_to(tmp_path)
    root = alias / "sub"
    assert bakeoff.plan(_spec(), root) == bakeoff.plan(_spec(), tmp_path / "sub")
    bakeoff.write_report({"arms": {}}, root)
    for name in ("report.json", "pareto.tsv"):
        assert (root / name).stat().st_mode & 0o777 == 0o644
    broken = alias / "broken"
    broken.symlink_to(tmp_path / "absent")
    with pytest.raises(FileNotFoundError):
        bakeoff.plan(_spec(), broken)
    with pytest.raises(FileNotFoundError):
        bakeoff.write_report({}, broken)


def test_shared_router(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from swarmlab.contracts import canonical_sha256

    spec = _spec()
    job = bakeoff.plan(spec, tmp_path)[0]
    score: bakeoff.Row = {"turns": 1, "warnings": [], "relative_improvement": 1}
    job.manifest.parent.mkdir()
    job.manifest.write_text(
        json.dumps(dict(job.identity, problem_digest="p"))
        + "\n"
        + json.dumps(dict(observation_digest=canonical_sha256(score)))
        + "\n"
    )
    router = tmp_path / "shared"
    target = (
        json.dumps(
            dict(
                run_id=job.run_id,
                paid_nusd=1,
                http=200,
                prompt_tokens=2,
                completion_tokens=3,
                equiv_cost_usd=1,
            )
        )
        + "\n"
    )
    router.write_text('{"run_id":"foreign"}\n' * 50001 + "\n" + target)
    monkeypatch.setattr(bakeoff, "MAX_ROWS", 2)
    with patch.object(bakeoff, "observe_pool", return_value=score):
        assert bakeoff.ingest(job, spec.packs[0], router=router)["tokens"] == 5
        router.write_text(target * 3)
        with pytest.raises(ValueError, match="router row limit"):
            bakeoff.ingest(job, spec.packs[0], router=router)
    router.write_bytes(b"{}\n\n{}\n")
    assert list(_lines(router)) == [{}, {}]
    monkeypatch.setattr(bakeoff, "MAX_ROWS", 3)
    with pytest.raises(ValueError):
        list(_lines(router, sealed=True))
    for key, limit in [("MAX_ROUTER_LINES", 2), ("MAX_ROUTER_BYTES", 6), ("MAX_LINE", 2)]:
        with monkeypatch.context() as m:
            m.setattr(bakeoff, key, limit)
            with pytest.raises(ValueError):
                list(_lines(router))


def test_bootstrap_preflight() -> None:
    from swarmlab.rsi import hard_eval_suite as hard

    suite = build_hard_eval_suite(replicates=64)
    policy = hard.REFERENCE_STRONG_POLICY
    with patch.object(hard, "_run_arm") as run:
        with pytest.raises(hard.HardEvalError, match="bootstrap work limit"):
            hard.evaluate_harness_candidate(
                suite, policy, policy, config=hard.HardEvalConfig(bootstrap_samples=1000000)
            )
        run.assert_not_called()


def test_ingress_limits(tmp_path: Path) -> None:
    from swarmlab.rsi import cluster_eval as cluster
    from swarmlab.rsi import coord_diagnostics as coord

    path = tmp_path / "trace"
    path.write_text('{"value":1e999}')
    with pytest.raises(ValueError, match="non-finite"):
        coord._parse(path.read_bytes())
    with pytest.raises(ValueError, match="non-finite"):
        controlled_ab.load(path)
    with (
        patch.object(os, "fdopen") as opened,
        pytest.raises(ValueError, match="byte limit"),
        _bounded.regular(os.open(path, os.O_RDONLY), "rb", max_bytes=1),
    ):
        pytest.fail("oversized")
    opened.assert_not_called()
    assert cluster._pack_job({})
    with (
        patch.object(cluster.zlib, "compress", return_value=b"x" * ((16 << 20) + 1)),
        pytest.raises(cluster.ClusterError, match="compressed"),
    ):
        cluster._pack_job({})
