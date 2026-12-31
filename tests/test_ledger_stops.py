"""Recorded quorum stops: durability, authenticity, and use by the code before them."""

from __future__ import annotations

import io
import json
import os
import sqlite3
import subprocess
import sys
import tarfile
from collections.abc import Callable
from contextlib import closing, suppress
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

import ledger_compat_probe as probe
from swarmlab import cli
from swarmlab.contracts import LedgerIntegrityError, ledger_db, ledger_import
from swarmlab.contracts.ledger_db import DB_NAME, audit_key
from swarmlab.contracts.ledger_import import export_ledger, file_view
from swarmlab.harness.live_agent import LostQuorum, NicheReference, guarded_frontier

ROOT = Path(__file__).resolve().parents[1]
# The last main commit before stop records. A rollback goes back to this code.
OLD_SHA = "69dea1f3310c13849c3b83ed4bcd1565eaf58ac5"
LOST = [0.9, 1.1, 1.1, 1.1]
WIN = [0.8] * 5
type Run = Callable[..., dict[str, Any]]


@pytest.fixture(scope="module")
def old(tmp_path_factory: pytest.TempPathFactory) -> Run:
    """Run the probe on the real old source. Needs full git history (CI fetches it)."""
    src = tmp_path_factory.mktemp("old")
    archive = subprocess.run(
        ["git", "archive", OLD_SHA, "src"], cwd=ROOT, check=True, capture_output=True
    ).stdout
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        tar.extractall(src, filter="data")

    def run(root: Path, *args: object) -> dict[str, Any]:
        done = subprocess.run(
            [sys.executable, "-B", str(ROOT / "tests/ledger_compat_probe.py"), str(root)]
            + [str(a) for a in args],
            env=dict(os.environ, PYTHONPATH=str(src / "src")),
            check=True,
            capture_output=True,
            text=True,
        )
        out = json.loads(done.stdout)
        assert Path(out.pop("source")).is_relative_to(src)
        return out

    return run


def rows(root: Path, sql: str) -> list[Any]:
    db = sqlite3.connect(root / DB_NAME)
    try:
        return db.execute(sql).fetchall()
    finally:
        db.close()


def schema(root: Path) -> str:
    return rows(root, "SELECT value FROM meta WHERE key='schema'")[0][0]


def execute(root: Path, sql: str, *args: object) -> None:
    db = sqlite3.connect(root / DB_NAME)
    with db:
        db.execute(sql, args)
    db.close()


def stop(root: Path, value: str = "2", scores: list[float] = LOST) -> None:
    assert not probe.publish(root, value, scores, lost=LostQuorum())


def test_old_partial_batches_stay_retryable_in_new_code(tmp_path: Path, old: Run) -> None:
    before = old(tmp_path, "publish", "2", *LOST)
    assert before == {"promoted": False, "best": None, "batches": [4], "seen": []}
    assert probe.read(tmp_path) == {"best": None, "batches": [4], "seen": []}
    # A promotion that old code made after such a batch must survive the upgrade.
    assert old(tmp_path, "publish", "2", *WIN)["promoted"]
    assert probe.read(tmp_path)["best"] == 0.8


def test_new_code_without_stops_leaves_a_ledger_old_code_can_share(
    tmp_path: Path, old: Run
) -> None:
    assert not probe.publish(tmp_path, "2", LOST)
    audit_key(tmp_path)  # The audit key alone must not lock old code out either.
    assert schema(tmp_path) == "1"
    assert old(tmp_path, "read") == probe.read(tmp_path)
    assert old(tmp_path, "publish", "2", *WIN)["promoted"]
    assert probe.read(tmp_path) == {"best": 0.8, "batches": [4, 5], "seen": ["2"]}


def test_first_stop_locks_old_code_out_instead_of_giving_a_redraw(tmp_path: Path, old: Run) -> None:
    probe.publish(tmp_path, "9", [0.95] * 5)
    assert old(tmp_path, "read")["best"] == 0.95
    stop(tmp_path)
    assert schema(tmp_path) == "2"
    after = probe.read(tmp_path)
    assert after == {"best": 0.95, "batches": [5, 4], "seen": ["2", "9"]}
    # An old coordinator still running, and a rollback, both fail closed.
    for args in (["read"], ["publish", "2", *WIN]):
        out = old(tmp_path, *args)
        assert "unsupported ledger schema" in out["error"] and "promoted" not in out
    assert probe.read(tmp_path) == after
    assert not probe.publish(tmp_path, "2", WIN)


def test_export_is_the_only_way_back_and_names_what_it_drops(
    tmp_path: Path, old: Run, capsys: pytest.CaptureFixture[str]
) -> None:
    root, out = tmp_path / "ledger", tmp_path / "out"
    stop(root)
    key = audit_key(root).hex()
    with pytest.raises(ValueError, match="1 stopped quorums"):
        export_ledger(root, out)
    assert not out.exists()
    ((attempt_id,),) = rows(root, "SELECT attempt_id FROM batches")
    args = ["export-ledger", "--ledger", str(root), "--out", str(out), "--drop-stops"]
    assert cli.main(args) == 0
    assert json.loads(capsys.readouterr().out)["dropped_stops"] == [attempt_id]
    assert not any(key.encode() in p.read_bytes() for p in out.rglob("*") if p.is_file())
    with file_view(root) as view:
        assert (view / "attempts").is_dir()
    # The remaining exposure of a rollback: the stopped patch gets another draw.
    assert old(out, "publish", "2", *WIN)["promoted"]


def test_a_stop_only_judges_under_the_rules_it_was_made_with(tmp_path: Path) -> None:
    stop(tmp_path)

    def seen(**kwargs: Any) -> int:
        policy = replace(probe.POLICY, **kwargs)
        return len(guarded_frontier(tmp_path, probe.PROBLEM, probe.FLOOR, policy)[3])

    assert seen() == 1
    assert seen(quorum=7) == seen(noise_floor_ratio=0.0) == 0


@pytest.mark.parametrize(
    ("scores", "niche"),
    [
        ([0.9, 0.9, 1.1], None),
        (LOST, NicheReference(1.5, "app.py")),
        (LOST, NicheReference(None, "app.py")),
        ([0.9, 1.1, 1.1, 1.1, 1.1], None),
    ],
)
def test_an_unsupported_stop_claim_is_not_recorded(
    tmp_path: Path, scores: list[float], niche: NicheReference | None
) -> None:
    probe.publish(tmp_path, "2", scores, lost=LostQuorum(niche))
    assert schema(tmp_path) == "1"


def test_a_tampered_or_misplaced_stop_is_corruption(tmp_path: Path) -> None:
    for name, sql in {
        "edited": "UPDATE stops SET body=CAST(replace(CAST(body AS TEXT), '0.01', '0.02') AS BLOB)",
        "garbage": "UPDATE stops SET body=x'00'",
        "moved": "UPDATE stops SET seq=2",
    }.items():
        root = tmp_path / name
        stop(root)
        probe.publish(root, "3", LOST)
        assert probe.read(root)["seen"] == ["2"]
        execute(root, sql)
        with pytest.raises(LedgerIntegrityError, match="quorum stop record"):
            probe.read(root)


@pytest.mark.parametrize(
    "target",
    ["full quorum", "judged patch", "other problem", "no batch", "seq zero", "negative seq"],
)
def test_a_stop_moved_where_it_is_not_needed_is_still_corruption(
    tmp_path: Path, target: str
) -> None:
    stop(tmp_path)
    probe.publish(tmp_path, "3", [1.1] * 5)
    probe.publish(tmp_path, "3", LOST)
    if target == "other problem":
        execute(tmp_path, "UPDATE batches SET problem_id='other' WHERE seq=2")
    probe.read(tmp_path)
    seq = {"judged patch": 3, "no batch": 99, "seq zero": 0, "negative seq": -1}.get(target, 2)
    execute(tmp_path, "UPDATE stops SET seq=?", seq)
    # Unnoticed, the move would make the stopped patch retryable.
    with pytest.raises(LedgerIntegrityError, match="quorum stop record"):
        probe.read(tmp_path)
    with pytest.raises(LedgerIntegrityError, match="quorum stop record"):
        probe.publish(tmp_path, "2", WIN)


def test_batch_and_stop_commit_together(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from swarmlab.harness import live_agent

    probe.publish(tmp_path, "9", [0.95] * 5)

    def fail(*_args: object) -> None:
        raise RuntimeError("crash before the stop is stored")

    monkeypatch.setattr(live_agent, "save_stop", fail)
    with pytest.raises(RuntimeError):
        stop(tmp_path)
    assert probe.read(tmp_path)["batches"] == [5] and schema(tmp_path) == "1"


@pytest.mark.parametrize(
    ("body", "storage"),
    [
        ("private", "text"),
        (None, "null"),
        (3, "integer"),
        (2**40, "integer"),
        (2**63 - 1, "integer"),
        (1.5, "real"),
    ],
)
def test_invalid_stop_body(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, body: object, storage: str
) -> None:
    def forbidden(value: object) -> bytes:
        pytest.fail("invalid stop reached bytes()")

    stop(tmp_path)
    with closing(sqlite3.connect(tmp_path / DB_NAME)) as db:
        # The normal BLOB affinity permits integers and text, but not NULL with NOT NULL.
        if body is None:
            db.execute("DROP TABLE stops")
            db.execute("CREATE TABLE stops (seq INTEGER PRIMARY KEY, body BLOB)")
        db.execute("INSERT OR REPLACE INTO stops VALUES (1, ?)", (body,))
        assert db.execute("SELECT typeof(body), body FROM stops").fetchall() == [(storage, body)]
        # Trap even an attempted allocation, including on the unpatched reader.
        monkeypatch.setattr(ledger_db, "bytes", forbidden, raising=False)
        with pytest.raises(ledger_db.LedgerDatabaseError) as caught:
            ledger_db.load_stops(db)
        assert str(caught.value) == "invalid quorum stop record"


@pytest.mark.parametrize("after", [0, 5])
@pytest.mark.parametrize(
    ("seq", "storage"),
    [("private", "text"), ("2", "text"), (b"2", "blob"), (None, "null"), (1.5, "real")],
)
def test_invalid_stop_position(tmp_path: Path, seq: object, storage: str, after: int) -> None:
    stop(tmp_path)
    with closing(sqlite3.connect(tmp_path / DB_NAME)) as db:
        # INTEGER PRIMARY KEY would coerce or refuse these positions on insert.
        db.execute("DROP TABLE stops")
        db.execute("CREATE TABLE stops (seq, body)")
        db.execute("INSERT INTO stops VALUES (?, x'00')", (seq,))
        assert db.execute("SELECT typeof(seq), seq FROM stops").fetchall() == [(storage, seq)]
        with pytest.raises(ledger_db.LedgerDatabaseError) as caught:
            ledger_db.load_stops(db, after)
        assert str(caught.value) == "invalid quorum stop record"


@pytest.mark.parametrize("after", [0, -9])
@pytest.mark.parametrize("seq", [0, -5])
def test_invalid_stop_body_at_a_nonpositive_position(tmp_path: Path, seq: int, after: int) -> None:
    stop(tmp_path)
    execute(tmp_path, "INSERT INTO stops VALUES (?, 'private')", seq)
    with closing(sqlite3.connect(tmp_path / DB_NAME)) as db:
        found = db.execute("SELECT seq, typeof(body) FROM stops ORDER BY seq").fetchall()
        assert found == [(seq, "text"), (1, "blob")]
        with pytest.raises(ledger_db.LedgerDatabaseError, match=r"^invalid quorum stop record$"):
            ledger_db.load_stops(db, after)


READS = {"meta": "SELECT value FROM meta", "check": "SELECT total(", "fetch": "SELECT seq, body"}


def break_reads(db: sqlite3.Connection, path: Path, statement: str) -> list[str]:
    """Make every file read of SQLite fail from the start of ``statement`` on."""
    seen: list[str] = []

    def trace(sql: str) -> None:
        seen.append(sql)
        if not sql.startswith(statement):
            return
        # SQLite gets a real I/O error: its descriptor of the database is not readable now.
        unreadable = os.open(os.devnull, os.O_WRONLY)
        for fd in map(int, os.listdir("/dev/fd")):
            with suppress(OSError):
                if os.path.samestat(os.fstat(fd), path.stat()):
                    os.dup2(unreadable, fd)
        os.close(unreadable)

    db.set_trace_callback(trace)
    return seen


@pytest.mark.parametrize("begin", [None, "BEGIN", "BEGIN IMMEDIATE"])
@pytest.mark.parametrize("read", READS)
def test_an_io_error_is_not_replaced(tmp_path: Path, read: str, begin: str | None) -> None:
    stop(tmp_path)
    path = tmp_path / DB_NAME
    execute(tmp_path, "UPDATE stops SET body=zeroblob(20000)")  # The fetch needs more pages.
    with closing(ledger_db.connect(path)) as db:
        if begin:
            db.execute(begin)
        seen = break_reads(db, path, READS[read])
        with pytest.raises(sqlite3.OperationalError, match=r"^disk I/O error$") as caught:
            ledger_db.load_stops(db)
        assert any(sql.startswith(READS[read]) for sql in seen)
        assert caught.value.__context__ is None
        assert not db.in_transaction  # SQLite itself ends the caller's transaction here.


def test_an_io_error_reaches_the_ledger_error(tmp_path: Path) -> None:
    stop(tmp_path)
    with (
        pytest.raises(
            ledger_db.LedgerUnavailableError, match=r"^ledger database unavailable: disk I/O error$"
        ),
        ledger_db.transaction(tmp_path) as db,
    ):
        break_reads(db, tmp_path / DB_NAME, READS["check"])
        ledger_db.load_stops(db)


@pytest.mark.parametrize("outer", [False, True])
def test_a_damaged_page_leaves_only_the_callers_transaction(tmp_path: Path, outer: bool) -> None:
    stop(tmp_path)
    ((page, size),) = rows(
        tmp_path,
        "SELECT rootpage, page_size FROM sqlite_master, pragma_page_size WHERE name='stops'",
    )
    with (tmp_path / DB_NAME).open("r+b") as file:
        file.seek((page - 1) * size)
        file.write(b"\xff" * size)
    with closing(ledger_db.connect(tmp_path / DB_NAME)) as db:
        if outer:
            db.execute("BEGIN IMMEDIATE")
            db.execute("INSERT INTO meta VALUES ('mine', '1')")
        with pytest.raises(sqlite3.DatabaseError, match="malformed") as caught:
            ledger_db.load_stops(db)
        assert caught.value.__context__ is None
        assert db.in_transaction is outer
        if outer:
            with pytest.raises(sqlite3.OperationalError, match="no such savepoint"):
                db.execute("RELEASE read_stops")
        # The caller still decides. SQLite itself refuses a COMMIT after it saw the damage.
        assert db.execute("SELECT count(*) FROM meta WHERE key='mine'").fetchone() == (outer,)


def test_a_refusal_keeps_the_callers_transaction(tmp_path: Path) -> None:
    stop(tmp_path)
    execute(tmp_path, "UPDATE stops SET body='private'")
    with closing(ledger_db.connect(tmp_path / DB_NAME)) as db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("INSERT INTO meta VALUES ('mine', '1')")
        with pytest.raises(ledger_db.LedgerDatabaseError, match=r"^invalid quorum stop record$"):
            ledger_db.load_stops(db)
        assert db.in_transaction
        with pytest.raises(sqlite3.OperationalError, match="no such savepoint"):
            db.execute("RELEASE read_stops")
        db.execute("COMMIT")
    assert rows(tmp_path, "SELECT value FROM meta WHERE key='mine'") == [("1",)]


def test_a_failed_release_leaves_no_transaction(tmp_path: Path) -> None:
    stop(tmp_path)

    def refuse_release(action: int, operation: str | None, *_: str | None) -> int:
        denied = action == sqlite3.SQLITE_SAVEPOINT and operation == "RELEASE"
        return sqlite3.SQLITE_DENY if denied else sqlite3.SQLITE_OK

    with closing(ledger_db.connect(tmp_path / DB_NAME)) as db:
        db.set_authorizer(refuse_release)
        with pytest.raises(sqlite3.DatabaseError, match="not authorized"):
            ledger_db.load_stops(db)
        assert not db.in_transaction


def test_stop_scan_bounds(tmp_path: Path) -> None:
    probe.publish(tmp_path, "2", LOST)
    with closing(sqlite3.connect(tmp_path / DB_NAME)) as db:
        assert schema(tmp_path) == "1"
        assert ledger_db.load_stops(db) == ledger_db.load_stops(db, 1) == {}
        stops = {-2: b"negative", 0: b"zero", 1: b"first", 3: b"last"}
        for seq, body in stops.items():
            ledger_db.save_stop(db, seq, body)
        assert ledger_db.load_stops(db) == ledger_db.load_stops(db, -1) == stops
        assert ledger_db.load_stops(db, 1) == {3: b"last"}


def test_stop_limits_are_shared() -> None:
    assert ledger_db.MAX_RECORD_BYTES == ledger_import.MAX_RECORD_BYTES == 64 * 1024**2
    assert ledger_db.MAX_LEDGER_BYTES == ledger_import.MAX_LEDGER_BYTES == 4 * 1024**3


def test_stop_write_limits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ledger_import.ensure_ledger(tmp_path)
    monkeypatch.setattr(ledger_db, "MAX_RECORD_BYTES", 8, raising=False)
    monkeypatch.setattr(ledger_db, "MAX_LEDGER_BYTES", 12, raising=False)
    with closing(ledger_db.connect(tmp_path / DB_NAME)) as db:
        with pytest.raises(ledger_db.LedgerDatabaseError) as caught:
            ledger_db.save_stop(db, 1, b"private!!")
        assert str(caught.value) == "invalid quorum stop record"
        assert schema(tmp_path) == "1"
        assert not db.execute("SELECT 1 FROM sqlite_master WHERE name='stops'").fetchall()
        ledger_db.save_stop(db, 1, b"a" * 4)
        ledger_db.save_stop(db, 2, b"b" * 8)
        with pytest.raises(ledger_db.LedgerDatabaseError):
            ledger_db.save_stop(db, 3, b"c")
        assert ledger_db.load_stops(db) == {1: b"a" * 4, 2: b"b" * 8}


@pytest.mark.parametrize("total", [False, True])
def test_stop_read_limits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, total: bool) -> None:
    stop(tmp_path)
    monkeypatch.setattr(ledger_db, "MAX_RECORD_BYTES", 8, raising=False)
    monkeypatch.setattr(ledger_db, "MAX_LEDGER_BYTES", 12 if total else 100, raising=False)
    with closing(ledger_db.connect(tmp_path / DB_NAME)) as db:
        db.execute("UPDATE stops SET body=zeroblob(4)")
        db.execute("INSERT INTO stops VALUES (2, zeroblob(8))")
        assert ledger_db.load_stops(db) == {1: bytes(4), 2: bytes(8)}
        assert not db.in_transaction
        if total:
            db.execute("INSERT INTO stops VALUES (3, x'63')")
            assert ledger_db.load_stops(db, 1) == {2: bytes(8), 3: b"c"}
        else:
            db.execute("INSERT INTO stops VALUES (3, zeroblob(9))")
        assert db.execute("SELECT length(body) FROM stops ORDER BY seq").fetchall() == [
            (4,),
            (8,),
            (1 if total else 9,),
        ]

        def no_blobs(_cursor: sqlite3.Cursor, row: tuple[object, ...]) -> tuple[object, ...]:
            assert db.in_transaction
            assert not any(isinstance(value, bytes) for value in row), (
                "body fetched before validation"
            )
            return row

        db.row_factory = no_blobs
        with pytest.raises(ledger_db.LedgerDatabaseError) as caught:
            ledger_db.load_stops(db)
        assert str(caught.value) == "invalid quorum stop record"
        assert not db.in_transaction


def test_oversized_stop_rolls_back_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from swarmlab.harness import live_agent

    calls = 0

    def checked_save(db: sqlite3.Connection, seq: int, body: bytes) -> None:
        nonlocal calls
        calls += 1
        assert db.in_transaction and len(body) > 1
        assert db.execute("SELECT seq FROM batches").fetchall() == [(seq,)]
        assert db.execute("SELECT 1 FROM records WHERE kind='receipts'").fetchall()
        ledger_db.save_stop(db, seq, body)

    with monkeypatch.context() as patch:
        patch.setattr(ledger_db, "MAX_RECORD_BYTES", 1, raising=False)
        patch.setattr(live_agent, "save_stop", checked_save)
        with pytest.raises(ledger_db.LedgerDatabaseError) as caught:
            stop(tmp_path)
        assert str(caught.value) == "invalid quorum stop record"
    assert calls == 1 and ledger_db.lock_timeout(caught.value) is None
    assert schema(tmp_path) == "1"
    assert not rows(tmp_path, "SELECT 1 FROM sqlite_master WHERE name='stops'")
    assert not rows(tmp_path, "SELECT 1 FROM batches")
    assert not rows(tmp_path, "SELECT 1 FROM records")
    stop(tmp_path)
    assert probe.read(tmp_path)["seen"] == ["2"]


def test_bad_stop_rejects_replay_and_export(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root, out = tmp_path / "ledger", tmp_path / "out"
    stop(root)
    execute(root, "UPDATE stops SET body = 'private'")
    with pytest.raises(ledger_db.LedgerDatabaseError, match=r"^invalid quorum stop record$"):
        probe.read(root)
    args = ["export-ledger", "--ledger", str(root), "--out", str(out), "--drop-stops"]
    assert cli.main(args) == 1
    assert capsys.readouterr().err == "error: invalid quorum stop record\n"
    assert not out.exists()
