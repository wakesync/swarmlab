"""Worker journal compatibility, capture failures and WAL recovery."""

from __future__ import annotations

import os
import random
import sqlite3
import subprocess
import sys
from collections.abc import Iterator
from contextlib import closing, contextmanager, suppress
from pathlib import Path
from typing import Any

import pytest

import redemption_reference as ref
import test_jobticket_evidence as evidence
from swarmlab.cluster.redemption import SCHEMA, Store
from swarmlab.contracts.ticket import ticket_id
from test_jobticket_codec import load
from test_jobticket_redemption import Signer

ROOT = Path(__file__).resolve().parents[1]
SRC, TESTS = ROOT / "src", ROOT / "tests"
CHILD_IMPORTS = {
    "swarmlab": SRC / "swarmlab/__init__.py",
    "swarmlab.cluster.redemption": SRC / "swarmlab/cluster/redemption.py",
    "test_redemption_delta": TESTS / "test_redemption_delta.py",
}
# Runs crash() from this checkout. Each origin is checked before that module's code runs, so a
# competing module cannot exit with 77 first. The printed files are what was really imported.
CHILD = """\
import sys
src, tests, path, point = sys.argv[1:]
sys.path.insert(0, tests)
sys.path.insert(0, src)
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path
for name, root in (
    ("swarmlab", src),
    ("swarmlab.cluster.redemption", src),
    ("test_redemption_delta", tests),
):
    spec = find_spec(name)
    origin = spec and spec.origin
    if not origin or not Path(origin).resolve().is_relative_to(root):
        sys.exit(f"wrong import: {name} from {origin}, expected below {root}")
    module = import_module(name)
    print(module.__file__, flush=True)
module.crash(Path(path), point)
"""

TABLES = (
    "writer",
    "admissions",
    "permits",
    "tombstones",
    "commit_evidence",
    "transitions",
    "receipts",
    "outbox",
)


class Recorder:
    def __init__(self):
        self.calls: list[tuple[int, tuple[int, str]]] = []
        self.fail = False

    def fence(self, epoch: int, head: tuple[int, str]):
        self.calls.append((epoch, head))
        return epoch, "sup"

    def checkpoint(self, epoch: int, head: tuple[int, str]) -> bool:
        self.calls.append((epoch, head))
        if self.fail:
            raise TimeoutError
        return True


class Candidate(Store):
    def _changed_rows(self, base: int):
        self.rows = super()._changed_rows(base)
        return self.rows


def state(s: Store):
    return {
        t: [tuple(r) for r in s.sql(f"SELECT * FROM {t} ORDER BY rowid")]
        for t in (*TABLES, "journal_chain", "outbox_queue")
    }


def connect(path: Path, cls: type[Store], sup: Recorder, epoch: int = 0):
    return cls(
        path,
        load("e1")["inc"],
        epoch,
        sup,
        Signer("evidence"),
        load("e1")["kid"],
        lambda: load("t1")["iat"] + 2,
    )


def history(path: Path, cls: type[Candidate] | type[ref.Reference], seed: int):
    sup = Recorder()
    events: list[Any] = []
    s = cls(
        path,
        load("e1")["inc"],
        0,
        sup,
        Signer("evidence"),
        load("e1")["kid"],
        lambda: load("t1")["iat"] + 2,
    )
    tx = s.tx

    @contextmanager
    def record(guard: str, event: str):
        prev = s.head()
        try:
            with tx(guard, event):
                yield
        finally:
            rows = s.rows if s.head() != prev else []
            events.append((guard, event, ref.packed({"rows": rows}), state(s), sup.calls.copy()))

    s.tx = record
    with closing(s.db):
        for _ in range(3):
            s.takeover("boot", "sup", lambda _: True)
        p = load("t1")
        r = load("r1")
        attempt = "a" * 32
        s.hold(p, r, attempt)
        with pytest.raises(ValueError):
            s.commit(p, "b" * 32, load("e1")["exec"], lambda p, r: True)
        s.commit(p, attempt, load("e1")["exec"], lambda p, r: True)
        with s.tx("N", "stored"):
            s.sql("UPDATE outbox SET status='acked'")
        with s.tx("N", "dispatch:" + attempt):
            pass
        s.finalize(load("u1"), Signer("receipt"))
        with s.tx("N", "W6"):
            s.sql("UPDATE admissions SET state='settled'")
            s.sql("UPDATE outbox SET status='acked',ack='d' WHERE kind='receipt'")
        q = p | {"nonce": "b" * 32}
        s.hold(q, r | {"ticket": ticket_id(q)}, attempt)
        s.release(q, attempt)
        with s.tx("N", "park"):
            s.sql("UPDATE outbox SET status='quarantined' WHERE status='pending'")
        s.clock = lambda: p["exp"]
        s.release(p | {"nonce": "c" * 32})
        s.takeover("boot", "sup", lambda _: True)
        with pytest.raises(ValueError), s.tx("I", "denied"):
            pytest.fail("guard")
        with s.tx("N", "seed"):
            s.sql("INSERT INTO tombstones VALUES(1,'n','tid','one','ready')")
            s.sql("INSERT INTO permits VALUES(42,5,'old'),('x',6,'two')")
        with s.tx("N", "typed key"):
            s.sql("UPDATE tombstones SET issuer_id=1.0 WHERE issuer_id=1")
        with s.tx("N", "restore"):
            s.sql("UPDATE permits SET epoch=7 WHERE execution_id='42'")
            s.sql("UPDATE permits SET epoch=5 WHERE execution_id='42'")
            s.sql("DELETE FROM permits WHERE execution_id='x'")
            s.sql("INSERT INTO permits VALUES('x',6,'two')")
            s.sql("INSERT INTO permits VALUES('gone',1,NULL)")
            s.sql("DELETE FROM permits WHERE execution_id='gone'")
        with s.tx("N", "move and restore source"):
            s.sql("UPDATE permits SET execution_id='z' WHERE execution_id='x'")
            s.sql("INSERT INTO permits VALUES('x',6,'two')")
        with s.tx("N", "swap"):
            for a, b in [("x", "tmp"), ("42", "x"), ("tmp", "42")]:
                s.sql("UPDATE permits SET execution_id=? WHERE execution_id=?", (b, a))
        with pytest.raises(ValueError), s.tx("N", "lost original"):
            s.sql("DELETE FROM permits WHERE execution_id='z'")
        with pytest.raises(sqlite3.IntegrityError), s.tx("N", "partial error"):
            s.sql("UPDATE permits SET epoch=99")
            s.sql("INSERT INTO permits VALUES('z',2,NULL)")
        with s.tx("N", "partial success"):
            with pytest.raises(sqlite3.IntegrityError):
                s.sql("INSERT OR FAIL INTO permits VALUES('new',1,NULL),('z',2,NULL)")
            s.sql("INSERT OR IGNORE INTO permits VALUES('z',2,NULL)")
        rng = random.Random(seed)
        for step in range(10):
            with s.tx("N", str(step)):
                for _ in range(rng.randint(1, 6)):
                    key = rng.choice(("x", "z", "new", "other"))
                    val = rng.choice((None, 1, 1.0, "\u00e9\x00z", "1"))
                    s.sql(
                        "INSERT INTO permits VALUES(?,1,?) ON CONFLICT DO UPDATE SET launch_digest=excluded.launch_digest",
                        (key, val),
                    )
        sup.fail = True
        with pytest.raises(TimeoutError), s.tx("N", "checkpoint lost"):
            s.sql("UPDATE permits SET epoch=8")
        assert s.head() == sup.calls[-1][1]
    return events


@pytest.mark.parametrize("seed", [17, 123])
def test_history(tmp_path: Path, seed: int):
    expected = history(tmp_path / "old", ref.Reference, seed)
    actual = history(tmp_path / "new", Candidate, seed)
    assert len(expected) == len(actual)
    for i, (a, b) in enumerate(zip(expected, actual, strict=True)):
        assert a == b, (seed, i, a[:2])


@pytest.fixture
def journal(tmp_path: Path) -> Iterator[Store]:
    s = connect(tmp_path / "db", Store, Recorder())
    with closing(s.db):
        s.sql("UPDATE writer SET fence_acked=1,admission_open=1")
        yield s


def test_schema(journal: Store):
    # Lock column order, affinities and constraints independently of capture metadata.
    assert (
        ref.sha(SCHEMA.lstrip().encode())
        == "23b6c0d93ff11d6df782c6f7f452a5a561ad51cff585bba6f58a1260b049c9ef"
    )
    assert {
        r[0] for r in journal.sql("SELECT name FROM temp.sqlite_schema WHERE type='trigger'")
    } == {f"delta_{t}_{op}" for t in TABLES for op in ("INSERT", "UPDATE", "DELETE")}
    assert journal.sql("PRAGMA recursive_triggers").fetchone()[0] == 1


@pytest.mark.parametrize("table", TABLES)
@pytest.mark.parametrize("op", ["INSERT", "UPDATE", "DELETE"])
def test_capture_fault(journal: Store, table: str, op: str):
    s = journal
    cols = [r[1] for r in s.sql(f"PRAGMA table_info({table})")]
    insert = f"INSERT INTO {table} VALUES({','.join('?' * len(cols))})"
    values = (
        tuple(s.sql("SELECT * FROM writer").fetchone())
        if table == "writer"
        else tuple(range(20, 20 + len(cols)))
    )
    if table != "writer" and op != "INSERT":
        s.sql(insert, values)
    before = state(s)
    s.sql(f"DROP TRIGGER temp.delta_{table}_{op}")
    with pytest.raises(RuntimeError, match="incomplete journal capture"), s.tx("N", "fault"):
        if op == "INSERT":
            if table == "writer":
                s.sql("DELETE FROM writer")
            s.sql(insert, values)
        elif op == "UPDATE":
            s.sql(f"UPDATE {table} SET {cols[-1]}=42")
        else:
            s.sql(f"DELETE FROM {table}")
    assert state(s) == before
    assert isinstance(s.supervisor, Recorder) and not s.supervisor.calls
    with s.tx("N", "recovered"):
        pass
    assert s.head()[0] == 1
    test_schema(s)


def test_counter(journal: Store):
    s = journal
    s.sql("INSERT INTO permits VALUES('x',1,NULL)")
    for statement in (
        "INSERT OR REPLACE INTO permits VALUES('x',2,NULL)",
        "INSERT OR ABORT INTO permits VALUES('y',1,NULL),('x',1,NULL)",
        "INSERT OR ROLLBACK INTO permits VALUES('x',1,NULL)",
        "SAVEPOINT sp",
    ):
        with pytest.raises(RuntimeError), s.tx("N", "refuse"):
            with suppress(sqlite3.IntegrityError):
                s.sql(statement)
            if statement == "SAVEPOINT sp":
                s.sql("UPDATE permits SET epoch=4")
                s.sql("ROLLBACK TO sp")
                s.sql("RELEASE sp")
        assert not s.sql("SELECT * FROM transitions").fetchall()
        assert s.head()[0] == 0


def test_touched_damage(journal: Store):
    s = journal
    s.sql("INSERT INTO permits VALUES('x',1,x'ff')")
    with s.tx("N", "unrelated"):
        pass
    with pytest.raises(TypeError), s.tx("N", "damaged old"):
        s.sql("UPDATE permits SET launch_digest='valid'")
    with pytest.raises(TypeError), s.tx("N", "damaged new"):
        s.sql("INSERT INTO permits VALUES('y',1,x'ff')")
    assert s.head()[0] == 1


def crash(path: Path, point: str):
    class Stop(Recorder):
        def checkpoint(self, epoch: int, head: tuple[int, str]) -> bool:
            os._exit(77)

    s = connect(path, Store, Stop(), 1)

    def trace(sql: str):
        if point == "precommit" and sql == "COMMIT":
            os._exit(77)

    s.db.set_trace_callback(trace)
    with s.tx("N", "cut"):
        s.sql("INSERT INTO permits VALUES('x',1,NULL)")
        if point == "body":
            os._exit(77)


def run_python(code: str, *args: str, cwd: Path, pythonpath: str | None = None):
    env = dict(os.environ)
    if pythonpath is not None:
        env["PYTHONPATH"] = pythonpath
    return subprocess.run(
        [sys.executable, "-B", "-c", code, *args],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )


def assert_crashed_here(child: subprocess.CompletedProcess[str]):
    assert child.returncode == 77, child.stderr
    assert child.stdout.splitlines() == [str(file) for file in CHILD_IMPORTS.values()]


def test_child_ignores_competing_checkout(tmp_path: Path):
    other = tmp_path / "other"
    package, tests = other / "src/swarmlab", other / "tests"
    package.mkdir(parents=True)
    tests.mkdir()
    (package / "__init__.py").touch()
    (tests / "test_redemption_delta.py").write_text(
        "import os, swarmlab\n"
        "from pathlib import Path\n"
        "def crash(path, point):\n"
        "    print(swarmlab.__file__, __file__, sep='\\n', flush=True)\n"
        "    os._exit(77)\n"
    )
    path = tmp_path / "db"
    s = connect(path, Store, Recorder())
    with closing(s.db):
        s.takeover("boot", "sup", lambda _: True)
    pythonpath = os.pathsep.join((str(package.parent), str(tests)))

    # The former child took both modules from the other checkout and still exited with 77.
    former = (
        "import sys;sys.path.insert(0,'tests');from test_redemption_delta import crash,Path;"
        "crash(Path(sys.argv[1]),sys.argv[2])"
    )
    child = run_python(former, str(path), "body", cwd=other, pythonpath=pythonpath)
    assert child.returncode == 77, child.stderr
    imported = [(other / file).resolve() for file in child.stdout.splitlines()]
    assert imported == [
        (package / "__init__.py").resolve(),
        (tests / "test_redemption_delta.py").resolve(),
    ]

    args = (str(SRC), str(TESTS), str(path), "body")
    assert_crashed_here(run_python(CHILD, *args, cwd=other, pythonpath=pythonpath))


@pytest.mark.parametrize("name", CHILD_IMPORTS)
def test_child_rejects_wrong_import(tmp_path: Path, name: str):
    # Loaded at interpreter start, so the child's sys.path entries come too late.
    (tmp_path / "competing.py").write_text("import os\ndef crash(*_): os._exit(77)\n")
    (tmp_path / "sitecustomize.py").write_text(
        f"import sys, competing\nsys.modules[{name!r}] = competing\n"
    )
    args = (str(SRC), str(TESTS), str(tmp_path / "db"), "body")
    child = run_python(CHILD, *args, cwd=tmp_path, pythonpath=str(tmp_path))
    assert child.returncode == 1, child.stderr
    assert f"wrong import: {name} from {tmp_path / 'competing.py'}" in child.stderr


@pytest.mark.parametrize("point", ["body", "precommit", "checkpoint"])
def test_crash(tmp_path: Path, point: str):
    path = tmp_path / "db"
    old = connect(tmp_path / "old", ref.Reference, Recorder())
    initial = connect(path, Store, Recorder())
    with closing(old.db), closing(initial.db):
        for s in (old, initial):
            s.takeover("boot", "sup", lambda _: True)
        if point == "checkpoint":
            with old.tx("N", "cut"):
                old.sql("INSERT INTO permits VALUES('x',1,NULL)")
        args = (str(SRC), str(TESTS), str(path), point)
        assert_crashed_here(run_python(CHILD, *args, cwd=tmp_path))
        restart = connect(path, Store, Recorder(), 1)
        with closing(restart.db):
            assert state(initial) == state(restart) == state(old)
            for s in (restart, old):
                s.takeover("next", "sup", lambda _: True)
            assert state(restart) == state(old)


@pytest.mark.parametrize("stage", ["hold", "W6"])
def test_broken_log(stage: str):
    rig = evidence.Evidence()
    try:
        rig.setUp()
        s = rig.s
        if stage == "W6":
            rig.commit()
            rig.client.step(rig.peer)
            s.finalize(load("u1"), Signer("receipt"))
        before = s.head()
        s.sql("DROP TABLE temp.delta")
        s.sql("CREATE TEMP TABLE delta(wrong)")

        def attempt():
            if stage == "hold":
                s.hold(rig.p, load("r1"), rig.attempt)
            else:
                rig.client.step(rig.peer)

        with pytest.raises(sqlite3.OperationalError, match="delta"):
            attempt()
        assert s.head() == before
        assert not s.db.in_transaction
        attempt()
        assert s.head()[0] == before[0] + 1
        assert s.sql("SELECT state FROM admissions").fetchone()[0] == (
            "held" if stage == "hold" else "settled"
        )
    finally:
        rig.doCleanups()
