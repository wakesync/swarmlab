from __future__ import annotations

import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from swarmlab.cluster.redemption import Store
from swarmlab.contracts.ticket import decode, ticket_id
from test_jobticket_codec import ed, load, seed


class Supervisor:
    def fence(self, epoch: int, head: tuple[int, str]):
        self.epoch = epoch
        return epoch, "sup"

    def checkpoint(self, epoch: int, head: tuple[int, str]):
        return epoch == self.epoch


class Signer:
    def __init__(self, key: str):
        self.key = key

    def sign(self, message: bytes):
        return ed.sign(seed(self.key), message)


class Fixture(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "journal.db"
        self.sup = Supervisor()
        self.p = load("t1")
        self.now = self.p["iat"] + 2
        self.attempt = "a" * 32
        self.s = self.connect(0)
        self.addCleanup(self.s.db.close)
        for _ in range(3):
            self.s.takeover("boot", "sup", lambda head: True)

    def connect(self, epoch: int):
        e = load("e1")
        return Store(
            self.path, e["inc"], epoch, self.sup, Signer("evidence"), e["kid"], lambda: self.now, 30
        )

    def commit(self):
        self.s.hold(self.p, load("r1"), self.attempt)
        return self.s.commit(self.p, self.attempt, load("e1")["exec"], lambda p, r: True)


class Redemption(Fixture):
    def test_commit(self):
        self.assertEqual(decode(self.commit(), "sce1")[0], load("e1"))
        self.assertRaises(ValueError, self.s.release, self.p, self.attempt)
        self.now = self.p["exp"] + 1
        self.assertRaises(ValueError, self.s.release, self.p)

    def test_expired(self):
        self.now = self.p["exp"] + 1
        self.assertEqual(decode(self.s.release(self.p), "snr1")[0], load("n1"))
        self.now = self.p["iat"]
        self.assertRaises(ValueError, self.s.hold, self.p, load("r1"), self.attempt)

    def test_skew(self):
        self.now = self.p["iat"] - 30
        self.s.hold(self.p, load("r1"), self.attempt)
        self.now -= 1
        self.assertRaises(ValueError, self.s.release, self.p, self.attempt)
        self.now += 1
        n = decode(self.s.release(self.p, self.attempt), "snr1")[0]
        self.assertEqual(n["ts"], self.now)
        self.assertEqual(n["ticket"], ticket_id(self.p))

    def test_guards(self):
        for guard in ("I", "R", "O"):
            with self.assertRaises(ValueError), self.s.tx(guard, "deny"):
                self.fail()
        stale = self.connect(2)
        self.addCleanup(stale.db.close)
        for guard in "TIRON":
            with self.assertRaises(ValueError), stale.tx(guard, "deny"):
                self.fail()

    def test_race(self):
        self.s.hold(self.p, load("r1"), self.attempt)
        barrier = threading.Barrier(2)

        def run(commit: bool):
            s = self.connect(3)
            try:
                barrier.wait(10)
                if commit:
                    s.commit(self.p, self.attempt, load("e1")["exec"], lambda p, r: True)
                else:
                    s.release(self.p, self.attempt)
                return True
            except ValueError:
                return False
            finally:
                s.db.close()

        with ThreadPoolExecutor(2) as pool:
            self.assertEqual(sum(pool.map(run, [True, False])), 1)
        self.assertEqual(self.s.sql("SELECT count(*) FROM outbox").fetchone()[0], 1)
