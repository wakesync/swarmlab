"""Two recovery faults found while modeling ticket_issuer_outbox_lifecycle."""

import json
from typing import Any
from unittest.mock import MagicMock

import pytest

from swarmlab.cluster.worker_ticket import TicketEnforcer
from test_jobticket_codec import load
from test_jobticket_redemption import Fixture
from test_worker_ticket_enforce import Issuer, body
from test_worker_ticket_enforce import rig as rig


def test_crash_while_closing_unlaunched_work_stays_never_started(
    rig: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The commit is never acknowledged, then the worker dies between closing and finalize.

    No dispatch marker exists, so nothing ran. Reporting an unknown outcome would make the
    issuer hold the ticket's quota as an invalid measurement until an operator steps in.
    """
    p, worker, sup, _ = rig

    def interrupt(*args: Any, **kwargs: Any) -> None:
        raise InterruptedError

    monkeypatch.setattr(worker, "flush", interrupt)
    monkeypatch.setattr(worker, "receipt", MagicMock(sign=interrupt))
    with pytest.raises(InterruptedError):
        worker.pool.submit(worker.run, json.dumps(body(p)).encode()).result()
    states = worker.pool.submit(
        lambda: [r[0] for r in worker.s.sql("SELECT state FROM admissions")]
    ).result()
    assert states == ["closing"]
    assert not sup.sql("SELECT * FROM creates").fetchall()

    replacement = TicketEnforcer(worker.config, worker.clock)
    try:
        replacement.pool.submit(replacement.flush).result()
        receipt = Issuer.state["sur1"]
        assert (receipt["exit"], receipt["measure"]) == ("launch_failed", "complete")
        assert receipt["used"]["vcpus"] == receipt["used"]["run_ms"] == 0
    finally:
        replacement.close()


class BareTakeover(Fixture):
    def test_every_live_execution_blocks_takeover(self) -> None:
        """Store.takeover has no supervisor inventory, so it must not adopt live work."""

        def continuous(head: tuple[int, str]) -> bool:
            return True

        self.commit()
        for state in ("committed", "running", "closing"):
            with self.subTest(state=state):
                with self.s.tx("N", "advance"):
                    self.s.sql("UPDATE admissions SET state=?", (state,))
                self.assertRaises(ValueError, self.s.takeover, "boot", "sup", continuous)
                row = self.s.sql("SELECT admission_open FROM writer").fetchone()
                self.assertEqual(row[0], 0)
                # Reopen by hand so the next state starts from an open journal.
                with self.s.tx("O", "reopen"):
                    self.s.sql("UPDATE writer SET admission_open=1")
        self.assertEqual(load("e1")["inc"], self.s.inc)
