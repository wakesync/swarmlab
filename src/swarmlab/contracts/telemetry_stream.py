"""Whether the stored events of one fleet run can be whole.

The fleet runner leaves a gap in ``seq`` where it lost events, and a whole recording ends with a
finish. A crash leaves no finish, and the next runner then leaves a gap before its own start.

These losses leave no mark, so a whole recording is no proof that nothing is missing:

- events that never reached the telemetry writer, or a runner without telemetry;
- everything dropped after a finish was queued;
- a runner process that stored nothing: it never opened the database, was killed before its first
  commit, or lost every event. An earlier finish then still ends the recording;
- recordings from before gap tracking, and a stale copy, for example without its WAL file;
- copies that were cut right after an earlier finish, renumbered or otherwise rewritten.
"""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

# In every started event of a runner that leaves gaps. It says how the events were recorded, not
# that they are whole or unchanged.
GAP_TRACKING = "gap_tracking"
UNTRACKED = "not shown to be recorded with gap tracking, so events may be missing without a trace"


@dataclass
class StreamCheck:
    """Feed every row of one run in ``seq`` order, before any filter, then ask for the fault."""

    rows: int = 0
    gap: bool = False
    # A start or a finish was seen, so this claims to be more than a compact list of results.
    lifecycle: bool = False
    # Between a start and its finish.
    running: bool = False
    # A second start without a finish in between: the first process crashed or still runs.
    restarted: bool = False
    # The last row is a finish.
    finished: bool = False
    starts: int = 0
    # Every row belongs to a segment that began with a marked start.
    marked: bool = True

    def add(self, seq: object, kind: object, payload: Mapping[str, object]) -> None:
        self.rows += 1
        self.gap |= type(seq) is not int or seq != self.rows
        phase = payload.get("phase") if kind == "run.lifecycle" else None
        started, self.finished = phase == "started", phase == "finished"
        self.lifecycle |= started or self.finished
        if started:
            marker = payload.get(GAP_TRACKING)
            self.marked &= type(marker) is int and marker == 1
            self.starts += 1
            self.restarted |= self.running
        elif phase != "warning":  # The runner may warn before its start.
            self.marked &= self.running
        self.running = started or (self.running and not self.finished)

    @property
    def tracked(self) -> bool:
        """Whether all of it was recorded by runners that leave gaps."""
        return self.starts > 0 and self.marked

    def fault(self) -> str:
        """Why this is not a whole, closed recording, or an empty string."""
        if self.gap:
            return "telemetry_incomplete: events are missing"
        if self.restarted:
            return "telemetry_incomplete: restarted without a finish"
        return "" if self.finished else "telemetry_incomplete: no finish at the end"


def check_stream(rows: Iterable[tuple[object, object, Mapping[str, object]]]) -> StreamCheck:
    """Check all ``(seq, kind, payload)`` rows of one run."""
    check = StreamCheck()
    for row in rows:
        check.add(*row)
    return check
