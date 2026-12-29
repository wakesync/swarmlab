"""Pure lifecycle reducer for ExternalCommandAdapter and its POSIX subreaper.

Zero I/O and zero OS/subprocess/signal dependencies. Models:
- Pipe fd lifecycle across spawn failure, normal exit, timeout, cancel, and crash.
- Boot-phase cancellation before target launch (cancel pipe / signal).
- Separation of parent settlement intent from supervisor-observed stop.
- Exit status preservation across normal exit, signal death, timeout, cancel,
  and SIGCHLD=SIG_IGN auto-reaping.
- Descendant draining and leader process-group ownership under competing signals.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import asdict, dataclass, replace
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from swarmlab.core.itf import Snapshot

MAX_DESCENDANTS = 2

# Rejects malformed records such as "", "X", "X-0", "Xabc", and trailing junk.
EXIT_RECORD_RE = re.compile(r"X(0|[1-9][0-9]{0,3}|-[1-9][0-9]{0,3})")
DRAINED_RECORDS = frozenset({"X0", "Xnonzero", "Xsignaled", "Szero", "Snonzero", "Ssignaled"})
STOPPED_RECORDS = frozenset({"Sboot", "Szero", "Snonzero", "Ssignaled"})

type Event = tuple[str, str]

ALL_EVENTS: tuple[Event, ...] = (
    ("open_pipe", ""),
    ("spawn_supervisor", ""),
    ("spawn_supervisor_fail", ""),
    ("close_parent_write", ""),
    ("settle_spawn_fail", ""),
    ("subreaper_fail", ""),
    ("cmd_spawn_fail", ""),
    ("spawn_target", ""),
    ("spawn_descendant", ""),
    ("target_exit", "zero"),
    ("target_exit", "nonzero"),
    ("target_exit", "signaled"),
    ("stop", "timeout"),
    ("stop", "cancel"),
    ("stop", "signal"),
    ("supervisor_crash", ""),
    ("signal_group", ""),
    ("kill_leader", ""),
    ("leader_graceful_exit", ""),
    ("leader_error", ""),
    ("reap_leader", ""),
    ("reap_descendant", ""),
    ("drain_complete", ""),
    ("drain_timeout", ""),
    ("settle", "normal"),
    ("settle", "auto_reaped"),
)


@dataclass(frozen=True)
class AdapterSubreaperState:
    """Finite joint state of the adapter parent and POSIX subreaper supervisor."""

    phase: str = "init"
    p_read_open: bool = False
    p_read_closed: int = 0
    p_write_open: bool = False
    p_write_closed: int = 0
    c_write_created: bool = False
    c_write_open: bool = False
    c_write_closed: int = 0
    leader: str = "none"
    descendants: int = 0
    target_exit: str = "none"
    parent_stop: str = "none"
    supervisor_stop: bool = False
    competing_signal: bool = False
    record: str = "none"
    drained: bool = False
    auto_reaped: bool = False
    stale_pgid_signal: bool = False
    outcome: str = "pending"


def should_signal_group(leader_state: str) -> bool:
    return leader_state in ("running", "exited", "alive", "zombie")


def report_record(
    child: int | None,
    stop_signal: int | None,
    *,
    complete: bool,
    spawned: bool = True,
) -> str:
    """ECHILD proves emptiness, not the leader status. Neither alone permits X."""
    if not spawned:
        return f"S{stop_signal}" if stop_signal is not None else ""
    if not complete:
        return "C" if child is None else f"C:X{child}"
    if child is None:
        return ""
    kind = _drain_record(
        "zero" if child == 0 else "signaled" if child < 0 else "nonzero",
        stop_signal is not None,
    )
    return f"S{stop_signal}:X{child}" if kind.startswith("S") else f"X{child}"


def resolve_supervisor_status(raw: str, supervisor: int) -> int:
    """Preserve child status separately from stop failures. Auto-reap can supply zero."""
    if raw.startswith("E"):
        name, _, number = raw[1:].partition(" ")
        raise ValueError(f"Failed to execute external command: {name[:64]} (errno {number[:16]})")
    if raw.startswith("R"):
        raise ValueError(
            f"Failed to execute external command: could not enable child subreaper (errno {raw[1:17]})"
        )
    if raw.startswith("C"):
        detail = EXIT_RECORD_RE.fullmatch(raw[2:]) if raw.startswith("C:") else None
        suffix = f" (child returncode {detail[1]})" if detail else ""
        raise ValueError(
            "External command cleanup timed out: descendant processes were still alive" + suffix
        )
    boot_stopped = re.fullmatch(r"S([1-9][0-9]?)", raw)
    if boot_stopped:
        stop = int(boot_stopped[1])
        mirror = 128 + stop
        if supervisor not in {0, mirror}:
            raise ValueError(
                f"External command supervisor status mismatch: reported {mirror}, supervisor returncode {supervisor}"
            )
        outcome = _settled_outcome("none", "Sboot")
        if outcome == "stopped":
            raise ValueError(f"External command stopped by signal {stop} before target launch")
        raise ValueError("Invalid supervisor outcome")
    stopped = re.fullmatch(r"S([1-9][0-9]?):(X.+)", raw)
    stop = int(stopped[1]) if stopped else None
    match = EXIT_RECORD_RE.fullmatch(stopped[2] if stopped else raw)
    if not match:
        raise ValueError(
            "External command supervisor exited without reporting an exit status "
            f"(supervisor returncode {supervisor})"
        )
    child = int(match[1])
    mirror = child if stop is None else 128 + stop
    consistent = {0, mirror}
    if mirror < 0:
        consistent.add(128 - mirror)
    if supervisor not in consistent:
        raise ValueError(
            f"External command supervisor status mismatch: reported {mirror}, supervisor returncode {supervisor}"
        )
    category = "zero" if child == 0 else "signaled" if child < 0 else "nonzero"
    record = "S" + category if stopped else "X0" if child == 0 else "X" + category
    outcome = _settled_outcome("none", record)
    if outcome == "stopped":
        raise ValueError(f"External command stopped by signal {stop} (child returncode {child})")
    if outcome not in ("ok", "signaled", "nonzero"):
        raise ValueError("Invalid supervisor outcome")
    return child


def _drain_record(target_exit: str, supervisor_stop: bool) -> str:
    if supervisor_stop:
        return "S" + target_exit
    if target_exit == "zero":
        return "X0"
    if target_exit == "nonzero":
        return "Xnonzero"
    return "Xsignaled"


def _settled_outcome(parent_stop: str, record: str) -> str:
    if parent_stop == "timeout":
        return "timeout"
    if parent_stop == "cancel":
        return "cancelled"
    if record == "R":
        return "subreaper_error"
    if record == "E":
        return "spawn_error"
    if record == "C":
        return "cleanup_timeout"
    if record == "X0":
        return "ok"
    if record in STOPPED_RECORDS:
        return "stopped"
    if record == "Xnonzero":
        return "nonzero"
    if record == "Xsignaled":
        return "signaled"
    return "protocol_error"


def transition(s: AdapterSubreaperState, event: Event) -> AdapterSubreaperState:
    """Pure transition step. Refused events return the original object (stutter)."""
    op, arg = event

    if op == "open_pipe" and s.phase == "init":
        return replace(s, phase="pipe_open", p_read_open=True, p_write_open=True)

    if op == "spawn_supervisor" and s.phase == "pipe_open":
        return replace(s, phase="boot", c_write_created=True, c_write_open=True)

    if op == "spawn_supervisor_fail" and s.phase == "pipe_open":
        return replace(s, phase="spawn_failed")

    if (
        op == "close_parent_write"
        and s.p_write_open
        and s.phase in ("spawn_failed", "boot", "running", "draining", "reported")
    ):
        return replace(s, p_write_open=False, p_write_closed=s.p_write_closed + 1)

    if (
        op == "settle_spawn_fail"
        and s.phase == "spawn_failed"
        and not s.p_write_open
        and s.p_read_open
    ):
        return replace(
            s,
            phase="settled",
            p_read_open=False,
            p_read_closed=s.p_read_closed + 1,
            outcome="spawn_error",
        )

    if op == "subreaper_fail" and s.phase == "boot" and s.c_write_open:
        return replace(
            s,
            phase="reported",
            record="R",
            c_write_open=False,
            c_write_closed=s.c_write_closed + 1,
        )

    if op == "cmd_spawn_fail" and s.phase == "boot" and s.c_write_open:
        return replace(
            s,
            phase="reported",
            record="E",
            c_write_open=False,
            c_write_closed=s.c_write_closed + 1,
        )

    if op == "spawn_target" and s.phase == "boot" and s.c_write_open:
        return replace(s, phase="running", leader="alive")

    if (
        op == "spawn_descendant"
        and s.phase == "running"
        and s.leader == "alive"
        and s.descendants < MAX_DESCENDANTS
    ):
        return replace(s, descendants=s.descendants + 1)

    if (
        op == "target_exit"
        and arg in ("zero", "nonzero", "signaled")
        and s.phase == "running"
        and s.leader == "alive"
    ):
        return replace(s, phase="draining", leader="zombie", target_exit=arg)

    if op == "stop" and arg in ("timeout", "cancel", "signal"):
        allowed = arg == "signal" or not s.p_write_open
        next_parent_stop = (
            arg if (s.parent_stop == "none" and arg in ("timeout", "cancel")) else s.parent_stop
        )
        if s.phase == "boot" and s.c_write_open and allowed:
            return replace(
                s,
                phase="reported",
                parent_stop=next_parent_stop,
                supervisor_stop=True,
                record="Sboot",
                c_write_open=False,
                c_write_closed=s.c_write_closed + 1,
            )
        if s.phase == "running" and allowed:
            return replace(
                s,
                phase="draining",
                parent_stop=next_parent_stop,
                supervisor_stop=True,
            )
        if s.phase == "draining" and not s.competing_signal and allowed:
            return replace(
                s,
                parent_stop=next_parent_stop,
                competing_signal=True,
            )
        if (
            s.phase == "reported"
            and arg in ("timeout", "cancel")
            and s.parent_stop == "none"
            and not s.p_write_open
        ):
            return replace(s, parent_stop=arg)

    if op == "supervisor_crash" and s.phase in ("boot", "running") and s.c_write_open:
        return replace(
            s,
            phase="reported",
            record="none",
            c_write_open=False,
            c_write_closed=s.c_write_closed + 1,
            drained=False,
        )

    if op == "signal_group" and s.phase == "draining" and should_signal_group(s.leader):
        return replace(s, stale_pgid_signal=s.leader == "reaped")

    if op == "kill_leader" and s.phase == "draining" and s.leader == "alive":
        next_exit = "signaled" if s.target_exit == "none" else s.target_exit
        return replace(s, leader="zombie", target_exit=next_exit)

    if (
        op in ("leader_graceful_exit", "leader_error")
        and s.phase == "draining"
        and s.leader == "alive"
        and s.supervisor_stop
    ):
        return replace(
            s, leader="zombie", target_exit="zero" if op == "leader_graceful_exit" else "nonzero"
        )

    if op == "reap_leader" and s.phase == "draining" and s.leader == "zombie":
        return replace(s, leader="reaped")

    if op == "reap_descendant" and s.phase == "draining" and s.descendants > 0:
        return replace(s, descendants=s.descendants - 1)

    if (
        op == "drain_complete"
        and s.phase == "draining"
        and s.c_write_open
        and s.leader == "reaped"
        and s.descendants == 0
    ):
        return replace(
            s,
            phase="reported",
            record=_drain_record(s.target_exit, s.supervisor_stop),
            c_write_open=False,
            c_write_closed=s.c_write_closed + 1,
        )

    if (
        op == "drain_timeout"
        and s.phase == "draining"
        and s.c_write_open
        and (s.leader != "reaped" or s.descendants > 0)
    ):
        return replace(
            s,
            phase="reported",
            drained=False,
            record="C",
            c_write_open=False,
            c_write_closed=s.c_write_closed + 1,
        )

    if (
        op == "settle"
        and arg in ("normal", "auto_reaped")
        and s.phase == "reported"
        and not s.p_write_open
        and not s.c_write_open
        and s.p_read_open
    ):
        return replace(
            s,
            phase="settled",
            p_read_open=False,
            p_read_closed=s.p_read_closed + 1,
            drained=s.record in DRAINED_RECORDS,
            auto_reaped=arg == "auto_reaped",
            outcome=_settled_outcome(s.parent_stop, s.record),
        )

    return s


def check_invariants(s: AdapterSubreaperState) -> dict[str, bool]:
    """Evaluate all eight formal safety invariants on a state."""
    return {
        "inv_no_double_close": (
            s.p_read_closed <= 1 and s.p_write_closed <= 1 and s.c_write_closed <= 1
        ),
        "inv_pipes_closed_on_settle": (
            s.phase != "settled"
            or (
                not s.p_read_open
                and not s.p_write_open
                and not s.c_write_open
                and s.p_read_closed >= 1
                and s.p_write_closed >= 1
                and (not s.c_write_created or s.c_write_closed >= 1)
            )
        ),
        "inv_exit_status_preserved": (
            (not s.drained or s.record == _drain_record(s.target_exit, s.supervisor_stop))
            and (
                s.outcome != "ok"
                or (
                    s.target_exit == "zero"
                    and s.parent_stop == "none"
                    and not s.supervisor_stop
                    and s.record == "X0"
                )
            )
            and (
                not (
                    s.phase == "settled"
                    and s.drained
                    and s.parent_stop == "none"
                    and not s.supervisor_stop
                    and s.target_exit == "nonzero"
                )
                or s.outcome == "nonzero"
            )
            and (
                not (
                    s.phase == "settled"
                    and s.drained
                    and s.parent_stop == "none"
                    and not s.supervisor_stop
                    and s.target_exit == "signaled"
                )
                or s.outcome == "signaled"
            )
            and (
                not (
                    s.phase == "settled"
                    and s.drained
                    and s.parent_stop == "none"
                    and s.supervisor_stop
                )
                or s.outcome == "stopped"
            )
        ),
        "inv_drained_requires_empty_tree": (
            not s.drained
            or (
                s.phase == "settled"
                and s.leader == "reaped"
                and s.descendants == 0
                and not (s.c_write_open or s.p_read_open or s.p_write_open)
            )
        ),
        "inv_no_stale_pgid_signal": not s.stale_pgid_signal,
        "inv_cleanup_timeout_fails_closed": (
            s.record != "C"
            or (
                not s.drained
                and (
                    s.phase != "settled" or s.outcome in ("cleanup_timeout", "timeout", "cancelled")
                )
            )
        ),
        "inv_subreaper_gates_spawn": (
            s.record != "R"
            or (s.leader == "none" and s.descendants == 0 and s.target_exit == "none")
        ),
        "inv_boot_cancel_prevents_spawn": (
            s.record != "Sboot"
            or (
                s.supervisor_stop
                and s.leader == "none"
                and s.descendants == 0
                and s.target_exit == "none"
                and not s.drained
                and (s.phase != "settled" or s.outcome in ("stopped", "timeout", "cancelled"))
            )
        ),
    }


class Lifecycle:
    """Finite instance matching specs/quint/adapter_subreaper_lifecycle.qnt."""

    def initial(self) -> AdapterSubreaperState:
        return AdapterSubreaperState()

    def actions(self, state: AdapterSubreaperState) -> Iterable[Event]:
        del state
        return ALL_EVENTS

    def step(self, state: AdapterSubreaperState, action: Event) -> AdapterSubreaperState:
        return transition(state, action)

    def project(self, state: AdapterSubreaperState) -> Snapshot:
        return {"s": asdict(state)}
