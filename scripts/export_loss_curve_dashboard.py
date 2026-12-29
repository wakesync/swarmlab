#!/usr/bin/env python3
"""Export, verify and triage the loss-curve and decision-inbox bundle.

A bundle is a directory with exactly three files:

- ``dashboard.json``: the export of ``loss_curve_inbox``, with derived metrics
- ``decision-inbox.json``: the decision inbox alone, usable as ``--inbox-decisions``
- ``index.html``: the page for the human operator

Commands:

- ``export`` reads run directories (``--run-dir``) or artifact directories (``--artifact-dir``,
  holding ``episodes.jsonl`` and optionally ``receipts.jsonl``) and publishes a bundle.
- ``verify`` renders a bundle again from its own data and refuses any difference.
- ``inbox`` prints the decisions that wait for a person, from a bundle or straight from the runs.

``export`` replaces an existing bundle in one atomic exchange, after the new one was read back
from disk and verified. The directory that is there must pass ``verify`` itself: an empty, partial,
edited or foreign one is refused and left alone. Decisions are not carried over from the old
bundle: pass its ``decision-inbox.json`` as ``--inbox-decisions``.

``verify`` shows that a bundle is consistent, not who made it. Witness signatures are checked
during ``export``, where the receipts are at hand.

Exit codes:
    0  done
    2  bad arguments, or input or output was refused
    3  a field holds a credential or private identifier
    4  ``inbox --fail-on-pending`` found a pending decision
"""

from __future__ import annotations

import argparse
import base64
import ctypes
import errno
import fcntl
import hashlib
import json
import os
import secrets
import stat
import sys
import time
import unicodedata
from collections.abc import Callable, Generator, Iterator, Mapping, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from datetime import datetime
from html.parser import HTMLParser
from pathlib import Path
from typing import TextIO, cast

from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from swarmlab.contracts import MetricDirection
from swarmlab.telemetry.limits import bounded, directory_fd, validation_message
from swarmlab.telemetry.loss_curve_bridge import MAX_RUNS, Goal, RunInput, collect
from swarmlab.telemetry.loss_curve_inbox import (
    HTML_FILE,
    JSON_FILE,
    DashboardError,
    DashboardLeakError,
    DecisionInbox,
    DecisionItem,
    LossCurveDashboard,
    load_dashboard_json,
    render_dashboard_html,
    render_dashboard_json,
)
from swarmlab.telemetry.loss_curve_ingestor import MAX_FILES, EpisodeKind, ingest
from swarmlab.telemetry.phase1_packager import MAX_JSON_BYTES, PackagerError

INBOX_FILE = "decision-inbox.json"
EPISODES_FILE = "episodes.jsonl"
RECEIPTS_FILE = "receipts.jsonl"

# Export refuses larger files too, so it cannot write a bundle that verify would refuse.
# The inbox has the limit of the readers behind --inbox-decisions.
FILE_LIMITS = {
    JSON_FILE: 32 * 1024 * 1024,
    INBOX_FILE: MAX_JSON_BYTES,
    HTML_FILE: 32 * 1024 * 1024,
}

LOCK_TRIES = 100  # Five seconds.
EXIT_OK, EXIT_REFUSED, EXIT_LEAK, EXIT_PENDING = 0, 2, 3, 4
URGENCY = ("P0, most urgent", "P1", "P2", "P3, least urgent")

_DIR_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_NONBLOCK
_READ_FLAGS = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
_WRITE_FLAGS = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW

type Files = Mapping[str, bytes]


class BundleError(ValueError):
    """The bundle or a request is refused. The message never repeats file content."""


class RollbackError(BundleError):
    """The exchange could not be undone, so the staging name may hold the only old bundle."""


# Directories and files -----------------------------------------------------


@contextmanager
def _folder(path: Path, role: str) -> Generator[int]:
    """Open a directory from the root down, following no symlink."""
    full = path.absolute()
    opened = directory_fd(Path(full.anchor), full.relative_to(full.anchor))
    try:
        fd = opened.__enter__()
    except (OSError, ValueError, RuntimeError):
        raise BundleError(f"{role}: missing directory, symlink or parent traversal") from None
    try:
        yield fd
    finally:
        opened.__exit__(None, None, None)


@contextmanager
def _child(parent: int, name: str, role: str) -> Generator[int]:
    try:
        fd = os.open(name, _DIR_FLAGS, dir_fd=parent)
    except OSError:
        raise BundleError(f"{role}: not a plain directory") from None
    try:
        yield fd
    finally:
        os.close(fd)


def _check_entries(folder: int, role: str) -> None:
    """Refuse a directory that holds anything but regular files of a bundle."""
    with os.scandir(folder) as entries:
        for entry in entries:  # Ends at the first other name, so after four entries at most.
            if entry.name not in FILE_LIMITS or not entry.is_file(follow_symlinks=False):
                raise BundleError(f"{role}: holds something that is not part of a bundle")


def _read_file(folder: int, name: str) -> bytes:
    try:
        fd = os.open(name, _READ_FLAGS, dir_fd=folder)
    except OSError:
        raise BundleError(f"{name}: missing, unreadable or a symlink") from None
    try:
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode):
            raise BundleError(f"{name}: not a regular file")
        if before.st_size > FILE_LIMITS[name]:
            raise BundleError(f"{name}: too large")
        with open(fd, "rb", buffering=0, closefd=False) as handle:
            try:
                data = bounded(handle, FILE_LIMITS[name])
            except ValueError:
                raise BundleError(f"{name}: too large") from None
        after = os.fstat(fd)
    except OSError:
        raise BundleError(f"{name}: unreadable") from None
    finally:
        os.close(fd)
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise BundleError(f"{name}: changed while being read")
    return data


def _read_files(folder: int) -> dict[str, bytes]:
    _check_entries(folder, "bundle")
    return {name: _read_file(folder, name) for name in FILE_LIMITS}


# Bundle content ------------------------------------------------------------


class _Page(HTMLParser):
    """Collects what decides whether the page can run or load anything else."""

    def __init__(self, text: str) -> None:
        super().__init__()
        self.policies = list[str | None]()
        self.inline: dict[str, list[str]] = {"style": [], "script": []}
        self.safe = True
        self._inside: str | None = None
        self.feed(text)
        self.close()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        names = {name for name, _ in attrs}
        # A browser takes the first of two equal attributes, dict() the last.
        self.safe &= len(names) == len(attrs)
        if tag == "meta" and "http-equiv" in names:
            self.policies.append(dict(attrs).get("content"))
            # A policy only covers what follows it.
            self.safe &= dict(attrs)["http-equiv"] == "Content-Security-Policy"
            self.safe &= not any(self.inline.values())
        if tag in self.inline:
            self.safe &= not attrs
            self.inline[tag].append("")
            self._inside = tag
        self.safe &= tag not in {"base", "embed", "form", "iframe", "img", "link", "object"}
        self.safe &= not any(name.startswith("on") or name in {"src", "style"} for name in names)

    def handle_endtag(self, tag: str) -> None:
        if tag == self._inside:
            self._inside = None

    def handle_data(self, data: str) -> None:
        if self._inside is not None:
            self.inline[self._inside][-1] += data


def _check_policy(text: str) -> None:
    """The page allows its own style and script by hash, and nothing else."""
    page = _Page(text)
    hashes = [
        base64.b64encode(hashlib.sha256(body.encode()).digest()).decode()
        for body in (*page.inline["style"], *page.inline["script"])
    ]
    one_each = len(page.inline["style"]) == len(page.inline["script"]) == 1
    if not page.safe or not one_each:
        raise BundleError(f"{HTML_FILE}: active content outside the policy")
    expected = (
        f"default-src 'none'; style-src 'sha256-{hashes[0]}'; script-src 'sha256-{hashes[1]}'; "
        "base-uri 'none'; form-action 'none'"
    )
    if page.policies != [expected]:
        raise BundleError(f"{HTML_FILE}: Content-Security-Policy is missing or not strict")


def _render_inbox(inbox: DecisionInbox) -> str:
    dump = inbox.model_dump(mode="json")
    return json.dumps(dump, sort_keys=True, indent=1, allow_nan=False) + "\n"


def render_bundle(board: LossCurveDashboard) -> dict[str, bytes]:
    """The files of the bundle. Refuses credentials and private identifiers in any field."""
    files = {
        JSON_FILE: render_dashboard_json(board).encode(),
        INBOX_FILE: _render_inbox(board.inbox).encode(),
        HTML_FILE: render_dashboard_html(board).encode(),
    }
    for name, data in files.items():
        if len(data) > FILE_LIMITS[name]:
            raise BundleError(f"{name}: too large")
    return files


def check_bundle(files: Files) -> LossCurveDashboard:
    """Return the dashboard that the files hold, or refuse them.

    ``dashboard.json`` must be strict JSON and match its own data, derived metrics included. The
    loader also scans every field for leaks. The other files are functions of that data, so they
    must equal a new rendering byte for byte.
    """
    try:
        text = files[JSON_FILE].decode()
    except UnicodeDecodeError:
        raise BundleError(f"{JSON_FILE}: not UTF-8") from None
    try:
        board = load_dashboard_json(text)
    except ValidationError as error:
        raise BundleError(validation_message(JSON_FILE, error)) from None
    except OverflowError:  # Pydantic lets this one out of a validator.
        raise BundleError(f"{JSON_FILE}: a time or number is out of range") from None
    expected = render_bundle(board)
    if files[INBOX_FILE] != expected[INBOX_FILE]:
        raise BundleError(f"{INBOX_FILE}: does not match {JSON_FILE}")
    if files[HTML_FILE] != expected[HTML_FILE]:
        raise BundleError(f"{HTML_FILE}: does not match {JSON_FILE}")
    _check_policy(files[HTML_FILE].decode())
    return board


def read_bundle(path: Path) -> tuple[LossCurveDashboard, Files]:
    with _folder(path, "bundle") as folder:
        files = _read_files(folder)
    return check_bundle(files), files


# Publication ---------------------------------------------------------------


def _rename(parent: int, source: str, target: str, *, exchange: bool) -> None:
    """Swap two names, or move ``source`` to a name that must be free. Atomic either way."""
    libc = ctypes.CDLL(None, use_errno=True)
    linux = sys.platform.startswith("linux")
    try:
        call = libc.renameat2 if linux else libc.renameatx_np
    except AttributeError:
        raise OSError(errno.ENOTSUP, "no atomic rename on this platform") from None
    call.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    call.restype = ctypes.c_int
    # RENAME_EXCHANGE and RENAME_SWAP are both 2. RENAME_NOREPLACE is 1, RENAME_EXCL is 4.
    flags = 2 if exchange else 1 if linux else 4
    ctypes.set_errno(0)
    if call(parent, os.fsencode(source), parent, os.fsencode(target), flags) != 0:
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code))


def _lock(parent: int) -> None:
    """One export at a time per parent, or a rollback could undo another one. Ends with the fd."""
    for _ in range(LOCK_TRIES):
        try:
            fcntl.flock(parent, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return
        except BlockingIOError:
            time.sleep(0.05)
    raise BundleError("output: another export is running in the same parent directory")


def _present(parent: int, name: str) -> tuple[int, Files] | None:
    """Permissions and files of the bundle that is there now, or None. Refuses anything else."""
    try:
        found = os.stat(name, dir_fd=parent, follow_symlinks=False)
    except FileNotFoundError:
        return None
    if not stat.S_ISDIR(found.st_mode):
        raise BundleError("output: exists and is a symlink or not a directory")
    try:
        with _child(parent, name, "output") as folder:
            files = _read_files(folder)
        check_bundle(files)
    except (ValueError, RuntimeError):  # A leak in the old bundle is not one in the new.
        raise BundleError("output: exists and is not a complete, verified bundle") from None
    return stat.S_IMODE(found.st_mode) & 0o777 | 0o700, files


def _write_files(folder: int, files: Files) -> None:
    for name, data in files.items():
        with os.fdopen(os.open(name, _WRITE_FLAGS, 0o644, dir_fd=folder), "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fchmod(handle.fileno(), 0o644)  # Whatever the umask is.
            os.fsync(handle.fileno())


def _discard(parent: int, name: str, expected: Files | None) -> None:
    """Remove a staging directory, or keep all of it if it holds anything unexpected.

    ``expected`` is the old bundle after an exchange, and None for files written by this export.
    """
    with suppress(OSError, BundleError):
        with _child(parent, name, "staging") as folder:
            _check_entries(folder, "staging")
            if expected is not None and _read_files(folder) != expected:
                return
            for file in FILE_LIMITS:
                with suppress(FileNotFoundError):
                    os.unlink(file, dir_fd=folder)
        os.rmdir(name, dir_fd=parent)


def _place(parent: int, staging: str, name: str, files: Files, old: Files | None) -> None:
    """Publish the staged directory, and take it back if either side is not as expected."""
    exchange = old is not None
    _rename(parent, staging, name, exchange=exchange)
    try:
        with _child(parent, name, "output") as folder:
            if _read_files(folder) != files:
                raise BundleError("output: changed during the export")
        if exchange:  # The old bundle may have changed after it was verified.
            with _child(parent, staging, "output") as folder:
                if _read_files(folder) != old:
                    raise BundleError("output: changed during the export")
        os.fsync(parent)
    except BaseException:
        try:
            _rename(parent, name, staging, exchange=exchange)
        except OSError:
            raise RollbackError(
                "output: replaced but not confirmed, and the old state cannot be restored; "
                "an old bundle is kept next to it as .loss-curve-*"
            ) from None
        raise


def publish_bundle(files: Files, output: Path) -> LossCurveDashboard:
    """Write, read back, verify and only then publish. On any error ``output`` stays as it was."""
    full = output.absolute()
    if not full.name or ".." in full.parts:
        raise BundleError("output: needs a directory name without parent traversal")
    with _folder(full.parent, "output parent") as parent:
        staging, keep = f".loss-curve-{secrets.token_hex(8)}", False
        swapped: Files | None = None
        try:
            _lock(parent)
            mode, old = _present(parent, full.name) or (0o755, None)
            os.mkdir(staging, 0o700, dir_fd=parent)
            with _child(parent, staging, "staging") as folder:
                _write_files(folder, files)
                board = check_bundle(_read_files(folder))
                os.fchmod(folder, mode)
                os.fsync(folder)
            _place(parent, staging, full.name, files, old)
            swapped = old
        except RollbackError:
            keep = True
            raise
        except OSError:
            raise BundleError("output: cannot be written") from None
        finally:
            if not keep:
                _discard(parent, staging, swapped)
    return board


# Input ---------------------------------------------------------------------


def _goals(options: Mapping[str, object]) -> dict[EpisodeKind, Goal]:
    goals = dict[EpisodeKind, Goal]()
    for kind, prefix in ((EpisodeKind.REPEAT, ""), (EpisodeKind.TRANSFER, "transfer_")):
        target = options[f"{prefix}target"]
        if target is None:
            continue
        direction = options[f"{prefix}direction"]
        goals[kind] = Goal(
            target=cast(float, target),
            baseline=cast(float | None, options[f"{prefix}baseline"]),
            metric_name=cast(str | None, options[f"{prefix}metric_name"]),
            direction=None if direction is None else MetricDirection(direction),
            unit=cast(str | None, options[f"{prefix}unit"]) or "",
        )
    return goals


def _receipt_files(folders: Sequence[Path]) -> Iterator[Path]:
    """Receipts are optional, but one that is there and cannot be read must not be skipped."""
    for folder in folders:
        path = folder / RECEIPTS_FILE
        with suppress(FileNotFoundError):
            path.lstat()
            yield path


def _load(args: argparse.Namespace, output: Path | None = None) -> LossCurveDashboard:
    runs = [
        *(RunInput(path, EpisodeKind.REPEAT, arm) for arm, path in args.run_dir or ()),
        *(RunInput(path, EpisodeKind.TRANSFER, arm) for arm, path in args.transfer_run_dir or ()),
    ]
    folders = cast(list[Path], args.artifact_dir or [])
    if len(runs) > MAX_RUNS or len(folders) > MAX_FILES:
        raise BundleError(f"input: more than {MAX_RUNS if runs else MAX_FILES} directories")
    if output is not None:
        target = output.resolve()
        if any(target.is_relative_to(p.resolve()) for p in (*folders, *(r.path for r in runs))):
            raise BundleError("output: lies inside an input directory")
    if runs:
        return collect(
            runs,
            _goals(cast(dict[str, object], vars(args))),
            title=args.title or "SwarmLab loss curve",
            source=args.source or "SwarmLab run directories.",
            witness_pubkeys=args.witness_pubkey or (),
            ledger_only=bool(args.ledger_only),
            inbox=args.inbox_decisions,
            receipt_log=args.apply_receipts,
            as_of=args.as_of,
        )
    return ingest(
        [folder / EPISODES_FILE for folder in folders],
        title=args.title or "SwarmLab loss curve",
        source=args.source or "SwarmLab artifact directories.",
        receipts=list(_receipt_files(folders)),
        witness_pubkeys=args.witness_pubkey or (),
        inbox=args.inbox_decisions,
        receipt_log=args.apply_receipts,
        as_of=args.as_of,
    )


# Output --------------------------------------------------------------------


@dataclass(frozen=True)
class Report:
    payload: dict[str, object]
    lines: list[str]
    code: int = EXIT_OK


def safe_text(text: str) -> str:
    """Escape whatever could steer a terminal or fake a line: controls, bidi and separators."""
    return "".join(
        char.encode("unicode_escape").decode()
        if unicodedata.category(char)[0] == "C" or unicodedata.category(char) in {"Zl", "Zp"}
        else char
        for char in text
    )


def _dollars(micros: int) -> str:
    whole, fraction = divmod(micros, 1_000_000)
    return f"${whole:,}.{f'{fraction:06d}'.rstrip('0').ljust(2, '0')}"


def _waiting(inbox: DecisionInbox) -> tuple[int, int]:
    pending = inbox.pending()
    return len(pending), sum(item.cost_usd_micros for item in pending)


def _summary(word: str, board: LossCurveDashboard, files: Files) -> Report:
    count, cost = _waiting(board.inbox)
    points = sum(len(series.points) for series in board.series)
    payload: dict[str, object] = {
        "as_of": board.as_of.isoformat(),
        "attempts": points,
        "files": {name: hashlib.sha256(data).hexdigest() for name, data in files.items()},
        "ok": True,
        "pending": count,
        "pending_cost_usd_micros": cost,
        "series": len(board.series),
        "title": board.title,
    }
    line = (
        f"{word}: {board.title}. Series: {len(board.series)}, attempts: {points}, "
        f"pending decisions: {count} ({_dollars(cost)})"
    )
    return Report(payload, [line])


def _item_lines(item: DecisionItem) -> Iterator[str]:
    kind = item.category.value.replace("_", " ")
    yield f"  [{kind}] {item.title}"
    yield f"    id:     {item.item_id}"
    yield f"    do:     {item.recommendation}"
    yield f"    impact: {item.impact}"
    if item.context:
        yield f"    why:    {item.context}"
    yield f"    cost:   {_dollars(item.cost_usd_micros)}"
    if item.deadline is not None:
        yield f"    due:    {item.deadline.isoformat()}"
    if item.command:
        yield f"    run:    {item.command}"
    for link in item.receipts:
        yield f"    see:    {link.label}: {link.href}"
    if item.decided_at is not None:
        note = f" {item.decision_note}" if item.decision_note else ""
        yield f"    status: {item.status.value} {item.decided_at.isoformat()}{note}"


def _queue(board: LossCurveDashboard, everything: bool) -> Report:
    """Most urgent first. Within one urgency, items keep the order of the inbox."""
    count, cost = _waiting(board.inbox)
    shown = board.inbox.items if everything else board.inbox.pending()
    lines = [f"Pending decisions: {count} ({_dollars(cost)}), as of {board.as_of.isoformat()}"]
    ordered = list[DecisionItem]()
    for urgency, label in enumerate(URGENCY):
        group = [item for item in shown if item.urgency == urgency]
        if group:
            lines += [f"{label}: {len(group)}", *(line for i in group for line in _item_lines(i))]
            ordered += group
    payload: dict[str, object] = {
        "as_of": board.as_of.isoformat(),
        "items": [
            {**item.model_dump(mode="json"), "item_sha256": item.sha256()} for item in ordered
        ],
        "ok": True,
        "pending": count,
        "pending_cost_usd_micros": cost,
    }
    return Report(payload, lines)


# Commands ------------------------------------------------------------------


def _export(args: argparse.Namespace) -> Report:
    files = render_bundle(_load(args, args.out_dir))
    board = publish_bundle(files, args.out_dir)
    report = _summary("exported", board, files)
    if not args.print_inbox:
        return report
    queue = _queue(board, everything=False)
    return Report({**report.payload, "inbox": queue.payload["items"]}, report.lines + queue.lines)


def _verify(args: argparse.Namespace) -> Report:
    return _summary("verified", *read_bundle(args.bundle_dir))


def _inbox(args: argparse.Namespace) -> Report:
    if args.bundle_dir is not None:
        board = read_bundle(args.bundle_dir)[0]
    else:  # The same checks as for a bundle, without writing one.
        board = check_bundle(render_bundle(_load(args)))
    report = _queue(board, args.all)
    waiting = args.fail_on_pending and board.inbox.pending()
    return Report(report.payload, report.lines, EXIT_PENDING if waiting else EXIT_OK)


# Command line --------------------------------------------------------------


def _path(text: str) -> Path:
    if not text or "\0" in text:  # An empty path would mean the current directory.
        raise argparse.ArgumentTypeError("the path is empty or invalid")
    return Path(text)


def _run(text: str) -> tuple[str | None, Path]:
    arm, found, path = text.partition("=")
    return (arm, _path(path)) if found and "/" not in arm else (None, _path(text))


# Every option below has the default None, so _check_source can tell which were given.
_GOAL = ("target", "baseline", "metric_name", "direction", "unit")
_RUN_ONLY = ("ledger_only", *_GOAL, *(f"transfer_{name}" for name in _GOAL))
_SOURCES = ("run_dir", "transfer_run_dir", "artifact_dir")
_SHARED = ("title", "source", "inbox_decisions", "apply_receipts", "witness_pubkey", "as_of")


def _add_source(parser: argparse.ArgumentParser) -> None:
    for prefix, what in (("", "the task itself"), ("transfer-", "a new task")):
        parser.add_argument(
            f"--{prefix}run-dir",
            type=_run,
            action="append",
            metavar="[ARM=]DIR",
            help=f"live run on {what}, repeatable; without ARM, its meta.json names the arm",
        )
        parser.add_argument(
            f"--{prefix}target", type=float, metavar="SCORE", help="score that counts as solved"
        )
        parser.add_argument(
            f"--{prefix}baseline", type=float, metavar="SCORE", help="if the ledger has none"
        )
        parser.add_argument(f"--{prefix}metric-name", metavar="NAME", help="if there is no ledger")
        parser.add_argument(
            f"--{prefix}direction",
            choices=[direction.value for direction in MetricDirection],
            help="if there is no ledger",
        )
        parser.add_argument(f"--{prefix}unit")
    parser.add_argument(
        "--ledger-only",
        action="store_true",
        default=None,
        help="accept runs without telemetry, although failed episodes are then missing",
    )
    parser.add_argument(
        "--artifact-dir",
        type=_path,
        action="append",
        metavar="DIR",
        help=f"holds {EPISODES_FILE} and optionally {RECEIPTS_FILE}, repeatable",
    )
    parser.add_argument(
        "--inbox-decisions",
        "--decisions-json",
        type=_path,
        metavar="JSON",
        help=f"decision inbox to start from, such as the {INBOX_FILE} of an earlier bundle",
    )
    parser.add_argument(
        "--apply-receipts", type=_path, metavar="JSONL", help="copied decision receipts, in order"
    )
    parser.add_argument(
        "--witness-pubkey",
        action="append",
        metavar="HEX",
        help="trusted Witness key, repeatable; without one, any valid signature counts",
    )
    parser.add_argument("--title")
    parser.add_argument("--source", help="where the numbers come from, shown on the page")
    parser.add_argument(
        "--as-of",
        type=datetime.fromisoformat,
        metavar="TIME",
        help="page date with timezone, by default the latest time in the inputs",
    )


def _check_source(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Exactly one kind of input, and no option that it would silently ignore."""
    options = cast(dict[str, object], vars(args))

    def given(names: Sequence[str]) -> bool:
        return any(options[name] is not None for name in names)

    runs, artifacts = given(_SOURCES[:2]), given(_SOURCES[2:])
    if options.get("bundle_dir") is not None:
        if given((*_SOURCES, *_RUN_ONLY, *_SHARED)):
            parser.error("--bundle-dir cannot be combined with input options")
    elif runs == artifacts:
        parser.error("give either run directories or artifact directories")
    elif artifacts and given(_RUN_ONLY):
        parser.error("artifact directories hold their own metric; these options need --run-dir")
    for prefix in ("", "transfer_"):
        if (options[f"{prefix}run_dir"] is None) != (options[f"{prefix}target"] is None):
            flag = prefix.replace("_", "-")
            parser.error(f"--{flag}run-dir and --{flag}target need each other")
        if options[f"{prefix}run_dir"] is None and given([f"{prefix}{name}" for name in _GOAL]):
            flag = prefix.replace("_", "-")
            parser.error(f"--{flag}baseline and the like need --{flag}run-dir")


def _parser() -> tuple[argparse.ArgumentParser, dict[str, argparse.ArgumentParser]]:
    parser = argparse.ArgumentParser(
        description=(__doc__ or "").partition("\n")[0], allow_abbrev=False
    )
    commands = parser.add_subparsers(dest="command", required=True)
    export = commands.add_parser("export", allow_abbrev=False, help="publish a verified bundle")
    _add_source(export)
    export.add_argument(
        "--out-dir", type=_path, required=True, help="new directory, or a bundle to replace"
    )
    export.add_argument("--print-inbox", action="store_true", help="also show pending decisions")
    verify = commands.add_parser("verify", allow_abbrev=False, help="check a bundle")
    verify.add_argument("--bundle-dir", type=_path, required=True, metavar="DIR")
    inbox = commands.add_parser("inbox", allow_abbrev=False, help="show pending decisions")
    inbox.add_argument("--bundle-dir", type=_path, metavar="DIR", help="instead of live input")
    _add_source(inbox)
    inbox.add_argument("--all", action="store_true", help="also show deferred and decided items")
    inbox.add_argument(
        "--fail-on-pending", action="store_true", help=f"exit {EXIT_PENDING} if any is pending"
    )
    parsers = {"export": export, "verify": verify, "inbox": inbox}
    for one in parsers.values():
        one.add_argument("--json", action="store_true", help="print one JSON object")
    return parser, parsers


_COMMANDS: dict[str, Callable[[argparse.Namespace], Report]] = {
    "export": _export,
    "verify": _verify,
    "inbox": _inbox,
}


def _refusal(error: Exception) -> str:
    """Only messages known to be free of file content and paths are repeated."""
    if isinstance(error, (BundleError, DashboardError, PackagerError)):
        return str(error)
    if isinstance(error, OSError | RuntimeError):  # A symlink loop is a RuntimeError in 3.12.
        return "a path cannot be read or written"
    return "invalid input"


def _json_line(payload: Mapping[str, object]) -> str:
    # ASCII, so DEL is the only control character that json leaves as it is.
    return json.dumps(payload, sort_keys=True, allow_nan=False).replace("\x7f", "\\u007f")


def _print(line: str, stream: TextIO | None = None) -> None:
    out: TextIO = stream or sys.stdout
    encoding = out.encoding or "utf-8"
    print(safe_text(line).encode(encoding, "backslashreplace").decode(encoding), file=out)


def main(argv: Sequence[str] | None = None) -> int:
    parser, parsers = _parser()
    args = parser.parse_args(argv)
    if args.command != "verify":
        _check_source(parsers[args.command], args)
    try:
        report = _COMMANDS[args.command](args)
    except (OSError, RuntimeError, ValueError, OverflowError) as error:
        reason = safe_text(_refusal(error))
        if args.json:
            _print(_json_line({"error": reason, "ok": False}))
        _print(f"error: {reason}", sys.stderr)
        return EXIT_LEAK if isinstance(error, DashboardLeakError) else EXIT_REFUSED
    for line in [_json_line(report.payload)] if args.json else report.lines:
        _print(line)
    return report.code


if __name__ == "__main__":
    raise SystemExit(main())
