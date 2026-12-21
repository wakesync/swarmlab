"""Trusted in-process pytest plugin for Liquid Fuzzer report delivery.

Writes one bounded canonical JSON report to an inherited write-only pipe FD
and closes the FD inside ``pytest_sessionfinish`` before ``atexit`` callbacks
can execute. Also provides the ``fuzz_seed`` fixture so generated tests do not
need ``os`` or ``sys``.
"""

from __future__ import annotations

import contextlib
import json
import os
from collections.abc import Generator
from pathlib import Path

import pytest

REPORT_FD_ENV = "_SWARMLAB_FUZZ_REPORT_FD"
SEED_ENV = "SWARMLAB_FUZZ_SEED"
MAX_REPORT_BYTES = 4 * 1024 * 1024
REPORT_VERSION = 1

_SEED_KEY: pytest.StashKey[int] = pytest.StashKey()
_PLUGIN_KEY: pytest.StashKey[_LiquidFuzzerPlugin] = pytest.StashKey()


def _write_all(fd: int, data: bytes) -> None:
    view = memoryview(data)
    offset = 0
    total = len(view)
    while offset < total:
        written = os.write(fd, view[offset:])
        if written <= 0:
            raise OSError("short write on report pipe")
        offset += written


def _extract_frames(excinfo: pytest.ExceptionInfo[BaseException]) -> list[dict[str, object]]:
    frames: list[dict[str, object]] = []
    for entry in excinfo.traceback:
        frames.append(
            {
                "path": str(entry.path),
                "lineno": int(entry.lineno) + 1,
                "func": str(entry.name),
            }
        )
    return frames


class _LiquidFuzzerPlugin:
    def __init__(self, fd: int | None, seed: int, rootpath: Path) -> None:
        self._fd: int | None = fd
        self._seed = seed
        self._rootpath = rootpath.resolve()
        self._collection_errors: list[str] = []
        self._setup_teardown_errors: list[str] = []
        self._internal_errors: list[str] = []
        self._cases: list[dict[str, object]] = []

    def _item_identity(self, item: pytest.Item) -> tuple[str, str | None, str, str]:
        try:
            rel_file = item.path.resolve().relative_to(self._rootpath).as_posix()
        except (OSError, ValueError):
            rel_file = item.nodeid.split("::", 1)[0]
        if isinstance(item, pytest.Function):
            cls = item.cls
            class_name = cls.__name__ if cls is not None else None
            func_name = item.originalname
            item_name = item.name
        else:
            class_name = None
            func_name = item.name
            item_name = item.name
        return rel_file, class_name, func_name, item_name

    def pytest_collectreport(self, report: pytest.CollectReport) -> None:
        if report.failed:
            self._collection_errors.append(str(report.nodeid)[:500])

    def pytest_internalerror(self, excrepr: object) -> None:
        self._internal_errors.append(str(excrepr)[:500])

    @pytest.hookimpl(wrapper=True)
    def pytest_runtest_makereport(
        self,
        item: pytest.Item,
        call: pytest.CallInfo[object],
    ) -> Generator[None, pytest.TestReport, pytest.TestReport]:
        report = yield
        rel_file, class_name, func_name, item_name = self._item_identity(item)
        if report.when == "setup":
            if report.failed:
                self._setup_teardown_errors.append(f"setup:{item.nodeid}"[:500])
            elif report.skipped:
                self._cases.append(
                    {
                        "nodeid": item.nodeid,
                        "rel_file": rel_file,
                        "class_name": class_name,
                        "func_name": func_name,
                        "item_name": item_name,
                        "outcome": "skipped",
                        "xfail": hasattr(report, "wasxfail"),
                    }
                )
        elif report.when == "call":
            case: dict[str, object] = {
                "nodeid": item.nodeid,
                "rel_file": rel_file,
                "class_name": class_name,
                "func_name": func_name,
                "item_name": item_name,
                "outcome": str(report.outcome),
                "xfail": hasattr(report, "wasxfail"),
            }
            if call.excinfo is not None and report.failed:
                exc_type = call.excinfo.type.__name__
                try:
                    exc_message = str(call.excinfo.value)[:2000]
                except Exception:
                    exc_message = exc_type
                case["exc_type"] = exc_type
                case["exc_message"] = exc_message
                case["frames"] = _extract_frames(call.excinfo)
            self._cases.append(case)
        elif report.when == "teardown" and report.failed:
            self._setup_teardown_errors.append(f"teardown:{item.nodeid}"[:500])
        return report

    @pytest.hookimpl(tryfirst=True)
    def pytest_sessionfinish(
        self,
        session: pytest.Session,
        exitstatus: int | pytest.ExitCode,
    ) -> None:
        del session
        fd = self._fd
        if fd is None:
            return
        self._fd = None
        try:
            payload: dict[str, object] = {
                "version": REPORT_VERSION,
                "seed": self._seed,
                "exitstatus": int(exitstatus),
                "collection_errors": self._collection_errors[:64],
                "setup_teardown_errors": self._setup_teardown_errors[:64],
                "internal_errors": self._internal_errors[:64],
                "cases": self._cases,
            }
            encoded = json.dumps(payload, sort_keys=True, allow_nan=False).encode("utf-8")
            if len(encoded) > MAX_REPORT_BYTES:
                encoded = encoded[: MAX_REPORT_BYTES + 1]
            with contextlib.suppress(OSError):
                _write_all(fd, encoded)
        finally:
            with contextlib.suppress(OSError):
                os.close(fd)


def pytest_configure(config: pytest.Config) -> None:
    raw_fd = os.environ.pop(REPORT_FD_ENV, None)
    fd: int | None = None
    if raw_fd is not None:
        try:
            parsed = int(raw_fd)
            if parsed >= 3:
                fd = parsed
                with contextlib.suppress(OSError):
                    os.set_inheritable(fd, False)
        except ValueError:
            fd = None
    raw_seed = os.environ.get(SEED_ENV, "0")
    try:
        seed = int(raw_seed)
    except ValueError:
        seed = 0
    config.stash[_SEED_KEY] = seed
    plugin = _LiquidFuzzerPlugin(fd=fd, seed=seed, rootpath=Path(config.rootpath))
    config.stash[_PLUGIN_KEY] = plugin
    config.pluginmanager.register(plugin, name="swarmlab_liquid_fuzzer_reporter")


@pytest.fixture(name="fuzz_seed")
def fuzz_seed(request: pytest.FixtureRequest) -> int:
    """Deterministic integer replay seed supplied by the Liquid Fuzzer harness."""
    return request.config.stash.get(_SEED_KEY, 0)
