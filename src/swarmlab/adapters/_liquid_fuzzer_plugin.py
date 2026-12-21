"""Trusted in-process pytest plugin for Liquid Fuzzer report delivery.

Writes one bounded canonical JSON report to an inherited write-only pipe FD
and closes the FD inside ``pytest_sessionfinish`` before ``atexit`` callbacks
can execute. Case records are serialized immediately to immutable bytes inside
a closure so in-process test code cannot mutate prior results.
"""

from __future__ import annotations

import contextlib
import json
import os
import secrets
import sys
from collections.abc import Generator
from pathlib import Path

import pytest


def _load_protocol() -> tuple[int, str, int, str]:
    if __package__:
        from swarmlab.adapters._liquid_fuzzer_protocol import (
            MAX_REPORT_BYTES as max_bytes,
        )
        from swarmlab.adapters._liquid_fuzzer_protocol import (
            REPORT_FD_ENV as fd_env,
        )
        from swarmlab.adapters._liquid_fuzzer_protocol import (
            REPORT_SCHEMA_VERSION as schema_version,
        )
        from swarmlab.adapters._liquid_fuzzer_protocol import (
            SEED_ENV as seed_env,
        )

        return max_bytes, fd_env, schema_version, seed_env

    import importlib.util as importlib_util

    proto_path = Path(__file__).resolve().with_name("_liquid_fuzzer_protocol.py")
    proto_spec = importlib_util.spec_from_file_location("_liquid_fuzzer_protocol", proto_path)
    if proto_spec is None or proto_spec.loader is None:
        raise ImportError("Unable to load _liquid_fuzzer_protocol")
    proto_mod = importlib_util.module_from_spec(proto_spec)
    proto_spec.loader.exec_module(proto_mod)
    return (
        int(proto_mod.MAX_REPORT_BYTES),
        str(proto_mod.REPORT_FD_ENV),
        int(proto_mod.REPORT_SCHEMA_VERSION),
        str(proto_mod.SEED_ENV),
    )


MAX_REPORT_BYTES, REPORT_FD_ENV, REPORT_SCHEMA_VERSION, SEED_ENV = _load_protocol()
REPORT_VERSION = REPORT_SCHEMA_VERSION

_SEED_KEY: pytest.StashKey[int] = pytest.StashKey()


def _write_all(fd: int, data: bytes) -> None:
    view = memoryview(data)
    offset = 0
    total = len(view)
    while offset < total:
        written = os.write(fd, view[offset:])
        if written <= 0:
            raise OSError("short write on report pipe")
        offset += written


def _extract_frames(
    excinfo: pytest.ExceptionInfo[BaseException],
    expected_path: Path | None,
) -> list[dict[str, object]]:
    raw_entries = list(excinfo.traceback)
    start_idx = 0
    if expected_path is not None:
        for idx, entry in enumerate(raw_entries):
            try:
                if Path(str(entry.path)).resolve() == expected_path:
                    start_idx = idx
                    break
            except OSError:
                continue
    frames: list[dict[str, object]] = []
    for entry in raw_entries[start_idx:]:
        frames.append(
            {
                "path": str(entry.path),
                "lineno": int(entry.lineno) + 1,
                "func": str(entry.name),
            }
        )
    return frames


def _make_reporter_plugin(fd: int | None, seed: int, rootpath: Path) -> object:
    pipe_fd: int | None = fd
    resolved_root = rootpath.resolve()
    collection_errors: tuple[str, ...] = ()
    setup_teardown_errors: tuple[str, ...] = ()
    internal_errors: tuple[str, ...] = ()
    serialized_cases: tuple[bytes, ...] = ()
    total_case_bytes = 0
    overflowed = False

    def _item_identity(item: pytest.Item) -> tuple[str, Path | None, str | None, str, str]:
        resolved_item: Path | None = None
        try:
            resolved_item = item.path.resolve()
            rel_file = resolved_item.relative_to(resolved_root).as_posix()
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
        return rel_file, resolved_item, class_name, func_name, item_name

    def _record_case(case: dict[str, object]) -> None:
        nonlocal serialized_cases, total_case_bytes, overflowed
        if overflowed:
            return
        encoded = json.dumps(case, sort_keys=True, allow_nan=False).encode("utf-8")
        projected = total_case_bytes + len(encoded) + 1
        if projected > MAX_REPORT_BYTES:
            overflowed = True
            return
        serialized_cases = (*serialized_cases, encoded)
        total_case_bytes = projected

    class _LiquidFuzzerReporter:
        __slots__ = ()

        def pytest_collectreport(self, report: pytest.CollectReport) -> None:
            nonlocal collection_errors
            if report.failed and len(collection_errors) < 64:
                collection_errors = (*collection_errors, str(report.nodeid)[:500])

        def pytest_internalerror(self, excrepr: object) -> None:
            nonlocal internal_errors
            if len(internal_errors) < 64:
                internal_errors = (*internal_errors, str(excrepr)[:500])

        @pytest.hookimpl(wrapper=True)
        def pytest_runtest_makereport(
            self,
            item: pytest.Item,
            call: pytest.CallInfo[object],
        ) -> Generator[None, pytest.TestReport, pytest.TestReport]:
            nonlocal setup_teardown_errors
            report = yield
            rel_file, resolved_item, class_name, func_name, item_name = _item_identity(item)
            if report.when == "setup":
                if report.failed and len(setup_teardown_errors) < 64:
                    setup_teardown_errors = (
                        *setup_teardown_errors,
                        f"setup:{item.nodeid}"[:500],
                    )
                elif report.skipped:
                    _record_case(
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
                    case["frames"] = _extract_frames(call.excinfo, resolved_item)
                _record_case(case)
            elif report.when == "teardown" and report.failed and len(setup_teardown_errors) < 64:
                setup_teardown_errors = (
                    *setup_teardown_errors,
                    f"teardown:{item.nodeid}"[:500],
                )
            return report

        @pytest.hookimpl(tryfirst=True)
        def pytest_sessionfinish(
            self,
            session: pytest.Session,
            exitstatus: int | pytest.ExitCode,
        ) -> None:
            nonlocal pipe_fd
            del session
            active_fd = pipe_fd
            if active_fd is None:
                return
            pipe_fd = None
            try:
                if overflowed:
                    encoded = b" " * (MAX_REPORT_BYTES + 1)
                else:
                    header = json.dumps(
                        {
                            "collection_errors": list(collection_errors),
                            "exitstatus": int(exitstatus),
                            "internal_errors": list(internal_errors),
                            "seed": seed,
                            "setup_teardown_errors": list(setup_teardown_errors),
                            "version": REPORT_SCHEMA_VERSION,
                        },
                        sort_keys=True,
                        allow_nan=False,
                    ).encode("utf-8")
                    cases_json = b"[" + b",".join(serialized_cases) + b"]"
                    encoded = header[:-1] + b',"cases":' + cases_json + b"}"
                    if len(encoded) > MAX_REPORT_BYTES:
                        encoded = encoded[: MAX_REPORT_BYTES + 1]
                with contextlib.suppress(OSError):
                    _write_all(active_fd, encoded)
            finally:
                with contextlib.suppress(OSError):
                    os.close(active_fd)

    return _LiquidFuzzerReporter()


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
    plugin = _make_reporter_plugin(fd=fd, seed=seed, rootpath=Path(config.rootpath))
    config.pluginmanager.register(plugin, name=f"_swarmlab_lf_{secrets.token_hex(8)}")


@pytest.fixture(name="fuzz_seed")
def fuzz_seed(request: pytest.FixtureRequest) -> int:
    """Deterministic integer replay seed supplied by the Liquid Fuzzer harness."""
    return request.config.stash.get(_SEED_KEY, 0)


def _run_as_entrypoint() -> int:
    adapter_dir = str(Path(__file__).resolve().parent)
    sys.path = [p for p in sys.path if p != adapter_dir]
    return int(pytest.main(sys.argv[1:], plugins=[sys.modules[__name__]]))


if __name__ == "__main__":
    raise SystemExit(_run_as_entrypoint())
