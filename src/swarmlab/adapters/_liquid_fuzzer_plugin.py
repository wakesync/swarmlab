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
from types import FrameType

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

# Capture stdlib/OS primitives at plugin import time before any test code runs.
_OS_WRITE = os.write
_OS_CLOSE = os.close
_JSON_DUMPS = json.dumps
_SYS_SETPROFILE = sys.setprofile
_SYS_GETPROFILE = sys.getprofile
_OS_PATH_REALPATH = os.path.realpath
_OS_PATH_RELPATH = os.path.relpath
_OS_SEP = os.sep
_SUPPRESS = contextlib.suppress
_MAX_EXECUTED_TARGETS = 512


def _make_reporter_plugin(fd: int | None, seed: int, rootpath: Path) -> object:
    pipe_fd: int | None = fd
    _os_write = _OS_WRITE
    _os_close = _OS_CLOSE
    _json_dumps = _JSON_DUMPS
    _sys_setprofile = _SYS_SETPROFILE
    _sys_getprofile = _SYS_GETPROFILE
    _os_path_realpath = _OS_PATH_REALPATH
    _os_path_relpath = _OS_PATH_RELPATH
    _os_sep = _OS_SEP
    _suppress = _SUPPRESS
    _pytest_function = pytest.Function
    _max_report_bytes = MAX_REPORT_BYTES
    _report_schema_version = REPORT_SCHEMA_VERSION
    _max_executed_targets = _MAX_EXECUTED_TARGETS

    resolved_root_str = _os_path_realpath(str(rootpath))
    resolved_root_prefix = (
        resolved_root_str if resolved_root_str.endswith(_os_sep) else resolved_root_str + _os_sep
    )
    collection_errors: tuple[str, ...] = ()
    setup_teardown_errors: tuple[str, ...] = ()
    internal_errors: tuple[str, ...] = ()
    serialized_cases: tuple[bytes, ...] = ()
    total_case_bytes = 0
    overflowed = False
    path_rel_cache: dict[str, str | None] = {}
    last_executed_nodeid: str | None = None
    last_executed_targets: tuple[tuple[str, str], ...] = ()

    def _write_all_local(target_fd: int, data: bytes) -> None:
        view = memoryview(data)
        offset = 0
        total = len(view)
        while offset < total:
            written = _os_write(target_fd, view[offset:])
            if written <= 0:
                raise OSError("short write on report pipe")
            offset += written

    def _extract_frames_local(
        excinfo: pytest.ExceptionInfo[BaseException],
        expected_path: str | None,
    ) -> list[dict[str, object]]:
        raw_entries = list(excinfo.traceback)
        start_idx = 0
        if expected_path is not None:
            for idx, entry in enumerate(raw_entries):
                try:
                    if _os_path_realpath(str(entry.path)) == expected_path:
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

    def _resolve_repo_rel_py(filename: str) -> str | None:
        if not filename or filename.startswith("<") or not filename.endswith(".py"):
            return None
        try:
            real = _os_path_realpath(filename)
        except OSError:
            return None
        if not real.startswith(resolved_root_prefix):
            return None
        try:
            rel = _os_path_relpath(real, resolved_root_str)
        except ValueError:
            return None
        if _os_sep != "/":
            rel = rel.replace(_os_sep, "/")
        if not rel or rel == ".." or rel.startswith("../"):
            return None
        return rel

    def _item_identity(item: pytest.Item) -> tuple[str, str | None, str | None, str, str]:
        resolved_item: str | None = None
        try:
            resolved_item = _os_path_realpath(str(item.path))
            if resolved_item.startswith(resolved_root_prefix):
                rel_file = _os_path_relpath(resolved_item, resolved_root_str)
                if _os_sep != "/":
                    rel_file = rel_file.replace(_os_sep, "/")
            else:
                rel_file = item.nodeid.split("::", 1)[0]
        except (OSError, ValueError):
            rel_file = item.nodeid.split("::", 1)[0]
        if isinstance(item, _pytest_function):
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
        encoded = _json_dumps(case, sort_keys=True, allow_nan=False).encode("utf-8")
        projected = total_case_bytes + len(encoded) + 1
        if projected > _max_report_bytes:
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

        @pytest.hookimpl(hookwrapper=True)
        def pytest_runtest_call(self, item: pytest.Item) -> Generator[None, None, None]:
            nonlocal last_executed_nodeid, last_executed_targets
            item_rel_file, _, _, _, _ = _item_identity(item)
            executed: set[tuple[str, str]] = set()
            cache = path_rel_cache

            def _profile(frame: FrameType, event: str, arg: object) -> None:
                del arg
                if event != "call" or len(executed) >= _max_executed_targets:
                    return
                code = frame.f_code
                filename = code.co_filename
                rel = cache.get(filename)
                if rel is None:
                    if filename in cache:
                        return
                    rel = _resolve_repo_rel_py(filename)
                    if len(cache) < 4096:
                        cache[filename] = rel
                    if rel is None:
                        return
                if rel == item_rel_file:
                    return
                executed.add((rel, code.co_name))

            prev_profile = _sys_getprofile()
            _sys_setprofile(_profile)
            try:
                yield
            finally:
                _sys_setprofile(prev_profile)
                last_executed_nodeid = item.nodeid
                last_executed_targets = tuple(sorted(executed))

        @pytest.hookimpl(wrapper=True)
        def pytest_runtest_makereport(
            self,
            item: pytest.Item,
            call: pytest.CallInfo[object],
        ) -> Generator[None, pytest.TestReport, pytest.TestReport]:
            nonlocal setup_teardown_errors, last_executed_nodeid, last_executed_targets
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
                executed_pairs = (
                    last_executed_targets if last_executed_nodeid == item.nodeid else ()
                )
                last_executed_nodeid = None
                last_executed_targets = ()
                case: dict[str, object] = {
                    "nodeid": item.nodeid,
                    "rel_file": rel_file,
                    "class_name": class_name,
                    "func_name": func_name,
                    "item_name": item_name,
                    "outcome": str(report.outcome),
                    "xfail": hasattr(report, "wasxfail"),
                    "executed_targets": [
                        {"path": exec_path, "func": exec_func}
                        for exec_path, exec_func in executed_pairs
                    ],
                }
                if call.excinfo is not None and report.failed:
                    exc_type = call.excinfo.type.__name__
                    try:
                        exc_message = str(call.excinfo.value)[:2000]
                    except Exception:
                        exc_message = exc_type
                    case["exc_type"] = exc_type
                    case["exc_message"] = exc_message
                    case["frames"] = _extract_frames_local(call.excinfo, resolved_item)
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
                    encoded = b" " * (_max_report_bytes + 1)
                else:
                    header = _json_dumps(
                        {
                            "collection_errors": list(collection_errors),
                            "exitstatus": int(exitstatus),
                            "internal_errors": list(internal_errors),
                            "seed": seed,
                            "setup_teardown_errors": list(setup_teardown_errors),
                            "version": _report_schema_version,
                        },
                        sort_keys=True,
                        allow_nan=False,
                    ).encode("utf-8")
                    cases_json = b"[" + b",".join(serialized_cases) + b"]"
                    encoded = header[:-1] + b',"cases":' + cases_json + b"}"
                    if len(encoded) > _max_report_bytes:
                        encoded = encoded[: _max_report_bytes + 1]
                with _suppress(OSError):
                    _write_all_local(active_fd, encoded)
            finally:
                with _suppress(OSError):
                    _os_close(active_fd)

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
