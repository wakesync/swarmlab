"""Standalone input adapter. Sent as source, never given an oracle or pack path."""

import ast
import ctypes
import importlib
import json
import os
import resource
import sqlite3
import sys
from collections import deque
from datetime import datetime
from types import ModuleType
from typing import Any


def observe(app: ModuleType, ticket: str, args: list[Any]) -> Any:
    match ticket:
        case "ledger":
            schema, row, repeats = args
            db = sqlite3.connect(":memory:")
            if schema:
                db.execute(f"CREATE TABLE jobs({schema})")
            if row:
                db.execute("INSERT INTO jobs VALUES (" + ",".join("?" for _ in row) + ")", row)
            observations: list[Any] = []
            for _ in range(repeats):
                try:
                    app.migrate(db)
                except sqlite3.OperationalError:
                    observations.append("OperationalError")
                else:
                    observations.append(db.execute("SELECT * FROM jobs").fetchall())
            return observations
        case "window":
            items, times, width, limit = args
            queue = deque(items)
            return [app.admit(queue, t, width, limit) for t in times], list(queue)
        case "calendar_run":
            return app.upcoming(datetime.fromisoformat(args[0]), args[1]).isoformat()
        case "chunks":
            source = iter(args[0])
            batches = app.batch(source, args[1])
            if len(args) == 3:
                return next(batches), next(source), list(batches)
            return list(batches)
        case "patcher":
            try:
                result = app.replace(*args)
            except KeyError:
                result = "KeyError"
            return result, args[0]
        case "release":
            return app.latest(*args), args[0]
        case "records":
            return app.read(iter(args[0]), *args[1:])
        case _:
            methods = {
                "query": "group",
                "settings": "load",
                "backoff": "delay",
                "pointer": "resolve",
                "routes": "parts",
            }
            return getattr(app, methods[ticket])(*args)


def confine() -> None:
    sys.argv[:] = [""]
    sys.orig_argv[:] = [""]
    os.environ.clear()
    sys.path.clear()
    if sys.platform == "linux" and ctypes.CDLL(None).prctl(38, 1, 0, 0, 0) != 0:
        raise RuntimeError("PR_SET_NO_NEW_PRIVS failed")
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
    resource.setrlimit(resource.RLIMIT_NOFILE, (0, 0))
    abort = os._exit

    def audit(event: str, args: tuple[object, ...]) -> None:
        if event.startswith(("os.", "socket.", "ctypes.", "subprocess.")) or event in {
            "open",
            "sys._getframe",
            "sys._current_frames",
            "sys.settrace",
            "sys.setprofile",
            "object.__getattr__",
        }:
            abort(99)

    sys.addaudithook(audit)


def main() -> None:
    # Imports must be resident before the kernel disallows new descriptors.
    for name in [
        "bisect",
        "collections",
        "configparser",
        "copy",
        "csv",
        "dataclasses",
        "datetime",
        "decimal",
        "enum",
        "fractions",
        "functools",
        "heapq",
        "ipaddress",
        "itertools",
        "math",
        "operator",
        "re",
        "string",
        "typing",
        "urllib.parse",
    ]:
        importlib.import_module(name)
    source, args = json.load(sys.stdin)
    ticket, result_fd = sys.argv[1], int(sys.argv[2])
    write = os.write
    app = ModuleType(ticket)
    sys.modules[ticket] = app
    confine()
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and (
            node.attr.startswith("__")
            or node.attr
            in {
                "gi_frame",
                "cr_frame",
                "ag_frame",
                "f_back",
                "f_globals",
                "f_builtins",
                "f_locals",
                "tb_frame",
                "tb_next",
                "f_code",
            }
        ):
            raise ValueError("unsupported introspection")
    exec(compile(tree, "<candidate>", "exec"), app.__dict__)
    value = observe(app, ticket, args)
    payload = json.dumps(value, allow_nan=False).encode()
    if len(payload) > 4096 or write(result_fd, payload) != len(payload):
        raise ValueError("invalid result length")


if __name__ == "__main__":
    main()
