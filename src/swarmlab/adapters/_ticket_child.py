"""Standalone input adapter. Sent as source, never given an oracle or pack path."""

import importlib
import json
import os
import sqlite3
import sys
from collections import deque
from datetime import datetime
from typing import Any


def observe(ticket: str, args: list[Any]) -> Any:
    app = importlib.import_module(ticket)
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


if __name__ == "__main__":
    sys.path.append(os.getcwd())
    value = observe(sys.argv[1], json.load(sys.stdin))
    payload = json.dumps(value, allow_nan=False).encode()
    with os.fdopen(int(sys.argv[2]), "wb") as channel:
        channel.write(payload)
