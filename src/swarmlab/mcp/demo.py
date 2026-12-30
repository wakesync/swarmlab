"""``python -m swarmlab.mcp.demo``: drive a real stdio server from end to end.

The bounties and the Witness are the built-in data-only samples. The demo checks the
protocol, the commit-reveal flow, signatures and leaderboard separation. It does not
exercise a sandbox.
"""

from __future__ import annotations

import difflib
import json
import os
import secrets
import signal
import subprocess
import sys
import tempfile
import threading
from contextlib import suppress
from pathlib import Path
from typing import cast

from swarmlab.mcp._mcp_bounded import MAX_BYTES, read_file, validate_tree
from swarmlab.mcp.prescreen import commit_hash
from swarmlab.mcp.receipts import PUBLIC_KEY_FILE, verify_receipt

TIMEOUT_SECONDS = 60.0
BOUNTY = "golomb-ruler-10"
SOLUTION = "0 1 6 10 23 26 34 41 53 55\n"

type Json = dict[str, object]


class DemoError(RuntimeError):
    pass


def check(condition: bool, label: str) -> None:
    if not condition:
        raise DemoError(f"FAILED: {label}")
    sys.stdout.write(f"ok   {label}\n")


def obj(value: object) -> Json:
    if not isinstance(value, dict):
        raise DemoError("expected a JSON object")
    return cast(Json, value)


def items(value: object) -> list[Json]:
    if not isinstance(value, list):
        raise DemoError("expected a JSON array")
    return [obj(item) for item in cast(list[object], value)]


def make_diff(path: str, old: str, new: str) -> str:
    if len(path) > 4096 or len(old) + len(new) > 1048576:
        raise DemoError("diff input too large")
    old_lines = old.splitlines(keepends=True)
    new_lines = new.splitlines(keepends=True)
    if len(old_lines) + len(new_lines) > 131072:
        raise DemoError("diff input too large")
    return "".join(difflib.unified_diff(old_lines, new_lines, f"a/{path}", f"b/{path}"))


class StdioClient:
    """Minimal MCP client for a server subprocess."""

    def __init__(self, state_dir: Path) -> None:
        env = {k: v for k, v in os.environ.items() if k in ("PATH", "HOME", "LANG", "VIRTUAL_ENV")}
        if any(len(value) > 32768 for value in env.values()):
            raise DemoError("environment too large")
        env["SWARMLAB_MCP_CONTRIBUTOR"] = "demo-alice"
        env["PYTHONPATH"] = str(Path(__file__).resolve().parents[2])
        self.process = subprocess.Popen(
            [sys.executable, "-B", "-m", "swarmlab.mcp", "--state-dir", str(state_dir)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            env=env,
            start_new_session=True,
        )
        self._process_lock = threading.Lock()
        self._watchdog = threading.Timer(TIMEOUT_SECONDS, self._kill)
        self._watchdog.daemon = True
        self._watchdog.start()
        self._next_id = 0

    def _kill(self) -> None:
        with self._process_lock, suppress(ProcessLookupError, PermissionError):
            if self.process.poll() is None:
                os.killpg(self.process.pid, signal.SIGKILL)

    def __enter__(self) -> StdioClient:
        return self

    def __exit__(self, *exc: object) -> None:
        assert self.process.stdin is not None and self.process.stdout is not None
        try:
            with suppress(BrokenPipeError):
                self.process.stdin.close()
            try:
                with self._process_lock:
                    self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self._kill()
                with self._process_lock:
                    self.process.wait(timeout=5)
        finally:
            self._watchdog.cancel()
            self.process.stdout.close()

    def send_raw(self, line: bytes) -> None:
        assert self.process.stdin is not None
        if len(line) >= MAX_BYTES:
            raise DemoError("request too large")
        self.process.stdin.write(line + b"\n")
        self.process.stdin.flush()

    def read(self) -> Json:
        assert self.process.stdout is not None
        line = self.process.stdout.readline(MAX_BYTES + 1)
        if len(line) > MAX_BYTES or not line.endswith(b"\n"):
            raise DemoError("the server closed its output")
        parsed: object = json.loads(line.decode())
        validate_tree(parsed)
        return obj(parsed)

    def request(self, method: str, params: Json | None = None) -> Json:
        self._next_id += 1
        message = {"jsonrpc": "2.0", "id": self._next_id, "method": method, "params": params or {}}
        validate_tree(message)
        self.send_raw(json.dumps(message).encode("utf-8"))
        reply = self.read()
        if reply.get("id") != self._next_id:
            raise DemoError("reply id does not match the request")
        return reply

    def notify(self, method: str) -> None:
        self.send_raw(json.dumps({"jsonrpc": "2.0", "method": method}).encode("utf-8"))

    def call(self, tool: str, **arguments: object) -> Json:
        """Call a tool that must succeed and return its structured result."""
        reply = self.request("tools/call", {"name": tool, "arguments": arguments})
        result = obj(reply.get("result"))
        if result.get("isError") is not False:
            raise DemoError(f"{tool} failed: {result.get('structuredContent')}")
        return obj(result.get("structuredContent"))

    def submit(self, contributor: str, patch: str) -> Json:
        lease = self.call("swarmlab_claim_lease", bounty_id=BOUNTY, contributor_id=contributor)
        lease_id = str(lease["lease_id"])
        nonce = secrets.token_hex(32)
        self.call(
            "swarmlab_commit_patch",
            lease_id=lease_id,
            contributor_id=contributor,
            commit_hash=commit_hash(patch, nonce, lease_id, contributor),
        )
        return self.call(
            "swarmlab_submit_patch",
            lease_id=lease_id,
            contributor_id=contributor,
            patch_diff=patch,
            nonce=nonce,
        )


def run(client: StdioClient, state_dir: Path) -> None:
    hello = obj(
        client.request(
            "initialize",
            {
                "protocolVersion": "2025-06-18",
                "capabilities": {},
                "clientInfo": {"name": "spoofed-frontier-model", "version": "1"},
            },
        ).get("result")
    )
    check(hello.get("protocolVersion") == "2025-06-18", "initialize")
    client.notify("notifications/initialized")
    tools = items(obj(client.request("tools/list").get("result")).get("tools"))
    check(len(tools) == 6, "tools/list returns 6 tools")

    bounties = items(client.call("swarmlab_list_bounties")["bounties"])
    bounty = next(b for b in bounties if b["bounty_id"] == BOUNTY)
    check(bounty["current_best"] == 80.0, "list_bounties shows the baseline")
    path = str(cast(list[object], bounty["allowed_paths"])[0])
    patch = make_diff(path, "0 1 3 7 12 20 30 44 65 80\n", SOLUTION)

    first = client.submit("demo-alice", patch)
    receipt = obj(first["receipt"])
    check(receipt["verdict"] == "pass", "claim, commit and submit give a passing receipt")
    fetched = client.call("swarmlab_get_receipt", receipt_id=receipt["receipt_id"])
    check(fetched["receipt"] == receipt, "get_receipt returns the same receipt")
    # Pin the key from the server's state directory, not from the receipt itself.
    pinned = read_file(state_dir / PUBLIC_KEY_FILE, 256).decode("ascii").strip()
    check(verify_receipt(receipt, pinned), "receipt signature verifies with the pinned key")
    forged = {**receipt, "log_improvement_score": 99.0}
    check(not verify_receipt(forged, pinned), "edited receipt fails verification")

    copied = obj(client.submit("demo-alice", patch)["receipt"])
    check(copied["log_improvement_score"] == 0.0, "resubmitting the same patch scores 0")
    hostile = obj(
        client.submit("demo-alice", make_diff("verifier/check.py", "a\n", "b\n"))["receipt"]
    )
    check(hostile["verdict"] == "rejected_hostile", "patch to a frozen path is rejected")

    spoof = client.request(
        "tools/call",
        {
            "name": "swarmlab_claim_lease",
            "arguments": {
                "bounty_id": BOUNTY,
                "contributor_id": "demo-alice",
                "model_id": "spoofed-frontier-model",
            },
        },
    )
    check(obj(spoof.get("error")).get("code") == -32602, "self-reported model_id is refused")
    attested = client.call("swarmlab_leaderboard", track="attested_evals")
    check(attested["rows"] == [], "attested_evals is still empty")
    arena = items(client.call("swarmlab_leaderboard", track="open_arena")["rows"])
    check(arena[0]["contributor_id"] == "demo-alice", "open_arena ranks demo-alice first")

    sys.stdout.write("\nsigned receipt:\n" + json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    sys.stdout.write("\nopen_arena:\n" + json.dumps(arena, indent=2, sort_keys=True) + "\n")


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="swarmlab-mcp-demo-") as tmp:
        state_dir = Path(tmp).resolve() / "state"
        try:
            with StdioClient(state_dir) as client:
                run(client, state_dir)
        except (DemoError, OSError, ValueError, RecursionError, subprocess.TimeoutExpired) as exc:
            sys.stdout.write(f"{exc}\nDEMO FAILED\n")
            return 1
    sys.stdout.write("\nDEMO PASSED\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
