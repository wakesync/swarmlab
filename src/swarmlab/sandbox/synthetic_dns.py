"""Single-question synthetic DNS, no recursion or upstream forwarding."""

import hashlib
import socket
import socketserver
import struct
import threading
import time
from collections import deque
from contextlib import suppress
from ipaddress import IPv4Address
from typing import Any

from .authz_pep import STEWARD, SandboxBinding, SwarmlabAuthzEngine, hostname

HEADER = struct.Struct("!6H")


def question(data: bytes) -> tuple[str, int, int]:
    if len(data) < 12:
        raise ValueError
    _, flags, count, an, ns, ar = HEADER.unpack_from(data)
    if flags & ~0x130 or (count, an, ns) != (1, 0, 0) or ar > 1:
        raise ValueError
    labels: list[str] = []
    pos = 12
    if len(data) == 12:
        raise ValueError
    while size := data[pos]:
        label = data[pos + 1 : pos + 1 + size]
        if size > 63 or pos + 1 + size >= len(data) or b"." in label:
            raise ValueError
        labels.append(label.decode("ascii"))
        pos += 1 + size
    end = pos + 5
    if end > len(data):
        raise ValueError
    kind, klass = struct.unpack_from("!HH", data, pos + 1)
    if ar:
        opt = data[end:]
        if (
            len(opt) < 11
            or opt[:3] != b"\x00\x00)"
            or opt[5:7] != b"\0\0"
            or len(opt) != 11 + int.from_bytes(opt[9:11], "big")
        ):
            raise ValueError
        offset = 11
        while offset < len(opt):
            if offset + 4 > len(opt):
                raise ValueError
            offset += 4 + int.from_bytes(opt[offset + 2 : offset + 4], "big")
        if offset != len(opt):
            raise ValueError
    elif end != len(data):
        raise ValueError
    if klass != 1:
        raise ValueError
    if pos - 12 >= 255:
        raise ValueError
    return ".".join(labels).lower(), kind, end


def synthetic(sandbox: str, name: str) -> IPv4Address:
    name = name.lower()
    if name == STEWARD:
        return IPv4Address("198.18.0.1")
    digest = hashlib.sha256(f"{sandbox}\0{name}".encode()).digest()
    return IPv4Address("198.18.0.2") + int.from_bytes(digest, "big") % 131069


class _LimitedServer(socketserver.ThreadingMixIn, socketserver.BaseServer):
    """One thread per request, up to ``slots``. A request beyond that is dropped."""

    allow_reuse_address = True
    slots: threading.BoundedSemaphore

    def process_request(self, request: Any, client_address: Any) -> None:
        if not self.slots.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except Exception:
            self.slots.release()
            raise

    def process_request_thread(self, request: Any, client_address: Any) -> None:
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.slots.release()


class SyntheticDnsStub:
    def __init__(self, engine: SwarmlabAuthzEngine, limit: int = 100, window: float = 1):
        if limit < 1 or window <= 0:
            raise ValueError("invalid rate")
        self.engine, self.limit, self.window = engine, limit, window
        self.windows: dict[str, deque[float]] = {}
        self.lock = threading.Lock()

    def admit(self, sandbox: str) -> bool:
        with self.lock:
            now = time.monotonic()
            for key in list(self.windows):
                if self.windows[key][-1] <= now - self.window:
                    del self.windows[key]
            times = self.windows.setdefault(sandbox, deque())
            while times and times[0] <= now - self.window:
                times.popleft()
            if len(times) >= self.limit:
                return False
            times.append(now)
            return True

    def allowed(self, b: SandboxBinding, name: str) -> bool:
        try:
            return self.engine.permits(b, hostname(name))
        except ValueError:
            return False

    def reply(self, data: bytes, ip: str) -> bytes:
        ident = int.from_bytes(data[:2], "big")
        flags = 0x8080 | (int.from_bytes(data[2:4], "big") & 0x100)
        try:
            name, kind, end = question(data)
        except (ValueError, IndexError, struct.error):
            return HEADER.pack(ident, flags | 1, 0, 0, 0, 0)
        answer = b""
        reg = self.engine.registry
        b = reg.lookup(ip)
        if not b or not self.admit(b.sandbox_id) or kind not in (1, 28):
            flags |= 5
        elif not self.allowed(b, name):
            flags |= 3
        elif reg.lookup(ip, b.generation) is not b:
            flags |= 5
        elif kind == 1:
            answer = struct.pack(
                "!HHHIH4s", 0xC00C, 1, 1, 30, 4, synthetic(b.sandbox_id, hostname(name)).packed
            )
        opt = b""
        if end < len(data):  # question() validated the sole additional RR as EDNS0.
            opt = struct.pack("!BHHIH", 0, 41, 1232, 0, 0)
        header = HEADER.pack(ident, flags, 1, int(bool(answer)), 0, int(bool(opt)))
        return header + data[12:end] + answer + opt

    def servers(
        self,
        host: str,
        port: int = 19104,
        *,
        tcp_limit: int = 64,
        udp_limit: int = 64,
        tcp_lifetime_s: float = 30,
    ) -> tuple[socketserver.UDPServer, socketserver.TCPServer]:
        """Excess datagrams get no reply. Excess connections are closed.

        A connection is shut down ``tcp_lifetime_s`` after its handler starts, whatever it is
        doing. Its slot is free once a policy check that is still running returns. A single
        read or reply gets at most 3 s of that time.
        """
        stub = self

        class UDP(socketserver.DatagramRequestHandler):
            def handle(self) -> None:
                self.wfile.write(stub.reply(self.rfile.read(), self.client_address[0]))

        class TCP(socketserver.StreamRequestHandler):
            def take(self, size: int, deadline: float) -> bytes | None:
                # The socket timeout restarts with every byte, so it does not limit the connection.
                data = b""
                while len(data) < size:
                    left = deadline - time.monotonic()
                    if left <= 0:
                        return None
                    self.connection.settimeout(min(3, left))
                    block = self.connection.recv(size - len(data))
                    if not block:
                        return None
                    data += block
                return data

            def cutoff(self) -> None:
                with suppress(OSError):
                    self.connection.shutdown(socket.SHUT_RDWR)

            def handle(self) -> None:
                deadline = time.monotonic() + tcp_lifetime_s
                # A policy check can wait for a lock, where no socket timeout applies.
                timer = threading.Timer(tcp_lifetime_s, self.cutoff)
                timer.daemon = True
                timer.start()
                try:
                    self.answer(deadline)
                finally:
                    timer.cancel()
                    timer.join()

            def answer(self, deadline: float) -> None:
                while prefix := self.take(2, deadline):
                    data = self.take(int.from_bytes(prefix, "big"), deadline)
                    if data is None or time.monotonic() >= deadline:
                        return
                    reply = stub.reply(data, self.client_address[0])
                    left = deadline - time.monotonic()
                    if left <= 0:
                        return
                    self.connection.settimeout(min(3, left))  # For all of sendall
                    self.connection.sendall(len(reply).to_bytes(2, "big") + reply)

        class DatagramServer(_LimitedServer, socketserver.UDPServer):
            max_packet_size = 65535
            slots = threading.BoundedSemaphore(udp_limit)

        class StreamServer(_LimitedServer, socketserver.TCPServer):
            slots = threading.BoundedSemaphore(tcp_limit)

        tcp = StreamServer((host, port), TCP)
        try:
            return DatagramServer((host, tcp.server_address[1]), UDP), tcp
        except OSError:
            tcp.server_close()
            raise
