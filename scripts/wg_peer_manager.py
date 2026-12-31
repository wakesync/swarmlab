"""Hub-side GPU peers. Use one registry in a trusted directory per hub.

Pass the verb first. Feed reconcile-state --instance-id ID --lifecycle-state STATE
on controller events. Allocate with a public key or an exclusive private-key-out.
Provision the latter separately on the outbound-only pod (keepalive 25).
"""

import argparse
import base64
import fcntl
import json
import os
import re
import secrets
import stat
import subprocess
import sys
from collections.abc import Callable, Iterable
from contextlib import ExitStack, suppress
from datetime import UTC, datetime
from ipaddress import IPv4Address, ip_network
from pathlib import Path
from typing import Never

from pydantic import BaseModel, ConfigDict

POOL = tuple(f"10.77.0.{n}/32" for n in range(200, 221))
POOL_RANGE = f"{POOL[0].split('/')[0]}-{POOL[-1].split('/')[0]}"
CLIENTS = ", ".join(f"10.77.0.{n}" for n in (*range(1, 7), 10))
ACTIVE = ("WARMING", "READY", "DRAINING", "PREEMPTING")
TERMINAL = ("STOPPED", "LOST")
LIMIT = 16384
CREATE = os.O_WRONLY | os.O_NOFOLLOW | os.O_CREAT | os.O_EXCL
Runner = Callable[[list[str], str], str]
Generator = Callable[[], tuple[str, str]]


def require(condition: object) -> None:
    if not condition:
        raise ValueError("peer operation refused")


def key(value: str) -> str:
    require(len(value) == 44)
    raw = base64.b64decode(value, validate=True)
    require(len(raw) == 32 and any(raw) and base64.b64encode(raw).decode() == value)
    return value


def endpoint(value: str) -> None:
    host, _, port = value.rpartition(":")
    require(re.fullmatch(r"[1-9][0-9]{0,4}", port) and int(port) <= 65535)
    require(len(host) <= 253)
    if re.fullmatch(r"[0-9.]+", host):
        IPv4Address(host)
    else:
        for label in host.split("."):
            require(re.fullmatch(r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?", label))


class Peer(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    instance_id: str
    peer_ip: str
    public_key: str
    lifecycle_state: str
    allocated_at_utc: str


class Registry(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    interface: str
    peers: list[Peer]

    def validate_pool(self, interface: str) -> None:
        require(self.interface == interface and len(self.peers) <= len(POOL))
        require(len({p.peer_ip for p in self.peers}) == len(self.peers))
        require(len({p.public_key for p in self.peers}) == len(self.peers))
        require(len({p.instance_id for p in self.peers}) == len(self.peers))
        for p in self.peers:
            require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", p.instance_id))
            require(p.peer_ip in POOL and p.lifecycle_state in ACTIVE)
            key(p.public_key)
            require(datetime.fromisoformat(p.allocated_at_utc).tzinfo == UTC)


def rules(peers: Iterable[Peer], interface: str) -> str:
    table = "inet swarmlab_gpu_peers"
    lines = [f"add table {table}", f"flush table {table}", f"table {table} {{"]
    ips = sorted(p.peer_ip for p in peers)
    for hook in ("input", "forward", "output"):
        lines.append(f"chain gpu_{hook} {{ type filter hook {hook} priority -10; policy accept;")
        for ip in ips:
            dst = f"ip daddr {ip}"
            src = f"ip saddr {ip}"
            ingress = f'iifname "{interface}" ' if hook == "forward" else ""
            egress = f'oifname "{interface}" ' if hook == "forward" else ""
            if hook != "input":
                client = f'{ingress}oifname "{interface}" {dst} ip saddr {{ {CLIENTS} }}'
                lines.append(f"{client} tcp dport 8000 ct direction original ct state new accept")
                lines.append(f"{client} ct state established,related accept")
            if hook != "output":
                lines.append(
                    f'{egress}iifname "{interface}" {src} ip daddr {{ {CLIENTS} }} '
                    "ct direction reply ct state established,related accept"
                )
        lines.extend((f"ip daddr {POOL_RANGE} drop", f"ip saddr {POOL_RANGE} drop"))
        lines.append("}")
    return "\n".join([*lines, "}", ""])


def directory(path: Path) -> int:
    parent = path.parent.absolute()
    require(parent.resolve(strict=True) == parent and path.name not in ("", ".."))
    info = parent.stat()
    require(info.st_uid == os.geteuid() and not info.st_mode & 0o022)
    return os.open(parent, os.O_DIRECTORY | os.O_NOFOLLOW)


def publish(fd: int, path: Path, data: bytes, *, rollback: ExitStack | None = None) -> None:
    name = path.name
    temp = ".gpu-" + secrets.token_hex(16)
    handle = os.open(temp, CREATE, 0o600, dir_fd=fd)
    try:
        with os.fdopen(handle, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(handle)
        if rollback is None:
            os.replace(temp, name, src_dir_fd=fd, dst_dir_fd=fd)
        else:
            os.link(temp, name, src_dir_fd=fd, dst_dir_fd=fd, follow_symlinks=False)
            rollback.callback(path.unlink, missing_ok=True)
    finally:
        with suppress(FileNotFoundError):
            os.unlink(temp, dir_fd=fd)
    os.fsync(fd)


def load(fd: int, name: str, interface: str) -> Registry | None:
    try:
        handle = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd)
    except FileNotFoundError:
        return None
    with os.fdopen(handle, "rb") as stream:
        info = os.fstat(handle)
        require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and info.st_size <= LIMIT)
        require(info.st_uid == os.geteuid() and not info.st_mode & 0o077)
        data = stream.read(LIMIT + 1)
        require(len(data) <= LIMIT)
    registry = Registry.model_validate_json(data)
    registry.validate_pool(interface)
    return registry


def live_runner() -> Runner:
    binaries = {"wg": Path("/usr/bin/wg"), "nft": Path("/usr/sbin/nft")}
    for path in binaries.values():
        info = path.lstat()
        require(stat.S_ISREG(info.st_mode) and os.access(path, os.X_OK))
        require(info.st_uid == 0 and not info.st_mode & 0o022)

    def run(argv: list[str], payload: str) -> str:
        return subprocess.run(
            [str(binaries[argv[0]]), *argv[1:]],
            input=payload,
            capture_output=True,
            text=True,
            shell=False,
            timeout=10,
            check=True,
            env={"PATH": "/usr/bin:/usr/sbin"},
        ).stdout.strip()

    return run


def mint(run: Runner) -> tuple[str, str]:
    private = key(run(["wg", "genkey"], ""))
    return private, key(run(["wg", "pubkey"], private + "\n"))


def verify_live(run: Runner, registry: Registry, missing: bool, new_key: str | None) -> None:
    snapshot = run(["wg", "show", registry.interface, "allowed-ips"], "")
    pool = {ip: IPv4Address(ip.split("/")[0]) for ip in POOL}
    expected = {p.public_key: p.peer_ip for p in registry.peers}
    for line in snapshot.splitlines():
        public, routes = line.split(maxsplit=1)
        require(key(public) != new_key)
        allowed = [] if routes == "(none)" else routes.replace(",", " ").split()
        require(allowed or routes == "(none)")
        if public in expected:
            require(allowed == [expected[public]])
        for route in allowed:
            network = ip_network(route)
            for ip, address in pool.items():
                if address in network:
                    require(not missing and expected.get(public) == ip)


def operate(
    a: argparse.Namespace,
    fd: int,
    runner: Runner | None,
    gen: Generator | None,
    rollback: ExitStack,
) -> None:
    interface: str = a.interface
    require(re.fullmatch(r"wg[A-Za-z0-9_-]{1,13}", interface))
    name = Path(a.state_file).name
    loaded = load(fd, name, interface)
    registry = loaded or Registry(interface=interface, peers=[])
    peers = registry.peers
    commands: list[list[str]] = []
    run = (runner or live_runner()) if a.apply and a.action != "status" else None
    instance: str = a.instance_id
    if a.action != "status":
        require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", instance))
    current = next((p for p in peers if p.instance_id == instance), None)
    prefix = ["wg", "set", interface, "peer"]

    def save() -> None:
        registry.validate_pool(interface)
        data = json.dumps(registry.model_dump(), allow_nan=False, sort_keys=True).encode()
        require(len(data) <= LIMIT)
        if run:
            publish(fd, Path(a.state_file), data)

    def firewall() -> None:
        commands.append(["nft", "-f", "-"])
        if run:
            run(commands[-1], rules(peers, interface))

    if a.action == "allocate":
        free = [ip for ip in POOL if all(p.peer_ip != ip for p in peers)]
        require(not current and free)
        ip: str = a.peer_ip if a.peer_ip is not None else free[0]
        require(ip in free)
        if a.endpoint is not None:
            endpoint(a.endpoint)
        private = ""
        public: str = a.public_key
        if a.private_key_out is not None:
            path = Path(a.private_key_out)
            require(path.absolute() != Path(a.state_file).absolute())
            out = directory(path)
            try:
                require(not os.path.lexists(path))
                if gen:
                    private, public = gen()
                elif run:
                    commands.extend((["wg", "genkey"], ["wg", "pubkey"]))
                    private, public = mint(run)
                else:
                    raise ValueError("dry run requires a public key or generator")
                require(key(private) != key(public))
                require(all(p.public_key != public for p in peers))
            finally:
                os.close(out)
        peers.append(
            Peer(
                instance_id=instance,
                peer_ip=ip,
                public_key=key(public),
                lifecycle_state="WARMING",
                allocated_at_utc=datetime.now(UTC).isoformat(),
            )
        )
        registry.validate_pool(interface)
        if run:
            verify_live(run, registry, loaded is None, public)
            if a.private_key_out is not None:
                path = Path(a.private_key_out)
                out = directory(path)
                try:
                    publish(out, path, (private + "\n").encode(), rollback=rollback)
                finally:
                    os.close(out)
        firewall()
        # Reserve before wg: even a timeout cannot orphan a live, reusable IP.
        # On ambiguous failure remove the reservation explicitly before retrying.
        save()
        tail = ["allowed-ips", ip]
        commands.append([*prefix, "<public-key>", *tail])
        if a.endpoint is not None:
            commands[-1].extend(["endpoint", "<endpoint>"])
            tail.extend(["endpoint", a.endpoint])
        if run:
            run([*prefix, public, *tail], "")
    elif a.action != "status":
        terminal = a.action == "remove" or a.lifecycle_state in TERMINAL
        require(current or terminal)
        if run and (current or loaded is None):
            verify_live(run, registry, loaded is None, None)
        if current and terminal:
            commands.append([*prefix, "<public-key>", "remove"])
            if run:
                run([*prefix, current.public_key, "remove"], "")
            peers.remove(current)
            firewall()
            save()
        elif current:
            current.lifecycle_state = a.lifecycle_state
            firewall()
            allowed = ["allowed-ips", current.peer_ip]
            commands.append([*prefix, "<public-key>", *allowed])
            if run:
                run([*prefix, current.public_key, *allowed], "")
            save()
    rollback.pop_all()
    receipt = [(p.peer_ip, p.lifecycle_state) for p in peers]
    result = dict(apply=a.apply, commands=commands, peers=receipt)
    if not a.apply:
        result["nftables"] = rules(peers, interface)
    print(json.dumps(result, allow_nan=False))


class Parser(argparse.ArgumentParser):
    def error(self, message: str) -> Never:
        raise ValueError("invalid arguments")


def main(
    argv: list[str] | None = None, *, runner: Runner | None = None, gen: Generator | None = None
) -> int:
    parser = Parser(description=__doc__, allow_abbrev=False)
    verbs = parser.add_subparsers(dest="action", required=True)
    for action in ("allocate", "remove", "reconcile-state", "status"):
        sub = verbs.add_parser(action, allow_abbrev=False)
        sub.add_argument("--state-file", required=True)
        sub.add_argument("--interface", default="wg-robot0")
        sub.add_argument("--apply", action="store_true")
        sub.set_defaults(instance_id="")
        if action != "status":
            sub.add_argument("--instance-id", required=True)
        if action == "allocate":
            sub.add_argument("--peer-ip")
            sub.add_argument("--endpoint")
            group = sub.add_mutually_exclusive_group(required=True)
            group.add_argument("--public-key")
            group.add_argument("--private-key-out")
        if action == "reconcile-state":
            sub.add_argument("--lifecycle-state", required=True, choices=ACTIVE + TERMINAL)
    try:
        args = parser.parse_args(argv)
        fd = directory(Path(args.state_file))
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            with ExitStack() as rollback:
                operate(args, fd, runner, gen, rollback)
        finally:
            os.close(fd)
    except Exception:
        # Neither subprocess diagnostics nor validation errors are safe to echo.
        print('{"error":"peer operation refused"}', file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
