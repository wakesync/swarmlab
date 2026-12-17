"""Host-only enforcement. One daemon owns the journal and the tap-sb-* namespace.

Requires the swarmlab-envoy system user, iproute2, conntrack, and Linux >= 6.3
with nft >= 1.0.8 for nft destroy.
"""

import json
import math
import os
import re
import stat
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, replace
from ipaddress import IPv6Address, ip_address
from pathlib import Path
from typing import Any, TypeGuard

import cedarpy  # type: ignore[import-not-found]

from swarmlab.core.network_grants import Slot, identity

BASE_RULES = """
table inet swarmlab_egress {
  set tap_pair { type ifname . ipv4_addr; }
  set no_egress_v4 { type ipv4_addr; flags interval; auto-merge; elements = {
      0.0.0.0/8, 10.0.0.0/8, 100.64.0.0/10, 127.0.0.0/8, 169.254.0.0/16, 172.16.0.0/12,
      192.0.0.0/24, 192.0.2.0/24, 192.88.99.0/24, 192.168.0.0/16, 198.18.0.0/15,
      198.51.100.0/24, 203.0.113.0/24, 224.0.0.0/4, 240.0.0.0/4 } }
  set no_egress_v6 { type ipv6_addr; flags interval; auto-merge; elements = {
      ::/96, ::1/128, ::ffff:0:0/96, 64:ff9b::/96, 64:ff9b:1::/48, 100::/64, 2001::/32,
      2001:db8::/32, 2002::/16, fc00::/7, fe80::/10, fec0::/10, ff00::/8 } }
  chain verify_guest {
    type filter hook prerouting priority raw; policy accept;
    iifname "tap-sb-*" iifname . ip saddr @tap_pair accept
    iifname "tap-sb-*" drop
  }
  chain prerouting_nat {
    type nat hook prerouting priority dstnat; policy accept;
    iifname "tap-sb-*" udp dport 53 redirect to :19104
    iifname "tap-sb-*" tcp dport 53 redirect to :19104
    iifname "tap-sb-*" ip daddr 198.18.0.1 tcp dport 443 redirect to :19103
    iifname "tap-sb-*" tcp dport 443 redirect to :19100
    iifname "tap-sb-*" tcp dport 80  redirect to :19101
  }
  chain input {
    type filter hook input priority filter; policy accept;
    iifname "tap-sb-*" ct status dnat accept
    iifname "tap-sb-*" drop
  }
  chain forward {
    type filter hook forward priority filter; policy accept;
    iifname "tap-sb-*" drop
    oifname "tap-sb-*" drop
  }
  chain output {
    type filter hook output priority filter; policy accept;
    meta skuid "swarmlab-envoy" ip  daddr @no_egress_v4 reject
    meta skuid "swarmlab-envoy" ip6 daddr @no_egress_v6 reject
  }
}
"""


def base_rules(envoy_user: str = "swarmlab-envoy") -> str:
    if not re.fullmatch(r"[a-z_][a-z0-9_-]*", envoy_user):
        raise ValueError("invalid envoy user")
    return BASE_RULES.replace('"swarmlab-envoy"', f'"{envoy_user}"')


def tap_rules(index: int) -> str:
    i = identity(index)
    return f'''table netdev swarmlab_tap_{index} {{
  chain ingress {{
    type filter hook ingress device "{i.tap}" priority -500; policy drop;
    ether saddr != {i.mac} drop
    ether type ip6 drop
    ether type arp arp operation request arp saddr ether {i.mac} arp saddr ip {i.guest} arp daddr ip {i.host} accept
    ether type arp arp operation reply arp saddr ether {i.mac} arp saddr ip {i.guest} arp daddr ip {i.host} accept
    ether type ip ip saddr {i.guest} udp dport 53 accept
    ether type ip ip saddr {i.guest} tcp dport {{ 53, 80, 443 }} accept
  }}
}}
add element inet swarmlab_egress tap_pair {{ "{i.tap}" . {i.guest} }}
'''


def execute(argv: list[str], stdin: str | None) -> None:
    proc = subprocess.run(argv, input=stdin, text=True, capture_output=True, timeout=15)
    if (
        argv[0] == "conntrack"
        and proc.returncode == 1
        and "0 flow entries have been deleted" in proc.stderr
    ):
        return
    proc.check_returncode()


def _record(value: object) -> TypeGuard[dict[str, Any]]:
    return isinstance(value, dict)


def _array(value: object) -> TypeGuard[list[Any]]:
    return isinstance(value, list)


class NetworkPepManager:
    """Single writer. Inputs are trusted minted leases, never guest claims."""

    def __init__(
        self,
        journal: Path,
        runner: Callable[[list[str], str | None], None] = execute,
        clock: Callable[[], float] = time.time,
        capacity: int = 64,
    ):
        if type(capacity) is not int:
            raise ValueError("invalid capacity")
        identity(capacity - 1)
        self.lock = threading.Lock()
        self.clock = clock
        self.run = runner
        self.path = journal
        self.slots = [Slot() for _ in range(capacity)]
        self.used: set[str] = set()
        self.failed = False
        if journal.is_symlink():
            raise ValueError("unsafe journal")
        if journal.exists():
            flags = os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0)
            fd = os.open(journal, flags)
            try:
                if not stat.S_ISREG(os.fstat(fd).st_mode):
                    raise ValueError("journal must be a regular file")
                with os.fdopen(fd, closefd=False) as stream:
                    data = json.load(stream)
            finally:
                os.close(fd)
            if (
                not _record(data)
                or set(data) != {"used", "slots"}
                or not _array(data["used"])
                or not _array(data["slots"])
            ):
                raise ValueError("invalid journal")
            if not all(isinstance(t, str) and t for t in data["used"]):
                raise ValueError("invalid grants")
            self.used = set(data["used"])
            if len(self.used) != len(data["used"]):
                raise ValueError("duplicate grant")
            defaults = asdict(Slot())
            for row in data["slots"]:
                if not _record(row) or row.keys() != defaults.keys():
                    raise ValueError("invalid slot")
                for key, v in row.items():
                    if key in ("now", "release"):
                        if type(v) not in (int, float) or not math.isfinite(v):
                            raise ValueError(key)
                    elif type(v) is not type(defaults[key]):
                        raise ValueError(key)
                if (
                    row["phase"]
                    not in ("free", "quarantined", "active", "installing_rules", "revoking")
                    or row["grant"] not in ("bound", "minted", "expired", "consumed", "revoked")
                    or row["event"] not in ("idle", "failed", "restart")
                ):
                    raise ValueError("invalid state")
            self.slots = [Slot(**row) for row in data["slots"]]
            if len(self.slots) != capacity:
                raise ValueError("capacity changed")
            tokens = [s.token for s in self.slots if s.token]
            if (
                len(tokens) != len(set(tokens))
                or not self.used.issuperset(tokens)
                or sum(s.generation for s in self.slots) != len(self.used)
            ):
                raise ValueError("invalid reservations")
            for s in self.slots:
                if (
                    s.generation < 0
                    or s.previous != s.generation - 1
                    or s.allowed
                    or s.lookup != 0
                    or s.expires <= 0
                    or (s.generation > 0 and s.grant == "minted")
                    or (s.phase == "installing_rules" and s.grant != "bound")
                    or (s.phase == "free" and s.now < s.release + 60)
                    or s.now < 0
                    or s.release > s.now
                    or (s.release < 0 and (s.generation != 0 or s.release != Slot().release))
                    or s.rules != (s.phase in ("active", "revoking"))
                    or s.owners != int(s.grant == "bound")
                    or s.uses != int(s.grant == "consumed")
                    or bool(s.generation) != bool(s.token and s.sandbox)
                    or (s.phase != "free" and not s.generation)
                    or (s.phase in ("free", "quarantined") and s.grant == "bound")
                ):
                    raise ValueError("inconsistent slot")
            for index, s in enumerate(self.slots):
                if s.phase not in ("free", "quarantined"):
                    self._cleanup(index)
                self.slots[index] = s.advance(max(s.now, self.clock())).apply("restart")
        self.run(["nft", "-f", "-"], "destroy table inet swarmlab_egress\n" + base_rules())
        self._save()

    def _save(self) -> None:
        tmp: Path | None = None
        try:
            if self.path.is_symlink():
                raise ValueError("unsafe journal")
            with tempfile.NamedTemporaryFile(mode="w", dir=self.path.parent, delete=False) as f:
                tmp = Path(f.name)
                json.dump(
                    {"used": sorted(self.used), "slots": [asdict(s) for s in self.slots]},
                    f,
                    allow_nan=False,
                )
                f.flush()
                os.fsync(f.fileno())
            tmp.replace(self.path)
            tmp = None
            fd = os.open(self.path.parent, os.O_DIRECTORY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        except Exception:
            self.failed = True
            raise

        finally:
            if tmp is not None:
                tmp.unlink(missing_ok=True)

    def _cleanup(self, index: int, installed: bool = True, created: bool = True) -> None:
        i = identity(index)
        commands: list[list[str]] = []
        if installed:
            commands.append(["nft", "destroy", "table", "netdev", f"swarmlab_tap_{index}"])
        if created:
            commands.append(["conntrack", "-D", "-s", i.guest])
        if installed:
            commands.append(
                [
                    "nft",
                    "destroy",
                    "element",
                    "inet",
                    "swarmlab_egress",
                    "tap_pair",
                    "{",
                    f'"{i.tap}"',
                    ".",
                    i.guest,
                    "}",
                ]
            )
        if created:
            commands.append(["ip", "link", "delete", i.tap])
        errors: list[Exception] = []
        for argv in commands:
            try:
                self.run(argv, None)
            except Exception as exc:
                if isinstance(exc, subprocess.CalledProcessError):
                    message = (exc.stderr or "").strip()
                    if argv[0] == "ip" and message == f'Cannot find device "{i.tap}"':
                        continue
                    if (
                        argv[0] == "nft"
                        and message.splitlines()
                        and message.splitlines()[0].endswith(": No such file or directory")
                        and message.count("Error:") == 1
                    ):
                        continue
                errors.append(exc)
        if errors:
            self.failed = True
            raise ExceptionGroup("host cleanup incomplete", errors)

    def setup(self, sandbox: str, token: str, expires: int) -> tuple[int, int]:
        with self.lock:
            if (
                self.failed
                or type(sandbox) is not str
                or type(token) is not str
                or type(expires) is not int
                or not sandbox
                or not token
                or token in self.used
            ):
                raise ValueError("invalid lease")
            for index in range(len(self.slots)):
                s = self.slots[index].advance(self.clock())
                if s.phase == "quarantined" and s.now >= s.release + 60:
                    s = s.apply("free")
                if s.phase == "free":
                    break
            else:
                raise RuntimeError("no TAP available")
            i = identity(index)
            # Core bind retains the unused-slot sentinel; never journal it after allocation.
            s = replace(s.bind(sandbox, token, expires), release=max(0, s.release))
            self.slots[index] = s
            self.used.add(token)
            self._save()
            installed = created = False
            try:
                self.run(["ip", "tuntap", "add", "dev", i.tap, "mode", "tap"], None)
                created = True
                for family, key in [
                    ("ipv4", "rp_filter=1"),
                    ("ipv4", "accept_local=0"),
                    ("ipv6", "disable_ipv6=1"),
                ]:
                    self.run(["sysctl", "-w", f"net.{family}.conf.{i.tap}.{key}"], None)
                self.run(["ip", "addr", "add", i.host + "/30", "dev", i.tap], None)
                self.run(
                    [
                        "ip",
                        "neigh",
                        "replace",
                        i.guest,
                        "lladdr",
                        i.mac,
                        "nud",
                        "permanent",
                        "dev",
                        i.tap,
                    ],
                    None,
                )
                self.run(["nft", "-f", "-"], tap_rules(index))
                installed = True
                self.run(["ip", "link", "set", i.tap, "up"], None)
                self.slots[index] = s.advance(self.clock()).apply("install")
                self._save()
            except Exception:
                self._cleanup(index, installed, created)
                self.slots[index] = s.advance(max(self.clock(), s.now)).apply("fail")
                self._save()
                raise
            return index, s.generation

    def transition(self, index: int, generation: int, op: str) -> None:
        with self.lock:
            if (
                self.failed
                or type(index) is not int
                or type(generation) is not int
                or not 0 <= index < len(self.slots)
                or op not in ("consume", "revoke", "stop")
            ):
                raise ValueError(op)
            current = self.slots[index]
            now = self.clock()
            s = current.advance(max(now, current.now) if op in ("stop", "revoke") else now)
            if s.generation != generation:
                raise ValueError("stale")
            self.slots[index] = s.apply(op)
            self._save()
            if op == "stop":
                self._cleanup(index)
                self.slots[index] = (
                    self.slots[index].advance(max(s.now, self.clock())).apply("release")
                )
                self._save()

    def authorize(
        self, evaluator: "CedarAuthzEvaluator", index: int, generation: int, request: dict[str, Any]
    ) -> str:
        with self.lock:
            if (
                self.failed
                or type(index) is not int
                or type(generation) is not int
                or not 0 <= index < len(self.slots)
                or not _record(request)
                or not _record(request.get("context"))
            ):
                return "Deny"
            slot, now = self.slots[index], self.clock()
        result = evaluator.evaluate(slot, generation, now, request)
        with self.lock:
            if (
                self.failed
                or self.slots[index] is not slot
                or not now <= self.clock() < slot.expires
            ):
                return "Deny"
            return result


DEFAULT_BUNDLE = Path(__file__).resolve().parents[3] / "policies/cedar"


class CedarAuthzEvaluator:
    def __init__(
        self,
        entities: list[dict[str, Any]],
        bundle: Path = DEFAULT_BUNDLE,
    ):
        self.entities = entities
        self.ready = False
        try:
            self.schema = cedarpy.Schema.from_str((bundle / "swarmlab.cedarschema").read_text())
            self.policies = "\n".join(p.read_text() for p in sorted(bundle.glob("*.cedar")))
            self.ready = cedarpy.validate_policies(self.policies, self.schema).validation_passed  # pyright: ignore[reportUnknownMemberType]
        except Exception:
            self.ready = False

    def evaluate(self, slot: Slot, generation: int, now: float, request: dict[str, Any]) -> str:
        try:
            if (
                not self.ready
                or type(generation) is not int
                or not slot.advance(now).live(generation)
                or slot.sandbox != request["principal"]
            ):
                return "Deny"
            if not any(
                e["uid"] == {"type": "SwarmLab::Sandbox", "id": slot.sandbox}
                and e["attrs"]["grant_id"] == slot.token
                for e in self.entities
            ):
                return "Deny"
            kind, name = request["resource"]
            ctx = dict(request["context"])

            def uid(t: str, v: str) -> str:
                return f"SwarmLab::{t}::{json.dumps(v)}"

            req = {
                "principal": uid("Sandbox", slot.sandbox),
                "action": uid("Action", request["action"]),
                "resource": uid(kind, name),
                "context": ctx,
            }
            addresses: list[str | None] = [None]
            if "dst_ip" in ctx:
                if not isinstance(ctx["dst_ip"], str):
                    return "Deny"
                addr = ip_address(ctx["dst_ip"])
                addresses = [str(addr)]
                # Check both forms: G2 also forbids mapped public addresses.
                if isinstance(addr, IPv6Address) and addr.ipv4_mapped:
                    addresses.insert(0, str(addr.ipv4_mapped))
            for address in addresses:
                if address:
                    ctx["dst_ip"] = {"__extn": {"fn": "ip", "arg": address}}
                result = cedarpy.is_authorized(req, self.policies, self.entities, self.schema)  # pyright: ignore[reportUnknownMemberType]
                if result.diagnostics.errors or result.decision.value != "Allow":
                    return "Deny"
            return "Allow"
        except Exception:
            return "Deny"
