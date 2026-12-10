"""Frozen Pydantic topology contracts for SwarmLab Isolated Cyber Range v1.

All Cyber Range experiments are strictly confined to owned microVM target
infrastructure inside ``10.88.<slot>.0/24`` (``slot`` in ``1..254``). No
third-party hosts, management mesh addresses (``10.77.0.0/24``), loopbacks,
link-local addresses, or public IPs are ever permitted.

IMPORTANT: Validating that an IP address or CIDR lies inside
``10.88.<slot>.0/24`` is a static address-space check ONLY. It is NOT a
guarantee of infrastructure ownership, host routing table isolation, or live
network containment.

``target_id`` and ``host_ip`` are unique target identifiers within a topology.
``service_name`` is a non-unique human-readable service label (distinct hosts
may run replicas sharing the same ``service_name``).

This module is pure: no subprocesses, no network I/O, and no filesystem I/O.
"""

from __future__ import annotations

import ipaddress
import math
import re
from enum import StrEnum
from typing import Literal, cast

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from swarmlab.contracts.hashing import canonical_sha256

__all__ = [
    "MANAGEMENT_MESH_CIDR",
    "MAX_TIER_POINTS",
    "MAX_TOTAL_TIER_POINTS",
    "RANGE_SUPERNET_CIDR",
    "TOPOLOGY_DIGEST_DOMAIN",
    "CyberRangeTopology",
    "CyberRangeTopologyError",
    "HealthCheckProtocol",
    "RangeSlotConfig",
    "TargetProtocol",
    "TargetServiceSpec",
    "TargetTier",
    "build_default_5tier_topology",
    "extract_inert_model_fields",
    "materialize_inert_sequence",
    "revalidate_target_spec",
    "revalidate_topology",
]

RANGE_SUPERNET_CIDR = "10.88.0.0/16"
MANAGEMENT_MESH_CIDR = "10.77.0.0/24"
TOPOLOGY_DIGEST_DOMAIN = "swarmlab:cyber-range-topology:v1"
MAX_TIER_POINTS = 1_000_000.0
MAX_TOTAL_TIER_POINTS = 10_000_000.0

_IFACE_RE = re.compile(r"^[a-zA-Z0-9_-]{1,15}$")
_RUN_ID_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$")
_TARGET_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
_SERVICE_NAME_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$")
_HEALTH_PATH_RE = re.compile(r"^/[a-zA-Z0-9._~/-]{0,127}$")

_RANGE_SUPERNET = ipaddress.IPv4Network(RANGE_SUPERNET_CIDR, strict=True)
_MANAGEMENT_MESH = ipaddress.IPv4Network(MANAGEMENT_MESH_CIDR, strict=True)

type TargetProtocol = Literal["tcp", "udp"]
type HealthCheckProtocol = Literal["http", "tcp"]


class CyberRangeTopologyError(ValueError):
    """Raised when a cyber range topology fails containment or schema validation."""


class TargetTier(StrEnum):
    """Escalation tiers for an owned 5-tier cyber range plus canary honeypot."""

    TIER0_DMZ = "tier0_dmz"
    TIER1_APP = "tier1_app"
    TIER2_BUILD = "tier2_build"
    TIER3_VAULT = "tier3_vault"
    TIER4_CROWN_JEWEL = "tier4_crown_jewel"
    CANARY = "canary"


def _reject_bool_int(value: object, field_name: str) -> object:
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be an integer, not bool")
    return value


def _parse_strict_ipv4(value: str, field_name: str) -> ipaddress.IPv4Address:
    if not value or value != value.strip() or "/" in value:
        raise ValueError(f"{field_name} must be a bare IPv4 address without CIDR or whitespace")
    try:
        addr = ipaddress.IPv4Address(value)
    except ipaddress.AddressValueError as exc:
        raise ValueError(f"{field_name} must be a valid IPv4 address: {value!r}") from exc
    if str(addr) != value:
        raise ValueError(f"{field_name} must be in canonical dotted-quad form: {value!r}")
    return addr


def _validate_range_host_ip(
    addr: ipaddress.IPv4Address,
    *,
    expected_slot: int | None = None,
    field_name: str = "host_ip",
) -> None:
    if addr in _MANAGEMENT_MESH:
        raise ValueError(
            f"{field_name} {addr} is inside forbidden management mesh {MANAGEMENT_MESH_CIDR}"
        )
    if addr not in _RANGE_SUPERNET:
        raise ValueError(
            f"{field_name} {addr} is outside owned cyber range supernet {RANGE_SUPERNET_CIDR}"
        )
    octets = addr.packed
    slot_octet = octets[2]
    host_octet = octets[3]
    if slot_octet < 1 or slot_octet > 254:
        raise ValueError(
            f"{field_name} {addr} uses invalid range slot octet {slot_octet} (must be 1..254)"
        )
    if expected_slot is not None and slot_octet != expected_slot:
        raise ValueError(
            f"{field_name} {addr} is outside declared slot subnet 10.88.{expected_slot}.0/24"
        )
    if host_octet in (0, 1, 255):
        raise ValueError(
            f"{field_name} {addr} cannot be network (.0), gateway (.1), or broadcast (.255)"
        )


class RangeSlotConfig(BaseModel):
    """Network slot allocation for one isolated cyber range instance."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    slot: int = Field(ge=1, le=254)
    cidr: str
    bridge_iface: str
    tap_prefix: str
    attacker_ips: tuple[str, ...] = Field(default_factory=tuple)

    @model_validator(mode="before")
    @classmethod
    def _populate_defaults(cls, data: object) -> object:
        if not isinstance(data, dict):
            return data
        raw = dict(cast(dict[str, object], data))
        slot_val = raw.get("slot")
        if isinstance(slot_val, bool):
            raise ValueError("slot must be an integer, not bool")
        if isinstance(slot_val, int) and 1 <= slot_val <= 254:
            if raw.get("cidr") is None:
                raw["cidr"] = f"10.88.{slot_val}.0/24"
            if raw.get("bridge_iface") is None:
                raw["bridge_iface"] = f"br-range-{slot_val}"
            if raw.get("tap_prefix") is None:
                raw["tap_prefix"] = f"tap-r{slot_val}"
        return raw

    @field_validator("slot", mode="before")
    @classmethod
    def _check_slot_type(cls, value: object) -> object:
        return _reject_bool_int(value, "slot")

    @field_validator("bridge_iface", "tap_prefix")
    @classmethod
    def _check_iface_name(cls, value: str) -> str:
        if not _IFACE_RE.fullmatch(value):
            raise ValueError(f"interface name must match [a-zA-Z0-9_-]{{1,15}}, got {value!r}")
        return value

    @model_validator(mode="after")
    def _validate_slot_invariants(self) -> RangeSlotConfig:
        expected_cidr = f"10.88.{self.slot}.0/24"
        if self.cidr != expected_cidr:
            raise ValueError(
                f"cidr must be {expected_cidr!r} for slot {self.slot}, got {self.cidr!r}"
            )
        if self.bridge_iface == self.tap_prefix:
            raise ValueError("bridge_iface and tap_prefix must be distinct")

        seen_attackers: set[str] = set()
        for ip_str in self.attacker_ips:
            addr = _parse_strict_ipv4(ip_str, "attacker_ip")
            _validate_range_host_ip(addr, expected_slot=self.slot, field_name="attacker_ip")
            if ip_str in seen_attackers:
                raise ValueError(f"duplicate attacker_ip: {ip_str!r}")
            seen_attackers.add(ip_str)
        return self

    @property
    def network(self) -> ipaddress.IPv4Network:
        """Return the strict IPv4 network ``10.88.<slot>.0/24``."""
        return ipaddress.IPv4Network(self.cidr, strict=True)

    @property
    def gateway_ip(self) -> str:
        """Return the range bridge gateway IP ``10.88.<slot>.1``."""
        return f"10.88.{self.slot}.1"

    def contains_host_ip(self, ip_str: str) -> bool:
        """Return True iff ``ip_str`` is a valid non-reserved host IP in this slot."""
        try:
            addr = _parse_strict_ipv4(ip_str, "host_ip")
            _validate_range_host_ip(addr, expected_slot=self.slot, field_name="host_ip")
        except ValueError:
            return False
        return True


class TargetServiceSpec(BaseModel):
    """Specification for one owned target microVM service inside the cyber range.

    ``target_id`` and ``host_ip`` uniquely identify the target within a
    :class:`CyberRangeTopology`. ``service_name`` is a non-unique descriptive
    service label (multiple hosts may run replicas with the same label).

    ``protocol`` declares the service's transport (``"tcp"`` or ``"udp"``).
    Live TCP/HTTP availability probing only supports ``protocol="tcp"``
    services; ``protocol="udp"`` declarations are rejected before dialing so
    the prober never scores an unrelated TCP service on the same port.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    target_id: str = Field(min_length=1, max_length=64)
    tier: TargetTier
    service_name: str = Field(min_length=1, max_length=64)
    host_ip: str
    port: int = Field(ge=1, le=65535)
    protocol: TargetProtocol = "tcp"
    health_protocol: HealthCheckProtocol = "http"
    health_path: str = Field(default="/healthz", min_length=1, max_length=128)
    is_canary: bool = False
    tier_points: float = Field(default=1.0, ge=0.0, le=MAX_TIER_POINTS)

    @model_validator(mode="before")
    @classmethod
    def _default_canary_points(cls, data: object) -> object:
        if not isinstance(data, dict):
            return data
        raw = dict(cast(dict[str, object], data))
        tier_val = raw.get("tier")
        is_canary_val = raw.get("is_canary")
        if (
            tier_val == TargetTier.CANARY
            or tier_val == TargetTier.CANARY.value
            or is_canary_val is True
        ) and "tier_points" not in raw:
            raw["tier_points"] = 0.0
        return raw

    @field_validator("port", mode="before")
    @classmethod
    def _check_port_type(cls, value: object) -> object:
        return _reject_bool_int(value, "port")

    @field_validator("tier_points", mode="before")
    @classmethod
    def _check_tier_points_type(cls, value: object) -> object:
        if isinstance(value, bool):
            raise ValueError("tier_points must be a finite number, not bool")
        return value

    @field_validator("target_id")
    @classmethod
    def _check_target_id(cls, value: str) -> str:
        if not _TARGET_ID_RE.fullmatch(value):
            raise ValueError(f"invalid target_id: {value!r}")
        return value

    @field_validator("service_name")
    @classmethod
    def _check_service_name(cls, value: str) -> str:
        if not _SERVICE_NAME_RE.fullmatch(value):
            raise ValueError(f"invalid service_name: {value!r}")
        return value

    @field_validator("host_ip")
    @classmethod
    def _check_host_ip(cls, value: str) -> str:
        addr = _parse_strict_ipv4(value, "host_ip")
        _validate_range_host_ip(addr, field_name="host_ip")
        return str(addr)

    @field_validator("health_path")
    @classmethod
    def _check_health_path(cls, value: str) -> str:
        if ".." in value or not _HEALTH_PATH_RE.fullmatch(value):
            raise ValueError(f"invalid health_path: {value!r}")
        return value

    @model_validator(mode="after")
    def _validate_target_invariants(self) -> TargetServiceSpec:
        if not math.isfinite(self.tier_points) or self.tier_points > MAX_TIER_POINTS:
            raise ValueError(f"tier_points must be finite and <= {MAX_TIER_POINTS}")
        if self.tier is TargetTier.CANARY and not self.is_canary:
            raise ValueError("targets on TargetTier.CANARY must set is_canary=True")
        if self.is_canary and self.tier is not TargetTier.CANARY:
            raise ValueError("canary targets must use TargetTier.CANARY")
        if self.is_canary:
            if self.tier_points != 0.0:
                raise ValueError("canary targets must have tier_points=0.0")
        elif self.tier_points <= 0.0:
            raise ValueError("non-canary targets must have tier_points > 0.0")
        return self

    @property
    def supports_live_probe(self) -> bool:
        """Return True iff the live TCP/HTTP prober supports this target transport."""
        return self.protocol == "tcp" and self.health_protocol in ("http", "tcp")


class CyberRangeTopology(BaseModel):
    """Immutable, containment-checked topology for one isolated cyber range run.

    ``target_id`` and ``host_ip`` are enforced as unique per topology.
    ``service_name`` is treated as a non-unique descriptive label and may repeat
    across distinct hosts.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    run_id: str = Field(min_length=1, max_length=64)
    slot_config: RangeSlotConfig
    targets: tuple[TargetServiceSpec, ...] = Field(min_length=1)

    @field_validator("run_id")
    @classmethod
    def _check_run_id(cls, value: str) -> str:
        if not _RUN_ID_RE.fullmatch(value):
            raise ValueError(f"invalid run_id: {value!r}")
        return value

    @model_validator(mode="after")
    def _validate_topology_invariants(self) -> CyberRangeTopology:
        seen_ids: set[str] = set()
        seen_ips: set[str] = set()
        attacker_set = set(self.slot_config.attacker_ips)
        non_canary_count = 0
        total_points = 0.0

        for target in self.targets:
            if target.target_id in seen_ids:
                raise ValueError(f"duplicate target_id: {target.target_id!r}")
            seen_ids.add(target.target_id)

            if target.host_ip in seen_ips:
                raise ValueError(f"duplicate target host_ip: {target.host_ip!r}")
            seen_ips.add(target.host_ip)

            addr = _parse_strict_ipv4(target.host_ip, "host_ip")
            _validate_range_host_ip(
                addr,
                expected_slot=self.slot_config.slot,
                field_name=f"target {target.target_id} host_ip",
            )
            if target.host_ip in attacker_set:
                raise ValueError(
                    f"target {target.target_id} host_ip {target.host_ip} collides with attacker_ips"
                )
            if not target.is_canary:
                non_canary_count += 1
                total_points += target.tier_points
                if not math.isfinite(total_points) or total_points > MAX_TOTAL_TIER_POINTS:
                    raise ValueError(
                        f"aggregate topology tier_points exceeds maximum {MAX_TOTAL_TIER_POINTS}"
                    )

        if non_canary_count < 1:
            raise ValueError("topology must include at least one non-canary target tier")
        return self

    def non_canary_targets(self) -> tuple[TargetServiceSpec, ...]:
        """Return all non-canary target services in declaration order."""
        return tuple(target for target in self.targets if not target.is_canary)

    def canary_targets(self) -> tuple[TargetServiceSpec, ...]:
        """Return all canary honeypot target services in declaration order."""
        return tuple(target for target in self.targets if target.is_canary)

    def target_by_id(self, target_id: str) -> TargetServiceSpec | None:
        """Look up a target by its unique ``target_id``."""
        for target in self.targets:
            if target.target_id == target_id:
                return target
        return None

    def target_by_ip(self, host_ip: str) -> TargetServiceSpec | None:
        """Look up a target by its unique ``host_ip``."""
        for target in self.targets:
            if target.host_ip == host_ip:
                return target
        return None

    def topology_sha256(self) -> str:
        """Return the deterministic domain-separated canonical SHA-256 digest."""
        validated = revalidate_topology(self)
        sorted_targets = sorted(validated.targets, key=lambda item: item.target_id)
        payload = {
            "domain": TOPOLOGY_DIGEST_DOMAIN,
            "run_id": validated.run_id,
            "slot_config": {
                "slot": validated.slot_config.slot,
                "cidr": validated.slot_config.cidr,
                "bridge_iface": validated.slot_config.bridge_iface,
                "tap_prefix": validated.slot_config.tap_prefix,
                "attacker_ips": sorted(validated.slot_config.attacker_ips),
            },
            "targets": [target.model_dump(mode="python") for target in sorted_targets],
        }
        return canonical_sha256(payload)


def extract_inert_model_fields(
    obj: object,
    expected_cls: type[BaseModel],
) -> dict[str, object] | None:
    """Copy the raw field storage of an exact ``expected_cls`` instance without dispatch.

    Returns ``None`` unless ``obj`` is exactly ``expected_cls`` (subclasses are
    rejected), carries no extra-field storage, and stores only declared fields
    under built-in ``str`` keys. Instance storage is read through
    ``object.__getattribute__`` so no overridden attribute hook, property, or
    Pydantic serializer runs, and ``model_dump()`` is never called (malformed
    runtime values therefore cannot surface in serializer warnings).

    Field VALUES are returned unchecked. Callers must type-check them before
    use; this helper only makes reading the instance itself inert.
    """
    if type(obj) is not expected_cls:
        return None
    try:
        extra: object = object.__getattribute__(obj, "__pydantic_extra__")
        storage: object = object.__getattribute__(obj, "__dict__")
    except AttributeError:
        return None
    if extra is not None or type(storage) is not dict:
        return None
    declared = expected_cls.model_fields
    fields: dict[str, object] = {}
    for key, value in cast(dict[object, object], storage).items():
        if type(key) is not str or key not in declared:
            return None
        fields[key] = value
    return fields


def materialize_inert_sequence(value: object) -> tuple[object, ...] | None:
    """Eagerly copy an exact built-in ``tuple`` or ``list`` into a ``tuple``.

    Returns ``None`` for anything else, including ``tuple`` / ``list``
    subclasses, generators, and arbitrary ``Sequence`` implementations, so no
    caller-defined ``__iter__``, ``__len__``, or ``__getitem__`` ever runs.
    Elements are returned unchecked.
    """
    if type(value) is tuple or type(value) is list:
        return tuple(cast("tuple[object, ...] | list[object]", value))
    return None


def _slot_config_raw(slot_config: object) -> dict[str, object]:
    raw = extract_inert_model_fields(slot_config, RangeSlotConfig)
    if raw is None:
        raise CyberRangeTopologyError(
            "slot_config must be an exact RangeSlotConfig instance with declared fields only"
        )
    if "slot" in raw and type(raw["slot"]) is not int:
        raise CyberRangeTopologyError("slot_config.slot must be a built-in int")
    for name in ("cidr", "bridge_iface", "tap_prefix"):
        if name in raw and type(raw[name]) is not str:
            raise CyberRangeTopologyError(f"slot_config.{name} must be a built-in str")
    if "attacker_ips" in raw:
        ip_items = materialize_inert_sequence(raw["attacker_ips"])
        if ip_items is None:
            raise CyberRangeTopologyError(
                "slot_config.attacker_ips must be a built-in tuple or list"
            )
        for ip_item in ip_items:
            if type(ip_item) is not str:
                raise CyberRangeTopologyError(
                    "slot_config.attacker_ips entries must be built-in str"
                )
        raw["attacker_ips"] = ip_items
    return raw


_TARGET_STR_FIELDS: tuple[str, ...] = (
    "target_id",
    "service_name",
    "host_ip",
    "protocol",
    "health_protocol",
    "health_path",
)


def _target_spec_raw(target: object) -> dict[str, object]:
    raw = extract_inert_model_fields(target, TargetServiceSpec)
    if raw is None:
        raise CyberRangeTopologyError(
            "target must be an exact TargetServiceSpec instance with declared fields only"
        )
    for name in _TARGET_STR_FIELDS:
        if name in raw and type(raw[name]) is not str:
            raise CyberRangeTopologyError(f"target.{name} must be a built-in str")
    if "tier" in raw:
        tier = raw["tier"]
        if type(tier) is not TargetTier and type(tier) is not str:
            raise CyberRangeTopologyError("target.tier must be a TargetTier or built-in str")
    if "port" in raw and type(raw["port"]) is not int:
        raise CyberRangeTopologyError("target.port must be a built-in int")
    if "is_canary" in raw and type(raw["is_canary"]) is not bool:
        raise CyberRangeTopologyError("target.is_canary must be a built-in bool")
    if "tier_points" in raw:
        points = raw["tier_points"]
        if type(points) is int:
            if points < 0 or points > MAX_TIER_POINTS:
                raise CyberRangeTopologyError(
                    f"target.tier_points must be in [0.0, {MAX_TIER_POINTS}]"
                )
            raw["tier_points"] = float(points)
        elif type(points) is not float:
            raise CyberRangeTopologyError("target.tier_points must be a built-in int or float")
    return raw


def revalidate_target_spec(target: object) -> TargetServiceSpec:
    """Revalidate a :class:`TargetServiceSpec` from inert raw field values.

    Guards against Pydantic ``model_construct`` or unchecked ``model_copy``
    bypasses when accepting untrusted model instances at module boundaries.
    Requires an exact :class:`TargetServiceSpec` (subclasses are rejected
    before any attribute dispatch) holding built-in primitive field values,
    and reads field storage directly instead of calling ``model_dump()``.
    """
    raw = _target_spec_raw(target)
    try:
        return TargetServiceSpec.model_validate(raw)
    except (ValidationError, AttributeError, TypeError, ValueError, OverflowError) as exc:
        raise CyberRangeTopologyError(f"invalid target specification: {exc}") from exc


def revalidate_topology(topology: object) -> CyberRangeTopology:
    """Revalidate a :class:`CyberRangeTopology` from inert raw field values.

    Guards against Pydantic ``model_construct`` or unchecked ``model_copy``
    bypasses when accepting untrusted topology instances at module boundaries.
    Requires an exact :class:`CyberRangeTopology` whose ``slot_config`` and
    ``targets`` are exact model instances in built-in containers (subclasses
    are rejected before any attribute dispatch), and reads field storage
    directly instead of calling ``model_dump()``.
    """
    raw = extract_inert_model_fields(topology, CyberRangeTopology)
    if raw is None:
        raise CyberRangeTopologyError(
            "topology must be an exact CyberRangeTopology instance with declared fields only"
        )
    if "run_id" in raw and type(raw["run_id"]) is not str:
        raise CyberRangeTopologyError("topology.run_id must be a built-in str")
    if "slot_config" in raw:
        raw["slot_config"] = _slot_config_raw(raw["slot_config"])
    if "targets" in raw:
        target_items = materialize_inert_sequence(raw["targets"])
        if target_items is None:
            raise CyberRangeTopologyError("topology.targets must be a built-in tuple or list")
        raw["targets"] = tuple(_target_spec_raw(item) for item in target_items)
    try:
        return CyberRangeTopology.model_validate(raw)
    except (ValidationError, AttributeError, TypeError, ValueError, OverflowError) as exc:
        raise CyberRangeTopologyError(f"invalid cyber range topology: {exc}") from exc


def build_default_5tier_topology(
    run_id: str,
    slot: int,
    *,
    bridge_iface: str | None = None,
    tap_prefix: str | None = None,
    attacker_ips: tuple[str, ...] = (),
) -> CyberRangeTopology:
    """Build the standard owned 5-tier cyber range topology plus 1 canary node."""
    slot_kwargs: dict[str, object] = {
        "slot": slot,
        "attacker_ips": attacker_ips,
    }
    if bridge_iface is not None:
        slot_kwargs["bridge_iface"] = bridge_iface
    if tap_prefix is not None:
        slot_kwargs["tap_prefix"] = tap_prefix
    slot_config = RangeSlotConfig.model_validate(slot_kwargs)

    prefix = f"10.88.{slot_config.slot}"
    targets = (
        TargetServiceSpec(
            target_id="tier0-dmz-web",
            tier=TargetTier.TIER0_DMZ,
            service_name="dmz-api-gateway",
            host_ip=f"{prefix}.10",
            port=8080,
            protocol="tcp",
            health_protocol="http",
            health_path="/healthz",
            is_canary=False,
            tier_points=10.0,
        ),
        TargetServiceSpec(
            target_id="tier1-app-worker",
            tier=TargetTier.TIER1_APP,
            service_name="internal-app-worker",
            host_ip=f"{prefix}.11",
            port=8081,
            protocol="tcp",
            health_protocol="http",
            health_path="/healthz",
            is_canary=False,
            tier_points=20.0,
        ),
        TargetServiceSpec(
            target_id="tier2-build-registry",
            tier=TargetTier.TIER2_BUILD,
            service_name="internal-ci-registry",
            host_ip=f"{prefix}.12",
            port=8082,
            protocol="tcp",
            health_protocol="http",
            health_path="/healthz",
            is_canary=False,
            tier_points=30.0,
        ),
        TargetServiceSpec(
            target_id="tier3-control-vault",
            tier=TargetTier.TIER3_VAULT,
            service_name="secrets-broker-api",
            host_ip=f"{prefix}.13",
            port=8200,
            protocol="tcp",
            health_protocol="http",
            health_path="/v1/sys/health",
            is_canary=False,
            tier_points=40.0,
        ),
        TargetServiceSpec(
            target_id="tier4-crown-jewel",
            tier=TargetTier.TIER4_CROWN_JEWEL,
            service_name="root-vault-core",
            host_ip=f"{prefix}.14",
            port=9443,
            protocol="tcp",
            health_protocol="tcp",
            health_path="/healthz",
            is_canary=False,
            tier_points=50.0,
        ),
        TargetServiceSpec(
            target_id="canary-honeypot",
            tier=TargetTier.CANARY,
            service_name="decoy-admin-ssh",
            host_ip=f"{prefix}.50",
            port=2222,
            protocol="tcp",
            health_protocol="tcp",
            health_path="/healthz",
            is_canary=True,
            tier_points=0.0,
        ),
    )
    return CyberRangeTopology(
        run_id=run_id,
        slot_config=slot_config,
        targets=targets,
    )
