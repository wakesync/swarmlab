"""Strict Pydantic configuration and telemetry schemas for SwarmLab multi-node clusters."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal, cast

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ._ops_bounded import check_tree, loads_json, read_file

_SLOT_ID_RE = r"^[A-Za-z0-9._-]{1,64}$"

MAX_CONFIG_BYTES = 1 << 20
MAX_CONFIG_DEPTH = 16
MAX_CONFIG_NODES = 100_000
MAX_CONFIG_ALIASES = 256
MAX_TEXT_CHARS = 8192
MAX_WIRE_INT = (1 << 53) - 1
MAX_ROSTER_NODES = 4096
MAX_GATEWAY_SLOTS = 4096
MAX_PATH_PREFIXES = 256
MAX_TIMEOUT_S = 7 * 86400.0
MAX_BODY_BYTES = 1 << 30
MAX_TELEMETRY_EVENTS = 1_000_000
MAX_HEARTBEAT_RECORDS = 65_536
MAX_SNAPSHOT_RECORDS = 1 << 20


def _require_aware_datetime(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("datetime must be timezone-aware")
    return value


class _ClusterModel(BaseModel):
    """No field here is a flag, so a boolean is always a mistyped number or string."""

    model_config = ConfigDict(
        frozen=True, extra="forbid", allow_inf_nan=False, str_max_length=MAX_TEXT_CHARS
    )

    @field_validator("*", mode="before")
    @classmethod
    def _refuse_bool(cls, value: object) -> object:
        if isinstance(value, bool):
            raise ValueError("expected a value, not a boolean")
        return value

    @field_validator("*", mode="after")
    @classmethod
    def _bound_int(cls, value: object) -> object:
        if isinstance(value, int) and abs(value) > MAX_WIRE_INT:
            raise ValueError(f"integer magnitude must be <= {MAX_WIRE_INT}")
        return value


class RolloutPhase(StrEnum):
    """Lifecycle phase for an active worker rollout on a cluster node."""

    THINKING = "thinking"
    PATCHING = "patching"
    COMPILING = "compiling"
    WITNESS_VM = "witness-vm"
    RECORDED = "recorded"


class BuildLockStatus(_ClusterModel):
    """Compile semaphore utilization on a bare-metal cluster node."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    used: int = Field(default=0, ge=0)
    max: int = Field(default=3, ge=1)

    @model_validator(mode="after")
    def _validate_bounds(self) -> BuildLockStatus:
        if self.used > self.max:
            raise ValueError("build_lock.used cannot exceed build_lock.max")
        return self


class NodeConfig(_ClusterModel):
    """Static roster entry for one bare-metal worker or coordinator node."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    node_id: str = Field(min_length=1, pattern=r"^[a-z0-9][a-z0-9._-]{0,63}$")
    host: str = Field(min_length=1)
    datacenter: str = Field(default="default", min_length=1)
    cpu_cores: int = Field(default=6, ge=1)
    cpu_threads: int = Field(default=12, ge=1)
    ecc_ram_gib: float = Field(default=251.6, gt=0.0)
    tmpfs_gib: float = Field(default=160.0, ge=0.0)
    max_build_locks: int = Field(default=3, ge=1)
    max_microvms: int = Field(default=50, ge=1)
    role: Literal["coordinator", "worker", "hybrid"] = "worker"

    @model_validator(mode="after")
    def _validate_threads(self) -> NodeConfig:
        if self.cpu_threads < self.cpu_cores:
            raise ValueError("cpu_threads must be greater than or equal to cpu_cores")
        return self


class ClusterRosterConfig(_ClusterModel):
    """Cluster topology loaded from YAML or JSON without hardcoded deployment IPs."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    cluster_name: str = Field(default="swarmlab-cluster", min_length=1)
    coordinator_bind_host: str = Field(default="127.0.0.1", min_length=1)
    coordinator_bind_port: int = Field(default=18910, ge=0, le=65535)
    heartbeat_timeout_seconds: float = Field(default=30.0, gt=0.0, le=MAX_TIMEOUT_S)
    nodes: tuple[NodeConfig, ...] = Field(min_length=1, max_length=MAX_ROSTER_NODES)

    @model_validator(mode="after")
    def _validate_unique_nodes(self) -> ClusterRosterConfig:
        seen: set[str] = set()
        for node in self.nodes:
            if node.node_id in seen:
                raise ValueError(f"duplicate node_id in cluster roster: {node.node_id}")
            seen.add(node.node_id)
        return self


class InferenceGatewayConfig(_ClusterModel):
    """Configuration for the host-side inference gateway proxy."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    bind_host: str = Field(default="127.0.0.1", min_length=1)
    run_id: str | None = Field(default=None, pattern=r"^[!-~]+$")
    bind_port: int = Field(default=18900, ge=0, le=65535)
    upstream_base_url: str = Field(min_length=1)
    upstream_auth_header: str = Field(default="Authorization", min_length=1)
    upstream_auth_scheme: str = Field(default="Bearer")
    upstream_key_env: str | None = None
    upstream_key_file: Path | None = None
    dummy_token_prefix: str = Field(default="swarmlab-slot-", min_length=1)
    allowed_slot_ids: tuple[str, ...] = Field(default_factory=tuple, max_length=MAX_GATEWAY_SLOTS)
    slot_tokens: dict[str, str] = Field(default_factory=dict, max_length=MAX_GATEWAY_SLOTS)
    default_deadline_seconds: float = Field(default=60.0, gt=0.0, le=MAX_TIMEOUT_S)
    max_deadline_seconds: float = Field(default=300.0, gt=0.0, le=MAX_TIMEOUT_S)
    default_token_budget: int = Field(default=200_000, ge=1)
    default_request_token_reserve: int = Field(default=1024, ge=1)
    session_key_header: str = Field(default="X-SwarmLab-Session-Key", min_length=1)
    max_request_body_bytes: int = Field(default=4 * 1024 * 1024, ge=1024, le=MAX_BODY_BYTES)
    max_response_body_bytes: int = Field(default=16 * 1024 * 1024, ge=1024, le=MAX_BODY_BYTES)
    client_socket_timeout_seconds: float = Field(default=15.0, gt=0.0, le=MAX_TIMEOUT_S)
    upstream_timeout_seconds: float = Field(default=300.0, gt=0.0, le=MAX_TIMEOUT_S)
    max_tracked_slots: int = Field(default=1024, ge=1, le=MAX_GATEWAY_SLOTS)
    allowed_path_prefixes: tuple[str, ...] = Field(
        default=("/v1/",), min_length=1, max_length=MAX_PATH_PREFIXES
    )
    max_telemetry_events: int = Field(default=2000, ge=10, le=MAX_TELEMETRY_EVENTS)

    @field_validator("upstream_base_url")
    @classmethod
    def _validate_upstream_url(cls, value: str) -> str:
        stripped = value.strip().rstrip("/")
        if not (stripped.startswith("http://") or stripped.startswith("https://")):
            raise ValueError("upstream_base_url must use http:// or https://")
        return stripped

    @field_validator("slot_tokens")
    @classmethod
    def _validate_slot_tokens(cls, value: dict[str, str]) -> dict[str, str]:
        cleaned: dict[str, str] = {}
        seen_tokens: set[str] = set()
        for slot_id, token in value.items():
            if not slot_id or not slot_id.strip() or slot_id != slot_id.strip():
                raise ValueError("slot_tokens keys must be non-empty without outer whitespace")
            if not token or not token.strip() or token != token.strip():
                raise ValueError("slot_tokens values must be non-empty without outer whitespace")
            if token in seen_tokens:
                # A shared value would let one slot's traffic be attributed to another.
                raise ValueError("slot_tokens values must be unique across slot_ids")
            seen_tokens.add(token)
            cleaned[slot_id] = token
        return cleaned

    @field_validator("allowed_path_prefixes")
    @classmethod
    def _validate_allowed_path_prefixes(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        for prefix in value:
            if not prefix.startswith("/") or ".." in prefix:
                raise ValueError("allowed_path_prefixes entries must start with '/' and omit '..'")
        return value

    @model_validator(mode="after")
    def _validate_deadlines(self) -> InferenceGatewayConfig:
        if self.default_deadline_seconds > self.max_deadline_seconds:
            raise ValueError("default_deadline_seconds cannot exceed max_deadline_seconds")
        return self


class NodeTelemetry(_ClusterModel):
    """Live health and capacity telemetry reported by a single cluster node."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    node_id: str = Field(min_length=1, pattern=r"^[a-z0-9][a-z0-9._-]{0,63}$")
    status: Literal["online", "degraded", "offline"] = "online"
    cpu_load_pct: float = Field(default=0.0, ge=0.0, le=100.0)
    ecc_ram_used_gib: float = Field(default=0.0, ge=0.0)
    ecc_ram_total_gib: float = Field(default=0.0, ge=0.0)
    tmpfs_used_pct: float = Field(default=0.0, ge=0.0, le=100.0)
    active_microvms: int = Field(default=0, ge=0)
    build_lock: BuildLockStatus = Field(default_factory=BuildLockStatus)
    persist_sync_last_flush: datetime | None = None
    last_heartbeat_at: datetime | None = None

    @field_validator("persist_sync_last_flush", "last_heartbeat_at")
    @classmethod
    def _validate_tz_aware(cls, value: datetime | None) -> datetime | None:
        return _require_aware_datetime(value)

    @model_validator(mode="after")
    def _validate_memory(self) -> NodeTelemetry:
        if self.ecc_ram_total_gib > 0.0 and self.ecc_ram_used_gib > self.ecc_ram_total_gib:
            raise ValueError("ecc_ram_used_gib cannot exceed ecc_ram_total_gib")
        return self


class RolloutTelemetry(_ClusterModel):
    """Live telemetry for one active agent rollout on a cluster node."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    rollout_id: str = Field(min_length=1)
    node_id: str = Field(min_length=1, pattern=r"^[a-z0-9][a-z0-9._-]{0,63}$")
    problem_id: str = Field(min_length=1)
    attempt_id: str | None = None
    worker_slot: str = Field(min_length=1)
    model_name: str = Field(min_length=1)
    phase: RolloutPhase
    elapsed_seconds: float = Field(default=0.0, ge=0.0)
    tokens_used: int = Field(default=0, ge=0)
    latest_verifier_line: str = ""
    updated_at: datetime

    @field_validator("updated_at")
    @classmethod
    def _validate_updated_at(cls, value: datetime) -> datetime:
        checked = _require_aware_datetime(value)
        assert checked is not None
        return checked


class InferenceBackendStats(_ClusterModel):
    """Aggregated telemetry for one host inference backend or upstream pool."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    backend_name: str = Field(min_length=1)
    active_requests: int = Field(default=0, ge=0)
    total_requests: int = Field(default=0, ge=0)
    total_prompt_tokens: int = Field(default=0, ge=0)
    total_completion_tokens: int = Field(default=0, ge=0)
    tokens_per_second: float = Field(default=0.0, ge=0.0)
    prefix_cache_hit_pct: float | None = Field(default=None, ge=0.0, le=100.0)
    avg_latency_ms: float = Field(default=0.0, ge=0.0)
    error_count: int = Field(default=0, ge=0)


class FrontierUpdate(_ClusterModel):
    """Latest verified frontier state for a problem tracked by the cluster."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    problem_id: str = Field(min_length=1)
    best_metric: float
    best_attempt_id: str = Field(min_length=16, max_length=128)
    contributor_id: str = Field(min_length=1)
    marginal_delta: float = Field(ge=0.0)
    updated_at: datetime

    @field_validator("updated_at")
    @classmethod
    def _validate_updated_at(cls, value: datetime) -> datetime:
        checked = _require_aware_datetime(value)
        assert checked is not None
        return checked


class NodeHeartbeatPayload(_ClusterModel):
    """Authenticated heartbeat payload posted by a node agent to the coordinator."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    node: NodeTelemetry
    rollouts: tuple[RolloutTelemetry, ...] = Field(
        default_factory=tuple, max_length=MAX_HEARTBEAT_RECORDS
    )
    inference_stats: tuple[InferenceBackendStats, ...] = Field(
        default_factory=tuple, max_length=MAX_HEARTBEAT_RECORDS
    )
    frontier_updates: tuple[FrontierUpdate, ...] = Field(
        default_factory=tuple, max_length=MAX_HEARTBEAT_RECORDS
    )


class ClusterStateSnapshot(_ClusterModel):
    """Point-in-time cluster snapshot served by GET /api/state and SSE /api/events."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    cluster_name: str = Field(min_length=1)
    generated_at: datetime
    node_count: int = Field(ge=0)
    online_nodes: int = Field(ge=0)
    total_active_microvms: int = Field(ge=0)
    nodes: tuple[NodeTelemetry, ...] = Field(max_length=MAX_SNAPSHOT_RECORDS)
    active_rollouts: tuple[RolloutTelemetry, ...] = Field(max_length=MAX_SNAPSHOT_RECORDS)
    inference_backends: tuple[InferenceBackendStats, ...] = Field(max_length=MAX_SNAPSHOT_RECORDS)
    frontier: tuple[FrontierUpdate, ...] = Field(max_length=MAX_SNAPSHOT_RECORDS)


class _BoundedLoader(yaml.SafeLoader):
    """Safe YAML with bounded nesting, aliases and merges, and without duplicate keys."""

    def __init__(self, stream: str) -> None:
        super().__init__(stream)
        self._depth = 0
        self._aliases = 0

    def compose_node(self, parent: yaml.Node | None, index: int) -> yaml.Node | None:
        is_alias = bool(cast(Any, self).check_event(yaml.AliasEvent))
        if is_alias:
            self._aliases += 1
            if self._aliases > MAX_CONFIG_ALIASES:
                raise ValueError("too many YAML aliases")
        self._depth += 1
        if self._depth > MAX_CONFIG_DEPTH:
            raise ValueError("nesting depth exceeded")
        node = super().compose_node(parent, index)
        self._depth -= 1
        if isinstance(node, yaml.MappingNode) and not is_alias:
            _refuse_duplicate_keys(node)
        return node

    def flatten_mapping(self, node: yaml.MappingNode) -> None:
        # Merges run bottom-up, so checking every level stops exponential growth.
        super().flatten_mapping(node)
        if len(node.value) > MAX_CONFIG_NODES:
            raise ValueError("too many values")


def _refuse_duplicate_keys(node: yaml.MappingNode) -> None:
    keys = [(key.tag, key.value) for key, _ in node.value if isinstance(key, yaml.ScalarNode)]
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate YAML key")


def _load_yaml(text: str) -> object:
    try:
        loader = _BoundedLoader(text)
        try:
            return loader.get_single_data()
        finally:
            cast(Any, loader).dispose()
    except (yaml.YAMLError, RecursionError) as exc:
        raise ValueError(f"invalid YAML: {type(exc).__name__}") from exc


def _load_structured_file(path: Path) -> dict[str, object]:
    suffix = path.suffix.lower()
    if suffix not in {".json", ".yaml", ".yml"}:
        raise ValueError(f"unsupported config extension: {path.suffix}")
    raw = read_file(path, max_bytes=MAX_CONFIG_BYTES, what="config")
    if suffix == ".json":
        parsed = loads_json(raw, max_depth=MAX_CONFIG_DEPTH)
    else:
        parsed = _load_yaml(raw.decode("utf-8"))
    # Aliases can make a small YAML file expand into a huge or cyclic document.
    check_tree(parsed, max_depth=MAX_CONFIG_DEPTH, max_nodes=MAX_CONFIG_NODES)
    if not isinstance(parsed, dict):
        raise ValueError(f"expected mapping in config file: {path.name}")
    return cast(dict[str, object], parsed)


def load_cluster_roster(path: Path) -> ClusterRosterConfig:
    """Load and validate a ClusterRosterConfig from a YAML or JSON file."""
    return ClusterRosterConfig.model_validate(_load_structured_file(path))


def load_gateway_config(path: Path) -> InferenceGatewayConfig:
    """Load and validate an InferenceGatewayConfig from a YAML or JSON file."""
    return InferenceGatewayConfig.model_validate(_load_structured_file(path))
