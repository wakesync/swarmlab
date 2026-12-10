"""Offline accessibility grounding, action validation and trajectory interchange."""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Iterator, Mapping
from types import MappingProxyType
from typing import Annotated, Literal, Protocol, Self

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, model_validator

from swarmlab.harness.scrub import scrub_text

Source = Literal["a11y_ref", "pixel_fallback", "ungrounded"]


def _coord(value: object) -> float:
    if type(value) not in (int, float) or not isinstance(value, (int, float)):
        raise ValueError("coordinate must be numeric")
    if (isinstance(value, float) and not math.isfinite(value)) or not 0 <= value <= 2**31 - 1:
        raise ValueError("coordinate outside supported range")
    return float(value)


Coord = Annotated[float, BeforeValidator(_coord)]
Ref = Annotated[str, Field(pattern=r"^@e[1-9][0-9]{0,15}$", max_length=18)]
Label = Annotated[str, Field(min_length=1, max_length=256)]
Payload = Annotated[str, Field(min_length=1, max_length=2048)]


class _Data(BaseModel):
    model_config = ConfigDict(
        strict=True, extra="forbid", frozen=True, revalidate_instances="always"
    )


class A11yNode(_Data):
    """Element identity comes from the driver, independent of label or geometry."""

    node_id: Label
    role: Label
    name: Annotated[str, Field(max_length=256)] = ""
    actionable: bool = False
    bbox: tuple[Coord, Coord, Coord, Coord] | None = None
    children: Annotated[tuple[A11yNode, ...], Field(max_length=1024)] = ()


class A11ySnapshot:
    """Refs are stable across consecutive snapshots. A returning element gets a new ref."""

    def __init__(
        self,
        roots: tuple[A11yNode, ...],
        *,
        width: int,
        height: int,
        max_elements: int = 256,
        max_depth: int = 16,
        previous: A11ySnapshot | None = None,
    ):
        for number, ceiling in (
            (max_elements, 1024),
            (max_depth, 64),
            (width, 65536),
            (height, 65536),
        ):
            if type(number) is not int or not 1 <= number <= ceiling:
                raise ValueError("invalid snapshot bounds")
        if type(roots) is not tuple or len(roots) > max_elements:
            raise ValueError("invalid snapshot roots")
        # Bound the raw tree before asking Pydantic to revalidate it recursively.
        pending = [(node, 1) for node in reversed(roots)]
        count = len(roots)
        while pending:
            node, depth = pending.pop()
            if type(node) is not A11yNode or depth > max_depth or type(node.children) is not tuple:
                raise ValueError("invalid or too-deep accessibility node")
            count += len(node.children)
            if count > max_elements:
                raise ValueError("accessibility element limit exceeded")
            pending.extend((child, depth + 1) for child in node.children)
        old = {node.node_id: ref for ref, node in previous.refs.items()} if previous else {}
        serial = previous._serial if previous else 0
        self._width, self._height = width, height
        refs: dict[str, A11yNode] = {}
        nodes = [A11yNode.model_validate(root) for root in reversed(roots)]
        seen: set[str] = set()
        while nodes:
            node = nodes.pop()
            if node.node_id in seen:
                raise ValueError("duplicate accessibility node")
            seen.add(node.node_id)
            if node.bbox is not None:
                x, y, w, h = node.bbox
                if (
                    not all(map(math.isfinite, node.bbox))
                    or w <= 0
                    or h <= 0
                    or x + w > width
                    or y + h > height
                ):
                    raise ValueError("invalid bounding box for viewport")
            if node.actionable:
                ref = old.get(node.node_id)
                if ref is None:
                    serial += 1
                    ref = f"@e{serial}"
                refs[ref] = node
            nodes.extend(reversed(node.children))
        self._refs = MappingProxyType(refs)
        self._serial = serial

    @property
    def refs(self) -> Mapping[str, A11yNode]:
        return self._refs

    def render_refs(self) -> str:
        return "\n".join(
            f"{ref} {json.dumps(scrub_text(node.role)[0])} {json.dumps(scrub_text(node.name)[0])}"
            for ref, node in self._refs.items()
        )

    def check_xy(self, x: float, y: float) -> None:
        if not (_coord(x) < self._width and _coord(y) < self._height):
            raise ValueError("point outside viewport")


class PerceptionGrounder(Protocol):
    def __call__(self, snapshot: A11ySnapshot, query: str, /) -> tuple[float, float] | None: ...


class GroundingResult(_Data):
    source: Source
    ref: Ref | None = None
    point: tuple[Coord, Coord] | None = None

    @model_validator(mode="after")
    def consistent(self) -> Self:
        ref_ok = (self.ref is not None) == (self.source == "a11y_ref")
        point_ok = (self.point is not None) == (self.source == "pixel_fallback")
        if not (ref_ok and point_ok):
            raise ValueError("invalid grounding provenance")
        return self


def ground_target(
    snapshot: A11ySnapshot, query: str, perception: PerceptionGrounder | None = None
) -> GroundingResult:
    """Prefer exact ref/name/role matches. Ambiguity is not a reason to consult pixels."""
    if type(query) is not str or len(query) > 256 or not query.strip():
        raise ValueError("invalid target query")
    target = query.strip().casefold()
    if target.startswith("@e"):
        if target in snapshot.refs:
            return GroundingResult(source="a11y_ref", ref=target)
        return GroundingResult(source="ungrounded")
    matches = [
        ref
        for ref, node in snapshot.refs.items()
        if target in (node.name.strip().casefold(), node.role.casefold())
    ]
    if len(matches) == 1:
        return GroundingResult(source="a11y_ref", ref=matches[0])
    if not matches and perception is not None:
        point = perception(snapshot, query)
        if point is not None:
            if type(point) is not tuple or len(point) != 2:
                raise ValueError("perception must return a point")
            snapshot.check_xy(*point)
            return GroundingResult(source="pixel_fallback", point=point)
    return GroundingResult(source="ungrounded")


class GroundedAction(_Data):
    """Data only, never executed. Parse against the snapshot before recording a step."""

    kind: Literal["click_ref", "type_ref", "click_xy", "press_key", "shell", "finish"]
    ref: Ref | None = None
    x: Coord | None = None
    y: Coord | None = None
    payload: Payload | None = None

    @model_validator(mode="after")
    def shape(self) -> Self:
        fields: dict[str, set[str]] = {
            "click_ref": {"ref"},
            "type_ref": {"ref", "payload"},
            "click_xy": {"x", "y"},
            "press_key": {"payload"},
            "shell": {"payload"},
            "finish": set(),
        }
        expected = fields[self.kind]
        if self.model_fields_set != expected | {"kind"} or any(
            getattr(self, k) is None for k in expected
        ):
            raise ValueError("wrong fields for action kind")
        if self.payload is not None and len(self.payload.encode()) > 2048:
            raise ValueError("action payload exceeds byte limit")
        return self

    @classmethod
    def parse(cls, data: Mapping[str, object], snapshot: A11ySnapshot) -> Self:
        action = cls.model_validate(data)
        if action.ref is not None and action.ref not in snapshot.refs:
            raise ValueError("unknown accessibility reference in current snapshot")
        if action.x is not None and action.y is not None:
            snapshot.check_xy(action.x, action.y)
        return action


class CuaTrajectoryStep(_Data):
    """CUA-style observation/action pair with explicit grounding provenance."""

    step_idx: Annotated[int, Field(ge=0, le=2**31 - 1)]
    observation: Annotated[str, Field(max_length=4096)]
    action: GroundedAction
    source: Source

    @model_validator(mode="after")
    def provenance(self) -> Self:
        expected = {"click_ref": "a11y_ref", "type_ref": "a11y_ref", "click_xy": "pixel_fallback"}
        if self.source != expected.get(self.action.kind, "ungrounded"):
            raise ValueError("source does not match action")
        return self


def trajectory_jsonl(steps: Iterable[CuaTrajectoryStep]) -> Iterator[str]:
    """Yield one deterministic JSON line per step; scrub values before JSON escaping."""
    for step in steps:
        if type(step) is not CuaTrajectoryStep:
            raise ValueError("expected a trajectory step")
        # Unchecked model_copy updates must not bypass shape checks at the export boundary.
        step = CuaTrajectoryStep.model_validate(step.model_dump(exclude_unset=True))
        action = step.action.model_dump(exclude_none=True)
        if step.action.payload is not None:
            action["payload"] = scrub_text(step.action.payload)[0]
        record = {
            "step_idx": step.step_idx,
            "observation": scrub_text(step.observation)[0],
            "action": action,
            "source": step.source,
        }
        yield json.dumps(record, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n"
