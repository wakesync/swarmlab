"""Grounding, redaction and dataset admission decisions, independent of text and files.

The harness calls the module functions. ``Lifecycle`` composes the same functions into the
relation of ``specs/quint/harness_grounding_lifecycle.qnt``.
"""

from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, replace
from itertools import product

from swarmlab.core.itf import Snapshot

ACTION_SOURCES = {"click_ref": "a11y_ref", "type_ref": "a11y_ref", "click_xy": "pixel_fallback"}
# Every received record passes these in order. The shell supplies the evidence.
CHECKS = (
    "scrubbed",
    "receipt",
    "address",
    "fresh",
    "split",
    "reward",
    "ledger",
    "secrets",
    "leakage",
)
REFUSED = -1


def assign_ref(previous: int | None, serial: int) -> tuple[int, int]:
    """Keep the ref of an element that stayed. Never hand out an old number again."""
    return (previous, serial) if previous is not None else (serial + 1, serial + 1)


def route(exact: bool, matches: int, perception: bool) -> str:
    """Pixels are consulted only if a descriptive query matches no element."""
    if matches == 1:
        return "a11y_ref"
    return "pixel_fallback" if not exact and matches == 0 and perception else "ungrounded"


def source_for(kind: str) -> str:
    return ACTION_SOURCES.get(kind, "ungrounded")


def ref_usable[T](ref: T | None, live: Iterable[T]) -> bool:
    return ref is None or ref in live


def redaction(rewritable: bool, hits: int, changed: bool) -> str:
    """Free text is rewritten. Identifiers and received records are refused instead."""
    if not (hits or changed):
        return "keep"
    return "redact" if rewritable else "refuse"


def may_scrub(scrubbed: bool, on_fly: bool) -> bool:
    return scrubbed or on_fly


def readdress(scrubbed: bool, on_fly: bool, address_ok: bool) -> bool:
    """Redaction may move a raw record to a new address, but only from a proven one."""
    return not scrubbed and on_fly and address_ok


def reward_class(
    verdict: str, *, improving: bool, referenced: bool, promoted: bool, duplicate: bool
) -> str:
    match verdict:
        case "rejected_hostile":
            return "hostile"
        case "rejected_vacuous":
            return "vacuous"
        case "error" | "timeout":
            return "error"
        case "fail":
            return "fail"
        case "pass":
            if improving:
                return "improving" if referenced else "invalid"
            if duplicate:
                return "duplicate"
            return "baseline" if promoted and not referenced else "flat"
        case _:
            raise ValueError(f"Unsupported verdict: {verdict}")


def reward_classes(verdict: str, improving: bool) -> frozenset[str]:
    """Classes a record can carry, given only the fields it stores."""
    return frozenset(
        reward_class(verdict, improving=improving, referenced=r, promoted=p, duplicate=d)
        for r, p, d in product((False, True), repeat=3)
    ) - {"invalid"}


def first_mismatch(pairs: Sequence[tuple[str, object, object]]) -> str | None:
    return next((name for name, left, right in pairs if left != right), None)


def admit(position: int, check: str, passed: bool) -> int:
    """Advance by one check. Skipping or reordering checks is a programming error."""
    if not 0 <= position < len(CHECKS) or CHECKS[position] != check:
        raise ValueError(f"admission check {check!r} is out of order")
    return position + 1 if passed else REFUSED


def admitted(position: int) -> bool:
    return position == len(CHECKS)


def audit_status(supplied: bool, valid: bool, override: bool) -> str:
    """An override replaces a missing audit, never a failed one."""
    if supplied:
        return "audited" if valid else "refused"
    return "unaudited_override" if override else "refused"


def group_outcome(size: int, minimum: int, signal: bool) -> str:
    if size < minimum:
        return "undersized"
    return "informative" if signal else "zero_variance"


@dataclass(frozen=True)
class Row:
    obs: int
    seen: int
    kind: str
    source: str
    ref: int
    who: str
    want: str
    raw: bool


@dataclass(frozen=True)
class Ground:
    a: int = 0
    b: int = 0
    owner: tuple[str, ...] = ()
    snaps: int = 0
    route: str = "none"
    ref: int = 0
    seen: int = 0
    want: str = "none"
    ask: str = "none"
    hits: int = 0
    pixels: bool = False
    rows: tuple[Row, ...] = ()
    sent: tuple[Row, ...] = ()
    denied: bool = False


@dataclass(frozen=True)
class Episode:
    phase: str = "draft"
    verdict: str = "none"
    improving: bool = False
    earned: str = "none"
    reward: str = "none"
    raw: bool = False
    scrubbed: bool = False
    address: str = "none"
    receipt: str = "match"
    held: bool = False
    leak: bool = False
    fault: str = "none"
    ledger: bool = False
    referenced: bool = False
    promoted: bool = False
    duplicate: bool = False
    dirty: bool = False
    fly: bool = False
    position: int = 0
    audit: str = "none"
    override: bool = False
    group: str = "none"


@dataclass(frozen=True)
class State:
    g: Ground = Ground()
    r: Episode = Episode()


@dataclass(frozen=True)
class Event:
    name: str
    text: str = "none"
    other: str = "none"
    flags: tuple[bool, ...] = ()
    obs: int = 0


VERDICTS = ("pass", "fail", "error", "timeout", "rejected_hostile", "rejected_vacuous")
CLASSES = (
    "hostile",
    "vacuous",
    "error",
    "fail",
    "improving",
    "duplicate",
    "baseline",
    "flat",
)
FAULTS = (
    "reward",
    "receipt",
    "noreceipt",
    "address",
    "raw",
    "unscrubbed",
    "held",
    "leak",
    "duplicate",
)
BOOLS = (False, True)


def _fault(r: Episode, fault: str, claimed: str) -> Episode:
    r = replace(r, fault=fault)
    match fault:
        case "reward":
            return replace(r, reward=claimed)
        case "receipt" | "noreceipt":
            return replace(r, receipt="other" if fault == "receipt" else "none")
        case "address":
            return replace(r, address="stale")
        case "raw":
            return replace(r, raw=True)
        case "unscrubbed":
            return replace(r, raw=True, scrubbed=False)
        case "held":
            return replace(r, held=True)
        case "leak":
            return replace(r, leak=True)
        case _:
            return r


def _faults() -> Iterable[tuple[str, str]]:
    for fault in FAULTS:
        for claimed in CLASSES if fault == "reward" else ("none",):
            yield fault, claimed


class Lifecycle:
    def initial(self) -> State:
        return State()

    def project(self, state: State) -> Snapshot:
        ground = asdict(state.g)
        for name in ("owner", "rows", "sent"):
            ground[name] = list(ground[name])
        return {"g": ground, "r": asdict(state.r)}

    def actions(self, state: State) -> Iterable[Event]:
        yield from self.ground_actions(state.g)
        yield from self.episode_actions(state.r)

    def step(self, state: State, action: Event) -> State:
        if action.name in ("look", "ground", "act", "emit"):
            return replace(state, g=self.ground_step(state.g, action))
        return replace(state, r=self.episode_step(state.r, action))

    def ground_actions(self, g: Ground) -> Iterable[Event]:
        if not g.sent and g.snaps < 3:
            yield from (Event("look", flags=f) for f in product(BOOLS, repeat=2))
        if not g.sent and len(g.rows) < 2:
            if g.route != "none":
                sources = ("a11y_ref", "pixel_fallback", "ungrounded")
                for claim, obs, raw in product(sources, range(1, g.snaps + 1), BOOLS):
                    yield Event("act", claim, flags=(raw,), obs=obs)
            elif g.snaps:
                for query in ("A", "B", "both", "nothing", "exact"):
                    yield from (Event("ground", query, flags=(p,)) for p in BOOLS)
        if len(g.sent) < len(g.rows):
            yield Event("emit")

    def ground_step(self, g: Ground, action: Event) -> Ground:
        match action.name:
            case "look":
                refs: list[int] = []
                owner = g.owner
                for name, old, present in zip("AB", (g.a, g.b), action.flags, strict=True):
                    ref = 0
                    if present:
                        ref, serial = assign_ref(old or None, len(owner))
                        owner += (name,) * (serial - len(owner))
                    refs.append(ref)
                return replace(g, a=refs[0], b=refs[1], owner=owner, snaps=g.snaps + 1)
            case "ground":
                exact = action.text == "exact"
                live = {"A": g.a, "B": g.b}
                names = {"both": "AB", "nothing": "", "exact": "AB"}.get(action.text, action.text)
                found = [n for n in names if live[n] and (not exact or live[n] == 1)]
                source = route(exact, len(found), action.flags[0])
                hit = source == "a11y_ref"
                return replace(
                    g,
                    route=source,
                    ref=live[found[0]] if hit else 0,
                    seen=g.snaps,
                    want=found[0] if hit else "none",
                    ask=action.text,
                    hits=len(found),
                    pixels=action.flags[0],
                )
            case "act":
                kind = {"a11y_ref": "click_ref", "pixel_fallback": "click_xy"}.get(g.route, "shell")
                live = {ref: name for name, ref in (("A", g.a), ("B", g.b)) if ref}
                usable = ref_usable(g.ref or None, live)
                paired = first_mismatch((("observation", g.seen, action.obs),)) is None
                done = replace(
                    g, route="none", ref=0, seen=0, want="none", ask="none", hits=0, pixels=False
                )
                if not usable or not paired or action.text != source_for(kind):
                    return replace(done, denied=True)
                row = Row(
                    obs=action.obs,
                    seen=g.seen,
                    kind=kind,
                    source=action.text,
                    ref=g.ref,
                    who=live.get(g.ref, "gone") if g.ref else "none",
                    want=g.want,
                    raw=action.flags[0],
                )
                return replace(done, rows=(*g.rows, row))
            case _:
                row = g.rows[len(g.sent)]
                still_raw = row.raw and redaction(True, int(row.raw), row.raw) != "redact"
                return replace(g, sent=(*g.sent, replace(row, raw=still_raw)))

    def episode_actions(self, r: Episode) -> Iterable[Event]:
        match r.phase:
            case "draft":
                for verdict in VERDICTS:
                    yield from (Event("build", verdict, flags=f) for f in product(BOOLS, repeat=5))
            case "built" | "stored":
                yield from (Event("export", flags=(fly,)) for fly in BOOLS)
                if r.phase == "built":
                    yield from (Event("store", flags=(fly,)) for fly in BOOLS)
                    if r.fault == "none":
                        yield from (Event("alter", *fault) for fault in _faults())
            case "exported":
                for ledger in BOOLS:
                    yield Event("receive", flags=(ledger,))
                    if r.fault == "none":
                        yield from (Event("receive", *f, flags=(ledger,)) for f in _faults())
            case "checking":
                yield Event("check")
            case "admitted":
                for audit in ("none", "good", "bad"):
                    for group in ("undersized", "zero_variance", "informative"):
                        yield from (Event("prepare", audit, group, (o,)) for o in BOOLS)
            case _:
                yield Event("rest")

    def episode_step(self, r: Episode, action: Event) -> Episode:
        match action.name:
            case "build":
                improving, referenced, promoted, duplicate, dirty = action.flags
                earned = reward_class(
                    action.text,
                    improving=improving,
                    referenced=referenced,
                    promoted=promoted,
                    duplicate=duplicate,
                )
                refused = earned == "invalid" or redaction(False, int(dirty), dirty) == "refuse"
                return replace(
                    r,
                    phase="refused" if refused else "built",
                    verdict=action.text,
                    improving=improving,
                    earned=earned,
                    reward=earned,
                    scrubbed=True,
                    address="content",
                    referenced=referenced,
                    promoted=promoted,
                    duplicate=duplicate,
                    dirty=dirty,
                )
            case "alter":
                return _fault(r, action.text, action.other)
            case "store" | "export":
                fly = action.flags[0]
                r = replace(r, fly=fly)
                if not may_scrub(r.scrubbed, fly):
                    return replace(r, phase="refused")
                # The address covers the scrubbed flag, so scrubbing always moves a raw record.
                stale = r.raw or not r.scrubbed or r.address == "stale"
                if action.name == "store" and readdress(r.scrubbed, fly, r.address == "content"):
                    stale = False
                clean = replace(
                    r, raw=False, scrubbed=True, address="stale" if stale else "content"
                )
                if action.name == "export":
                    return replace(clean, phase="exported")
                return replace(clean, phase="refused" if stale else "stored")
            case "receive":
                if action.text != "none":
                    r = _fault(r, action.text, action.other)
                return replace(r, phase="checking", ledger=action.flags[0])
            case "check":
                if admitted(r.position):
                    return replace(r, phase="admitted")
                check = CHECKS[r.position]
                position = admit(r.position, check, self.evidence(r)[check])
                if position == REFUSED:
                    return replace(r, phase="refused")
                return replace(r, position=position)
            case "prepare":
                override = action.flags[0]
                size = 1 if action.other == "undersized" else 2
                status = audit_status(action.text != "none", action.text == "good", override)
                group = group_outcome(size, 2, action.other == "informative")
                ready = status != "refused" and group == "informative"
                return replace(
                    r,
                    phase="prepared" if ready else "refused",
                    audit=action.text,
                    override=override,
                    group=group,
                )
            case _:
                return r

    def evidence(self, r: Episode) -> dict[str, bool]:
        return {
            "scrubbed": r.scrubbed,
            "receipt": r.receipt != "none",
            "address": r.address == "content",
            "fresh": r.fault != "duplicate",
            "split": not r.held,
            "reward": r.reward in reward_classes(r.verdict, r.improving),
            "ledger": not r.ledger or r.receipt == "match",
            "secrets": redaction(False, int(r.raw), r.raw) != "refuse",
            "leakage": not r.leak,
        }
