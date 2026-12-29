"""Independent transcription of the grounding and record relations, plus Rust ITF traces."""

import shutil
import subprocess
from collections.abc import Callable, Iterable
from dataclasses import replace
from itertools import product
from pathlib import Path

import pytest

from swarmlab.core import harness_grounding as core
from swarmlab.core.harness_grounding import Episode, Event, Ground, Lifecycle, Row, State
from swarmlab.core.itf import replay_itf_trace

BOOLS = (False, True)
SOURCES = {"click_ref": "a11y_ref", "click_xy": "pixel_fallback", "shell": "ungrounded"}
KINDS = {source: kind for kind, source in SOURCES.items()}
FIXED = {
    "rejected_hostile": {"hostile"},
    "rejected_vacuous": {"vacuous"},
    "error": {"error"},
    "timeout": {"error"},
    "fail": {"fail"},
}
PLAIN = {"duplicate", "baseline", "flat"}
CLASSES = {"hostile", "vacuous", "error", "fail", "improving"} | PLAIN


def allowed(r: Episode) -> set[str]:
    return FIXED.get(r.verdict, {"improving"} if r.improving else PLAIN)


def check_ground(g: Ground) -> None:
    assert not g.a or g.owner[g.a - 1] == "A"
    assert not g.b or g.owner[g.b - 1] == "B"
    if g.route == "pixel_fallback":
        assert not g.hits and g.pixels and g.ask != "exact"
    for row in g.rows:
        assert 1 <= row.obs == row.seen <= g.snaps
        assert row.who == row.want and row.source == SOURCES[row.kind]
    assert g.sent == tuple(replace(row, raw=False) for row in g.rows[: len(g.sent)])


def expected_ground(g: Ground) -> set[Ground]:
    check_ground(g)
    result: set[Ground] = set()
    if not g.sent and g.snaps < 3:
        for sees_a, sees_b in product(BOOLS, repeat=2):
            owner, a, b = list(g.owner), 0, 0
            if sees_a:
                if not g.a:
                    owner.append("A")
                a = g.a or len(owner)
            if sees_b:
                if not g.b:
                    owner.append("B")
                b = g.b or len(owner)
            result.add(replace(g, a=a, b=b, owner=tuple(owner), snaps=g.snaps + 1))
    if not g.sent and len(g.rows) < 2 and g.route == "none" and g.snaps:
        for query, pixels in product(("A", "B", "both", "nothing", "exact"), BOOLS):
            hits: list[tuple[str, int]] = []
            for name, ref in (("A", g.a), ("B", g.b)):
                if ref and (query in (name, "both") or (query == "exact" and ref == 1)):
                    hits.append((name, ref))
            asked = replace(g, seen=g.snaps, ask=query, hits=len(hits), pixels=pixels)
            if len(hits) == 1:
                result.add(replace(asked, route="a11y_ref", want=hits[0][0], ref=hits[0][1]))
            elif not hits and pixels and query != "exact":
                result.add(replace(asked, route="pixel_fallback"))
            else:
                result.add(replace(asked, route="ungrounded"))
    if not g.sent and len(g.rows) < 2 and g.route != "none":
        rest = replace(
            g, route="none", ref=0, seen=0, want="none", ask="none", hits=0, pixels=False
        )
        gone = g.ref != 0 and g.ref not in (g.a, g.b)
        result.add(replace(rest, denied=True))  # a wrong source claim is always possible
        if not gone:
            who = "none" if not g.ref else "A" if g.ref == g.a else "B"
            for raw in BOOLS:
                row = Row(g.seen, g.seen, KINDS[g.route], g.route, g.ref, who, g.want, raw)
                result.add(replace(rest, rows=(*g.rows, row)))
    if len(g.sent) < len(g.rows):
        result.add(replace(g, sent=(*g.sent, replace(g.rows[len(g.sent)], raw=False))))
    return result


def check_episode(r: Episode) -> None:
    assert not r.dirty or r.phase == "refused"
    trained = r.phase in {"admitted", "prepared"}
    assert r.fault == "reward" or r.reward == r.earned
    if trained or r.phase == "stored":
        assert r.address == "content" and r.fault != "address"
    if trained or r.phase in {"stored", "exported"}:
        assert r.scrubbed and not r.raw
    if trained:
        assert r.reward in allowed(r)
        assert r.fault != "duplicate" and not r.held and not r.leak
        assert r.receipt != "none" and (not r.ledger or r.receipt == "match")
    if r.phase == "prepared":
        assert r.group == "informative"
        assert r.audit == "good" or (r.audit == "none" and r.override)


def with_faults(r: Episode) -> set[Episode]:
    return {replace(r, fault="reward", reward=name) for name in CLASSES} | {
        replace(r, fault="receipt", receipt="other"),
        replace(r, fault="noreceipt", receipt="none"),
        replace(r, fault="address", address="stale"),
        replace(r, fault="raw", raw=True),
        replace(r, fault="unscrubbed", raw=True, scrubbed=False),
        replace(r, fault="held", held=True),
        replace(r, fault="leak", leak=True),
        replace(r, fault="duplicate"),
    }


def expected_episode(r: Episode) -> set[Episode]:
    check_episode(r)
    refused = replace(r, phase="refused")
    if r.phase in {"refused", "prepared"}:
        return {r}
    result: set[Episode] = set()
    if r.phase == "draft":
        for verdict, flags in product((*FIXED, "pass"), product(BOOLS, repeat=5)):
            improving, referenced, promoted, duplicate, dirty = flags
            if verdict != "pass":
                (name,) = FIXED[verdict]
            elif improving:
                name = "improving" if referenced else "invalid"
            elif duplicate:
                name = "duplicate"
            else:
                name = "baseline" if promoted and not referenced else "flat"
            result.add(
                replace(
                    r,
                    phase="refused" if dirty or name == "invalid" else "built",
                    verdict=verdict,
                    improving=improving,
                    earned=name,
                    reward=name,
                    scrubbed=True,
                    address="content",
                    referenced=referenced,
                    promoted=promoted,
                    duplicate=duplicate,
                    dirty=dirty,
                )
            )
        return result
    if r.phase in {"built", "stored"}:
        moved = r.raw or not r.scrubbed or r.address == "stale"
        clean = replace(r, raw=False, scrubbed=True, address="stale" if moved else "content")
        for fly in BOOLS:
            if not r.scrubbed and not fly:
                result.add(replace(refused, fly=False))
                continue
            result.add(replace(clean, phase="exported", fly=fly))
            if r.phase == "built" and not r.scrubbed and r.address == "content":
                result.add(replace(clean, address="content", phase="stored", fly=fly))
            elif r.phase == "built":
                result.add(replace(clean, phase="refused" if moved else "stored", fly=fly))
        if r.phase == "built" and r.fault == "none":
            result |= with_faults(r)
        return result
    if r.phase == "exported":
        rows = {r}
        if r.fault == "none":
            rows |= with_faults(r)
        return {replace(x, phase="checking", ledger=b) for x in rows for b in BOOLS}
    if r.phase == "checking":
        bad = (
            not r.scrubbed,
            r.receipt == "none",
            r.address != "content",
            r.fault == "duplicate",
            r.held,
            r.reward not in allowed(r),
            r.ledger and r.receipt == "other",
            r.raw,
            r.leak,
        )
        if r.position == len(bad):
            return {replace(r, phase="admitted")}
        return {refused if bad[r.position] else replace(r, position=r.position + 1)}
    assert r.phase == "admitted"
    for audit, override in product(("none", "good", "bad"), BOOLS):
        for group in ("undersized", "zero_variance", "informative"):
            authorized = audit == "good" or (audit == "none" and override)
            phase = "prepared" if authorized and group == "informative" else "refused"
            result.add(replace(r, audit=audit, override=override, group=group, phase=phase))
    return result


def explore[S](
    start: S,
    actions: Callable[[S], Iterable[Event]],
    step: Callable[[S, Event], S],
    expected: Callable[[S], set[S]],
) -> set[S]:
    todo, seen = {start}, {start}
    while todo:
        state = todo.pop()
        actual = {step(state, action) for action in actions(state)}
        assert actual == expected(state)
        todo |= actual - seen
        seen |= actual
    return seen


def explore_ground(machine: Lifecycle) -> set[Ground]:
    return explore(Ground(), machine.ground_actions, machine.ground_step, expected_ground)


def explore_episode(machine: Lifecycle) -> set[Episode]:
    return explore(Episode(), machine.episode_actions, machine.episode_step, expected_episode)


def test_exhaustive_ground() -> None:
    seen = explore_ground(Lifecycle())
    assert any(len(g.owner) > 2 for g in seen)
    assert any(len(g.sent) == 2 for g in seen)
    assert any(g.denied for g in seen)
    assert any(len({row.obs for row in g.rows}) == 2 for g in seen)


def test_mismatched_observation_is_refused() -> None:
    machine = Lifecycle()
    g = Ground()
    for event in (
        Event("look", flags=(True, False)),
        Event("ground", "A", flags=(False,)),
        Event("look", flags=(True, False)),
    ):
        g = machine.ground_step(g, event)
    assert (g.seen, g.snaps) == (1, 2)
    good, bad = (
        machine.ground_step(g, Event("act", "a11y_ref", flags=(False,), obs=obs)) for obs in (1, 2)
    )
    assert [(row.obs, row.seen) for row in good.rows] == [(1, 1)] and not good.denied
    assert not bad.rows and bad.denied


def test_exhaustive_episode() -> None:
    seen = explore_episode(Lifecycle())
    assert {r.position for r in seen if r.phase == "refused"} == set(range(10))
    assert {r.reward for r in seen if r.phase == "prepared"} == CLASSES
    assert any(r.phase == "stored" and r.fault == "unscrubbed" for r in seen)


def always(value: object) -> Callable[..., object]:
    def replacement(*args: object, **kwargs: object) -> object:
        return value

    return replacement


def renumbered(previous: int | None, serial: int) -> tuple[int, int]:
    return serial + 1, serial + 1


def no_pixels(exact: bool, matches: int, perception: bool) -> str:
    return "a11y_ref" if matches == 1 else "ungrounded"


def scrubbed_only(scrubbed: bool, on_fly: bool) -> bool:
    return scrubbed


def flag_inverted(scrubbed: bool, on_fly: bool) -> bool:
    return scrubbed or not on_fly


def skipping(position: int, check: str, passed: bool) -> int:
    return position + 1


def early(position: int) -> bool:
    return position >= 5


def lenient_audit(supplied: bool, valid: bool, override: bool) -> str:
    return "audited" if valid or override else "refused"


REWARD_CLASS = core.reward_class


def swapped_rewards(
    verdict: str, *, improving: bool, referenced: bool, promoted: bool, duplicate: bool
) -> str:
    name = REWARD_CLASS(
        verdict,
        improving=improving,
        referenced=referenced,
        promoted=promoted,
        duplicate=duplicate,
    )
    return {"duplicate": "flat", "flat": "duplicate"}.get(name, name)


def recycled(previous: int | None, serial: int) -> tuple[int, int]:
    return (previous or 1, max(serial, 1))


def eager_pixels(exact: bool, matches: int, perception: bool) -> str:
    if matches == 1:
        return "a11y_ref"
    return "pixel_fallback" if perception else "ungrounded"


GROUND_MUTANTS: dict[str, tuple[str, Callable[..., object]]] = {
    "ref recycled": ("assign_ref", recycled),
    "ref not kept": ("assign_ref", renumbered),
    "pixels on ambiguity": ("route", eager_pixels),
    "pixels never": ("route", no_pixels),
    "source constant": ("source_for", always("ungrounded")),
    "stale ref": ("ref_usable", always(True)),
    "wrong observation": ("first_mismatch", always(None)),
    "raw step": ("redaction", always("keep")),
}
EPISODE_MUTANTS: dict[str, tuple[str, Callable[..., object]]] = {
    "dirty identifier": ("redaction", always("keep")),
    "unscrubbed export": ("may_scrub", always(True)),
    "never scrub": ("may_scrub", scrubbed_only),
    "scrub flag inverted": ("may_scrub", flag_inverted),
    "address kept": ("readdress", always(False)),
    "address laundered": ("readdress", always(True)),
    "reward constant": ("reward_class", always("flat")),
    "rewards swapped": ("reward_class", swapped_rewards),
    "any reward": ("reward_classes", always(frozenset(CLASSES))),
    "check skipped": ("admit", skipping),
    "admitted early": ("admitted", early),
    "override beats audit": ("audit_status", lenient_audit),
    "groups all informative": ("group_outcome", always("informative")),
}


@pytest.mark.parametrize("name", GROUND_MUTANTS)
def test_ground_mutant(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    target, mutant = GROUND_MUTANTS[name]
    monkeypatch.setattr(core, target, mutant)
    with pytest.raises(AssertionError):
        explore_ground(Lifecycle())


@pytest.mark.parametrize("name", EPISODE_MUTANTS)
def test_episode_mutant(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    target, mutant = EPISODE_MUTANTS[name]
    monkeypatch.setattr(core, target, mutant)
    with pytest.raises(AssertionError):
        explore_episode(Lifecycle())


def test_swapped_export_mutant() -> None:
    class Swapped(Lifecycle):
        def ground_step(self, g: Ground, action: Event) -> Ground:
            after = super().ground_step(g, action)
            if action.name == "emit" and len(g.rows) == 2:
                return replace(g, sent=(*g.sent, replace(g.rows[1 - len(g.sent)], raw=False)))
            return after

    with pytest.raises(AssertionError):
        explore_ground(Swapped())


def test_replay(tmp_path: Path) -> None:
    spec = Path(__file__).resolve().parents[1] / "specs/quint/harness_grounding_lifecycle.qnt"
    quint = shutil.which("quint") or shutil.which(str(Path.home() / ".npm-global/bin/quint"))
    assert quint
    subprocess.run(
        [
            quint,
            "run",
            str(spec),
            "--backend=rust",
            "--n-threads=1",
            "--seed=35",
            "--max-samples=300",
            "--max-steps=40",
            "--n-traces=300",
            f"--out-itf={tmp_path}/trace_{{seq}}.json",
            "--verbosity=0",
        ],
        check=True,
        timeout=90,
    )
    paths = list(tmp_path.glob("*.json"))
    assert len(paths) == 300
    machine = Lifecycle()
    seen: list[State] = []

    def visit(state: State) -> None:
        actual = {machine.step(state, action) for action in machine.actions(state)}
        assert actual == {replace(state, g=g) for g in expected_ground(state.g)} | {
            replace(state, r=r) for r in expected_episode(state.r)
        }
        seen.append(state)

    for path in paths:
        replay_itf_trace(machine, path.read_text(), visit=visit)
    assert len(seen) > 300 * 20
    assert any(len(s.g.owner) > 2 for s in seen)
    assert any(len(s.g.sent) == 2 for s in seen)
    assert any(s.g.denied for s in seen)
    assert {s.r.phase for s in seen} >= {"stored", "exported", "checking", "admitted", "prepared"}
    assert len({s.r.position for s in seen if s.r.phase == "refused"}) >= 6
