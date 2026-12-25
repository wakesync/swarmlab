// covered_files: src/swarmlab/core/gateway_lease.py, src/swarmlab/cluster/gateway_lease.py
// last_checked_digest: 64639d46fbd8dbd3d9366408ce54755749e518cabbe9c349975db0c40953a211
// One exclusive slot, two assignments, two simultaneous attempts, two keys per epoch.
// Reset IO is hidden while the authority claim is still held. Rejections stutter.
module gateway_lease_lifecycle {
  type Slot = { generation: int, phase: str, pins: int, pinned: int, writer: int,
    stopped: bool, a: bool, b: bool, charges: int }
  var s: Slot
  pure val empty = { generation: 0, phase: "free", pins: 0, pinned: 0, writer: 0,
    stopped: false, a: false, b: false, charges: 0 }
  action init = s' = empty
  val active = s.phase == "open"
  val busy = s.pins > 0
  val reassigned = active and s.generation == 2
  val draining = s.stopped and busy
  val drained = s.stopped and not(busy) and s.generation > 0
  val both = s.a and s.b
  type Event = { op: str, g: int, key: str }
  pure def events(x: Slot): Set[Event] = {
    val requests = Set(1, 2).map(g => Set(
      {op: "pin", g: g, key: ""}, {op: "finish", g: g, key: ""},
      {op: "release", g: g, key: ""}, {op: "charge", g: g, key: "a"},
      {op: "charge", g: g, key: "b"})).flatten()
    val local = Set({op: "stop", g: x.generation, key: ""})
    requests.union(if (x.generation < 2) local.union(Set({op: "acquire", g: x.generation, key: ""})) else local)
  }
  pure def outcome(x: Slot, e: Event, bug: str): {accepted: bool, post: Slot} = {
    val g = e.g
    val open = x.phase == "open"
    val held = x.pins > 0
    val stop = e.op == "stop"
    val refused = {accepted: false, post: x}
    if (g != x.generation and bug != "stale") refused
    else if (e.op == "acquire" and (x.phase == "free" or bug == "steal") and not(x.stopped))
      {accepted: true, post: { ...empty, generation: g + 1, phase: "open", pins: x.pins, pinned: x.pinned }}
    else if (e.op == "pin" and open and (x.pins < 2 or bug == "overflow"))
      {accepted: true, post: { ...x, pins: x.pins + 1, pinned: g }}
    else if (stop or (e.op == "release" and open))
      {accepted: true, post: { ...x, writer: g, stopped: x.stopped or stop,
        phase: if (held and bug != "leak") "closing" else "free" }}
    else if (e.op == "finish" and held)
      {accepted: true, post: { ...x, pins: x.pins - 1, pinned: if (x.pins == 1) 0 else g,
        phase: if (x.pins == 1 and not(open)) "free" else x.phase }}
    else if (e.op == "charge" and held and e.key == "a" and (not(x.a) or bug == "duplicate"))
      {accepted: true, post: { ...x, a: true, charges: x.charges + 1, writer: g }}
    else if (e.op == "charge" and held and e.key == "b" and not(x.b))
      {accepted: true, post: { ...x, b: true, charges: x.charges + 1, writer: g }}
    else refused
  }
  pure def relation(x: Slot, bug: str): Set[{event: Event, result: {accepted: bool, post: Slot}}] =
    events(x).map(e => {event: e, result: outcome(x, e, bug)})
  action protocol(bug: str): bool = {
    nondet edge = relation(s, bug).oneOf()
    s' = edge.result.post
  }
  action step = protocol("none")
  val inv_pin = not(busy) or (s.phase != "free" and s.pinned == s.generation)
  val inv_fence = s.writer == 0 or s.writer == s.generation
  val inv_once = s.charges == (if (s.a) 1 else 0) + (if (s.b) 1 else 0)
  val inv_bound = s.pins >= 0 and s.pins <= 2
  val inv_stop = not(s.stopped) or s.phase == (if (busy) "closing" else "free")
  action steal = protocol("steal")
  action stale = protocol("stale")
  action duplicate = protocol("duplicate")
  action overflow = protocol("overflow")
  action leak = protocol("leak")
}
