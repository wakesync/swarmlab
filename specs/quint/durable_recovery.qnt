// covered_files: src/swarmlab/core/durable_recovery.py, src/swarmlab/cluster/resume.py, src/swarmlab/cluster/recovery_bundle.py
// last_checked_digest: ea4b61ea279d6c8fb57adc39214d9d9e9cb17c9b687a523672d2aa6f2d37c547
// The offline round journal (RoundJournal) and its private checkpoint bundles. Only
// "swarmlab resume" and "verify --bundle" use them. No live fleet run does.
// Two agents. An accepted request appends to the log and folds the same event into the
// cache. Refusals and exact repeats stutter and are not edges. All three terminal
// statuses behave alike, so there is one here.
// Assumed, not modeled: a commit is all or nothing and survives a crash, hashes do not
// collide, stored rows are not lost (export refuses an empty log or a gap in the event numbers), the bundle
// has one writer at a time. Prompts, patches and workspaces are absent.
// begin..commit is one SQLite transaction: nothing is on disk before the commit.
// "older" restores the first export, taken before any request. A journal that then moves
// counts as forked. The code compares bytes, so repeating the identical requests is no fork there.
// "damaged" is any bundle whose hashes do not fit. "cut" has hashes made to fit the first event,
// with the summary digest of the whole log. That digest names who is pending and the totals, so a
// reservation of zero does not show in it: a cut that loses only those is accepted, and is no edge here.
// source is where the last action loaded the journal from: "latest" or "older" for a restore from
// that manifest, "log" for a reopen and everything else. It follows from the request alone.
module durable_recovery {
  type Slot = { kind: str, ceiling: int, cost: int }
  // Disk: the last barrier (round, spent, losses, posts), the rows on the board and the open tail.
  type Disk = { round: int, spent: int, losses: int, posts: int, rows: int, slots: str -> Slot,
    pauses: int, paused: bool, sku: str, mixed: bool }
  type Cache = { round: int, spent: int, reserved: int, losses: int, posts: int, pauses: int,
    paused: bool, sku: str, mixed: bool }
  type Truth = { slots: str -> Slot, turns: int, moved: bool }
  type Bundle = { mark: str, disk: Disk, truth: Truth }
  type State = { disk: Disk, cache: Cache, truth: Truth, up: bool, sealing: bool, pub: Bundle,
    rel: str, source: str, lost: bool }
  type Bounds = { cap: int, rounds: int, pauses: int, bundles: bool }
  pure val AG = Set("a", "b")
  pure val NONE = { kind: "none", ceiling: 0, cost: 0 }
  pure val CLEAR = AG.mapBy(_ => NONE)
  pure val GEN = { round: 0, spent: 0, losses: 0, posts: 0, rows: 0, slots: CLEAR, pauses: 0,
    paused: false, sku: "A", mixed: false }
  pure val FRESH = { slots: CLEAR, turns: 0, moved: false }
  pure val FULL = { cap: 2, rounds: 2, pauses: 1, bundles: true }
  pure def settled(x: Slot): bool = Set("staged", "terminal").contains(x.kind)
  pure def total(m: str -> Slot, p: Slot => int): int = p(m.get("a")) + p(m.get("b"))
  pure def spends(x: Slot): int = if (settled(x)) x.cost else 0
  pure def holds(x: Slot): int = if (x.kind == "reserved") x.ceiling else 0
  pure def staged(x: Slot): int = if (x.kind == "staged") 1 else 0
  // Rebuild from the log: the barrier plus a fold of the tail.
  pure def rebuild(d: Disk): Cache = { round: d.round, spent: d.spent + total(d.slots, spends),
    reserved: total(d.slots, holds), losses: d.losses + d.pauses, posts: d.posts, pauses: d.pauses,
    paused: d.paused, sku: d.sku, mixed: d.mixed }
  // What the summary digest of a manifest covers. (Only losses are in it, but in round 0 they equal pauses.)
  pure def summary(d: Disk): { totals: Cache, pending: Set[str] } =
    { totals: rebuild(d), pending: AG.filter(a => not(settled(d.slots.get(a)))) }
  pure def moves(rel: str): str = if (rel == "none") "none"
    else if (Set("equal", "restored", "ahead").contains(rel)) "ahead" else "forked"
  // Accepted event: append to the log, fold the same event into the cache.
  pure def record(x: State, a: str, n: Slot): State = {
    val old = x.disk.slots.get(a)
    { ...x, disk: { ...x.disk, slots: x.disk.slots.set(a, n) },
      cache: { ...x.cache, spent: x.cache.spent + spends(n) - spends(old), reserved: x.cache.reserved + holds(n) - holds(old) },
      truth: { ...x.truth, slots: x.truth.slots.set(a, n) }, rel: moves(x.rel) }
  }
  pure def flag(x: State, pauses: int, losses: int, paused: bool, sku: str, mixed: bool): State =
    { ...x, disk: { ...x.disk, pauses: pauses, paused: paused, sku: sku, mixed: mixed },
      cache: { ...x.cache, pauses: pauses, losses: losses, paused: paused, sku: sku, mixed: mixed },
      truth: { ...x.truth, moved: x.truth.moved or sku != x.disk.sku }, rel: moves(x.rel) }
  pure def sealed(x: State): State = {
    val n = total(x.disk.slots, staged)
    val posts = x.cache.posts + n
    val c = { ...x.cache, round: x.cache.round + 1, posts: posts, pauses: 0 }
    { ...x, sealing: false, cache: c, rel: moves(x.rel),
      disk: { ...x.disk, round: c.round, spent: c.spent, losses: c.losses, posts: posts,
        rows: x.disk.rows + n, slots: CLEAR, pauses: 0 },
      truth: { ...x.truth, slots: CLEAR, turns: x.truth.turns + n } }
  }
  pure def load(x: State, d: Disk, t: Truth, rel: str): State =
    { ...x, disk: d, cache: rebuild(d), truth: t, up: true, sealing: false, rel: rel }
  pure val OPS = Set("reserve", "stage", "terminal", "begin", "commit", "abort", "pause", "resume",
    "mixed", "crash", "reopen", "export", "restore", "older", "damage", "cut")
  // What a reader finds in the latest bundle. pub.disk stays what was exported.
  pure def content(p: Bundle): { disk: Disk, truth: Truth } =
    if (p.mark == "cut") { disk: GEN, truth: FRESH } else { disk: p.disk, truth: p.truth }
  pure def edges(before: State, op: str, b: Bounds, bug: str): Set[State] = {
    val x = { ...before, source: if (op == "restore") "latest" else if (op == "older") "older" else "log" }
    val d = x.disk
    val live = x.up and not(x.sealing)
    val open = live and d.round < b.rounds and not(d.paused)
    def at(k: str): Set[str] = AG.filter(a => d.slots.get(a).kind == k)
    if (op == "reserve" and open) tuples(at("none"), 0.to(b.cap)).filter(((a, n)) =>
        bug == "over" or x.cache.spent + x.cache.reserved + n <= b.cap)
      .map(((a, n)) => record(x, a, { kind: "reserved", ceiling: n, cost: 0 }))
    else if (op == "stage" and open) tuples(at("reserved"), 0.to(b.cap)).filter(((a, n)) =>
        n <= d.slots.get(a).ceiling or (bug == "dear" and x.cache.spent + x.cache.reserved - d.slots.get(a).ceiling + n <= b.cap))
      .map(((a, n)) => {
        val y = record(x, a, { ...d.slots.get(a), kind: "staged", cost: n })
        if (bug == "eager") { ...y, disk: { ...y.disk, posts: d.posts + 1, rows: d.rows + 1 },
          cache: { ...y.cache, posts: x.cache.posts + 1 } } else y })
    else if (op == "terminal" and open) tuples(AG, 0.to(b.cap)).filter(((a, n)) =>
        Set("none", "reserved").contains(d.slots.get(a).kind) and n <= d.slots.get(a).ceiling)
      .map(((a, n)) => record(x, a, { ...d.slots.get(a), kind: "terminal", cost: n }))
      .union(if (bug == "rewrite") at("terminal").filter(a => d.slots.get(a).cost > 0).map(a =>
        { ...record(x, a, { ...d.slots.get(a), cost: 0 }), truth: x.truth }) else Set())
    else if (op == "begin" and open and AG.forall(a => settled(d.slots.get(a)))) Set({ ...x, sealing: true })
    else if (op == "commit" and x.up and x.sealing) Set(sealed(x))
    else if (op == "abort" and x.up and x.sealing) Set({ ...x, sealing: false, cache: rebuild(d) })
    else if (op == "pause" and open and (d.pauses < b.pauses or bug == "endless"))
      Set(flag(x, d.pauses + 1, x.cache.losses + 1, true, d.sku, d.mixed))
    else if (op == "resume" and live and d.paused) Set(flag(x, d.pauses, x.cache.losses, false, d.sku, d.mixed))
    else if (op == "mixed" and live and d.paused)
      Set(flag(x, d.pauses, x.cache.losses, false, if (d.sku == "A") "B" else "A", bug != "pure"))
    else if (op == "crash" and x.up) Set({ ...x, up: false, disk: if (bug == "torn" and x.sealing and total(d.slots, staged) > 0) { ...d, rows: d.rows + 1 }
      else if (bug == "forget") { ...d, slots: AG.mapBy(a => if (d.slots.get(a).kind == "reserved") NONE else d.slots.get(a)) } else d })
    else if (op == "reopen" and not(x.up)) {
      val y = load(x, d, x.truth, x.rel)
      Set(if (bug == "stale") { ...y, cache: { ...y.cache, pauses: 0 } } else y) }
    else if (not(b.bundles)) Set()
    else if (op == "export" and live and Set("none", "good").contains(x.pub.mark) and (bug == "rewind" or not(Set("behind", "forked").contains(x.rel))))
      Set({ ...x, pub: { mark: "good", disk: d, truth: x.truth }, rel: "equal", lost: x.lost or Set("behind", "forked").contains(x.rel) })
    else if (op == "restore" and not(x.up) and (x.pub.mark == "good" or (bug == "trust" and x.pub.mark == "cut")))
      Set(load(x, content(x.pub).disk, content(x.pub).truth, "restored"))
    else if (op == "older" and not(x.up) and x.pub.mark == "good") Set(load(x, GEN, FRESH, if (x.pub.disk == GEN) "restored" else "behind"))
    else if (op == "damage" and not(x.up) and x.pub.mark == "good") Set({ ...x, pub: { ...x.pub, mark: "damaged" } })
    // Consistent hashes over a prefix, with the summary digest of the whole log.
    else if (op == "cut" and not(x.up) and x.pub.mark == "good" and summary(x.pub.disk) != summary(GEN)) Set({ ...x, pub: { ...x.pub, mark: "cut" } })
    else Set()
  }
  pure def succ(x: State, b: Bounds): Set[State] = OPS.map(o => edges(x, o, b, "none")).flatten()
  var s: State
  pure val START = { disk: GEN, cache: rebuild(GEN), truth: FRESH, up: true, sealing: false,
    pub: { mark: "none", disk: GEN, truth: FRESH }, rel: "none", source: "log", lost: false }
  action init = s' = START
  action protocol(bug: str): bool = {
    nondet op = OPS.filter(o => edges(s, o, FULL, bug) != Set()).oneOf()
    nondet y = edges(s, op, FULL, bug).oneOf()
    s' = y
  }
  action step = protocol("none")
  val c = s.cache
  val inv_sealed_only = s.disk.posts == s.truth.turns
  val inv_barrier_atomic = s.disk.rows == s.disk.posts
  val inv_tail_survives = AG.forall(a => Set("reserved", "staged").contains(s.truth.slots.get(a).kind) implies s.disk.slots.get(a) == s.truth.slots.get(a))
  val inv_replay_equal = s.up implies c == rebuild(s.disk)
  val inv_budget_cap = rebuild(s.disk).spent + rebuild(s.disk).reserved <= FULL.cap
  val inv_cost_within = AG.forall(a => s.disk.slots.get(a).cost <= s.disk.slots.get(a).ceiling)
  val inv_no_rewind = not(s.lost)
  val inv_bundle_exact = and {
    s.source == "latest" implies s.pub.mark == "good" and s.disk == s.pub.disk and s.truth == s.pub.truth,
    s.source == "older" implies s.disk == GEN and s.truth == FRESH,
  }
  val inv_terminal_final = AG.forall(a => s.truth.slots.get(a).kind == "terminal" implies s.disk.slots.get(a) == s.truth.slots.get(a))
  val inv_pause_bound = s.disk.pauses <= FULL.pauses
  val inv_tier = s.disk.mixed == s.truth.moved
  val kinds = AG.map(a => s.disk.slots.get(a).kind)
  val twoRounds = s.disk.round == 2
  val crashedInSeal = not(s.up) and s.sealing
  val crashedMidRound = not(s.up) and kinds == Set("reserved", "staged")
  val restoredPaused = s.source == "latest" and s.disk.paused
  val restoredTail = s.source == "latest" and kinds.contains("reserved")
  val exportedAhead = s.rel == "ahead" and s.disk.round > s.pub.disk.round
  val forkRefused = s.up and s.rel == "forked"
  val rewindRefused = s.up and s.rel == "behind"
  val damagedRefused = s.pub.mark == "damaged"
  val cutRefused = s.pub.mark == "cut"
  val mixedSealed = s.disk.mixed and s.disk.round > 0
  val backToFirstSku = s.disk.mixed and s.disk.sku == "A"
  val limitReached = s.up and not(s.disk.paused) and s.disk.pauses == 1
  val capReached = c.spent + c.reserved == 2
  val zeroCeiling = AG.exists(a => s.disk.slots.get(a).kind == "reserved" and s.disk.slots.get(a).ceiling == 0)
  val terminalPaid = AG.exists(a => s.disk.slots.get(a).kind == "terminal" and s.disk.slots.get(a).cost > 0)
  action eagerStep = protocol("eager")
  action tornStep = protocol("torn")
  action forgetStep = protocol("forget")
  action staleStep = protocol("stale")
  action overStep = protocol("over")
  action dearStep = protocol("dear")
  action rewindStep = protocol("rewind")
  action trustStep = protocol("trust")
  action rewriteStep = protocol("rewrite")
  action endlessStep = protocol("endless")
  action pureStep = protocol("pure")
}
