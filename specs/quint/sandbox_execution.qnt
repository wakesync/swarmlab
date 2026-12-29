// covered_files: src/swarmlab/core/sandbox_witness.py, src/swarmlab/sandbox/local.py, src/swarmlab/sandbox/docker.py, src/swarmlab/sandbox/protocol.py
// last_checked_digest: dabd903ac0bf5396329bd3196f5516998bed9ac19ece6eca9f2ba831fb0987c2
// One local or docker run. host is what the host knows, world is what is really there; the
// host learns of the world only through events. A group signal reaches a child in the group
// and never an escaped one.
// Assumptions, not proved: waitid exists and nothing else reaps the leader, so it stays
// unreaped until the reap step. Every step and the handling of its exception are atomic.
// The code is weaker: an interrupt between the process start and storing its handle leaves
// the process alone, and a further interrupt during the recovery itself can skip cleanup.
module sandbox_execution {
  type Run = { docker: bool, todo: str, cut: bool, cause: str, fault: bool, code: str, outcome: str }
  // late: the deadline passed first. hit: an exception. stray: a signal to a free group ID.
  type World = { leader: str, child: bool, escaped: bool, box: bool, late: bool, hit: bool,
    stray: bool, signals: int, removals: int }
  type State = { host: Run, world: World }
  type Event = { op: str, v: str }
  var s: State
  pure val empty = {
    host: { docker: false, todo: "choose", cut: false, cause: "", fault: false, code: "", outcome: "" },
    world: { leader: "none", child: false, escaped: false, box: false, late: false, hit: false,
      stray: false, signals: 0, removals: 0 } }
  action init = s' = empty
  pure def plain(ops: Set[str]): Set[Event] = ops.map(o => { op: o, v: "" })
  pure val outside = Set("fork", "escape", "boxEnds")
  pure val events = Set("local", "docker").map(k => { op: "choose", v: k })
    .union(Set("zero", "nonzero", "unknown").map(c => { op: "reaped", v: c }))
    .union(plain(outside.union(Set("spawned", "cut", "exit", "deadline", "raised", "signalled",
      "removed", "kept"))))
  pure def expected(x: State): Set[Event] = {
    val r = x.host
    val w = x.world
    val own = if (r.todo == "choose") events.filter(e => e.op == "choose")
      else if (r.todo == "spawn") plain(Set("spawned", "raised"))
      else if (r.todo == "wait")
        plain(Set("exit", "deadline", "raised").union(if (r.cut) Set() else Set("cut")))
      else if (r.todo == "signal") plain(Set("signalled", "raised"))
      else if (r.todo == "reap") plain(Set("raised")).union(
        events.filter(e => e.op == "reaped" and (r.docker or e.v != "unknown")))
      else if (r.todo == "remove") plain(Set("removed", "kept", "raised"))
      else Set()
    own.union(if (w.leader == "running" and not(w.child)) plain(Set("fork")) else Set())
      .union(if (w.child) plain(Set("escape")) else Set())
      .union(if (w.box) plain(Set("boxEnds")) else Set())
  }
  pure def finish(r: Run, w: World, bug: str): Run = {
    val fault = r.fault and (bug != "cancelReturns" or w.child or w.leader != "reaped" or r.code == "unknown")
    if (fault or (r.code == "unknown" and r.cause != "deadline" and bug != "unknownReturns"))
      { ...r, todo: "raise" }
    else { ...r, todo: "return",
      cause: if (bug == "lateExit" and r.code == "zero") "exit" else r.cause,
      outcome: if (r.code == "zero" and (not(r.cut) or bug == "cutPasses")) "zero" else "nonzero" }
  }
  // Only a client that reports the exit code of the run has seen its container end.
  pure def cleanUp(r: Run, w: World, bug: str): Run =
    if (r.docker and (r.fault or r.cause == "deadline" or r.code == "unknown")) { ...r, todo: "remove" }
    else finish(r, w, bug)
  pure def advance(r: Run, w: World, e: Event, bug: str): Run =
    if (e.op == "choose") { ...r, docker: e.v == "docker", todo: "spawn" }
    else if (e.op == "spawned") { ...r, todo: "wait" }
    else if (e.op == "cut") { ...r, cut: true }
    else if (e.op == "exit" or e.op == "deadline") { ...r, cause: e.op, todo: "signal" }
    else if (e.op == "signalled") { ...r, todo: "reap" }
    else if (e.op == "reaped") cleanUp({ ...r, code: e.v }, w, bug)
    else if (e.op == "removed") finish(r, w, bug)
    else if (e.op == "kept") (if (bug == "ignoreKept") finish(r, w, bug) else { ...r, todo: "raise" })
    // The first exception repeats a cleanup step, a later one goes on to the next step.
    else if (not(r.fault) and Set("signal", "reap", "remove").contains(r.todo)) { ...r, fault: true }
    else if (r.todo == "wait") { ...r, fault: true, cause: "raised",
      todo: if (bug == "cancelSkips") "raise" else "signal" }
    else if (r.todo == "signal") { ...r, fault: true, todo: "reap" }
    else if (r.todo == "reap") cleanUp({ ...r, fault: true, code: "unknown" }, w, bug)
    else { ...r, fault: true, todo: "raise" }
  pure def world(r: Run, w: World, e: Event, bug: str): World = {
    val now = { ...w, hit: w.hit or e.op == "raised", late: w.late or e.op == "deadline",
      signals: if (r.todo == "signal") w.signals + 1 else w.signals,
      removals: if (r.todo == "remove") w.removals + 1 else w.removals }
    if (e.op == "fork") { ...w, child: true }
    else if (e.op == "escape") { ...w, child: false, escaped: true }
    else if (e.op == "boxEnds") { ...w, box: false }
    else if (e.op == "spawned") { ...now, leader: "running", box: r.docker }
    else if (e.op == "exit") { ...now, leader: if (bug == "reapFirst" and not(w.child)) "reaped" else "zombie" }
    else if (e.op == "signalled") (if (w.leader == "reaped") { ...now, stray: true }
      else { ...now, leader: "zombie", child: w.child and bug == "leaderOnly" })
    else if (e.op == "reaped") { ...now, leader: "reaped",
      box: w.box and (r.cause != "exit" or e.v == "unknown") }
    else if (e.op == "removed") { ...now, box: false }
    else now
  }
  pure def outcome(x: State, e: Event, bug: str): { accepted: bool, post: State } =
    if (not(expected(x).contains(e))) { accepted: false, post: x }
    else {
      // The host decides after the step, so it is given the world that the step left behind.
      val w = world(x.host, x.world, e, bug)
      { accepted: true, post: { world: w,
        host: if (outside.contains(e.op)) x.host else advance(x.host, w, e, bug) } }
    }
  pure def relation(x: State, bug: str): Set[{ event: Event, result: { accepted: bool, post: State } }] =
    events.map(e => { event: e, result: outcome(x, e, bug) })
  action protocol(bug: str): bool = any {
    { nondet e = events.oneOf()
      s' = outcome(s, e, bug).post },
    all {
      expected(s) != Set(),
      { nondet e = expected(s).oneOf()
        s' = outcome(s, e, bug).post }
    }
  }
  action step = protocol("none")
  val r = s.host
  val w = s.world
  val returned = r.todo == "return"
  val raised = r.todo == "raise"

  val inv_group_stopped = returned implies (w.leader == "reaped" and not(w.child))
  val inv_signal_before_reap = not(w.stray)
  val inv_container_gone = returned implies not(w.box)
  val inv_outcome_known = returned implies (r.code != "unknown" or w.late)
  val inv_timeout_sticky = returned implies (r.cause == "deadline") == w.late
  val inv_cut_not_success = (returned and r.cut) implies r.outcome == "nonzero"
  val inv_cancel_no_result = returned implies not(w.hit)
  // Also a run that ends in an exception tried every cleanup step, at most twice.
  val inv_cleanup_bounded = and {
    w.signals <= 2,
    w.removals <= 2,
    (raised and w.leader != "none") implies (w.signals > 0 and (r.docker implies w.removals > 0))
  }

  val cleanExit = returned and r.outcome == "zero" and not(w.late)
  val timedOutZero = returned and w.late and r.code == "zero"
  val cutReturned = returned and r.cut and r.code == "zero"
  val escapedLocal = returned and not(r.docker) and w.escaped
  val removedAfterTimeout = returned and r.docker and w.late
  val removalFailed = raised and r.docker and w.box and not(w.hit)
  val neverStarted = raised and r.code == "unknown" and not(w.hit)
  val cancelled = raised and r.cause == "raised" and w.leader == "reaped"
  val cancelledDocker = raised and r.docker and w.hit and not(w.box) and w.removals == 1
  val cleanupInterrupted = raised and w.signals == 2 and w.leader == "reaped" and not(w.child)
  val spawnFailed = raised and w.leader == "none"

  action leaderOnly = protocol("leaderOnly")
  action reapFirst = protocol("reapFirst")
  action ignoreKept = protocol("ignoreKept")
  action unknownReturns = protocol("unknownReturns")
  action lateExit = protocol("lateExit")
  action cutPasses = protocol("cutPasses")
  action cancelReturns = protocol("cancelReturns")
  action cancelSkips = protocol("cancelSkips")
}
