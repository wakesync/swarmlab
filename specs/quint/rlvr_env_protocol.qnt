// covered_files: src/swarmlab/core/rlvr_env.py, src/swarmlab/rlvr/env_server.py
// last_checked_digest: bab0907bcf8f84f5cfd1af0017bce0facf015b6fb57a8cc88e35889d169c5b5e
// One registered environment, two turns. The registry lock serializes events; remote calls
// run outside it. Capacity, reset and server shutdown are in rlvr_session_lifecycle.
module rlvr_env_protocol {
  type Env = { turns: int, frozen: bool, call: str, evidence: str, closing: bool,
    registered: bool, quiet: bool }
  // What really happened, recorded from events and never read by a decision.
  type History = { calls: Set[str], ran: int, ended: bool, shut: bool, stopped: bool,
    idle: bool, verified: int, commits: int, deletes: int, confirmed: bool, lost: str,
    repeated: bool, late: bool, forgot: bool, early: bool, reaped: bool, left: bool }
  var s: Env
  var h: History

  pure val env0 = { turns: 0, frozen: false, call: "", evidence: "none", closing: false,
    registered: true, quiet: false }
  pure val history0 = { calls: Set(), ran: 0, ended: false, shut: false, stopped: false,
    idle: false, verified: 0, commits: 0, deletes: 0, confirmed: false, lost: "",
    repeated: false, late: false, forgot: false, early: false, reaped: false,
    left: false }
  action init = all { s' = env0, h' = history0 }

  // step_lost and commit_lost: the work is done, its HTTP reply never arrives.
  // fail: any call that ends without a result, or an exception in the handler.
  pure val ops = Set("tick", "step", "step_ok", "step_lost", "step_finish", "score",
    "diff_ok", "diff_final", "verified", "commit", "commit_lost", "fail", "close", "stop",
    "drain", "reap", "deleted")

  type Outcome = { accepted: bool, post: Env }
  pure def decide(x: Env, op: str, bug: str): Outcome = {
    val no = { accepted: false, post: x }
    pure def yes(y: Env): Outcome = { accepted: true, post: y }
    // The end of every operation starts a new idle period.
    val done = { ...x, call: "", quiet: if (bug == "clock") x.quiet else false }
    val free = x.call == ""
    val admits = x.registered and free and (not(x.closing) or bug == "closing")
    if (op == "tick" and x.registered) yes({ ...x, quiet: true })
    else if (op == "step" and admits)
      yes({ ...x, quiet: false, call: if (x.frozen and bug != "thaw") "" else "guest" })
    else if (Set("step_ok", "step_lost", "step_finish").contains(op) and x.call == "guest")
      yes({ ...done, turns: if (x.turns < 2) x.turns + 1 else 2,
            frozen: op == "step_finish" or x.turns >= 1 })
    else if (op == "score" and admits) {
      val call = if (x.evidence == "scored" and bug != "forget") ""
        else if (x.evidence == "pending" and bug != "reverify") "publish" else "diff"
      yes({ ...x, quiet: false, frozen: true, call: call })
    }
    else if (op == "diff_ok" and x.call == "diff") yes({ ...x, call: "verify" })
    else if (op == "diff_final" and x.call == "diff") yes({ ...done, evidence: "scored" })
    else if (op == "verified" and x.call == "verify")
      yes({ ...x, call: "publish", evidence: "pending" })
    else if (Set("commit", "commit_lost").contains(op) and x.call == "publish")
      yes({ ...done, evidence: "scored" })
    else if (op == "fail" and not(free)) yes(done)
    else if (Set("close", "stop").contains(op) and x.registered and not(x.closing))
      yes({ ...x, closing: true })
    else if (op == "drain" and x.closing and (x.registered or bug == "twice")
        and (free or bug == "unlocked"))
      yes({ ...x, call: "delete", registered: false })
    else if (op == "reap" and x.registered and not(x.closing) and x.quiet and free)
      yes({ ...x, call: "delete", registered: false, closing: true })
    else if (op == "deleted" and x.call == "delete") yes(done)
    else no
  }

  pure def cap(n: int): int = if (n > 2) 2 else n
  // Only the event, the call it starts and earlier history count here.
  pure def record(y: History, x: Env, op: str, post: Env): History = {
    val starts = Set("step", "score", "drain", "reap").contains(op) and post.call != ""
    val ends = Set("step_ok", "step_lost", "step_finish", "diff_ok", "diff_final", "verified",
      "commit", "commit_lost", "fail", "deleted").contains(op)
    val rest = if (ends) y.calls.exclude(Set(x.call)) else y.calls
    val begins = starts or Set("diff_ok", "verified").contains(op)
    val stepped = Set("step_ok", "step_lost", "step_finish").contains(op)
    val ran = if (stepped) cap(y.ran + 1) else y.ran
    val committed = Set("commit", "commit_lost").contains(op)
    val asks = Set("step", "score").contains(op)
    val deletes = Set("drain", "reap").contains(op)
    {
      calls: if (begins) rest.union(Set(post.call)) else rest,
      ran: ran,
      ended: y.ended or Set("score", "step_finish").contains(op) or ran == 2,
      shut: y.shut or Set("close", "stop", "drain", "reap").contains(op),
      stopped: y.stopped or op == "stop",
      idle: if (op == "tick") y.idle or y.calls == Set() else y.idle and not(asks or ends),
      verified: if (op == "verified") cap(y.verified + 1) else y.verified,
      commits: if (committed) cap(y.commits + 1) else y.commits,
      deletes: if (deletes) cap(y.deletes + 1) else y.deletes,
      confirmed: y.confirmed or committed or op == "diff_final",
      lost: if (op == "step_lost") "step" else if (op == "commit_lost") "score"
        else if (asks) "" else y.lost,
      repeated: y.repeated or (op == "step" and starts and y.lost == "step"),
      late: y.late or (asks and starts and (y.shut or (op == "step" and y.ended))),
      forgot: y.forgot or (op == "score" and starts and y.confirmed),
      early: y.early or (op == "reap" and not(y.idle)),
      reaped: y.reaped or op == "reap",
      left: y.left or (op == "fail" and x.call == "delete")
    }
  }

  type Edge = { op: str, accepted: bool, s: Env, h: History }
  // The complete relation: a refused event changes nothing.
  pure def relation(x: Env, y: History, bug: str): Set[Edge] = ops.map(op => {
    val out = decide(x, op, bug)
    { op: op, accepted: out.accepted, s: out.post,
      h: if (out.accepted) record(y, x, op, out.post) else y }
  })

  // Sampling prefers accepted events and mostly postpones the end of the environment.
  // The relation itself has no such preference.
  action protocol(bug: str): bool = {
    val edges = relation(s, h, bug)
    val accepted = edges.filter(e => e.accepted)
    val working = accepted.filter(e => not(Set("tick", "close", "stop", "reap").contains(e.op)))
    nondet rare = 1.to(6).oneOf()
    val preferred = if (rare > 1 and working != Set()) working else accepted
    nondet edge = (if (preferred == Set()) edges else preferred).oneOf()
    all { s' = edge.s, h' = edge.h }
  }
  action step = protocol("none")

  val inv_one_rpc = h.calls.size() <= 1
  val inv_no_late_work = not(h.late)
  val inv_one_evidence = h.verified <= 1 and h.commits <= h.verified
  val inv_score_kept = not(h.forgot)
  val inv_no_early_reap = not(h.early)
  val inv_one_delete = h.deletes == (if (s.registered) 0 else 1)

  val repeatedStep = h.repeated
  val lostScore = h.lost == "score"
  val ledgerRetry = s.evidence == "pending" and s.call == "" and s.registered
  val closeWaits = s.closing and Set("diff", "verify", "publish").contains(s.call)
  val stopDuringStep = h.stopped and s.call == "guest"
  val reaped = h.reaped
  val remoteLeft = h.left

  action clock = protocol("clock")
  action closing = protocol("closing")
  action thaw = protocol("thaw")
  action reverify = protocol("reverify")
  action forget = protocol("forget")
  action unlocked = protocol("unlocked")
  action twice = protocol("twice")
}
