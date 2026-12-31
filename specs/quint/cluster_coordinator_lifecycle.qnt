// covered_files: src/swarmlab/core/cluster_coordinator.py, src/swarmlab/cluster/coordinator.py, src/swarmlab/cluster/board.py, src/swarmlab/cluster/fleet_board.py, src/swarmlab/cluster/fleet_budget.py
// last_checked_digest: b001e5970744451acdc6a1112b5ab336e2f88da920e73274a8b8894c8bbddf53
// One physical slot, runs a and b, run-scoped owners and one unscoped owner ("*").
// Up to three lease generations, three slot tokens, three posts and ticks 0..5.
// A lease covers [since, until). Every refusal keeps the state and records its reason.
// "dead_end" and "mismatch" stand for one matching and one mismatched synthetic receipt.
// Not modeled: attempt, winner and frontier-promotion lifecycle, verdict values, fleet_dvr,
// experiments and heartbeat storage. FleetBoard receipt matching is checked by Core and
// runtime tests, see tests/test_itf_cluster_coordinator.py.
// The budget shares the write predicate; its balances and cross-file crash
// schedules are covered by direct and seeded tests, not by this relation.
// One takeover per run opens both stores; restart alone joins the current runner,
// reopen alone revokes tokens. The unscoped coordinator has no runner fence.
// held selects the previous (1) or successor (2) handle for scoped writes only.
// A mismatched receipt is filtered before writing. Cleanup reports refusal as false.
// epoch, reopened, charged, moved, last, outcome and before are history variables.
module cluster_coordinator_lifecycle {
  type Run = { start: int, cap: int, spent: int, charged: int, count: int, epoch: int, reopened: int, runner: int }
  type Lease = { rid: str, exclusive: bool, state: str, since: int, until: int, epoch: int, moved: bool }
  type Token = { rid: str, lease: int, revoked: bool, epoch: int }
  type Post = { rid: str, author: str, digest: str, at: int, position: int }
  type Event = { op: str, who: str, id: int, key: str, n: int, held: int }
  type State = { now: int, a: Run, b: Run, leases: List[Lease], tokens: List[Token],
    posts: List[Post], last: Event, outcome: str, before: int }
  type Result = { outcome: str, post: State }
  var s: State

  pure val ttl = 3
  pure val interval = 1
  pure val window = 1
  pure val runs = Set("a", "b")
  pure val noEvent = { op: "init", who: "", id: 0, key: "", n: 0, held: 1 }
  pure val absent = { start: -1, cap: 0, spent: 0, charged: 0, count: 0, epoch: 0, reopened: 0, runner: 1 }
  pure val start = { now: 0, a: absent, b: absent, leases: [], tokens: [], posts: [],
    last: noEvent, outcome: "ok", before: 0 }

  pure def getRun(x: State, r: str): Run = if (r == "a") x.a else x.b
  pure def putRun(x: State, r: str, v: Run): State = if (r == "a") { ...x, a: v } else { ...x, b: v }
  pure def owns(owner: str, r: str): bool = owner == "*" or owner == r
  pure def live(l: Lease, now: int): bool = l.state == "active" and l.since <= now and now < l.until
  pure def mapLeases(ls: List[Lease], f: (Lease) => Lease): List[Lease] =
    ls.foldl([], (acc, l) => acc.append(f(l)))
  pure def mapTokens(ts: List[Token], f: (Token) => Token): List[Token] =
    ts.foldl([], (acc, t) => acc.append(f(t)))
  pure def someLease(ls: List[Lease], p: (Lease) => bool): bool = ls.indices().exists(i => p(ls[i]))
  pure def ok(x: State): Result = { outcome: "ok", post: x }
  pure def no(x: State, why: str): Result = { outcome: why, post: x }

  // Two leases contend when either is exclusive or both belong to the same run.
  pure def contends(l: Lease, r: str, exclusive: bool): bool =
    l.state == "active" and (exclusive or l.exclusive or l.rid == r)

  pure def acquire(x: State, r: str, exclusive: bool, bug: str): Result = {
    val shard = getRun(x, r)
    val swept = mapLeases(x.leases, l =>
      if (contends(l, r, exclusive) and l.until <= x.now) { ...l, state: "expired" } else l)
    val fresh = { rid: r, exclusive: exclusive, state: "active", since: x.now, until: x.now + ttl,
      epoch: shard.epoch, moved: false }
    val blocked = someLease(swept, l =>
      contends(l, r, exclusive) and not(bug == "peer" and l.rid != r) and not(bug == "steal" and l.rid == r))
    if (shard.start < 0) no(x, "no_shard")
    else if (shard.start != 0) no(x, "out_of_range")
    else if (blocked) no(x, "conflict")
    else ok({ ...x, leases: swept.append(fresh) })
  }

  // Slot 0 is the only leased slot, so start 1 displaces every lease of the run.
  pure def place(x: State, r: str, first: int, cap: int, bug: str): Result = {
    val old = getRun(x, r)
    val moved = mapLeases(x.leases, l =>
      if (l.rid == r and l.state == "active" and first != 0 and bug != "displace")
        { ...l, state: "retired", moved: true } else l)
    if (cap < old.spent and bug != "cap") no(x, "cap_below_spend")
    else ok(putRun({ ...x, leases: moved }, r,
      { ...old, start: first, cap: cap, spent: if (bug == "forget") 0 else old.spent }))
  }

  pure def spend(x: State, r: str, bug: str): Result = {
    val old = getRun(x, r)
    if (old.start < 0) no(x, "no_shard")
    else if (old.spent + 1 > old.cap and bug != "overspend") no(x, "over_budget")
    else ok(putRun(x, r, { ...old, spent: old.spent + 1, charged: old.charged + 1 }))
  }

  pure def releaseLease(x: State, owner: str, i: int): Result = {
    val l = x.leases[i - 1]
    if (l.state != "active" or not(owns(owner, l.rid))) no(x, "noop")
    else ok({ ...x, leases: x.leases.replaceAt(i - 1, { ...l, state: "released" }) })
  }

  pure def restart(x: State, owner: str, bug: str): Result = {
    val hit = if (bug == "wide") "*" else owner
    val leases = mapLeases(x.leases, l =>
      if (l.state == "active" and owns(hit, l.rid) and bug != "survive") { ...l, state: "retired" } else l)
    val a = if (owns(owner, "a")) { ...x.a, epoch: x.a.epoch + 1 } else x.a
    val b = if (owns(owner, "b")) { ...x.b, epoch: x.b.epoch + 1 } else x.b
    ok({ ...x, leases: leases, a: a, b: b })
  }

  pure def reopen(x: State, r: str, bug: str): Result = {
    val old = getRun(x, r)
    val tokens = mapTokens(x.tokens, t =>
      if (t.rid == r and bug != "keepTokens") { ...t, revoked: true } else t)
    ok(putRun({ ...x, tokens: tokens }, r, { ...old, reopened: old.reopened + 1 }))
  }

  // One agent per rid: a dead generation loses its token, a live one blocks the bind.
  pure def bind(x: State, i: int): Result = {
    val l = x.leases[i - 1]
    val swept = mapTokens(x.tokens, t =>
      if (t.rid == l.rid and not(live(x.leases[t.lease - 1], x.now))) { ...t, revoked: true } else t)
    if (not(live(l, x.now))) no(x, "no_lease")
    else if (swept.indices().exists(k => swept[k].rid == l.rid and not(swept[k].revoked)))
      no(x, "agent_bound")
    else ok({ ...x, tokens: swept.append(
      { rid: l.rid, lease: i, revoked: false, epoch: getRun(x, l.rid).reopened }) })
  }

  pure def revoke(x: State, i: int): Result = {
    val t = x.tokens[i - 1]
    if (t.revoked) no(x, "noop")
    else ok({ ...x, tokens: x.tokens.replaceAt(i - 1, { ...t, revoked: true }) })
  }

  pure def write(x: State, e: Event, bug: str): Result = {
    val t = x.tokens[e.id - 1]
    val l = x.leases[t.lease - 1]
    val agent = e.op == "finding"
    val author = if (agent) t.rid else "coordinator"
    val chain = getRun(x, t.rid)
    val own = x.posts.indices().filter(i => x.posts[i].rid == t.rid and x.posts[i].author == author)
    val authorized = and {
      not(t.revoked) or bug == "revoked",
      l.state == "active" or bug == "retired",
      x.now < l.until or bug == "expired"
    }
    val grown = putRun({ ...x, posts: x.posts.append({ rid: t.rid, author: author, digest: e.key,
      at: x.now, position: if (bug == "fork") 1 else chain.count + 1 }) },
      t.rid, { ...chain, count: chain.count + 1 })
    pure def refused(why: str): Result =
      no(if (bug == "leak" and x.posts.length() == 0) grown else x, why)
    if (e.op == "mismatch" and bug != "receipt") refused("receipt_mismatch")
    else if (not(authorized)) refused("stale")
    else if (agent and own.exists(i => x.now - x.posts[i].at < interval) and bug != "burst")
      refused("rate_limited")
    else if (own.exists(i => x.posts[i].digest == e.key and x.now - x.posts[i].at <= window)
             and bug != "duplicate") refused("duplicate")
    else ok(grown)
  }

  pure def ev(op: str, who: str, id: int, key: str, n: int): Event =
    { op: op, who: who, id: id, key: key, n: n, held: 1 }

  pure def scoped(e: Event): bool = runs.contains(e.who) and e.key != "exclusive" and
    not(Set("restart", "reopen", "takeover", "mismatch").contains(e.op))
  pure def previous(x: State, e: Event): bool = scoped(e) and e.held < getRun(x, e.who).runner
  pure def takeover(x: State, r: str, bug: str): Result = {
    val opened = reopen(restart(x, r, bug).post, r, bug).post
    ok(putRun(opened, r, { ...getRun(opened, r), runner: 2 }))
  }

  pure def events(x: State): Set[Event] = {
    val owners = Set("a", "b", "*")
    val perRun = runs.map(r => Set(ev("spend", r, 0, "", 0))
      .union(tuples(Set(0, 1), Set(1, 2)).map(((first, cap)) => ev("place", r, first, "", cap)))
      .union(if (x.leases.length() < 3) Set("scoped", "exclusive").map(k => ev("acquire", r, 0, k, 0)) else Set())
      .union(if (getRun(x, r).reopened < 1) Set(ev("reopen", r, 0, "", 0)) else Set())
      .union(if (getRun(x, r).epoch < 1) Set(ev("restart", r, 0, "", 0)) else Set())).flatten()
    val perLease = x.leases.indices().map(i =>
      owners.map(o => ev("release", o, i + 1, "", 0))
      .union(if (x.tokens.length() < 3) Set(ev("bind", x.leases[i].rid, i + 1, "", 0)) else Set())).flatten()
    val perToken = x.tokens.indices().map(i => {
      val r = x.tokens[i].rid
      Set(ev("revoke", r, i + 1, "", 0)).union(if (x.posts.length() < 3)
        tuples(Set("finding", "dead_end"), Set("x", "y")).map(((op, k)) => ev(op, r, i + 1, k, 0))
        .union(Set(ev("mismatch", r, i + 1, "x", 0))) else Set())
    }).flatten()
    val base = perRun.union(perLease).union(perToken)
    base.union(base.filter(e => previous(x, e)).map(e => { ...e, held: 2 }))
      .union(runs.filter(r => getRun(x, r).runner == 1).map(r => ev("takeover", r, 0, "", 0)))
      .union(if (x.now < 5) Set(ev("tick", "", 0, "", 0)) else Set())
      .union(if (x.a.epoch < 1 and x.b.epoch < 1) Set(ev("restart", "*", 0, "", 0)) else Set())
  }

  pure def outcome(x: State, e: Event, bug: str): Result = {
    val dropped = if (Set("release", "revoke").contains(e.op)) "cleanup" else "unchecked"
    val r =
      if (previous(x, e) and bug != dropped) no(x, "replaced")
      else if (e.op == "takeover") takeover(x, e.who, bug)
      else if (e.op == "tick") ok({ ...x, now: x.now + 1 })
      else if (e.op == "place") place(x, e.who, e.id, e.n, bug)
      else if (e.op == "acquire") acquire(x, e.who, e.key == "exclusive", bug)
      else if (e.op == "release") releaseLease(x, e.who, e.id)
      else if (e.op == "spend") spend(x, e.who, bug)
      else if (e.op == "restart") restart(x, e.who, bug)
      else if (e.op == "reopen") reopen(x, e.who, bug)
      else if (e.op == "bind") bind(x, e.id)
      else if (e.op == "revoke") revoke(x, e.id)
      else write(x, e, bug)
    { outcome: r.outcome, post: { ...r.post, last: e, outcome: r.outcome, before: x.posts.length() } }
  }

  pure def relation(x: State): Set[{ event: Event, post: State }] =
    events(x).map(e => { event: e, post: outcome(x, e, "none").post })

  action init = s' = start
  // Sampling bias only: every event stays enabled. Choose the operation first, and once
  // both shards hold the slot usually skip the operations that end or refuse schedules.
  action protocol(bug: str): bool = {
    // For the two missing-fence faults, isolate otherwise valid old-handle writes.
    val all_events = events(s)
    val candidates = if (bug == "unchecked" or bug == "cleanup")
      all_events.filter(e => not(previous(s, e)) or outcome(s, e, bug).outcome == "ok")
      // A dropped check can expose a *different refusal* before the actual
      // violation (e.g. a revoked duplicate). Keep the good and broken traces
      // identical up to the first illegal acceptance, as the store replay requires.
      else if (bug == "revoked" or bug == "burst") all_events.filter(e =>
        not(Set("finding", "dead_end").contains(e.op)) or
        outcome(s, e, bug).outcome == "ok" or outcome(s, e, bug).outcome == outcome(s, e, "none").outcome)
      else all_events
    nondet dice = 1.to(4).oneOf()
    val calm = candidates.filter(e => not(previous(s, e)) and e.op != "takeover" and
      (s.a.start != 0 or s.b.start != 0 or not(Set("place", "spend", "release", "revoke").contains(e.op))))
    // Exercise the wildcard restart while both scoped leases are still live.
    // The unrestricted draw (dice == 1) preserves every enabled event.
    val paired = if (bug == "none" and dice == 4 and s.a.epoch == 0 and s.b.epoch == 0)
      candidates.filter(e => if (s.a.start != 0 or s.b.start != 0)
        e.op == "place" and e.id == 0 and getRun(s, e.who).start != 0
        else if (runs.forall(r => someLease(s.leases, l => l.rid == r and live(l, s.now))))
          e.op == "restart" and e.who == "*"
        else e.op == "acquire" and e.key == "scoped" and not(someLease(s.leases, l => l.rid == e.who and live(l, s.now))))
      else Set()
    val pool = if (paired != Set()) paired else if (dice > 1 and calm != Set()) calm else candidates
    nondet op = pool.map(e => e.op).oneOf()
    nondet e = pool.filter(e => e.op == op).oneOf()
    s' = outcome(s, e, bug).post
  }
  action step = protocol("none")

  val leaseIds = s.leases.indices()
  val postIds = s.posts.indices()
  val writes = Set("finding", "dead_end", "mismatch")
  val wrote = s.outcome == "ok" and writes.contains(s.last.op)
  val usedToken = s.tokens[s.last.id - 1]
  val usedLease = s.leases[usedToken.lease - 1]
  pure def siblings(p: Post, q: Post): bool = p.rid == q.rid and p.author == q.author

  // Checked on active rows, not only unexpired ones: an expired holder must be
  // swept before a successor exists. An active lease must also be inside its shard.
  val inv_unique_live_lease_per_slot = leaseIds.forall(i => {
    val l = s.leases[i]
    l.state != "active" or and {
      getRun(s, l.rid).start == 0,
      leaseIds.forall(j => i == j or not(contends(s.leases[j], l.rid, l.exclusive)))
    }
  })
  // A write changes neither tokens nor leases, so its authority is still visible.
  val inv_stale_write_rejected = not(wrote) or and {
    not(usedToken.revoked), live(usedLease, s.now), usedLease.rid == usedToken.rid,
    s.last.op != "mismatch"
  }
  val inv_no_duplicate_finding_in_window = postIds.forall(i => postIds.forall(j => {
    val p = s.posts[i]
    val q = s.posts[j]
    i >= j or not(siblings(p, q)) or and {
      p.digest != q.digest or q.at - p.at > window,
      p.author == "coordinator" or q.at - p.at >= interval
    }
  }))
  val inv_chain_and_budget_monotone = and {
    s.posts.length() == s.before + (if (wrote) 1 else 0),
    runs.forall(r => {
      val x = getRun(s, r)
      and { x.count == postIds.filter(i => s.posts[i].rid == r).size(),
            x.spent == x.charged, 0 <= x.spent, x.spent <= x.cap }
    }),
    postIds.forall(i => s.posts[i].position ==
      postIds.filter(j => j <= i and s.posts[j].rid == s.posts[i].rid).size())
  }
  // A lease is retired only by its own run's restart or by its own displacement.
  val inv_restart_fences_prior_generation = and {
    s.outcome != "ok" or not(previous(s, s.last)),
    leaseIds.forall(i => {
      val l = s.leases[i]
      val epoch = getRun(s, l.rid).epoch
      and { l.state != "active" or l.epoch == epoch,
            l.state != "retired" or l.moved or l.epoch < epoch }
    }),
    s.tokens.indices().forall(i =>
      s.tokens[i].revoked or s.tokens[i].epoch == getRun(s, s.tokens[i].rid).reopened)
  }

  val staleWrite = s.outcome == "stale" and writes.contains(s.last.op)
  val leaseAcquired = s.last.op == "acquire" and s.outcome == "ok"
  val expiredReclaimed = leaseAcquired and leaseIds.exists(i =>
    s.leases[i].state == "expired" and s.leases[i].rid == s.last.who and s.leases[i].until <= s.now)
  val peersShareSlot = leaseIds.exists(i => leaseIds.exists(j =>
    s.leases[i].rid != s.leases[j].rid and live(s.leases[i], s.now) and live(s.leases[j], s.now)))
  val exclusiveConflict = s.last.op == "acquire" and s.outcome == "conflict" and
    leaseIds.exists(i => s.leases[i].rid != s.last.who and live(s.leases[i], s.now) and
      (s.leases[i].exclusive or s.last.key == "exclusive"))
  val placementDisplaced = s.last.op == "place" and
    leaseIds.exists(i => s.leases[i].moved and s.now < s.leases[i].until)
  val expiredWriteRejected = staleWrite and not(usedToken.revoked) and
    usedLease.state == "active" and usedLease.until <= s.now
  val retiredWriteRejected = staleWrite and not(usedToken.revoked) and
    usedLease.state == "retired" and s.now < usedLease.until
  val revokedWriteRejected = staleWrite and usedToken.revoked and live(usedLease, s.now)
  val mismatchSkipped = s.outcome == "receipt_mismatch" and not(usedToken.revoked) and
    live(usedLease, s.now)
  val burstLimited = s.outcome == "rate_limited"
  val duplicateSuppressed = s.outcome == "duplicate"
  val repeatedAfterWindow = postIds.exists(i => postIds.exists(j =>
    i < j and siblings(s.posts[i], s.posts[j]) and s.posts[i].digest == s.posts[j].digest))
  val restartKeptPeer = s.last.op == "restart" and s.last.who == "a" and
    leaseIds.exists(i => s.leases[i].rid == "a" and s.leases[i].state == "retired" and
      not(s.leases[i].moved)) and
    leaseIds.exists(i => s.leases[i].rid == "b" and live(s.leases[i], s.now))
  val restartRetiredAll = s.last.op == "restart" and s.last.who == "*" and
    runs.forall(r => leaseIds.exists(i => s.leases[i].rid == r and
      s.leases[i].state == "retired" and not(s.leases[i].moved)))
  val reopenRevoked = s.last.op == "reopen" and s.tokens.indices().exists(i =>
    s.tokens[i].rid == s.last.who and live(s.leases[s.tokens[i].lease - 1], s.now))
  val budgetRefused = s.outcome == "over_budget"
  val capRefused = s.outcome == "cap_below_spend"

  action uncheckedStep = protocol("unchecked")
  action cleanupStep = protocol("cleanup")
  action stealStep = protocol("steal")
  action peerStep = protocol("peer")
  action displaceStep = protocol("displace")
  action revokedStep = protocol("revoked")
  action retiredStep = protocol("retired")
  action expiredStep = protocol("expired")
  action receiptStep = protocol("receipt")
  action duplicateStep = protocol("duplicate")
  action burstStep = protocol("burst")
  action overspendStep = protocol("overspend")
  action capStep = protocol("cap")
  action forgetStep = protocol("forget")
  action forkStep = protocol("fork")
  action leakStep = protocol("leak")
  action surviveStep = protocol("survive")
  action wideStep = protocol("wide")
  action keepTokensStep = protocol("keepTokens")
}
