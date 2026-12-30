// covered_files: src/swarmlab/core/ticket_issuer_outbox.py, src/swarmlab/cluster/ticket_issuer.py, src/swarmlab/cluster/ticket_issuer_http.py, src/swarmlab/cluster/ticket_verify.py, src/swarmlab/cluster/redemption.py, src/swarmlab/cluster/evidence_outbox.py, src/swarmlab/cluster/worker_ticket.py, src/swarmlab/cluster/supervisor.py, tests/test_itf_ticket_issuer_outbox.py, tests/test_ticket_recovery_regressions.py
// last_checked_digest: f4f29bd5f89e0eeaaa68560dc1377b128b9cdfa7f9078765d27df6d8ca472313
// Two lanes that share no state. Job: one nonce, two concurrent requests, one worker with
// three epochs and one supervised child. Link: one worker journal of up to three rows, its
// supervisor checkpoint, the issuer's history of it, one-row batches and one restore.
// Sampled safety only. Durable commits, honest signatures and SIGKILL are assumed.
module ticket_issuer_outbox_lifecycle {
  type Job = {
    expired: bool, grant: str, signers: Set[int], wire: int, given: Set[int], pin: str,
    evidence: str, settles: int, mode: str, late: bool, epoch: int, adm: str, owner: int,
    tomb: bool, commitRow: str, endRow: str, go: bool, dispatched: int, report: str,
    fence: int, child: str, alive: bool, launches: int
  }
  type Link = {
    local: List[int], checkpoint: List[int], history: Set[List[int]], hw: List[int],
    anchor: List[int], queue: List[int], stored: Set[int], acked: Set[int],
    retry: List[int], reordered: bool, restored: bool, retired: bool, forked: bool,
    conflictSeen: bool
  }
  type Event = { op: str, n: int }
  var s: { job: Job, link: Link }

  pure val newJob: Job = {
    expired: false, grant: "none", signers: Set(), wire: 0, given: Set(), pin: "active",
    evidence: "none", settles: 0, mode: "open", late: false, epoch: 1, adm: "none", owner: 0,
    tomb: false, commitRow: "none", endRow: "none", go: false, dispatched: 0, report: "none",
    fence: 1, child: "none", alive: false, launches: 0
  }
  pure val newLink: Link = {
    local: [], checkpoint: [], history: Set(), hw: [], anchor: [], queue: [], stored: Set(),
    acked: Set(), retry: [], reordered: false, restored: false, retired: false, forked: false,
    conflictSeen: false
  }
  action init = s' = { job: newJob, link: newLink }

  pure val executing = Set("committed", "running", "closing")
  pure val closed = Set("released", "settled")
  pure def toInt(b: bool): int = if (b) 1 else 0

  // Issuer: reserve, sign outside the transaction, then publish by compare-and-set.
  pure def reclaim(j: Job, bug: str): Job =
    if (j.grant == "open" and j.expired and (j.wire == 0 or bug == "reclaim"))
      j.with("grant", "cancelled")
    else j

  pure def request(j: Job, c: int): Job =
    if (j.pin != "active") j
    else if (j.wire != 0) j.with("given", j.given.union(Set(j.wire)))
    else if (j.grant == "none" or j.grant == "open")
      { ...j, grant: "open", signers: j.signers.union(Set(c)) }
    else j

  pure def publish(j: Job, c: int, bug: str): Job = {
    val done = j.with("signers", j.signers.exclude(Set(c)))
    val free = j.wire == 0 or bug == "publish"
    if (not(j.signers.contains(c)) or j.pin != "active") done
    else if (j.grant == "open" and not(j.expired) and free)
      { ...done, wire: c, given: j.given.union(Set(c)) }
    else if (j.wire != 0) done.with("given", j.given.union(Set(j.wire)))
    else done
  }

  // One evidence object at the issuer. Returns the ledger and the reply for the worker.
  type Reply = { post: Job, status: str }
  pure def conflict(j: Job, reason: str): Reply = {
    val indicts = Set("contradiction", "wrong_exec").contains(reason)
    { post: { ...j,
        grant: if (j.grant == "open" and reason != "missing_commit") "conflict_held" else j.grant,
        pin: if (j.pin == "active" and indicts) "quarantined_conflict" else j.pin },
      status: "conflict_held" }
  }
  pure def settle(j: Job, grant: str): Reply =
    { post: { ...j, grant: grant, settles: j.settles + 1 }, status: "decided" }

  pure def receipt(j: Job, foreign: bool, bug: str): Reply = {
    val wrong = foreign and bug != "foreign"
    if (j.grant == "settled" and not(foreign))
      if (bug == "settle") settle(j, "settled") else { post: j, status: "decided" }
    else if (j.pin == "retired") { post: j, status: "fork_quarantined" }
    else if (closed.contains(j.grant)) conflict(j, "contradiction")
    else if (j.evidence != "none" and wrong) conflict(j, "wrong_exec")
    else if (j.grant == "conflict_held") { post: j, status: "conflict_held" }
    else if (j.pin != "active") conflict(j, "pin")
    else if (j.evidence == "none") conflict(j, "missing_commit")
    else if (j.report == "ambiguous_maybe_ran") conflict(j, "measurement")
    else settle(j, "settled")
  }
  pure def first(j: Job, evidence: str): Reply =
    if (closed.contains(j.grant) and j.evidence == evidence) { post: j, status: "decided" }
    else if (j.pin == "retired") { post: j, status: "fork_quarantined" }
    else if (j.evidence != "none" and j.evidence != evidence) conflict(j, "contradiction")
    else if (j.grant == "conflict_held") { post: j, status: "conflict_held" }
    else if (j.pin != "active") conflict(j, "pin")
    else if (j.evidence == evidence) { post: j, status: "duplicate" }
    else if (evidence == "commit") { post: j.with("evidence", "commit"), status: "stored" }
    else settle(j.with("evidence", "release"), "released")

  // The issuer commits first. A lost reply changes nothing at the worker.
  pure def send(j: Job, commit: bool, lost: bool, bug: str): Job = {
    val row = if (commit) j.commitRow else j.endRow
    val early = not(commit) and j.tomb and j.adm == "none" and not(j.expired)
    if (j.mode != "open" or row != "pending" or early) j
    else {
      val r = if (commit) first(j, "commit")
              else if (j.tomb) first(j, "release") else receipt(j, false, bug)
      val p = r.post
      if (lost) p
      else if (r.status == "fork_quarantined" and bug == "ack")
        if (commit) p.with("commitRow", "acked") else p.with("endRow", "acked")
      else if (r.status == "fork_quarantined") { ...p, mode: "retired", go: false }
      else if (commit and Set("stored", "duplicate").contains(r.status))
        { ...p, commitRow: "acked", go: p.adm == "committed" }
      else if (r.status != "decided") p
      else if (commit)
        if (p.grant == "settled" and Set("finalized", "settled").contains(p.adm))
          p.with("commitRow", "acked") else p
      else if (p.tomb)
        if (p.grant == "released") p.with("endRow", "acked") else p
      else if (p.grant == "settled" and p.adm == "finalized")
        { ...p, endRow: "acked", adm: "settled" }
      else p
    }
  }

  // Worker: every admission change is a compare-and-set on state and owner epoch.
  pure def outcome(j: Job, bug: str): str =
    if (j.child == "failed") "never_started"
    else if (j.child == "exited") "ran"
    else if (j.child == "gone") "ambiguous_maybe_ran"
    else if (j.child != "none") "pending"
    else if (j.dispatched != 0) if (j.mode == "recover") "ambiguous_maybe_ran" else "pending"
    // The fault trusts a missing dispatch marker only while the row is still committed.
    else if (bug == "closing" and j.adm != "committed" and j.mode == "recover")
      "ambiguous_maybe_ran"
    else "never_started"

  pure def work(j: Job, op: str, bug: str): Job = {
    val mine = j.owner == j.epoch
    val open = j.mode == "open"
    val writes = open or j.mode == "recover"
    val fate = outcome(j, bug)
    if (op == "hold")
      if (open and j.given != Set() and not(j.late) and j.adm == "none" and
          (not(j.tomb) or bug == "hold"))
        { ...j, adm: "held", owner: j.epoch } else j
    else if (op == "commit")
      if (open and mine and j.adm == "held" and not(j.late))
        { ...j, adm: "committed", commitRow: "pending" } else j
    else if (op == "release")
      if (writes and mine and j.adm == "held")
        { ...j, adm: "released", tomb: true, endRow: "pending" } else j
    // The issuer only asks about a published grant that expired without evidence.
    else if (op == "poll")
      if (open and j.late and j.adm == "none" and not(j.tomb) and j.grant == "open" and
          j.wire != 0 and j.evidence == "none" and j.expired)
        { ...j, tomb: true, endRow: "pending" } else j
    else if (op == "dispatch")
      if (open and j.adm == "committed" and j.dispatched == 0 and (j.go or bug == "dispatch"))
        { ...j, dispatched: j.epoch, go: false } else j
    else if (op == "run")
      if (open and mine and j.adm == "committed" and j.child == "running")
        j.with("adm", "running") else j
    else if (op == "close")
      if (writes and mine and executing.contains(j.adm) and fate != "pending")
        { ...j, adm: "closing", go: false } else j
    else if (writes and mine and j.adm == "closing" and fate != "pending")
      { ...j, adm: "finalized", report: fate, endRow: "pending" }
    else j
  }

  // A restart fences the old epoch, stops a survivor and reconciles before reopening.
  pure def restart(j: Job): Job = {
    val busy = Set("intent_recorded", "spawn_armed").contains(j.child)
    val bumped = { ...j, epoch: j.epoch + 1, fence: j.epoch + 1 }
    if (j.mode != "down" or j.epoch >= 3 or busy) j
    else if (j.pin == "retired") bumped.with("mode", "retired")
    else if (j.pin != "active") bumped
    else {
      val live = j.adm == "held" or executing.contains(j.adm)
      { ...bumped, mode: "recover", alive: j.alive and j.child != "running",
        child: if (j.child == "running") "exited" else j.child,
        owner: if (live) bumped.epoch else j.owner }
    }
  }
  pure def reopen(j: Job, bug: str): Job = {
    // The fault is a takeover that looks for committed rows only.
    val live = if (bug == "adopt") j.adm == "committed" else executing.contains(j.adm)
    if (j.mode == "recover" and j.adm != "held" and not(live)) j.with("mode", "open") else j
  }

  // Supervisor: intent, armed, spawned and recorded are separate, so each can be cut.
  pure def child(j: Job, op: str, bug: str): Job =
    if (op == "create") {
      val fenced = j.dispatched == j.fence or bug == "fence"
      val again = bug == "launch" and j.child == "exited" and executing.contains(j.adm)
      if (j.dispatched != 0 and fenced and (j.child == "none" or again))
        j.with("child", "intent_recorded") else j
    }
    else if (op == "arm")
      if (j.child == "intent_recorded") j.with("child", "spawn_armed") else j
    else if (op == "miss")
      if (j.child == "intent_recorded") j.with("child", "failed") else j
    else if (op == "spawn")
      if (j.child == "spawn_armed" and not(j.alive))
        { ...j, alive: true, launches: j.launches + 1 } else j
    else if (op == "record")
      if (j.child == "spawn_armed" and j.alive) j.with("child", "running") else j
    else if (op == "exit")
      if (j.child == "running") { ...j, child: "exited", alive: false } else j
    else {
      val cut = Set("spawn_armed", "running").contains(j.child)
      { ...j, mode: if (j.mode == "retired") "retired" else "down", go: false,
        alive: j.alive and (not(cut) or (bug == "orphan" and j.child == "running")),
        child: if (j.child == "intent_recorded" or (bug == "fate" and j.child == "spawn_armed"))
                 "failed"
               else if (cut) "gone" else j.child }
    }

  pure def jobStep(j: Job, e: Event, bug: str): Job =
    if (e.op == "request") request(reclaim(j, bug), e.n)
    else if (e.op == "publish") publish(reclaim(j, bug), e.n, bug)
    else if (e.op == "drop") j.with("signers", j.signers.exclude(Set(e.n)))
    else if (e.op == "sweep") reclaim(j, bug)
    else if (e.op == "expire") j.with("expired", j.grant != "none")
    else if (e.op == "retire") if (j.wire != 0 and j.pin == "active") j.with("pin", "retired") else j
    else if (e.op == "foreign") if (j.wire != 0) receipt(j, true, bug).post else j
    else if (e.op == "clock") if (j.wire != 0) j.with("late", not(j.late)) else j
    else if (e.op == "send") send(j, e.n < 2, e.n % 2 == 1, bug)
    else if (e.op == "crash")
      if (Set("open", "recover").contains(j.mode)) { ...j, mode: "down", go: false } else j
    else if (e.op == "restart") restart(j)
    else if (e.op == "open") reopen(j, bug)
    else if (Set("create", "arm", "miss", "spawn", "record", "exit", "supervisor").contains(e.op))
      child(j, e.op, bug)
    else work(j, e.op, bug)

  pure val jobEvents: Set[Event] =
    Set("request", "publish", "drop").map(op => Set(1, 2).map(n => { op: op, n: n })).flatten()
      .union(0.to(3).map(n => { op: "send", n: n }))
      .union(Set("sweep", "expire", "retire", "foreign", "clock", "hold", "commit", "release",
        "poll", "dispatch", "run", "close", "finalize", "crash", "restart", "open", "create",
        "arm", "miss", "spawn", "record", "exit", "supervisor").map(op => { op: op, n: 0 }))

  // Link lane. A journal is its list of row IDs, which stands for the hash chain.
  pure def prefixOf(a: List[int], b: List[int]): bool =
    a.length() <= b.length() and b.slice(0, a.length()) == a
  pure def batchHead(q: List[int]): List[int] = if (q.length() == 0) [] else [q[0]]
  pure def rotate(q: List[int]): List[int] =
    if (q.length() == 0) q else q.slice(1, q.length()).append(q[0])

  pure def exchange(x: Link, op: str, bug: str): Link =
    if (x.retired or x.local != x.checkpoint or x.local.length() == 0) x
    else {
      val batch = batchHead(x.queue)
      val ids = batch.indices().map(i => batch[i])
      val conflict = x.history.exists(h => h.length() == x.local.length() and h != x.local)
      val y = { ...x, retry: batch,
                conflictSeen: x.conflictSeen or conflict,
                reordered: x.reordered or (x.retry != [] and x.retry != batch) }
      // The claimed anchor and head must extend the one history the issuer has seen.
      val fork = bug != "fork" and or {
        conflict,
        x.anchor.length() > 0 and not(x.history.contains(x.anchor)),
        x.local.length() < x.anchor.length()
      }
      val stale = x.hw.length() > 0 and x.anchor.length() < x.hw.length()
      if (x.forked or fork) { ...y, forked: true, retired: op != "lost" }
      else {
        val at = if (stale) y else
          { ...y, history: y.history.union(Set(y.local)), hw: y.local,
            stored: if (op == "held") y.stored else y.stored.union(ids) }
        if (op == "lost")
          if (bug == "rotate") at.with("queue", rotate(at.queue)) else at
        else if (not(prefixOf(at.hw, at.local)) and bug != "anchor") at.with("retired", true)
        else if (stale) at.with("anchor", at.hw)
        else if (op == "held" and bug != "held")
          { ...at, anchor: at.hw, retry: [], queue: rotate(at.queue) }
        else
          { ...at, anchor: at.hw, retry: [], acked: at.acked.union(ids),
            queue: if (batch == []) [] else at.queue.slice(1, at.queue.length()) }
      }
    }

  pure def linkStep(x: Link, e: Event, bug: str): Link = {
    val n = x.local.length()
    if (e.op == "append")
      if (x.retired or n >= 3 or (x.local != x.checkpoint and bug != "append")) x
      else {
        val row = n + 1 + (if (x.restored) 10 else 0)
        { ...x, local: x.local.append(row), queue: x.queue.append(row) }
      }
    else if (e.op == "resume")
      if (x.retired) x
      else if (x.local == x.checkpoint) x.with("anchor", [])
      else if (n == x.checkpoint.length() + 1 and prefixOf(x.checkpoint, x.local))
        x.with("checkpoint", x.local)
      else { ...x, retired: true, anchor: [] }
    else if (e.op == "restore" or e.op == "restore_both")
      if (x.restored or e.n >= n) x
      else {
        val old = x.local.slice(0, e.n)
        { ...x, local: old, checkpoint: if (e.op == "restore_both") old else x.checkpoint,
          anchor: [], queue: old, acked: Set(), retry: [], restored: true }
      }
    else exchange(x, e.op, bug)
  }
  pure val linkEvents: Set[Event] =
    Set("append", "resume", "reply", "lost", "held").map(op => { op: op, n: 0 })
      .union(Set("restore", "restore_both").map(op =>
        0.to(2).map(n => { op: op, n: n })).flatten())

  // Prefer events that change the lane. Refusals are equal states, so they stutter.
  action protocol(bug: str): bool = {
    nondet lane = Set(0, 1, 2, 3).oneOf()
    if (lane > 0) {
      val posts = jobEvents.map(e => jobStep(s.job, e, bug)).exclude(Set(s.job))
      nondet post = posts.union(if (posts == Set()) Set(s.job) else Set()).oneOf()
      s' = s.with("job", post)
    } else {
      val posts = linkEvents.map(e => linkStep(s.link, e, bug)).exclude(Set(s.link))
      nondet post = posts.union(if (posts == Set()) Set(s.link) else Set()).oneOf()
      s' = s.with("link", post)
    }
  }
  // Bias some choices toward a complete launch. Every choice is still a single event.
  pure def progress(j: Job): Event = {
    val op = if (j.grant == "none") "request"
      else if (j.wire == 0) if (j.signers.contains(1)) "publish" else "request"
      else if (j.mode == "down") "restart"
      else if (j.adm == "none") "hold"
      else if (j.adm == "held") "commit"
      else if (j.adm == "closing") "finalize"
      else if (j.adm == "finalized") "send"
      else if (j.commitRow == "pending") "send"
      else if (j.dispatched == 0) "dispatch"
      else if (j.child == "none") "create"
      else if (j.child == "intent_recorded") "arm"
      else if (j.child == "spawn_armed") if (j.alive) "record" else "spawn"
      else if (j.child == "running") "exit"
      else "close"
    { op: op, n: if (op == "send") if (j.adm == "finalized") 2 else 0
                 else if (op == "request" or op == "publish") 1 else 0 }
  }
  action step = {
    nondet guide = 0.to(4).oneOf()
    val nextJob = jobStep(s.job, progress(s.job), "none")
    if (guide > 0 and nextJob != s.job) s' = s.with("job", nextJob)
    else protocol("none")
  }

  // Replay minimal event sequences through the same transition functions for controls.
  pure def ev(op: str): Event = { op: op, n: 0 }
  pure val issued = [{ op: "request", n: 1 }, { op: "publish", n: 1 }]
  pure val committed = issued.concat([ev("hold"), ev("commit")])
  pure val dispatched = committed.concat([ev("send"), ev("dispatch")])
  pure val spawned = dispatched.concat([ev("create"), ev("arm"), ev("spawn")])
  pure val finished = spawned.concat([ev("record"), ev("exit")])
  pure val synced = [ev("append"), ev("resume")]
  action jobFault(bug: str, events: List[Event]): bool =
    s' = s.with("job", events.foldl(newJob, (j, e) => jobStep(j, e, bug)))
  action linkFault(bug: str, events: List[Event]): bool =
    s' = s.with("link", events.foldl(newLink, (x, e) => linkStep(x, e, bug)))

  // Each control drops one guard and must break only the invariant beside it.
  action buggyPublishStep =
    jobFault("publish", [{ op: "request", n: 1 }, { op: "request", n: 2 }, { op: "publish", n: 1 }, { op: "publish", n: 2 }])
  val inv_one_ticket_per_nonce = s.job.given.subseteq(Set(s.job.wire))
  action buggyReclaimStep =
    jobFault("reclaim", issued.concat([ev("expire"), ev("sweep")]))
  val inv_published_never_reclaimed = s.job.grant == "cancelled" implies s.job.wire == 0
  action buggyHoldStep =
    jobFault("hold", issued.concat([ev("clock"), ev("expire"), ev("poll"), ev("clock"), ev("hold")]))
  val inv_nonce_redeemed_or_refused = s.job.tomb implies Set("none", "released").contains(s.job.adm)
  action buggyDispatchStep =
    jobFault("dispatch", committed.concat([ev("dispatch"), ev("create"), ev("arm"), ev("spawn")]))
  val inv_launch_after_stored_commit = s.job.launches > 0 implies s.job.evidence == "commit"
  action buggyLaunchStep =
    jobFault("launch", finished.concat([ev("create"), ev("arm"), ev("spawn")]))
  val inv_at_most_one_launch = s.job.launches <= 1
  action buggyFenceStep =
    jobFault("fence", dispatched.concat([ev("crash"), ev("restart"), ev("close"), ev("finalize"), ev("create"), ev("arm"), ev("spawn")]))
  val inv_no_child_after_finalize = s.job.alive implies executing.contains(s.job.adm)
  action buggyFateStep =
    jobFault("fate", spawned.concat([ev("supervisor"), ev("restart"), ev("close"), ev("finalize")]))
  val inv_zero_report_is_true = s.job.report == "never_started" implies s.job.launches == 0
  action buggyClosingStep =
    jobFault("closing", committed.concat([ev("close"), ev("crash"), ev("restart"), ev("finalize")]))
  val inv_undispatched_not_ambiguous =
    s.job.report == "ambiguous_maybe_ran" implies s.job.dispatched > 0
  action buggyAdoptStep =
    jobFault("adopt", spawned.concat([ev("record"), ev("run"), ev("crash"), ev("restart"), ev("open")]))
  val inv_open_after_reconcile =
    (s.job.mode == "open" and executing.contains(s.job.adm)) implies and {
      s.job.owner == s.job.epoch, s.job.epoch == s.job.fence,
      Set(0, s.job.epoch).contains(s.job.dispatched) }
  action buggyForeignStep =
    jobFault("foreign", dispatched.concat([ev("foreign")]))
  val inv_settled_by_own_receipt = s.job.grant == "settled" implies
    (s.job.evidence == "commit" and Set("never_started", "ran").contains(s.job.report))
  action buggySettleStep =
    jobFault("settle", committed.concat([ev("send"), ev("close"), ev("finalize"), { op: "send", n: 3 }, { op: "send", n: 2 }]))
  val inv_single_settlement = s.job.settles == toInt(closed.contains(s.job.grant))
  action buggyAckStep =
    jobFault("ack", committed.concat([ev("retire"), ev("send")]))
  val inv_ack_has_issuer_record = and {
    s.job.commitRow == "acked" implies s.job.evidence == "commit",
    s.job.endRow == "acked" implies closed.contains(s.job.grant) }
  action buggyOrphanStep =
    jobFault("orphan", spawned.concat([ev("record"), ev("supervisor")]))
  val inv_no_orphan_child = s.job.alive implies Set("spawn_armed", "running").contains(s.job.child)
  action buggyAppendStep =
    linkFault("append", [ev("append"), ev("append")])
  val inv_one_unacknowledged_write =
    s.link.restored or s.link.local.length() <= s.link.checkpoint.length() + 1
  action buggyForkStep =
    linkFault("fork", synced.concat([ev("reply"), { op: "restore_both", n: 0 }, ev("append"), ev("resume"), ev("reply")]))
  val inv_issuer_history_linear =
    s.link.history.forall(h => prefixOf(h, s.link.hw)) and
    (s.link.conflictSeen implies s.link.forked)
  action buggyAnchorStep =
    linkFault("anchor", synced.concat([ev("append"), ev("resume"), ev("reply"), { op: "restore_both", n: 1 }, ev("reply")]))
  val inv_anchor_in_journal = prefixOf(s.link.anchor, s.link.local)
  action buggyHeldStep =
    linkFault("held", synced.concat([ev("held")]))
  val inv_acked_rows_stored = s.link.acked.subseteq(s.link.stored)
  action buggyRotateStep =
    linkFault("rotate", synced.concat([ev("append"), ev("resume"), ev("lost"), ev("reply")]))
  val inv_retry_same_batch = not(s.link.reordered)

  val racedSigners = s.job.signers.size() == 2
  val lateSignerDiscarded = s.job.wire != 0 and s.job.signers.exists(c => c != s.job.wire)
  val holdCancelled = s.job.grant == "cancelled"
  val unusedReleased = s.job.grant == "released" and s.job.adm == "none"
  val settled = s.job.adm == "settled" and s.job.report == "ran"
  val crashedBeforeDispatch = s.job.report == "never_started" and s.job.dispatched == 0
  val staleCreatePending = s.job.dispatched > 0 and s.job.dispatched < s.job.fence and
    s.job.child == "none"
  val foreignQuarantined = s.job.pin == "quarantined_conflict"
  val settledReplyLost = s.job.grant == "settled" and s.job.endRow == "pending"
  val childLost = s.job.child == "gone" and s.job.launches == 1
  val deadlineMissed = s.job.report == "never_started" and s.job.child == "failed"
  val prefixAcked = s.link.acked.size() >= 2
  val replyLost = s.link.hw.length() > s.link.anchor.length() and s.link.retry != []
  val forkCaught = s.link.forked and s.link.retired
  val rollbackRetired = s.link.restored and s.link.retired and not(s.link.forked)
}
