// covered_files: src/swarmlab/cluster/redemption.py, src/swarmlab/cluster/worker_ticket.py, src/swarmlab/cluster/ticket_issuer.py, src/swarmlab/core/jobticket.py, tests/test_itf_jobticket.py
// last_checked_digest: d5df88a52462d8372d43df0de8d504eae028a753ff4a6cb69a683ae86b089936
// JobTicket v2: one durable writer, two different nonces, one execution slot.
// Sampled safety only. Trust durable storage and witness continuity (no rollback).
// Defer multi-party issuer accounting, unused-grant expiry reconciliation and
// concurrent same-nonce 409 handling to the JobTicket implementation.
module jobticket_lifecycle {
  type Key = (str, int)
  pure val ticketKeys = Set(("issuer", 1), ("issuer", 2))
  pure val nbf = 1
  pure val exp = 6
  pure val budget = 7
  pure def admissible(now: int): bool = nbf <= now and now < exp

  // launches, premature, settlements and returns count external effects,
  // including those which have not been acknowledged to the daemon.
  type Attempt = { key: Key, attemptEpoch: int, execId: int }
  type Receipt = { key: Key, execId: int }
  type Ticket = {
    phase: str, heldAt: int, deadline: int, committedAt: int,
    execId: int, paidId: int, paidEpoch: int,
    launches: int, premature: bool, deliveries: int, settlements: int, returns: int
  }
  pure val issued = {
    phase: "issued", heldAt: -1, deadline: -1, committedAt: -1,
    execId: 0, paidId: 0, paidEpoch: -1,
    launches: 0, premature: false, deliveries: 0, settlements: 0, returns: 0
  }
  type State = {
    epoch: int, pending: Set[Attempt], receipts: Set[Receipt],
    rejectedLaunch: bool, rejectedReceipt: bool, duplicate: bool, killed: bool,
    online: bool, now: int, tickets: Key -> Ticket, slots: Set[Key], vms: Set[Key]
  }
  var s: State
  action init = s' = {
    epoch: 0, pending: Set(), receipts: Set(),
    rejectedLaunch: false, rejectedReceipt: false, duplicate: false, killed: false,
    online: true, now: 0, tickets: ticketKeys.mapBy(_ => issued), slots: Set(), vms: Set()
  }

  pure def needsSlot(t: Ticket): bool = Set("held", "committed", "running", "closing").contains(t.phase)
  pure def release(t: Ticket): Ticket = { ...t, phase: "released", returns: t.returns + 1 }
  pure def settle(t: Ticket): Ticket = {
    ...t, phase: "settled", settlements: t.settlements + 1, returns: t.returns + 1
  }

  // A crash loses the slot table, not the journal, tagged VMs or elapsed time.
  // Fence old attempts and stop unmapped VMs before reopening admission.
  def recover(k: Key): Ticket = {
    val t = s.tickets.get(k)
    if (t.phase == "held") release(t)
    else if (t.phase == "committed" or (t.phase == "running" and not(s.vms.contains(k))))
      t.with("phase", "pending_review")
    else t
  }
  val restart = {
    val journal = ticketKeys.mapBy(k => recover(k))
    { ...s, epoch: s.epoch + 1, online: true, tickets: journal,
      vms: s.vms.filter(k => journal.get(k).phase == "running"),
      slots: ticketKeys.filter(k => needsSlot(journal.get(k))) }
  }

  // The supervisor keeps ticking even if the writer is offline. Admission
  // expiry cannot interrupt committed work. Teardown still owns its slot.
  def advance(t: Ticket): Ticket =
    if (not(s.online)) t
    else if (t.phase == "held" and s.now + 1 >= exp) release(t)
    else if (Set("running", "committed").contains(t.phase) and s.now + 1 >= t.deadline)
      t.with("phase", "closing")
    else t

  val tick = {
    val journal = ticketKeys.mapBy(k => advance(s.tickets.get(k)))
    { ...s, now: s.now + 1, tickets: journal,
      killed: s.killed or s.vms.exists(k => s.now + 1 == s.tickets.get(k).deadline),
      vms: s.vms.filter(k => s.now + 1 < s.tickets.get(k).deadline),
      slots: s.slots.filter(k => journal.get(k).phase != "released") }
  }

  def rejectStaleLaunch(a: Attempt): State =
    { ...s, pending: s.pending.exclude(Set(a)), rejectedLaunch: s.rejectedLaunch or a.attemptEpoch < s.epoch }

  // Single launch per nonce: pending_review is terminal, never re-committed.
  // Phase alone therefore fences restart here. Epoch and execId express the
  // protocol contract, not independently tested guards against re-launch.
  def complete(a: Attempt, unfenced: bool): State = {
    val t = s.tickets.get(a.key)
    val valid = a.attemptEpoch == s.epoch and a.execId == t.execId and
                t.phase == "committed" and s.now < t.deadline
    val bypass = unfenced and a.attemptEpoch < s.epoch and t.phase == "pending_review" and
                 s.slots != Set() and s.vms == Set() and s.now < t.deadline
    if (valid or bypass)
      { ...s, pending: s.pending.exclude(Set(a)), vms: s.vms.union(Set(a.key)) }
    else rejectStaleLaunch(a)
  }

  def deliver(r: Receipt, mode: str): State = {
    val t = s.tickets.get(r.key)
    val duplicate = t.phase == "settled"
    val paid = if (duplicate and mode != "double") t else
      { ...settle(t), paidId: r.execId, paidEpoch: s.epoch }
    if (r.execId != t.execId and mode != "wrong")
      { ...s, rejectedReceipt: true, receipts: s.receipts.exclude(Set(r)) }
    else { ...s, duplicate: s.duplicate or (duplicate and t.paidEpoch < s.epoch),
           tickets: s.tickets.set(r.key, paid.with("deliveries", t.deliveries + 1)) }
  }

  def handle(k: Key, mode: str): Set[State] = {
    val lateCommit = mode == "late"
    val t = s.tickets.get(k)
    val hasVM = s.vms.contains(k)
    val freed = s.slots.exclude(Set(k))
    val held = { ...t, execId: 10 * s.epoch + k._2, phase: "held", heldAt: s.now,
                 deadline: s.now + budget + (if (mode == "extend") 1 else 0) }
    val committed = { ...t, phase: "committed", committedAt: s.now }
    val called = { ...t, launches: t.launches + 1, premature: t.premature or t.committedAt < 0 }
    val a = { key: k, attemptEpoch: s.epoch, execId: t.execId }
    // Network can deliver a conflicting identity alongside the genuine receipt.
    val messages = Set({ key: k, execId: t.execId }, { key: k, execId: t.execId + 1 })
    Set(
      if (t.phase == "issued" and admissible(s.now) and s.slots == Set())
        Set({ ...s, tickets: s.tickets.set(k, held), slots: Set(k) }) else Set(),
      if ((t.phase == "held" or (mode == "refund" and t.phase == "committed")) and not(hasVM))
        Set({ ...s, tickets: s.tickets.set(k, release(t)), slots: freed }) else Set(),
      if (t.phase == "held" and admissible(s.now) and s.now < t.deadline and hasVM == lateCommit)
        Set(s.with("tickets", s.tickets.set(k, committed))) else Set(),
      // The launch-capable call is distinct from both durable writes.
      if (t.phase == (if (lateCommit) "held" else "committed") and not(hasVM) and
          (t.launches == 0 or mode == "retry") and s.now < t.deadline)
        Set({ ...s, tickets: s.tickets.set(k, called), pending: s.pending.union(Set(a)) }) else Set(),
      if (t.phase == "committed" and hasVM)
        Set(s.with("tickets", s.tickets.set(k, t.with("phase", "running")))) else Set(),
      if (Set("committed", "running").contains(t.phase))
        Set(s.with("tickets", s.tickets.set(k, t.with("phase", "closing")))) else Set(),
      if (t.phase == "closing")
        Set({ ...s, tickets: s.tickets.set(k, t.with("phase", "finalized")),
              receipts: s.receipts.union(messages), slots: if (mode == "leak") s.slots else freed,
              vms: s.vms.exclude(Set(k)) }) else Set()
    ).flatten()
  }

  // Export the actual step relation for reverse ITF replay. Re-presenting a
  // ticket without changing the durable record is covered by the idle edge.
  def successors(mode: str): Set[State] = {
    val clock = if (s.now < exp + budget) Set(tick) else Set()
    val writer = if (s.epoch >= 4) Set() else if (s.online)
      Set({ ...s, online: false, slots: Set() }) else Set(restart)
    val base = Set(s).union(clock).union(writer)
    if (not(s.online)) base else base
      .union(ticketKeys.map(k => handle(k, mode)).flatten())
      .union(s.pending.map(a => complete(a, mode == "unfenced")))
      .union(s.receipts.map(r => deliver(r, mode)))
  }

  // Keep long-lived executions in the sample without dropping any edge.
  // Split by hold time so that waiting is preferred across consecutive ticks,
  // not just on the first draw. Exercise both admission and runtime expiry.
  def progress(n: State): bool =
    if (s.vms != Set())
      n.now > s.now or s.vms.exists(k => {
        val t = s.tickets.get(k)
        (t.phase == "committed" and n.tickets.get(k).phase == "running") or
        (s.online and not(n.online) and s.now + 1 == t.deadline)
      })
    else if (ticketKeys.exists(k => {
      val t = s.tickets.get(k)
      t.phase == "held" and (not(s.online) or t.heldAt >= 3)
    }))
      if (s.online and s.now + 1 == exp) not(n.online) else n.now > s.now and s.now < exp
    else if (s.slots.exists(k => {
      val t = s.tickets.get(k)
      t.phase == "committed" and t.heldAt % 2 == 0
    })) n.now > s.now
    else n.vms != Set() or n.pending.size() > s.pending.size() or
      s.slots.exists(k => s.tickets.get(k).phase == "held" and n.tickets.get(k).phase == "committed")

  action stepWith(mode: str): bool = {
    val choices = successors(mode)
    val focus = choices.filter(n => progress(n))
    nondet draw = 1.to(4).oneOf()
    nondet nextState = (if (draw < 4 and focus != Set()) focus else choices).oneOf()
    s' = nextState
  }
  action step = stepWith("fixed")
  action buggyStep = stepWith("late")
  action doubleSettleStep = stepWith("double")
  action unfencedStep = stepWith("unfenced")
  action wrongReceiptStep = stepWith("wrong")

  action retryLaunchStep = stepWith("retry")
  action refundCommittedStep = stepWith("refund")
  action leakSlotStep = stepWith("leak")
  action extendDeadlineStep = stepWith("extend")

  val inv_launch_authority = s.vms.forall(k =>
    Set("committed", "running", "closing").contains(s.tickets.get(k).phase) and
    (not(s.online) or s.slots.contains(k)))
  val inv_receipt_identity = ticketKeys.forall(k => {
    val t = s.tickets.get(k)
    t.settlements > 0 implies t.paidId == t.execId
  })
  val inv_commit_before_launch = ticketKeys.forall(k => not(s.tickets.get(k).premature))
  val inv_at_most_one_launch = ticketKeys.forall(k => s.tickets.get(k).launches <= 1)
  val inv_no_release_after_commit = ticketKeys.forall(k => {
    val t = s.tickets.get(k)
    t.committedAt >= 0 implies not(Set("issued", "held", "released").contains(t.phase))
  })
  val inv_single_settlement = ticketKeys.forall(k => {
    val t = s.tickets.get(k)
    and { t.settlements == (if (t.phase == "settled") 1 else 0),
          t.returns == (if (t.phase == "released") 1 else t.settlements) }
  })
  val inv_capacity_accounting = and {
    s.slots.size() <= 1, s.vms.size() <= 1,
    s.online implies (s.slots == ticketKeys.filter(k => needsSlot(s.tickets.get(k))))
  }
  val inv_deadlines = ticketKeys.forall(k => {
    val t = s.tickets.get(k)
    and { t.heldAt < 0 or (admissible(t.heldAt) and t.deadline == t.heldAt + budget),
          t.committedAt < 0 or (admissible(t.committedAt) and t.heldAt <= t.committedAt),
          s.vms.contains(k) implies s.now < t.deadline }
  })

  val afterExpiry = s.now >= exp and s.vms != Set()
  val recovered = s.online and ticketKeys.exists(k => s.tickets.get(k).phase == "pending_review")
  val redelivered = ticketKeys.exists(k => s.tickets.get(k).deliveries > 1)
  val timedOut = s.killed
  val staleLaunchRejected = s.rejectedLaunch
  val staleReceiptRejected = s.rejectedReceipt
  val redeliveredAfterRestart = s.duplicate
  val crashedDuringClosing = not(s.online) and ticketKeys.exists(k => s.tickets.get(k).phase == "closing")
  val crashedWithVM = not(s.online) and s.vms != Set()
}
