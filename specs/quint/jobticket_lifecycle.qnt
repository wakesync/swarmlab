// covered_files: src/swarmlab/cluster/redemption.py, src/swarmlab/cluster/worker_ticket.py, src/swarmlab/cluster/ticket_issuer.py, src/swarmlab/core/jobticket.py, tests/test_itf_jobticket.py
// last_checked_digest: c7faa7a055dc8888a83dd135560b01caf2b7d612d4352b7eec24042394c2d3ee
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
  action restart = all {
    not(s.online), s.epoch < 4,
    val journal = ticketKeys.mapBy(k => recover(k))
    s' = { ...s, epoch: s.epoch + 1, online: true, tickets: journal,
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

  action tick = all {
    s.now < exp + budget,
    val journal = ticketKeys.mapBy(k => advance(s.tickets.get(k)))
    s' = { ...s, now: s.now + 1, tickets: journal,
           killed: s.killed or s.vms.exists(k => s.now + 1 == s.tickets.get(k).deadline),
           vms: s.vms.filter(k => s.now + 1 < s.tickets.get(k).deadline),
           slots: s.slots.filter(k => journal.get(k).phase != "released") }
  }

  action rejectStaleLaunch(a: Attempt): bool =
    s' = { ...s, pending: s.pending.exclude(Set(a)), rejectedLaunch: s.rejectedLaunch or a.attemptEpoch < s.epoch }

  // Single launch per nonce: pending_review is terminal, never re-committed.
  // Phase alone therefore fences restart here. Epoch and execId express the
  // protocol contract, not independently tested guards against re-launch.
  action complete(a: Attempt, unfenced: bool): bool = {
    val t = s.tickets.get(a.key)
    val valid = a.attemptEpoch == s.epoch and a.execId == t.execId and
                t.phase == "committed" and s.now < t.deadline
    val bypass = unfenced and a.attemptEpoch < s.epoch and t.phase == "pending_review" and
                 s.slots != Set() and s.vms == Set() and s.now < t.deadline
    if (valid or bypass)
      s' = { ...s, pending: s.pending.exclude(Set(a)), vms: s.vms.union(Set(a.key)) }
    else rejectStaleLaunch(a)
  }

  action deliver(r: Receipt, mode: str): bool = {
    val t = s.tickets.get(r.key)
    val duplicate = t.phase == "settled"
    val paid = if (duplicate and mode != "double") t else
      { ...settle(t), paidId: r.execId, paidEpoch: s.epoch }
    if (r.execId != t.execId and mode != "wrong")
      s' = { ...s, rejectedReceipt: true, receipts: s.receipts.exclude(Set(r)) }
    else s' = { ...s, duplicate: s.duplicate or (duplicate and t.paidEpoch < s.epoch),
                tickets: s.tickets.set(r.key, paid.with("deliveries", t.deliveries + 1)) }
  }

  action handle(k: Key, mode: str): bool = {
    val lateCommit = mode == "late"
    val t = s.tickets.get(k)
    val hasVM = s.vms.contains(k)
    val freed = s.slots.exclude(Set(k))
    any {
      // Admission is a compare-and-set. All other presentations return
      // status or a saved result without changing the durable record.
      all { t.phase == "issued", admissible(s.now), s.slots == Set(),
            val held = { ...t, execId: 10 * s.epoch + k._2, phase: "held", heldAt: s.now, deadline: s.now + budget }
            s' = { ...s, tickets: s.tickets.set(k, held), slots: Set(k) } },
      all { t.phase != "issued", s' = s },
      all { t.phase == "held", not(hasVM),
            s' = { ...s, tickets: s.tickets.set(k, release(t)), slots: freed } },
      all { t.phase == "held", admissible(s.now), s.now < t.deadline, hasVM == lateCommit,
            val committed = { ...t, phase: "committed", committedAt: s.now }
            s' = s.with("tickets", s.tickets.set(k, committed)) },
      // The launch-capable call is distinct from both durable writes.
      all { t.phase == (if (lateCommit) "held" else "committed"), not(hasVM), t.launches == 0, s.now < t.deadline,
            val called = { ...t, launches: t.launches + 1, premature: t.premature or t.committedAt < 0 }
            val a = { key: k, attemptEpoch: s.epoch, execId: t.execId }
            s' = { ...s, tickets: s.tickets.set(k, called), pending: s.pending.union(Set(a)) } },
      all { t.phase == "committed", hasVM,
            s' = s.with("tickets", s.tickets.set(k, t.with("phase", "running"))) },
      // Failed launch or ordinary completion. Neither permits admission again.
      all { Set("committed", "running").contains(t.phase),
            s' = s.with("tickets", s.tickets.set(k, t.with("phase", "closing"))) },
      all { t.phase == "closing",
            // Network can deliver a conflicting identity alongside the genuine receipt.
            val messages = Set({ key: k, execId: t.execId }, { key: k, execId: t.execId + 1 })
            s' = { ...s, tickets: s.tickets.set(k, t.with("phase", "finalized")),
                   receipts: s.receipts.union(messages), slots: freed, vms: s.vms.exclude(Set(k)) } }
    }
  }

  action stepWith(mode: str): bool = {
    nondet k = ticketKeys.oneOf()
    nondet fault = 1.to(8).oneOf()
    any {
      tick, restart,
      all { s.online, s.epoch < 4,
            // Sample crashes more often while a launch is in flight.
            fault == 1 or (s.pending != Set() and fault <= 4),
            s' = { ...s, online: false, slots: Set() } },
      all { s.online, handle(k, mode) },
      all { s.online, nondet a = s.pending.oneOf() complete(a, mode == "unfenced") },
      all { s.online, nondet r = s.receipts.oneOf() deliver(r, mode) },
      s' = s
    }
  }
  action step = stepWith("fixed")
  action buggyStep = stepWith("late")
  action doubleSettleStep = stepWith("double")
  action unfencedStep = stepWith("unfenced")
  action wrongReceiptStep = stepWith("wrong")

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
