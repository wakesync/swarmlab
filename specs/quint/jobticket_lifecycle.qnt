// JobTicket v2: one durable writer, two different nonces, one execution slot.
module jobticket_lifecycle {
  type Key = (str, int)
  pure val ticketKeys = Set(("issuer", 1), ("issuer", 2))
  pure val nbf = 1
  pure val exp = 6
  pure val budget = 7
  pure def admissible(now: int): bool = nbf <= now and now < exp

  // launches, premature, settlements and returns count external effects,
  // including those which have not been acknowledged to the daemon.
  type Ticket = {
    phase: str, heldAt: int, deadline: int, committedAt: int,
    launches: int, premature: bool, deliveries: int, settlements: int, returns: int
  }
  pure val issued = {
    phase: "issued", heldAt: -1, deadline: -1, committedAt: -1,
    launches: 0, premature: false, deliveries: 0, settlements: 0, returns: 0
  }
  type State = {
    online: bool, now: int, tickets: Key -> Ticket, slots: Set[Key], vms: Set[Key]
  }
  var s: State
  action init = s' = {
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
    not(s.online),
    val journal = ticketKeys.mapBy(k => recover(k))
    s' = { ...s, online: true, tickets: journal,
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
           vms: s.vms.filter(k => s.now + 1 < s.tickets.get(k).deadline),
           slots: s.slots.filter(k => journal.get(k).phase != "released") }
  }

  action handle(k: Key, lateCommit: bool, doublePay: bool): bool = {
    val t = s.tickets.get(k)
    val hasVM = s.vms.contains(k)
    val freed = s.slots.exclude(Set(k))
    any {
      // Admission is a compare-and-set. All other presentations return
      // status or a saved result without changing the durable record.
      all { t.phase == "issued", admissible(s.now), s.slots == Set(),
            val held = { ...t, phase: "held", heldAt: s.now, deadline: s.now + budget }
            s' = { ...s, tickets: s.tickets.set(k, held), slots: Set(k) } },
      all { t.phase != "issued", s' = s },
      all { t.phase == "held", not(hasVM),
            s' = { ...s, tickets: s.tickets.set(k, release(t)), slots: freed } },
      all { t.phase == "held", admissible(s.now), s.now < t.deadline, hasVM == lateCommit,
            val committed = { ...t, phase: "committed", committedAt: s.now }
            s' = s.with("tickets", s.tickets.set(k, committed)) },
      // The launch-capable call is distinct from both durable writes.
      all { t.phase == (if (lateCommit) "held" else "committed"), not(hasVM), s.now < t.deadline,
            val called = { ...t, launches: t.launches + 1, premature: t.premature or t.committedAt < 0 }
            s' = { ...s, tickets: s.tickets.set(k, called), vms: s.vms.union(Set(k)) } },
      all { t.phase == "committed", hasVM,
            s' = s.with("tickets", s.tickets.set(k, t.with("phase", "running"))) },
      // Failed launch or ordinary completion. Neither permits admission again.
      all { Set("committed", "running").contains(t.phase),
            s' = s.with("tickets", s.tickets.set(k, t.with("phase", "closing"))) },
      all { t.phase == "closing",
            s' = { ...s, tickets: s.tickets.set(k, t.with("phase", "finalized")),
                   slots: freed, vms: s.vms.exclude(Set(k)) } },
      // Duplicate delivery returns the prior settlement, even after restart.
      all { Set("finalized", "settled").contains(t.phase),
            val result = if (t.phase == "settled" and not(doublePay)) t else settle(t)
            val recorded = result.with("deliveries", t.deliveries + 1)
            s' = s.with("tickets", s.tickets.set(k, recorded)) }
    }
  }

  action stepWith(lateCommit: bool, doublePay: bool): bool = {
    nondet k = ticketKeys.oneOf()
    nondet fault = 1.to(10).oneOf()
    any {
      tick, restart,
      all { s.online, fault == 1, s' = { ...s, online: false, slots: Set() } },
      all { s.online, handle(k, lateCommit, doublePay) },
      s' = s
    }
  }
  action step = stepWith(false, false)
  action buggyStep = stepWith(true, false)
  action doubleSettleStep = stepWith(false, true)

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
    s.online implies (s.slots == ticketKeys.filter(k => needsSlot(s.tickets.get(k))) and
                      s.vms.subseteq(s.slots))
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
  val timedOut = ticketKeys.exists(k => {
    val t = s.tickets.get(k)
    t.phase == "closing" and t.launches == 1 and s.now == t.deadline
  })
  val crashedWithVM = not(s.online) and s.vms != Set()
}
