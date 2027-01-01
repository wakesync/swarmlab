// covered_files: src/swarmlab/rlvr/env_server.py, src/swarmlab/core/rlvr_session.py
// last_checked_digest: 485581080a8f57c3d3d0b4fdd7ab917de383579056206022ae3f5a00587d2515
// PR #35 R1: independent grading on two one-slot daemons. An environment
// is keyed by its work daemon_id; 0 denotes no witness or no lock owner.
// Scope in env_server.py: one reservation, whose work is always node 1 and witness node 2.
// NodePool alone decides which daemons these are, whether they are free, how many
// reservations share them, and when a witness is really booked: at reset for a pair, at
// score for a dedicated host, never for a same-node fallback. The server takes the slots
// here before it asks the pool. Close and a failed create return them after the pool has
// released its own. Exception: handoff on a stopping server drops owner and slots at once,
// while the pool still holds its bookings until the remote delete attempt has ended. What
// lasts through that cleanup is the entry in the server's registry of reservations, which
// this model does not have. The server is drained when that registry is empty.
module rlvr_session_lifecycle {
  pure val nodes = Set(1, 2)
  pure def peer(n: int): int = 3 - n
  type Env = { phase: str, witness: int }
  pure val idle = { phase: "idle", witness: 0 }
  type Server = {
    status: str, env: int -> Env, slots: int -> int,
    closing: Set[int], registryOwner: int
  }
  var s: Server

  action init = s' = {
    status: "serving", env: nodes.mapBy(_ => idle), slots: nodes.mapBy(_ => 0),
    closing: Set(), registryOwner: 0
  }

  val pending = nodes.filter(n => Set("creating", "created").contains(s.env.get(n).phase))
  val live = nodes.filter(n => Set("active", "scoring", "scored").contains(s.env.get(n).phase))
  val active = live.exclude(s.closing).filter(n => s.env.get(n).phase != "scored")
  val registryFree = s.registryOwner == 0
  def busy(n: int): bool = s.env.get(n).phase == "scoring"
  def canGrade(n: int): bool = s.env.get(n).witness == peer(n) or s.slots.get(peer(n)) == 0

  // Independent node counters: a forgotten release remains observable even
  // after the corresponding registry entry disappears.
  pure def adjust(slots: int -> int, n: int, delta: int): int -> int =
    if (n == 0) slots else slots.set(n, slots.get(n) + delta)

  def drop(n: int): Server = {
    val freed = adjust(s.slots, s.env.get(n).witness, -1)
    { ...s, env: s.env.set(n, idle), slots: adjust(freed, n, -1),
      closing: s.closing.exclude(Set(n)), registryOwner: 0 }
  }

  action reset(n: int, buggy: bool, uninterrupted: bool): bool = all {
    buggy or s.status == "serving", registryFree, s.slots.get(n) == 0,
    buggy or s.slots.get(peer(n)) == 0,
    // Fixed admission atomically reserves a distinct witness with work.
    val w = if (buggy) 0 else peer(n)
    // A reset with no interleaving can create and publish in this step.
    val phase = if (uninterrupted) "active" else "creating"
    s' = { ...s, env: s.env.set(n, { phase: phase, witness: w }),
           slots: adjust(adjust(s.slots, n, 1), w, 1) }
  }

  action create(n: int): bool = all {
    s.env.get(n).phase == "creating",
    s' = s.with("env", s.env.set(n, s.env.get(n).with("phase", "created")))
  }

  action handoff(n: int, buggy: bool): bool = all {
    registryFree, s.env.get(n).phase == "created",
    // Check stopping under the lock, or publish after the drain snapshot.
    s' = if (not(buggy) and s.status != "serving") drop(n)
         else s.with("env", s.env.set(n, s.env.get(n).with("phase", "active")))
  }

  action score(n: int): bool = all {
    registryFree, active.contains(n), not(busy(n)), canGrade(n),
    val slots = if (s.env.get(n).witness == 0) adjust(s.slots, peer(n), 1) else s.slots
    s' = { ...s, env: s.env.set(n, { phase: "scoring", witness: peer(n) }), slots: slots }
  }

  // Remote verification holds the env lock but can finish without the registry.
  action finishScore(n: int): bool = all {
    busy(n),
    s' = { ...s, env: s.env.set(n, { phase: "scored", witness: 0 }),
           slots: adjust(s.slots, s.env.get(n).witness, -1) }
  }

  action close(n: int, buggy: bool): bool = all {
    registryFree, live.contains(n), not(s.closing.contains(n)),
    s' = { ...s, closing: s.closing.union(Set(n)),
           registryOwner: if (buggy and busy(n)) n else 0 }
  }

  action drain(n: int): bool = all {
    s.closing.contains(n), not(busy(n)), registryFree or s.registryOwner == n,
    s' = drop(n)
  }

  action stepWith(buggy: bool): bool = {
    nondet n = nodes.oneOf()
    // Bias sampling toward successful handoffs before fault or stop events.
    nondet rare = 1.to(8).oneOf()
    any {
      reset(n, buggy, rare >= 5), create(n), handoff(n, buggy),
      all { rare == 1, registryFree, pending.contains(n), s' = drop(n) }, // failed create/setup
      score(n), finishScore(n), close(n, buggy), drain(n),
      all { rare == 2, registryFree, s.status == "serving",
            s' = { ...s, status: "stopping", closing: live } },
      all { registryFree, s.status == "stopping", s.closing == Set(),
            buggy or pending == Set(), s' = s.with("status", "stopped") },
      s' = s // idle, blocked I/O or a retry with no free witness
    }
  }
  action step = stepWith(false)
  action buggyStep = stepWith(true)

  // Each control below adds one faulty action to the fixed step.
  // Stop is complete although a reset is still creating its session.
  action buggyStopStep = any {
    step,
    all { registryFree, s.status == "stopping", s.closing == Set(),
          s' = s.with("status", "stopped") }
  }
  // Cleanup returns the work slot and forgets the witness slot.
  action buggyLeakStep = {
    nondet n = nodes.oneOf()
    any {
      step,
      all { registryFree, s.closing.contains(n), not(busy(n)),
            s' = { ...drop(n), slots: adjust(s.slots, n, -1) } }
    }
  }
  // Reset does not look at the slots that the other environment holds.
  action buggyOverbookStep = {
    nondet n = nodes.oneOf()
    any {
      step,
      all { registryFree, s.status == "serving", s.env.get(n).phase == "idle",
            s' = { ...s, env: s.env.set(n, { phase: "creating", witness: peer(n) }),
                   slots: adjust(adjust(s.slots, n, 1), peer(n), 1) } }
    }
  }
  // Score gives its witness back and grades on the daemon that did the work.
  action buggySelfGradeStep = {
    nondet n = nodes.oneOf()
    any {
      step,
      all { registryFree, active.contains(n), not(busy(n)),
            s' = { ...s, env: s.env.set(n, { phase: "scoring", witness: 0 }),
                   slots: adjust(s.slots, s.env.get(n).witness, -1) } }
    }
  }

  // Require two published owners, not temporary pending contention.
  val inv_no_slot_deadlock = s.status != "serving" or active != nodes or active.exists(n => canGrade(n))
  val inv_no_stranded_session_on_shutdown = s.status == "stopped" implies live == Set()
  val inv_shutdown_drained = s.status == "stopped" implies and {
    pending == Set(), s.closing == Set(), nodes.forall(n => s.slots.get(n) == 0)
  }
  val inv_no_lock_order_inversion = s.closing.forall(n => not(busy(n) and s.registryOwner == n))
  val inv_capacity_bounds = nodes.forall(n => {
    val work = if (s.env.get(n).phase == "idle") 0 else 1
    val witnesses = nodes.filter(m => s.env.get(m).witness == n).size()
    and { 0 <= s.slots.get(n), s.slots.get(n) <= 1, work + witnesses == s.slots.get(n),
          not(busy(n)) or s.env.get(n).witness == peer(n) }
  })

  val scored = live.exists(n => s.env.get(n).phase == "scored")
  val closeDuringScore = s.status == "serving" and s.closing.exists(n => busy(n))
  val stopDuringCreate = s.status == "stopping" and pending != Set()
  val stopped = s.status == "stopped"
}
