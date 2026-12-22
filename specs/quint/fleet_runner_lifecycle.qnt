// covered_files: src/swarmlab/core/fleet_runner.py, src/swarmlab/cluster/fleet_runner.py, src/swarmlab/harness/live_agent.py, src/swarmlab/harness/file_lock.py
// last_checked_digest: 4358e9cdeb3658e3c9841664198ad2be74c3be380c71b2acc0c24fc95be2b870
// One accepted episode. A deadline and a second signal share the force edge.
// Pending batches are staged under an owner lock before waiting on the relay lock:
// cancellation discards them under that lock; timeout or crash leaves them recoverable.
module fleet_runner_lifecycle {
  type Fleet = { phase: str, reason: str, grace: bool, overridden: bool, fatal: bool, code: int, work: str,
    spool: str, usage: int, receipts: int, pipe_open: bool, reader_owner: str, reader_closed: int }
  var s: Fleet
  action init = s' = { phase: "running", reason: "none", grace: false, overridden: false, fatal: false, code: 0,
    work: "idle", spool: "none", usage: 0, receipts: 0, pipe_open: true, reader_owner: "none", reader_closed: 0 }
  val verifying = Set("verifying_sync", "verifying_async").contains(s.work)
  val waiting = s.work == "waiting_relay"
  val pending = verifying or waiting or s.work == "queued"
  val accepting = s.phase == "running" and s.work == "idle"
  val ordinary = Set("signal", "budget").contains(s.reason)
  def reason_after(requested: str): str =
    if (requested == "strict_jail_error" or s.reason == "none") requested else s.reason
  action stop(requested: str): bool = {
    val jail = requested == "strict_jail_error"
    val reason = reason_after(requested)
    s' = { ...s, phase: if (s.phase == "escalated") s.phase else "draining_stop",
      reason: reason, code: if (reason == "strict_jail_error") 2 else 0,
      fatal: s.fatal or jail, overridden: s.overridden or (ordinary and jail) }
  }
  action advance = any {
    all { accepting, s' = { ...s, work: "queued", usage: 1 } },
    all { accepting, s' = { ...s, work: "verifying_sync", usage: 1 } },
    all { s.work == "queued", s' = s.with("work", "verifying_async") },
    all { verifying, s' = { ...s, work: "waiting_relay", spool: "owned" } },
    all { waiting, s' = { ...s, work: "infrastructure_timeout", spool: "recoverable" } },
    all { waiting, s' = { ...s, work: "published", spool: "none", grace: ordinary, receipts: s.receipts + 1 } },
    all { waiting, s' = { ...s, work: "published", spool: "recoverable", grace: ordinary, receipts: s.receipts + 1 } },
    all { s.phase == "running", s' = s.with("phase", "draining_normal") },
    stop("signal"), stop("budget"), stop("strict_jail_error"),
    all { s.phase == "draining_stop", s' = { ...s, phase: "escalated",
      work: if (pending) "cancelled" else s.work,
      spool: if (pending) "none" else s.spool } },
    all { s.phase != "running", not(pending), s' = s.with("phase", "stopped") }
  }
  // Signal context and sibling pending-batch recovery operate independently of runner stop.
  action step = any {
    if (s.phase == "stopped") s' = s else advance,
    all { s.spool == "recoverable", s.work == "infrastructure_timeout",
      s' = { ...s, work: "recovered", spool: "none", receipts: s.receipts + 1 } },
    all { s.spool == "recoverable", s.work == "published",
      s' = s.with("spool", "none") },
    all { s.pipe_open, s.reader_owner == "none", s' = s.with("reader_owner", "dispatcher") },
    all { s.pipe_open, s.reader_owner == "none", s' = s.with("reader_owner", "cleanup") },
    all { s.pipe_open, s.reader_owner != "none", s' = s },
    all { s.pipe_open, s.reader_owner != "none",
      s' = { ...s, pipe_open: false, reader_closed: s.reader_closed + 1 } }
  }
  val inv_at_most_once_publish = s.receipts <= 1
  val inv_no_publish_after_cancel = s.work != "cancelled" or (s.receipts == 0 and s.usage == 1 and s.spool == "none")
  val inv_timeout_preserves_work = s.work != "infrastructure_timeout" or (s.spool == "recoverable" and s.receipts == 0)
  val inv_waiting_owns_spool = s.work != "waiting_relay" or s.spool == "owned"
  val inv_recovered_has_receipt = s.work != "recovered" or (s.receipts == 1 and s.spool == "none")
  val inv_strict_jail_precedence = not(s.fatal) or (s.reason == "strict_jail_error" and s.code == 2)
  val inv_no_double_reader_close = s.reader_closed <= 1
  val inv_stopped_clean = s.phase != "stopped" or not(pending)
  val inv_reader_accounted = s.pipe_open or (s.reader_closed >= 1 and s.reader_owner != "none")

  val normalDrain = s.phase == "draining_normal" and s.work == "queued"
  val graceful = s.grace
  val forced = s.phase == "escalated" and s.work == "cancelled"
  val overrideStop = s.overridden
  val startupCleanup = s.phase == "running" and s.reader_owner == "cleanup" and not(s.pipe_open)
  val timedOutSurvives = s.work == "infrastructure_timeout" and s.spool == "recoverable"
  val recoveredBySibling = s.work == "recovered" and s.receipts == 1 and s.spool == "none"
  val uncleanedPublished = s.work == "published" and s.spool == "recoverable"

  action buggyPublishStep = if (s.work == "published" and s.phase != "stopped")
    s' = s.with("receipts", s.receipts + 1) else step
  action buggyDuplicateRecoverStep = if (s.work == "published" and s.spool == "recoverable")
    s' = { ...s, spool: "none", receipts: s.receipts + 1 } else step
  action buggyLateStep = if (forced and s.phase != "stopped")
    s' = s.with("receipts", s.receipts + 1) else step
  action buggyCancelRecoverStep = if (s.phase == "draining_stop" and s.work == "waiting_relay")
    s' = { ...s, phase: "escalated", work: "cancelled", spool: "recoverable" } else step
  action buggyTimeoutDropStep = if (s.work == "waiting_relay")
    s' = { ...s, work: "infrastructure_timeout", spool: "none" } else step
  action buggyMaskStep = if (s.fatal and s.phase == "draining_stop")
    s' = { ...s, phase: "escalated", reason: "signal", code: 0,
      work: if (pending) "cancelled" else s.work,
      spool: if (pending) "none" else s.spool } else step
  action buggyCloseStep = if (not(s.pipe_open) and s.reader_owner == "dispatcher")
    s' = { ...s, reader_owner: "cleanup", reader_closed: s.reader_closed + 1 } else step
  action buggyLeakStep = if (s.phase == "draining_normal" and pending)
    s' = s.with("phase", "stopped") else step
}
