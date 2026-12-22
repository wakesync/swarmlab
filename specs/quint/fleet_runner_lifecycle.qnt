// covered_files: src/swarmlab/core/fleet_runner.py, src/swarmlab/cluster/fleet_runner.py, src/swarmlab/harness/live_agent.py, src/swarmlab/cluster/witness_admission.py
// last_checked_digest: ab7603ca4748cd952633e3ba594a8ddde4f65b07c331b40fb09a6edf009ac0c1
// One accepted episode. A deadline and a second signal share the force edge.
module fleet_runner_lifecycle {
  type Fleet = { phase: str, reason: str, grace: bool, overridden: bool, fatal: bool, code: int, work: str,
    usage: int, receipts: int, pipe_open: bool, reader_owner: str, reader_closed: int }
  var s: Fleet
  action init = s' = { phase: "running", reason: "none", grace: false, overridden: false, fatal: false, code: 0,
    work: "idle", usage: 0, receipts: 0, pipe_open: true, reader_owner: "none", reader_closed: 0 }
  val verifying = Set("verifying_sync", "verifying_async").contains(s.work)
  val waiting = s.work == "waiting_admission"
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
    all { verifying, s' = s.with("work", "waiting_admission") },
    all { waiting, s' = s.with("work", "verifying_async") },
    all { waiting, s' = s.with("work", "infrastructure_timeout") },
    all { verifying, s' = { ...s, work: "published", grace: ordinary, receipts: s.receipts + 1 } },
    all { s.phase == "running", s' = s.with("phase", "draining_normal") },
    stop("signal"), stop("budget"), stop("strict_jail_error"),
    all { s.phase == "draining_stop", s' = { ...s, phase: "escalated",
      work: if (pending) "cancelled" else s.work } },
    all { s.phase != "running", not(pending), s' = s.with("phase", "stopped") }
  }
  // Signal context surrounds the runner and may unwind before run even starts.
  action step = any {
    if (s.phase == "stopped") s' = s else advance,
    all { s.pipe_open, s.reader_owner == "none", s' = s.with("reader_owner", "dispatcher") },
    all { s.pipe_open, s.reader_owner == "none", s' = s.with("reader_owner", "cleanup") },
    all { s.pipe_open, s.reader_owner != "none", s' = s },
    all { s.pipe_open, s.reader_owner != "none",
      s' = { ...s, pipe_open: false, reader_closed: s.reader_closed + 1 } }
  }
  val inv_at_most_once_publish = s.receipts <= 1
  val inv_no_publish_after_cancel = not(Set("cancelled", "infrastructure_timeout", "waiting_admission").contains(s.work)) or (s.receipts == 0 and s.usage == 1)
  val inv_strict_jail_precedence = not(s.fatal) or (s.reason == "strict_jail_error" and s.code == 2)
  val inv_no_double_reader_close = s.reader_closed <= 1
  val inv_stopped_clean = s.phase != "stopped" or not(pending)
  val inv_reader_accounted = s.pipe_open or (s.reader_closed >= 1 and s.reader_owner != "none")

  val normalDrain = s.phase == "draining_normal" and s.work == "queued"
  val graceful = s.grace
  val forced = s.phase == "escalated" and s.work == "cancelled"
  val overrideStop = s.overridden
  val startupCleanup = s.phase == "running" and s.reader_owner == "cleanup" and not(s.pipe_open)

  action buggyPublishStep = if (s.work == "published" and s.phase != "stopped")
    s' = s.with("receipts", s.receipts + 1) else step
  action buggyLateStep = if (forced and s.phase != "stopped")
    s' = s.with("receipts", s.receipts + 1) else step
  action buggyMaskStep = if (s.fatal and s.phase == "draining_stop")
    s' = { ...s, phase: "escalated", reason: "signal", code: 0,
      work: if (pending) "cancelled" else s.work } else step
  action buggyCloseStep = if (not(s.pipe_open) and s.reader_owner == "dispatcher")
    s' = { ...s, reader_owner: "cleanup", reader_closed: s.reader_closed + 1 } else step
  action buggyLeakStep = if (s.phase == "draining_normal" and pending)
    s' = s.with("phase", "stopped") else step
}
