// covered_files: src/swarmlab/core/fleet_runner.py, src/swarmlab/cluster/fleet_runner.py, src/swarmlab/harness/live_agent.py, src/swarmlab/contracts/ledger_db.py, src/swarmlab/cluster/witness_admission.py
// last_checked_digest: 608f81f60c48df0fa2a4e967bf2a987d3e0a1c80795225c076f52ea0fa152f8f
// Both exhaustion and overrun drain as budget stops. code is the lifecycle
// jail check; after it passes, the CLI reports overrun or unavailable final
// budget state separately (exit 1). The final budget read follows the drain;
// it cannot admit work or change publication evidence. reason identifies
// the drain trigger, not the final report: after the drain, a provider
// overrun supersedes ordinary reasons in that report, never a jail error.
// The best-effort shared status mirror does not affect this lifecycle.
// verifying_sync includes pre-screen work. Inline lane waits, yields and
// salvage rounds stutter there: one accepted episode, still cancellable, no
// publication evidence yet. Waiting episodes, also dispatched async replays, take
// free slots by arrival; with one episode here, that order is not modeled.
// waiting_admission is the wait of --witness-admission-dir: each POST, and there
// also a lane reservation that failed or timed out, which is reported the same way.
// "ended" is an accepted episode that ends by itself without a publication and
// without force: a dropped patch, a worker, model or ledger error, or an ordinary
// stop in the lane wait, or the deadline of a deferred replay there. The number
// stays spent and nothing is held.
// Frontier refreshes before lane release and at accounting are reads after
// publication, not another commit. The lane is not the evidence held here.
// One accepted episode. A deadline and a second signal share the force edge.
// One publish is one transaction: a batch has two parts (attempt, receipts) and
// COMMIT makes both visible. A quorum stop record commits with the receipts and is
// part of them here. What it means for a later draw is in relay_lineage.
// "uncertain" is a COMMIT that landed but reported an error; the publication ID
// lookup resolves it. Busy retries are stutters.
module fleet_runner_lifecycle {
  type Fleet = { phase: str, reason: str, grace: bool, overridden: bool, fatal: bool, code: int, work: str,
    usage: int, held: bool, visible: int, receipts: int, pipe_open: bool, reader_owner: str, reader_closed: int }
  var s: Fleet
  action init = s' = { phase: "running", reason: "none", grace: false, overridden: false, fatal: false, code: 0,
    work: "idle", usage: 0, held: false, visible: 0, receipts: 0, pipe_open: true, reader_owner: "none", reader_closed: 0 }
  val verifying = Set("verifying_sync", "verifying_async").contains(s.work)
  val publishing = Set("committing", "uncertain").contains(s.work)
  val waiting = s.work == "waiting_admission"
  val cancellable = verifying or waiting or Set("queued", "committing").contains(s.work)
  val pending = cancellable or s.work == "uncertain"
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
    all { verifying, s' = s.with("work", "ended") },
    all { verifying, s' = { ...s, work: "committing", held: true } },
    all { s.work == "committing", s' = { ...s, work: "published", held: false, visible: 2,
      grace: ordinary, receipts: s.receipts + 1 } },
    all { s.work == "committing", s' = { ...s, work: "uncertain", visible: 2,
      grace: ordinary, receipts: s.receipts + 1 } },
    all { s.work == "committing", s' = { ...s, work: "infrastructure_error", held: false } },
    all { s.work == "uncertain", s' = { ...s, work: "published", held: false } },
    all { s.phase == "running", s' = s.with("phase", "draining_normal") },
    stop("signal"), stop("budget"), stop("strict_jail_error"),
    all { s.phase == "draining_stop", s' = { ...s, phase: "escalated",
      work: if (cancellable) "cancelled" else s.work, held: s.work == "uncertain" } },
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
  val inv_no_publish_after_cancel = not(Set("cancelled", "infrastructure_timeout", "waiting_admission", "ended").contains(s.work)) or (s.receipts == 0 and s.usage == 1)
  val inv_batch_all_or_nothing = s.visible == (if (s.receipts == 0) 0 else 2)
  val inv_evidence_held_until_settled = s.held == publishing
  val inv_strict_jail_precedence = not(s.fatal) or (s.reason == "strict_jail_error" and s.code == 2)
  val inv_no_double_reader_close = s.reader_closed <= 1
  val inv_stopped_clean = s.phase != "stopped" or not(pending)
  val inv_reader_accounted = s.pipe_open or (s.reader_closed >= 1 and s.reader_owner != "none")

  val normalDrain = s.phase == "draining_normal" and s.work == "queued"
  val graceful = s.grace
  val forced = s.phase == "escalated" and s.work == "cancelled"
  val overrideStop = s.overridden
  val commitUnknown = s.work == "uncertain"
  val stoppedAfterCommit = s.phase == "escalated" and s.work == "uncertain"
  val infraReported = s.work == "infrastructure_error"
  val endedUnpublished = s.work == "ended" and s.phase == "stopped" and s.reason == "signal"
  val startupCleanup = s.phase == "running" and s.reader_owner == "cleanup" and not(s.pipe_open)

  action buggyPublishStep = if (s.work == "published" and s.phase != "stopped")
    s' = s.with("receipts", s.receipts + 1) else step
  action buggyLateStep = if (forced and s.phase != "stopped")
    s' = { ...s, visible: 2, receipts: s.receipts + 1 } else step
  // Retrying an uncertain COMMIT without looking up its publication ID.
  action buggyRetryStep = if (s.work == "uncertain")
    s' = { ...s, work: "published", held: false, receipts: s.receipts + 1 } else step
  // Committing the attempt and the receipts separately.
  action buggySplitStep = if (s.work == "committing" and s.visible == 0)
    s' = s.with("visible", 1) else step
  // Dropping the evidence when COMMIT fails.
  action buggyLostStep = if (s.work == "committing" and s.held)
    s' = s.with("held", false) else step
  action buggyMaskStep = if (s.fatal and s.phase == "draining_stop")
    s' = { ...s, phase: "escalated", reason: "signal", code: 0,
      work: if (cancellable) "cancelled" else s.work, held: s.work == "uncertain" } else step
  action buggyCloseStep = if (not(s.pipe_open) and s.reader_owner == "dispatcher")
    s' = { ...s, reader_owner: "cleanup", reader_closed: s.reader_closed + 1 } else step
  action buggyLeakStep = if (s.phase == "draining_normal" and pending)
    s' = s.with("phase", "stopped") else step
}
