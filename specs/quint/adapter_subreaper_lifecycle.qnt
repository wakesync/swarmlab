// covered_files: src/swarmlab/core/adapter_subreaper.py, src/swarmlab/harness/model_adapter.py, src/swarmlab/harness/_subreaper.py
// last_checked_digest: 38d07884ed27f86167be60587bd6bf3a44fe94a3dc44f0a20d69939d64edae83
// Joint lifecycle of ExternalCommandAdapter and its POSIX subreaper supervisor.
// Models pipe descriptor ownership (parent read, parent write, child write),
// boot-phase cancellation before target launch, separation of parent settlement
// intent from supervisor-observed stop, exit status preservation under normal
// exit, signal death, timeout, cancel, and caller SIGCHLD=SIG_IGN auto-reaping,
// plus descendant draining and leader process-group ownership under competing
// signals (bounded to two descendants).
module adapter_subreaper_lifecycle {
  type State = {
    phase: str,
    p_read_open: bool,
    p_read_closed: int,
    p_write_open: bool,
    p_write_closed: int,
    c_write_created: bool,
    c_write_open: bool,
    c_write_closed: int,
    leader: str,
    descendants: int,
    target_exit: str,
    parent_stop: str,
    supervisor_stop: bool,
    competing_signal: bool,
    record: str,
    drained: bool,
    auto_reaped: bool,
    stale_pgid_signal: bool,
    outcome: str
  }

  var s: State

  pure val empty: State = {
    phase: "init",
    p_read_open: false,
    p_read_closed: 0,
    p_write_open: false,
    p_write_closed: 0,
    c_write_created: false,
    c_write_open: false,
    c_write_closed: 0,
    leader: "none",
    descendants: 0,
    target_exit: "none",
    parent_stop: "none",
    supervisor_stop: false,
    competing_signal: false,
    record: "none",
    drained: false,
    auto_reaped: false,
    stale_pgid_signal: false,
    outcome: "pending"
  }

  action init = s' = empty

  type Event = { op: str, arg: str }

  pure val allEvents: Set[Event] = Set(
    { op: "open_pipe", arg: "" },
    { op: "spawn_supervisor", arg: "" },
    { op: "spawn_supervisor_fail", arg: "" },
    { op: "close_parent_write", arg: "" },
    { op: "settle_spawn_fail", arg: "" },
    { op: "subreaper_fail", arg: "" },
    { op: "cmd_spawn_fail", arg: "" },
    { op: "spawn_target", arg: "" },
    { op: "spawn_descendant", arg: "" },
    { op: "target_exit", arg: "zero" },
    { op: "target_exit", arg: "nonzero" },
    { op: "target_exit", arg: "signaled" },
    { op: "stop", arg: "timeout" },
    { op: "stop", arg: "cancel" },
    { op: "stop", arg: "signal" },
    { op: "supervisor_crash", arg: "" },
    { op: "signal_group", arg: "" },
    { op: "kill_leader", arg: "" },
    { op: "leader_graceful_exit", arg: "" },
    { op: "leader_error", arg: "" },
    { op: "reap_leader", arg: "" },
    { op: "reap_descendant", arg: "" },
    { op: "drain_complete", arg: "" },
    { op: "drain_timeout", arg: "" },
    { op: "settle", arg: "normal" },
    { op: "settle", arg: "auto_reaped" }
  )

  pure def drainRecord(target_exit: str, supervisor_stop: bool, parent_stop: str, bug: str): str =
    if (bug == "stop_mask" and supervisor_stop and target_exit == "zero") "X0"
    else if (
      supervisor_stop
      or (bug == "retroactive_stop" and parent_stop != "none")
    ) (if (target_exit == "zero") "Szero" else if (target_exit == "nonzero") "Snonzero" else "Ssignaled")
    else if (target_exit == "zero") "X0"
    else if (target_exit == "nonzero") "Xnonzero"
    else "Xsignaled"

  pure def settledOutcome(parent_stop: str, record: str, auto: bool, bug: str): str =
    if (bug == "mask_exit" and auto and parent_stop == "none" and record == "Xnonzero") "ok"
    else if (bug == "cleanup_ignore" and parent_stop == "none" and record == "C") "nonzero"
    else if (parent_stop == "timeout") "timeout"
    else if (parent_stop == "cancel") "cancelled"
    else if (record == "R") "subreaper_error"
    else if (record == "E") "spawn_error"
    else if (record == "C") "cleanup_timeout"
    else if (record == "X0") "ok"
    else if (Set("Sboot", "Szero", "Snonzero", "Ssignaled").contains(record)) "stopped"
    else if (record == "Xnonzero") "nonzero"
    else if (record == "Xsignaled") "signaled"
    else "protocol_error"

  pure def outcome(x: State, e: Event, bug: str): { accepted: bool, post: State } = {
    val refused = { accepted: false, post: x }
    val stopAllowed = e.arg == "signal" or not(x.p_write_open)
    val nextParentStop =
      if (x.parent_stop == "none" and Set("timeout", "cancel").contains(e.arg)) e.arg
      else x.parent_stop
    if (e.op == "open_pipe" and x.phase == "init")
      { accepted: true, post: { ...x, phase: "pipe_open", p_read_open: true, p_write_open: true } }
    else if (e.op == "spawn_supervisor" and x.phase == "pipe_open")
      { accepted: true, post: { ...x, phase: "boot", c_write_created: true, c_write_open: true } }
    else if (e.op == "spawn_supervisor_fail" and x.phase == "pipe_open")
      { accepted: true, post: { ...x, phase: "spawn_failed" } }
    else if (
      e.op == "close_parent_write"
      and x.p_write_open
      and Set("spawn_failed", "boot", "running", "draining", "reported").contains(x.phase)
    )
      { accepted: true, post: { ...x, p_write_open: false, p_write_closed: x.p_write_closed + 1 } }
    else if (
      e.op == "close_parent_write"
      and bug == "double_close"
      and x.phase == "settled"
      and x.p_write_closed == 1
    )
      { accepted: true, post: { ...x, p_write_closed: x.p_write_closed + 1 } }
    else if (
      e.op == "settle_spawn_fail"
      and x.phase == "spawn_failed"
      and not(x.p_write_open)
      and x.p_read_open
    )
      if (bug == "pipe_leak")
        { accepted: true, post: { ...x, phase: "settled", outcome: "spawn_error" } }
      else
        {
          accepted: true,
          post: {
            ...x,
            phase: "settled",
            p_read_open: false,
            p_read_closed: x.p_read_closed + 1,
            outcome: "spawn_error"
          }
        }
    else if (e.op == "subreaper_fail" and x.phase == "boot" and x.c_write_open)
      if (bug == "subreaper_spawn")
        { accepted: true, post: { ...x, phase: "running", record: "R", leader: "alive" } }
      else
        {
          accepted: true,
          post: {
            ...x,
            phase: "reported",
            record: "R",
            c_write_open: false,
            c_write_closed: x.c_write_closed + 1
          }
        }
    else if (e.op == "cmd_spawn_fail" and x.phase == "boot" and x.c_write_open)
      {
        accepted: true,
        post: {
          ...x,
          phase: "reported",
          record: "E",
          c_write_open: false,
          c_write_closed: x.c_write_closed + 1
        }
      }
    else if (e.op == "spawn_target" and x.phase == "boot" and x.c_write_open)
      { accepted: true, post: { ...x, phase: "running", leader: "alive" } }
    else if (
      e.op == "spawn_descendant"
      and x.phase == "running"
      and x.leader == "alive"
      and x.descendants < 2
    )
      { accepted: true, post: { ...x, descendants: x.descendants + 1 } }
    else if (
      e.op == "target_exit"
      and Set("zero", "nonzero", "signaled").contains(e.arg)
      and x.phase == "running"
      and x.leader == "alive"
    )
      { accepted: true, post: { ...x, phase: "draining", leader: "zombie", target_exit: e.arg } }
    else if (
      e.op == "stop"
      and Set("timeout", "cancel", "signal").contains(e.arg)
      and x.phase == "boot"
      and x.c_write_open
      and stopAllowed
    )
      if (bug == "boot_cancel_spawn")
        {
          accepted: true,
          post: {
            ...x,
            phase: "running",
            parent_stop: nextParentStop,
            supervisor_stop: true,
            record: "Sboot",
            leader: "alive"
          }
        }
      else
        {
          accepted: true,
          post: {
            ...x,
            phase: "reported",
            parent_stop: nextParentStop,
            supervisor_stop: true,
            record: "Sboot",
            c_write_open: false,
            c_write_closed: x.c_write_closed + 1
          }
        }
    else if (
      e.op == "stop"
      and Set("timeout", "cancel", "signal").contains(e.arg)
      and x.phase == "running"
      and stopAllowed
    )
      {
        accepted: true,
        post: { ...x, phase: "draining", parent_stop: nextParentStop, supervisor_stop: true }
      }
    else if (
      e.op == "stop"
      and Set("timeout", "cancel", "signal").contains(e.arg)
      and x.phase == "draining"
      and not(x.competing_signal)
      and stopAllowed
    )
      {
        accepted: true,
        post: { ...x, parent_stop: nextParentStop, competing_signal: true }
      }
    else if (
      e.op == "stop"
      and Set("timeout", "cancel").contains(e.arg)
      and x.phase == "reported"
      and x.parent_stop == "none"
      and not(x.p_write_open)
    )
      { accepted: true, post: { ...x, parent_stop: e.arg } }
    else if (
      e.op == "supervisor_crash"
      and Set("boot", "running").contains(x.phase)
      and x.c_write_open
    )
      {
        accepted: true,
        post: {
          ...x,
          phase: "reported",
          record: "none",
          c_write_open: false,
          c_write_closed: x.c_write_closed + 1,
          drained: false
        }
      }
    else if (e.op == "kill_leader" and x.phase == "draining" and x.leader == "alive") {
      val nextExit = if (x.target_exit == "none") "signaled" else x.target_exit
      { accepted: true, post: { ...x, leader: "zombie", target_exit: nextExit } }
    }
    else if (
      Set("leader_graceful_exit", "leader_error").contains(e.op)
      and x.phase == "draining"
      and x.leader == "alive"
      and x.supervisor_stop
    )
      { accepted: true, post: { ...x, leader: "zombie", target_exit: if (e.op == "leader_error") "nonzero" else "zero" } }
    else if (e.op == "reap_leader" and x.phase == "draining" and x.leader == "zombie")
      { accepted: true, post: { ...x, leader: "reaped" } }
    else if (e.op == "reap_descendant" and x.phase == "draining" and x.descendants > 0)
      {accepted: true, post: {...x, descendants: x.descendants - 1}}
    else if (e.op == "signal_group" and x.phase == "draining" and
      (x.leader != "reaped" or bug == "stale_pgid"))
      {accepted: true, post: {...x, stale_pgid_signal: x.leader == "reaped"}}
    else if (
      e.op == "drain_complete"
      and x.phase == "draining"
      and x.c_write_open
      and x.leader == "reaped"
      and (x.descendants == 0 or bug == "early_drain")
    )
      {
        accepted: true,
        post: {
          ...x,
          phase: "reported",
          record: drainRecord(x.target_exit, x.supervisor_stop, x.parent_stop, bug),
          c_write_open: false,
          c_write_closed: x.c_write_closed + 1
        }
      }
    else if (
      e.op == "drain_timeout"
      and x.phase == "draining"
      and x.c_write_open
      and (x.leader != "reaped" or x.descendants > 0)
    )
      {
        accepted: true,
        post: {
          ...x,
          phase: "reported",
          drained: false,
          record: "C",
          c_write_open: false,
          c_write_closed: x.c_write_closed + 1
        }
      }
    else if (
      e.op == "settle"
      and Set("normal", "auto_reaped").contains(e.arg)
      and x.phase == "reported"
      and not(x.p_write_open)
      and not(x.c_write_open)
      and x.p_read_open
    ) {
      val auto = e.arg == "auto_reaped"
      {
        accepted: true,
        post: {
          ...x,
          phase: "settled",
          p_read_open: false,
          p_read_closed: x.p_read_closed + 1,
          drained: Set("X0", "Xnonzero", "Xsignaled", "Szero", "Snonzero", "Ssignaled").contains(x.record),
          auto_reaped: auto,
          outcome: settledOutcome(x.parent_stop, x.record, auto, bug)
        }
      }
    }
    else refused
  }

  pure def relation(x: State, bug: str): Set[{ event: Event, result: { accepted: bool, post: State } }] =
    allEvents.map(e => { event: e, result: outcome(x, e, bug) })

  action protocol(bug: str): bool = {
    if (s.phase == "settled" and bug != "double_close") {
      s' = s
    } else {
      val choices = relation(s, bug).filter(edge => edge.result.accepted)
      if (choices.size() == 0) {
        s' = s
      } else {
        nondet edge = choices.oneOf()
        s' = edge.result.post
      }
    }
  }

  action step = protocol("none")

  val inv_no_double_close =
    s.p_read_closed <= 1 and s.p_write_closed <= 1 and s.c_write_closed <= 1

  val inv_pipes_closed_on_settle =
    s.phase != "settled" or (
      not(s.p_read_open)
      and not(s.p_write_open)
      and not(s.c_write_open)
      and s.p_read_closed >= 1
      and s.p_write_closed >= 1
      and (not(s.c_write_created) or s.c_write_closed >= 1)
    )

  val inv_exit_status_preserved =
    (not(s.drained) or s.record == drainRecord(s.target_exit, s.supervisor_stop, "none", "none"))
    and (s.outcome != "ok" or (s.target_exit == "zero" and s.parent_stop == "none" and not(s.supervisor_stop) and s.record == "X0"))
    and (not(s.phase == "settled" and s.drained and s.parent_stop == "none" and not(s.supervisor_stop) and s.target_exit == "nonzero") or s.outcome == "nonzero")
    and (not(s.phase == "settled" and s.drained and s.parent_stop == "none" and not(s.supervisor_stop) and s.target_exit == "signaled") or s.outcome == "signaled")
    and (not(s.phase == "settled" and s.drained and s.parent_stop == "none" and s.supervisor_stop) or s.outcome == "stopped")

  val inv_drained_requires_empty_tree =
    not(s.drained) or (s.phase == "settled" and s.leader == "reaped" and s.descendants == 0
      and not(s.c_write_open or s.p_read_open or s.p_write_open))

  val inv_no_stale_pgid_signal = not(s.stale_pgid_signal)

  val inv_cleanup_timeout_fails_closed =
    s.record != "C" or (
      not(s.drained)
      and (s.phase != "settled" or Set("cleanup_timeout", "timeout", "cancelled").contains(s.outcome))
    )

  val inv_subreaper_gates_spawn =
    s.record != "R" or (s.leader == "none" and s.descendants == 0 and s.target_exit == "none")

  val inv_boot_cancel_prevents_spawn =
    s.record != "Sboot" or (
      s.supervisor_stop
      and s.leader == "none"
      and s.descendants == 0
      and s.target_exit == "none"
      and not(s.drained)
      and (s.phase != "settled" or Set("stopped", "timeout", "cancelled").contains(s.outcome))
    )

  val normalOk = s.phase == "settled" and s.outcome == "ok" and s.drained
  val spawnFailedClean = s.phase == "settled" and s.outcome == "spawn_error" and not(s.c_write_created)
  val autoReapedNonzero = s.phase == "settled" and s.auto_reaped and s.outcome == "nonzero" and s.record == "Xnonzero"
  val autoReapedSignaled = s.phase == "settled" and s.auto_reaped and s.outcome == "signaled" and s.record == "Xsignaled"
  val autoReapedCrash = s.phase == "settled" and s.auto_reaped and s.outcome == "protocol_error" and s.record == "none"
  val competingSignalDrained = s.phase == "settled" and s.competing_signal and s.drained
  val twoDescendantsCompeting = s.phase == "draining" and s.descendants == 2 and s.competing_signal
  val cleanupTimedOut = s.phase == "settled" and s.outcome == "cleanup_timeout" and s.record == "C"
  val subreaperDenied = s.phase == "settled" and s.outcome == "subreaper_error" and s.record == "R"
  val timeoutStopped = s.phase == "settled" and s.outcome == "timeout" and s.parent_stop == "timeout"
  val cancelStopped = s.phase == "settled" and s.outcome == "cancelled" and s.parent_stop == "cancel"
  val timeoutDuringNormalDrain =
    s.phase == "settled" and s.parent_stop == "timeout" and not(s.supervisor_stop) and s.record == "Xnonzero" and s.outcome == "timeout" and s.drained
  val bootCancelled =
    s.phase == "settled" and s.record == "Sboot" and s.supervisor_stop and s.leader == "none" and Set("stopped", "timeout", "cancelled").contains(s.outcome)

  action buggyDoubleCloseStep = protocol("double_close")
  action buggyPipeLeakStep = protocol("pipe_leak")
  action buggyMaskExitStep = protocol("mask_exit")
  action buggyStopMaskStep = protocol("stop_mask")
  action buggyLateStopRecordStep = protocol("retroactive_stop")
  action buggyEarlyDrainStep = protocol("early_drain")
  action buggyStalePgidStep = protocol("stale_pgid")
  action buggyCleanupIgnoreStep = protocol("cleanup_ignore")
  action buggySubreaperSpawnStep = protocol("subreaper_spawn")
  action buggyBootCancelSpawnStep = protocol("boot_cancel_spawn")
}
