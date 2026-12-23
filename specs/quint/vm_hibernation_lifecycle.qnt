// covered_files: [src/swarmlab/core/hibernation.py]
// last_checked_digest: f629f9072bcc47b44ac4c955e40e03995eda7b16313a710fe762366bcd1c9998
// Two tenants, two attempts (a1 interactive tenant 1, a2 witness tenant 2),
// one active physical token, two sleep tokens, shared immutable base dependency.
module vm_hibernation_lifecycle {
  pure val ACTIVE_CAP = 1
  pure val SLEEP_CAP = 2

  type Attempt = {
    tenant: int,
    witness: bool,
    phase: str,
    epoch: int,
    runnable: int,
    active_held: bool,
    sleep_held: int,
    pin_base: bool,
    paused: bool,
    demoting: bool,
    wake_pending: bool,
    delete_pending: bool,
    hint_ended: bool,
    mem_epoch: int,
    disk_epoch: int,
    restored_mem_epoch: int,
    restored_disk_epoch: int,
    unsafe_debt: bool,
    terminal_ever: bool
  }

  type State = {
    a1: Attempt,
    a2: Attempt,
    active_free: int,
    sleep_free: int,
    unsafe_debt_count: int,
    base_exists: bool,
    base_refs: int,
    disk_full: bool,
    stale_thaw_seen: bool,
    event: str
  }

  pure def mkAttempt(t: int, w: bool): Attempt = {
    tenant: t,
    witness: w,
    phase: "COLD",
    epoch: 0,
    runnable: 0,
    active_held: false,
    sleep_held: 0,
    pin_base: false,
    paused: false,
    demoting: false,
    wake_pending: false,
    delete_pending: false,
    hint_ended: false,
    mem_epoch: 0,
    disk_epoch: 0,
    restored_mem_epoch: 0,
    restored_disk_epoch: 0,
    unsafe_debt: false,
    terminal_ever: false
  }

  var s: State

  action init = s' = {
    a1: mkAttempt(1, false),
    a2: mkAttempt(2, true),
    active_free: ACTIVE_CAP,
    sleep_free: SLEEP_CAP,
    unsafe_debt_count: 0,
    base_exists: true,
    base_refs: 0,
    disk_full: false,
    stale_thaw_seen: false,
    event: "init"
  }

  pure def isTerminal(p: str): bool = Set("REAPED", "QUARANTINED").contains(p)
  pure def isHibernated(p: str): bool = Set("HIBERNATED_RAM", "HIBERNATED_NVME").contains(p)
  pure def isSleepPipeline(p: str): bool =
    Set("HIBERNATING", "HIBERNATED_RAM", "HIBERNATED_NVME", "THAWING").contains(p)

  pure def getA(z: State, id: int): Attempt = if (id == 1) z.a1 else z.a2
  pure def putA(z: State, id: int, a: Attempt): State =
    if (id == 1) { ...z, a1: a } else { ...z, a2: a }

  pure def quarantineOne(z: State, id: int, cgroupEmpty: bool, ev: str): State = {
    val a = getA(z, id)
    val freedActive = if (a.active_held and cgroupEmpty) 1 else 0
    val addedDebt = if (a.active_held and not(cgroupEmpty)) 1 else 0
    val freedSleep = a.sleep_held
    val freedPin = if (a.pin_base) 1 else 0
    val nextA = {
      ...a,
      phase: "QUARANTINED",
      epoch: a.epoch + 1,
      runnable: 0,
      active_held: false,
      sleep_held: 0,
      pin_base: false,
      paused: false,
      demoting: false,
      wake_pending: false,
      delete_pending: false,
      mem_epoch: 0,
      disk_epoch: 0,
      unsafe_debt: a.unsafe_debt or addedDebt == 1,
      terminal_ever: true
    }
    putA({
      ...z,
      active_free: z.active_free + freedActive,
      sleep_free: z.sleep_free + freedSleep,
      unsafe_debt_count: z.unsafe_debt_count + addedDebt,
      base_refs: z.base_refs - freedPin,
      event: ev
    }, id, nextA)
  }

  pure def reapOne(z: State, id: int, ev: str, bug: str): State = {
    val a = getA(z, id)
    val freedActive = if (a.active_held) (if (bug == "double_release") 2 else 1) else 0
    val freedSleep = a.sleep_held
    val freedPin = if (a.pin_base) 1 else 0
    val nextA = {
      ...a,
      phase: "REAPED",
      epoch: a.epoch + 1,
      runnable: 0,
      active_held: false,
      sleep_held: 0,
      pin_base: false,
      paused: false,
      demoting: false,
      wake_pending: false,
      delete_pending: false,
      mem_epoch: 0,
      disk_epoch: 0,
      terminal_ever: true
    }
    putA({
      ...z,
      active_free: z.active_free + freedActive,
      sleep_free: z.sleep_free + freedSleep,
      base_refs: z.base_refs - freedPin,
      event: ev
    }, id, nextA)
  }

  action progressStep(id: int, bug: str): bool = {
    val a = getA(s, id)
    val nextEpoch = a.epoch + 1
    any {
      // COLD -> WARM_READY (reserve active physical token)
      all {
        a.phase == "COLD",
        s.active_free >= 1,
        s' = putA({
          ...s,
          active_free: s.active_free - 1,
          event: "warm_ready"
        }, id, {
          ...a,
          phase: "WARM_READY",
          epoch: nextEpoch,
          runnable: 1,
          active_held: true
        })
      },

      // WARM_READY -> ACTIVE_EXEC
      all {
        a.phase == "WARM_READY",
        not(a.delete_pending),
        s' = putA({ ...s, event: "active_exec" }, id, {
          ...a,
          phase: "ACTIVE_EXEC",
          epoch: nextEpoch,
          hint_ended: false
        })
      },

      // Next turn clears prior turn's hint_ended seal on ACTIVE_EXEC
      all {
        a.phase == "ACTIVE_EXEC",
        not(a.witness),
        a.hint_ended,
        not(a.delete_pending),
        s' = putA({ ...s, event: "next_turn" }, id, {
          ...a,
          hint_ended: false
        })
      },

      // ACTIVE_EXEC -> THINK_IDLE (interactive only)
      all {
        a.phase == "ACTIVE_EXEC",
        not(a.witness),
        not(a.hint_ended),
        not(a.delete_pending),
        s' = putA({ ...s, event: "think_start" }, id, {
          ...a,
          phase: "THINK_IDLE",
          epoch: nextEpoch
        })
      },

      // Witness completes verification cleanly -> REAPED (releases active token for interactive wake)
      all {
        a.phase == "ACTIVE_EXEC",
        a.witness,
        s' = reapOne(s, id, "witness_reap_clean", bug)
      },

      // THINK_IDLE -> ACTIVE_EXEC (direct wake / think end)
      all {
        a.phase == "THINK_IDLE",
        not(a.delete_pending),
        s' = putA({ ...s, event: "wake_from_idle" }, id, {
          ...a,
          phase: "ACTIVE_EXEC",
          epoch: nextEpoch,
          hint_ended: true
        })
      },

      // THINK_IDLE -> HIBERNATING (reserve sleep token & pin base before pause)
      all {
        a.phase == "THINK_IDLE",
        not(a.witness),
        not(a.delete_pending),
        s.sleep_free >= 1,
        s.base_exists,
        s' = putA({
          ...s,
          sleep_free: s.sleep_free - 1,
          base_refs: s.base_refs + 1,
          event: "begin_hibernation"
        }, id, {
          ...a,
          phase: "HIBERNATING",
          epoch: nextEpoch,
          sleep_held: a.sleep_held + 1,
          pin_base: true,
          paused: false,
          wake_pending: false
        })
      },

      // HIBERNATING mark paused (crosses pre-pause boundary)
      all {
        a.phase == "HIBERNATING",
        not(a.paused),
        s' = putA({ ...s, event: "hibernation_paused" }, id, {
          ...a,
          epoch: nextEpoch,
          paused: true,
          runnable: 0
        })
      },

      // Wake during post-pause HIBERNATING coalesces behind commit
      all {
        a.phase == "HIBERNATING",
        a.paused,
        not(a.wake_pending),
        not(a.delete_pending),
        s' = putA({ ...s, event: "wake_coalesced" }, id, {
          ...a,
          wake_pending: true
        })
      },

      // Commit hibernation cleanly (cgroup verified empty -> release active token once)
      all {
        a.phase == "HIBERNATING",
        a.paused,
        s' = putA({
          ...s,
          active_free: s.active_free + (if (bug == "double_release") 2 else 1),
          event: "commit_hibernation_ram"
        }, id, {
          ...a,
          phase: "HIBERNATED_RAM",
          epoch: nextEpoch,
          runnable: 0,
          active_held: false,
          paused: false,
          mem_epoch: nextEpoch,
          disk_epoch: if (bug == "epoch_mismatch") a.epoch else nextEpoch
        })
      },

      // Begin demote HIBERNATED_RAM -> HIBERNATED_NVME (reserve 2nd sleep token)
      all {
        a.phase == "HIBERNATED_RAM",
        not(a.demoting),
        not(a.delete_pending),
        s.sleep_free >= 1,
        s' = putA({
          ...s,
          sleep_free: s.sleep_free - 1,
          event: "begin_demote"
        }, id, {
          ...a,
          epoch: nextEpoch,
          demoting: true,
          sleep_held: a.sleep_held + 1
        })
      },

      // Complete demote when disk not full (atomic swap + drop old sleep token)
      all {
        a.phase == "HIBERNATED_RAM",
        a.demoting,
        not(s.disk_full),
        s' = putA({
          ...s,
          sleep_free: s.sleep_free + 1,
          event: "complete_demote_nvme"
        }, id, {
          ...a,
          phase: "HIBERNATED_NVME",
          epoch: nextEpoch,
          demoting: false,
          sleep_held: a.sleep_held - 1
        })
      },

      // ENOSPC on demote: fail closed, release scratch sleep token, remain HIBERNATED_RAM
      all {
        a.phase == "HIBERNATED_RAM",
        a.demoting,
        s.disk_full,
        s' = putA({
          ...s,
          sleep_free: s.sleep_free + 1,
          event: "enospc_demote_abort"
        }, id, {
          ...a,
          epoch: nextEpoch,
          demoting: false,
          sleep_held: a.sleep_held - 1
        })
      },

      // Begin thaw HIBERNATED_* -> THAWING (CAS epoch match, acquire active token first)
      all {
        isHibernated(a.phase),
        not(a.demoting),
        not(a.delete_pending),
        s.active_free >= 1,
        a.pin_base,
        s.base_exists,
        s' = putA({
          ...s,
          active_free: s.active_free - 1,
          event: "begin_thaw"
        }, id, {
          ...a,
          phase: "THAWING",
          epoch: nextEpoch,
          active_held: true,
          runnable: 0
        })
      },

      // Commit thaw THAWING -> ACTIVE_EXEC (matched disk+mem epoch, release sleep token & pin)
      all {
        a.phase == "THAWING",
        s' = putA({
          ...s,
          sleep_free: s.sleep_free + a.sleep_held,
          base_refs: s.base_refs - (if (a.pin_base) 1 else 0),
          event: "commit_thaw"
        }, id, {
          ...a,
          phase: "ACTIVE_EXEC",
          epoch: nextEpoch,
          runnable: 1,
          sleep_held: 0,
          pin_base: false,
          wake_pending: false,
          restored_mem_epoch: a.mem_epoch,
          restored_disk_epoch: a.disk_epoch,
          mem_epoch: 0,
          disk_epoch: 0
        })
      },

      // Complete deferred DELETE / expiry once transaction owner finishes
      all {
        a.delete_pending,
        not(isTerminal(a.phase)),
        not(a.phase == "HIBERNATING" and a.paused),
        a.phase != "THAWING",
        not(a.demoting),
        s' = reapOne(s, id, "reap_after_delete_race", bug)
      }
    }
  }

  action faultAndRaceStep(id: int, bug: str): bool = {
    val a = getA(s, id)
    val nextEpoch = a.epoch + 1
    any {
      // Reordered / duplicate think-end on ACTIVE_EXEC seals turn so delayed start is ignored
      all {
        a.phase == "ACTIVE_EXEC",
        not(a.witness),
        not(a.hint_ended),
        s' = putA({ ...s, event: "think_end_noop" }, id, { ...a, hint_ended: true })
      },

      // HIBERNATING pre-pause cancel on wake -> ACTIVE_EXEC
      all {
        a.phase == "HIBERNATING",
        not(a.paused),
        not(a.delete_pending),
        s' = putA({
          ...s,
          sleep_free: s.sleep_free + a.sleep_held,
          base_refs: s.base_refs - (if (a.pin_base) 1 else 0),
          event: "wake_cancel_prepause"
        }, id, {
          ...a,
          phase: "ACTIVE_EXEC",
          epoch: nextEpoch,
          runnable: 1,
          sleep_held: 0,
          pin_base: false,
          wake_pending: false
        })
      },

      // Safe pre-commit failure resumes original VM and drops sleep reservation
      all {
        a.phase == "HIBERNATING",
        s' = putA({
          ...s,
          sleep_free: s.sleep_free + a.sleep_held,
          base_refs: s.base_refs - (if (a.pin_base) 1 else 0),
          event: "precommit_safe_resume"
        }, id, {
          ...a,
          phase: "ACTIVE_EXEC",
          epoch: nextEpoch,
          runnable: 1,
          sleep_held: 0,
          pin_base: false,
          paused: false,
          wake_pending: false
        })
      },

      // Crash at commit edge / surviving cgroup -> QUARANTINED with unsafe debt
      all {
        a.phase == "HIBERNATING",
        a.paused,
        s' = quarantineOne(s, id, false, "quarantine_commit_edge")
      },

      // Stale-epoch thaw request rejected cleanly
      all {
        isHibernated(a.phase),
        a.epoch > 0,
        s' = { ...s, event: "stale_thaw_rejected" }
      },

      // Pre-resume retryable thaw failure -> back to HIBERNATED_RAM, release active token
      all {
        a.phase == "THAWING",
        s' = putA({
          ...s,
          active_free: s.active_free + 1,
          event: "thaw_retry_pre_resume"
        }, id, {
          ...a,
          phase: "HIBERNATED_RAM",
          epoch: nextEpoch,
          active_held: false,
          runnable: 0
        })
      },

      // Corrupt parent / ambiguous post-resume thaw failure -> QUARANTINED with unsafe debt
      all {
        a.phase == "THAWING",
        s' = quarantineOne(s, id, false, "quarantine_thaw_corrupt")
      },

      // DELETE / expiry racing with in-flight transaction owner (HIBERNATING paused, THAWING, demoting)
      all {
        (a.phase == "HIBERNATING" and a.paused) or a.phase == "THAWING" or a.demoting,
        not(a.delete_pending),
        s' = putA({ ...s, event: "delete_deferred" }, id, {
          ...a,
          delete_pending: true,
          wake_pending: false
        })
      },

      // DELETE / expiry clean reap on non-in-flight non-terminal state
      all {
        not(isTerminal(a.phase)),
        a.phase != "COLD",
        not(a.phase == "HIBERNATING" and a.paused),
        a.phase != "THAWING",
        not(a.demoting),
        s' = reapOne(s, id, if (a.delete_pending) "reap_after_delete_race" else "reap_clean", bug)
      },

      // Dirty teardown on resident attempt -> QUARANTINED with unsafe cgroup debt
      all {
        a.active_held,
        Set("WARM_READY", "ACTIVE_EXEC", "THINK_IDLE").contains(a.phase),
        s' = quarantineOne(s, id, false, "quarantine_dirty_teardown")
      },

      // Host cgroup sweep clears unsafe debt while preserving QUARANTINED terminal state
      all {
        a.phase == "QUARANTINED",
        a.unsafe_debt,
        s' = putA({
          ...s,
          active_free: s.active_free + 1,
          unsafe_debt_count: s.unsafe_debt_count - 1,
          event: "quarantine_swept"
        }, id, {
          ...a,
          unsafe_debt: false
        })
      },

      // Bug injection: dual runnable owner (violates ONLY inv_unique_runnable_owner)
      all {
        bug == "dual_owner",
        a.phase == "ACTIVE_EXEC",
        s' = putA({ ...s, event: "bug_dual_owner" }, id, { ...a, runnable: 2 })
      },

      // Bug injection: accept stale thaw (violates ONLY inv_no_stale_thaw)
      all {
        bug == "stale_thaw",
        isHibernated(a.phase),
        s' = { ...s, stale_thaw_seen: true, event: "bug_stale_thaw" }
      },

      // Bug injection: revive terminal REAPED attempt (violates ONLY inv_terminal_monotonic)
      all {
        bug == "revive_terminal",
        a.phase == "REAPED",
        s.active_free >= 1,
        s' = putA({
          ...s,
          active_free: s.active_free - 1,
          event: "bug_revive_terminal"
        }, id, {
          ...a,
          phase: "WARM_READY",
          epoch: nextEpoch,
          runnable: 1,
          active_held: true
        })
      },

      // Bug injection: witness enters HIBERNATING (violates ONLY inv_no_witness_sleep)
      all {
        bug == "witness_sleep",
        a.witness,
        a.phase == "ACTIVE_EXEC",
        s.sleep_free >= 1,
        s.base_exists,
        s' = putA({
          ...s,
          sleep_free: s.sleep_free - 1,
          base_refs: s.base_refs + 1,
          event: "bug_witness_sleep"
        }, id, {
          ...a,
          phase: "HIBERNATING",
          epoch: nextEpoch,
          sleep_held: a.sleep_held + 1,
          pin_base: true,
          paused: false
        })
      }
    }
  }

  action hostEnvStep(bug: str): bool = any {
    // Toggle ENOSPC disk_full fault state
    s' = { ...s, disk_full: not(s.disk_full), event: "toggle_disk_full" },
    // Evict unpinned immutable base (or buggy unpin while pinned)
    all {
      s.base_exists,
      s.base_refs == 0 or bug == "unpin_base",
      s' = { ...s, base_exists: false, event: "evict_base" }
    },
    // Re-stage immutable base
    all {
      not(s.base_exists),
      s' = { ...s, base_exists: true, event: "restage_base" }
    }
  }

  action protocol(bug: str): bool = any {
    progressStep(1, bug),
    progressStep(2, bug),
    faultAndRaceStep(1, bug),
    faultAndRaceStep(2, bug),
    hostEnvStep(bug),
    all { isTerminal(s.a1.phase), isTerminal(s.a2.phase), s' = s }
  }

  action step = protocol("fixed")

  // --- Safety Invariants (7) ---
  val attempts = Set(s.a1, s.a2)
  val activeHeldCount = (if (s.a1.active_held) 1 else 0) + (if (s.a2.active_held) 1 else 0)
  val sleepHeldCount = s.a1.sleep_held + s.a2.sleep_held
  val pinCount = (if (s.a1.pin_base) 1 else 0) + (if (s.a2.pin_base) 1 else 0)
  val debtFlags = (if (s.a1.unsafe_debt) 1 else 0) + (if (s.a2.unsafe_debt) 1 else 0)

  val inv_unique_runnable_owner =
    attempts.forall(a => a.runnable >= 0 and a.runnable <= 1 and (a.runnable == 1 implies a.active_held))
    and (s.a1.runnable + s.a2.runnable <= ACTIVE_CAP)

  val inv_no_stale_thaw = not(s.stale_thaw_seen)

  val inv_bounded_tokens_and_debt =
    s.active_free >= 0 and s.active_free <= ACTIVE_CAP
    and s.sleep_free >= 0 and s.sleep_free <= SLEEP_CAP
    and s.active_free + activeHeldCount + s.unsafe_debt_count == ACTIVE_CAP
    and s.sleep_free + sleepHeldCount == SLEEP_CAP
    and s.unsafe_debt_count == debtFlags
    and attempts.forall(a => a.unsafe_debt implies (a.phase == "QUARANTINED" and not(a.active_held)))

  val inv_no_unpinned_dependency =
    s.base_refs == pinCount
    and (pinCount > 0 implies s.base_exists)
    and attempts.forall(a => isSleepPipeline(a.phase) implies (a.pin_base and s.base_exists))

  val inv_matched_disk_mem_epoch =
    attempts.forall(a =>
      ((isHibernated(a.phase) or a.phase == "THAWING")
        implies (a.mem_epoch > 0 and a.mem_epoch == a.disk_epoch))
      and ((a.restored_mem_epoch > 0 or a.restored_disk_epoch > 0)
        implies (a.restored_mem_epoch == a.restored_disk_epoch))
    )

  val inv_terminal_monotonic =
    attempts.forall(a =>
      (a.terminal_ever implies isTerminal(a.phase))
      and (isTerminal(a.phase) implies a.terminal_ever)
    )

  val inv_no_witness_sleep =
    attempts.forall(a =>
      a.witness implies (not(isSleepPipeline(a.phase)) and a.phase != "THINK_IDLE" and a.sleep_held == 0)
    )

  // --- Non-vacuity Witnesses ---
  val hibernatedRam = s.a1.phase == "HIBERNATED_RAM"
  val demotedNvme = s.a1.phase == "HIBERNATED_NVME"
  val thawedActive = s.a1.phase == "ACTIVE_EXEC" and s.a1.restored_mem_epoch > 0
  val wakeCoalesced = s.a1.phase == "HIBERNATING" and s.a1.wake_pending
  val enospcHandled = s.event == "enospc_demote_abort" and s.a1.phase == "HIBERNATED_RAM"
  val quarantinedDebt = s.unsafe_debt_count > 0 and attempts.exists(a => a.phase == "QUARANTINED" and a.unsafe_debt)
  val witnessRanWhileSleeping = s.a2.phase == "ACTIVE_EXEC" and isHibernated(s.a1.phase)
  val deleteRaced = s.event == "reap_after_delete_race" and s.a1.phase == "REAPED"

  // --- Negative-control Bug-Injection Steps ---
  action buggyDualOwnerStep = protocol("dual_owner")
  action buggyStaleThawStep = protocol("stale_thaw")
  action buggyDoubleReleaseStep = protocol("double_release")
  action buggyUnpinBaseStep = protocol("unpin_base")
  action buggyEpochMismatchStep = protocol("epoch_mismatch")
  action buggyReviveTerminalStep = protocol("revive_terminal")
  action buggyWitnessSleepStep = protocol("witness_sleep")
}
