// covered_files: [src/swarmlab/core/hibernation.py, src/swarmlab/cluster/hibernation.py, src/swarmlab/cluster/worker_daemon.py, tests/test_hibernation_runtime.py]
// last_checked_digest: d6ffc72c57fea5f640366057884797f0c7087d53549dcd4056483a4dc8025260
// Two tenants, two attempts (a1 interactive tenant 1, a2 witness tenant 2),
// one active physical token, two sleep tokens, shared immutable base dependency.
module vm_hibernation_lifecycle {
  pure val ACTIVE_CAP = 1
  pure val SLEEP_CAP = 2
  // A third contender may reserve COLD, but not stage, while the two
  // detailed attempts exercise the physical and sleep ledgers.
  pure val LOGICAL_CAP = 2

  type Attempt = {
    tenant: int,
    witness: bool,
    phase: str,
    epoch: int,
    runnable: int,
    in_flight_ops: int,
    active_held: bool,
    sleep_held: int,
    tier: str,
    pin_base: bool,
    paused: bool,
    demoting: bool,
    wake_pending: bool,
    delete_pending: bool,
    expired: bool,
    hint_ended: bool,
    incarnation: int,
    gen_floor: int,
    prior_epoch: int,
    prior_gen: int,
    reserved_gen: int,
    aborted_gen: int,
    latest_generation: int,
    pending_gen: int,
    thaw_target_gen: int,
    last_thaw_req_epoch: int,
    last_thaw_actual_epoch: int,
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
    next_incarnation: int,
    epoch_floor: int,
    gen_floor: int,
    disk_full: bool,
    contender: bool,
    event: str
  }

  pure def maxInt(x: int, y: int): int = if (x > y) x else y

  // prior_epoch / prior_gen are ghosts: the highest values the previous
  // incarnation of this attempt id ever used, recorded independently of the floors.
  // aborted_gen is a ghost: the highest generation whose capture this incarnation
  // abandoned while staying alive, recorded independently of reserved_gen.
  pure def mkAttempt(t: int, w: bool, inc: int): Attempt = {
    tenant: t,
    witness: w,
    phase: "COLD",
    epoch: 0,
    runnable: 0,
    in_flight_ops: 0,
    active_held: false,
    sleep_held: 0,
    tier: "NONE",
    pin_base: false,
    paused: false,
    demoting: false,
    wake_pending: false,
    delete_pending: false,
    expired: false,
    hint_ended: false,
    incarnation: inc,
    gen_floor: 0,
    prior_epoch: -1,
    prior_gen: 0,
    reserved_gen: 0,
    aborted_gen: 0,
    latest_generation: 0,
    pending_gen: 0,
    thaw_target_gen: 0,
    last_thaw_req_epoch: 0,
    last_thaw_actual_epoch: 0,
    mem_epoch: 0,
    disk_epoch: 0,
    restored_mem_epoch: 0,
    restored_disk_epoch: 0,
    unsafe_debt: false,
    terminal_ever: false
  }

  var s: State

  action init = s' = {
    a1: mkAttempt(1, false, 1),
    a2: mkAttempt(2, true, 2),
    active_free: ACTIVE_CAP,
    sleep_free: SLEEP_CAP,
    unsafe_debt_count: 0,
    base_exists: true,
    base_refs: 0,
    next_incarnation: 3,
    epoch_floor: 0,
    gen_floor: 0,
    disk_full: false,
    contender: false,
    event: "init"
  }

  pure def isTerminal(p: str): bool = Set("REAPED", "QUARANTINED").contains(p)
  pure def charged(a: Attempt): int = if (isTerminal(a.phase) and not(a.unsafe_debt)) 0 else 1
  val logicalUsed = charged(s.a1) + charged(s.a2) + (if (s.contender) 1 else 0)
  pure def isHibernated(p: str): bool = Set("HIBERNATED_RAM", "HIBERNATED_NVME").contains(p)
  pure def isSleepPipeline(p: str): bool =
    Set("HIBERNATING", "HIBERNATED_RAM", "HIBERNATED_NVME", "THAWING").contains(p)
  pure def isResident(p: str): bool =
    Set("WARM_READY", "ACTIVE_EXEC", "THINK_IDLE").contains(p)
  pure def needsBasePin(a: Attempt): bool =
    isResident(a.phase) or isSleepPipeline(a.phase) or a.unsafe_debt or a.sleep_held > 0

  pure def getA(z: State, id: int): Attempt = if (id == 1) z.a1 else z.a2
  pure def putA(z: State, id: int, a: Attempt): State =
    if (id == 1) { ...z, a1: a } else { ...z, a2: a }

  pure def quarantineOne(z: State, id: int, cgroupEmpty: bool, ev: str): State = {
    val a = getA(z, id)
    val retain = a.active_held and not(cgroupEmpty)
    val freedActive = if (a.active_held and cgroupEmpty) 1 else 0
    val addedDebt = if (retain) 1 else 0
    val freedSleep = if (retain) 0 else a.sleep_held
    val freedPin = if (retain) 0 else (if (a.pin_base) 1 else 0)
    val nextA = {
      ...a,
      phase: "QUARANTINED",
      epoch: a.epoch + 1,
      runnable: 0,
      in_flight_ops: 0,
      active_held: false,
      sleep_held: if (retain) a.sleep_held else 0,
      tier: if (retain) a.tier else "NONE",
      pin_base: if (retain) a.pin_base else false,
      paused: false,
      demoting: false,
      wake_pending: false,
      delete_pending: false,
      pending_gen: 0,
      thaw_target_gen: 0,
      mem_epoch: 0,
      disk_epoch: 0,
      unsafe_debt: a.unsafe_debt or retain,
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
      in_flight_ops: 0,
      active_held: false,
      sleep_held: 0,
      tier: "NONE",
      pin_base: false,
      paused: false,
      demoting: false,
      wake_pending: false,
      delete_pending: false,
      pending_gen: 0,
      thaw_target_gen: 0,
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

  // Prune a settled terminal attempt, then re-admit the same id. The controller
  // floors survive pruning, so the new incarnation starts above every old value.
  pure def pruneReadmitOne(z: State, id: int, bug: str): State = {
    val a = getA(z, id)
    val oldGen = maxInt(a.latest_generation, a.reserved_gen)
    val epochFloor = if (bug == "readmit_aba") 0 else maxInt(z.epoch_floor, a.epoch + 1)
    val genFloor = if (bug == "readmit_aba") 0 else maxInt(z.gen_floor, oldGen)
    putA({
      ...z,
      next_incarnation: z.next_incarnation + 1,
      epoch_floor: epochFloor,
      gen_floor: genFloor,
      event: "prune_readmit"
    }, id, {
      ...mkAttempt(a.tenant, a.witness, z.next_incarnation),
      epoch: epochFloor,
      gen_floor: genFloor,
      latest_generation: genFloor,
      reserved_gen: genFloor,
      prior_epoch: a.epoch,
      prior_gen: oldGen
    })
  }

  action progressStep(id: int, bug: str): bool = {
    val a = getA(s, id)
    val nextEpoch = a.epoch + 1
    any {
      // COLD -> WARM_READY (reserve active physical token & pin shared base)
      all {
        a.phase == "COLD",
        not(a.delete_pending),
        not(a.expired),
        s.active_free >= 1,
        s.base_exists,
        s' = putA({
          ...s,
          active_free: s.active_free - 1,
          base_refs: s.base_refs + 1,
          event: "warm_ready"
        }, id, {
          ...a,
          phase: "WARM_READY",
          epoch: nextEpoch,
          runnable: 1,
          active_held: true,
          pin_base: true
        })
      },

      // WARM_READY -> ACTIVE_EXEC
      all {
        a.phase == "WARM_READY",
        not(a.delete_pending),
        not(a.expired),
        s' = putA({ ...s, event: "active_exec" }, id, {
          ...a,
          phase: "ACTIVE_EXEC",
          epoch: nextEpoch,
          hint_ended: false
        })
      },

      // Complete exactly one guest op in ACTIVE_EXEC (never clears concurrent ops)
      all {
        a.phase == "ACTIVE_EXEC",
        not(a.delete_pending),
        not(a.expired),
        a.in_flight_ops > 0,
        s' = putA({ ...s, event: "end_op" }, id, {
          ...a,
          epoch: nextEpoch,
          in_flight_ops: a.in_flight_ops - 1
        })
      },

      // Next turn clears prior turn's hint_ended seal on ACTIVE_EXEC
      all {
        a.phase == "ACTIVE_EXEC",
        not(a.witness),
        a.hint_ended,
        not(a.delete_pending),
        not(a.expired),
        s' = putA({ ...s, event: "next_turn" }, id, {
          ...a,
          hint_ended: false
        })
      },

      // ACTIVE_EXEC -> THINK_IDLE (interactive only, requires zero in-flight ops)
      all {
        a.phase == "ACTIVE_EXEC",
        not(a.witness),
        not(a.hint_ended),
        not(a.delete_pending),
        not(a.expired),
        a.in_flight_ops == 0,
        s' = putA({ ...s, event: "think_start" }, id, {
          ...a,
          phase: "THINK_IDLE",
          epoch: nextEpoch
        })
      },

      // Witness completes verification cleanly -> REAPED (releases active token & base pin)
      all {
        a.phase == "ACTIVE_EXEC",
        a.witness,
        s' = reapOne(s, id, "witness_reap_clean", bug)
      },

      // THINK_IDLE -> ACTIVE_EXEC (direct wake / think end)
      all {
        a.phase == "THINK_IDLE",
        not(a.delete_pending),
        not(a.expired),
        s' = putA({ ...s, event: "wake_from_idle" }, id, {
          ...a,
          phase: "ACTIVE_EXEC",
          epoch: nextEpoch,
          hint_ended: true
        })
      },

      // THINK_IDLE -> HIBERNATING (reserve sleep token & monotonic capture gen; base already pinned)
      all {
        a.phase == "THINK_IDLE",
        not(a.witness),
        not(a.delete_pending),
        not(a.expired),
        a.in_flight_ops == 0,
        s.sleep_free >= 1,
        a.pin_base,
        s.base_exists,
        // Skip generations reserved by aborted captures, not just committed ones.
        val nextGen =
          (if (bug == "reuse_aborted_gen") a.latest_generation
           else maxInt(a.latest_generation, a.reserved_gen)) + 1
        s' = putA({
          ...s,
          sleep_free: s.sleep_free - 1,
          event: "begin_hibernation"
        }, id, {
          ...a,
          phase: "HIBERNATING",
          epoch: nextEpoch,
          sleep_held: a.sleep_held + 1,
          tier: "RAM",
          pending_gen: nextGen,
          reserved_gen: maxInt(a.reserved_gen, nextGen),
          paused: false,
          wake_pending: false
        })
      },

      // HIBERNATING mark paused (crosses pre-pause boundary)
      all {
        a.phase == "HIBERNATING",
        not(a.paused),
        not(a.delete_pending),
        not(a.expired),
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
        not(a.expired),
        s' = putA({ ...s, event: "wake_coalesced" }, id, {
          ...a,
          wake_pending: true
        })
      },

      // Commit hibernation cleanly (monotonic reserved gen, cgroup verified empty -> release active token once)
      all {
        a.phase == "HIBERNATING",
        a.paused,
        not(a.delete_pending),
        not(a.expired),
        a.pending_gen > a.latest_generation,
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
          tier: "RAM",
          latest_generation: a.pending_gen,
          pending_gen: 0,
          mem_epoch: a.pending_gen,
          disk_epoch: if (bug == "epoch_mismatch") a.latest_generation else a.pending_gen
        })
      },

      // Capture owner settles a deferred DELETE / expiry directly, never via HIBERNATED_RAM
      all {
        a.phase == "HIBERNATING",
        a.paused,
        a.delete_pending or a.expired,
        any {
          s' = reapOne(s, id, if (a.delete_pending) "reap_after_delete_race" else "reap_expired", bug),
          s' = quarantineOne(s, id, false, "commit_fenced_quarantine")
        }
      },

      // Begin demote HIBERNATED_RAM -> HIBERNATED_NVME (reserve 2nd sleep token).
      // A queued wake takes priority. Byte-level chunk pacing is checked in Python only.
      all {
        a.phase == "HIBERNATED_RAM",
        not(a.demoting),
        not(a.wake_pending),
        not(a.delete_pending),
        not(a.expired),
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

      // Complete demote when disk not full (atomic swap + drop scratch sleep token)
      all {
        a.phase == "HIBERNATED_RAM",
        a.demoting,
        not(a.delete_pending),
        not(a.expired),
        not(s.disk_full),
        s' = putA({
          ...s,
          sleep_free: s.sleep_free + 1,
          event: "complete_demote_nvme"
        }, id, {
          ...a,
          phase: "HIBERNATED_NVME",
          epoch: nextEpoch,
          tier: "NVME",
          demoting: false,
          sleep_held: a.sleep_held - 1
        })
      },

      // ENOSPC on demote: fail closed, release scratch sleep token, preserve verified HIBERNATED_RAM
      all {
        a.phase == "HIBERNATED_RAM",
        a.demoting,
        not(a.delete_pending),
        not(a.expired),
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

      // Demotion owner settles a deferred DELETE / expiry on completion or failure
      // (sleeping attempt: cgroup was proven empty at capture commit)
      all {
        a.demoting,
        a.delete_pending or a.expired,
        s' = reapOne(s, id, "demote_fenced_reap", bug)
      },

      // Begin thaw HIBERNATED_* -> THAWING (caller-supplied request epoch & generation checked)
      all {
        isHibernated(a.phase),
        not(a.demoting),
        not(a.delete_pending),
        not(a.expired),
        s.active_free >= 1,
        a.pin_base,
        s.base_exists,
        a.mem_epoch == a.latest_generation,
        a.latest_generation > a.restored_mem_epoch,
        val reqEpoch = a.epoch
        val reqGen = a.latest_generation
        s' = putA({
          ...s,
          active_free: s.active_free - 1,
          event: "begin_thaw"
        }, id, {
          ...a,
          phase: "THAWING",
          epoch: nextEpoch,
          active_held: true,
          runnable: 0,
          thaw_target_gen: reqGen,
          last_thaw_req_epoch: reqEpoch,
          last_thaw_actual_epoch: a.epoch
        })
      },

      // Commit thaw THAWING -> ACTIVE_EXEC (fenced against delete_pending & expiry; retains base pin)
      all {
        a.phase == "THAWING",
        not(a.delete_pending),
        not(a.expired),
        a.thaw_target_gen == a.latest_generation,
        a.mem_epoch == a.disk_epoch,
        a.mem_epoch == a.thaw_target_gen,
        s' = putA({
          ...s,
          sleep_free: s.sleep_free + a.sleep_held,
          event: "commit_thaw"
        }, id, {
          ...a,
          phase: "ACTIVE_EXEC",
          epoch: nextEpoch,
          runnable: 1,
          sleep_held: 0,
          tier: "NONE",
          wake_pending: false,
          thaw_target_gen: 0,
          restored_mem_epoch: a.mem_epoch,
          restored_disk_epoch: a.disk_epoch,
          mem_epoch: 0,
          disk_epoch: 0
        })
      },

      // Late-commit fence: delete_pending or TTL expiry during THAWING NEVER resumes to ACTIVE_EXEC
      all {
        a.phase == "THAWING",
        a.delete_pending or a.expired,
        any {
          s' = reapOne(s, id, "thaw_fenced_reap", bug),
          s' = quarantineOne(s, id, false, "thaw_fenced_quarantine")
        }
      },

      // Reap an expired attempt that has no transaction in flight
      all {
        a.expired,
        not(isTerminal(a.phase)),
        not(a.phase == "HIBERNATING" and a.paused),
        a.phase != "THAWING",
        not(a.demoting),
        s' = reapOne(s, id, "reap_expired", bug)
      }
    }
  }

  action faultAndRaceStep(id: int, bug: str): bool = {
    val a = getA(s, id)
    val nextEpoch = a.epoch + 1
    any {
      // Non-terminal race/recovery steps (retryable failures, pre-pause cancel, deferred races, sweeps)
      any {
        // Start guest op in ACTIVE_EXEC (prevents hibernation mid-exec)
        all {
          a.phase == "ACTIVE_EXEC",
          not(a.witness),
          not(a.delete_pending),
          not(a.expired),
          a.in_flight_ops < 2,
          s' = putA({ ...s, event: "begin_op" }, id, {
            ...a,
            epoch: nextEpoch,
            in_flight_ops: a.in_flight_ops + 1
          })
        },

        // Caller supplies stale request epoch or generation on thaw -> rejected cleanly
        all {
          isHibernated(a.phase),
          a.epoch > 0,
          nondet reqEpoch = Set(a.epoch - 1, a.epoch).oneOf()
          nondet reqGen = Set(a.latest_generation - 1, a.latest_generation).oneOf()
          reqEpoch != a.epoch or reqGen != a.latest_generation,
          s' = { ...s, event: "stale_thaw_rejected" }
        },

        // Reordered / duplicate think-end on ACTIVE_EXEC seals turn so delayed start is ignored
        all {
          a.phase == "ACTIVE_EXEC",
          not(a.witness),
          not(a.hint_ended),
          not(a.delete_pending),
          not(a.expired),
          s' = putA({ ...s, event: "think_end_noop" }, id, { ...a, hint_ended: true })
        },

        // HIBERNATING pre-pause cancel on wake -> ACTIVE_EXEC (keeps base pin for live VM)
        all {
          a.phase == "HIBERNATING",
          not(a.paused),
          not(a.delete_pending),
          not(a.expired),
          s' = putA({
            ...s,
            sleep_free: s.sleep_free + a.sleep_held,
            event: "wake_cancel_prepause"
          }, id, {
            ...a,
            phase: "ACTIVE_EXEC",
            epoch: nextEpoch,
            runnable: 1,
            sleep_held: 0,
            tier: "NONE",
            aborted_gen: maxInt(a.aborted_gen, a.pending_gen),
            pending_gen: 0,
            wake_pending: false
          })
        },

        // Safe pre-commit failure resumes original VM and drops sleep reservation (keeps base pin)
        all {
          a.phase == "HIBERNATING",
          not(a.delete_pending),
          not(a.expired),
          s' = putA({
            ...s,
            sleep_free: s.sleep_free + a.sleep_held,
            event: "precommit_safe_resume"
          }, id, {
            ...a,
            phase: "ACTIVE_EXEC",
            epoch: nextEpoch,
            runnable: 1,
            sleep_held: 0,
            tier: "NONE",
            aborted_gen: maxInt(a.aborted_gen, a.pending_gen),
            pending_gen: 0,
            paused: false,
            wake_pending: false
          })
        },

        // Pre-resume retryable thaw failure -> preserves HIBERNATED_NVME vs HIBERNATED_RAM
        // (a deleted or expired attempt settles through the thaw fence instead)
        all {
          a.phase == "THAWING",
          not(a.delete_pending),
          not(a.expired),
          s' = putA({
            ...s,
            active_free: s.active_free + 1,
            event: if (a.tier == "NVME") "thaw_retry_pre_resume_nvme" else "thaw_retry_pre_resume_ram"
          }, id, {
            ...a,
            phase: if (a.tier == "NVME") "HIBERNATED_NVME" else "HIBERNATED_RAM",
            epoch: nextEpoch,
            active_held: false,
            runnable: 0,
            thaw_target_gen: 0
          })
        },

        // DELETE racing with in-flight transaction owner (HIBERNATING paused, THAWING, demoting)
        all {
          (a.phase == "HIBERNATING" and a.paused) or a.phase == "THAWING" or a.demoting,
          not(a.delete_pending),
          s' = putA({ ...s, event: "delete_deferred" }, id, {
            ...a,
            delete_pending: true,
            wake_pending: false
          })
        },

        // Prune settled terminal history and re-admit the same attempt id
        all {
          isTerminal(a.phase),
          not(a.unsafe_debt),
          logicalUsed < LOGICAL_CAP,
          s' = pruneReadmitOne(s, id, bug)
        },

        // Host cgroup sweep clears unsafe debt, pinned base, and retained sleep resources together
        all {
          a.phase == "QUARANTINED",
          a.unsafe_debt,
          s' = putA({
            ...s,
            active_free: s.active_free + 1,
            sleep_free: s.sleep_free + a.sleep_held,
            unsafe_debt_count: s.unsafe_debt_count - 1,
            base_refs: s.base_refs - (if (a.pin_base) 1 else 0),
            event: "quarantine_swept"
          }, id, {
            ...a,
            unsafe_debt: false,
            sleep_held: 0,
            tier: "NONE",
            pin_base: false
          })
        }
      },

      // Terminal / destructive fault & expiry steps (grouped so forward lifecycle is deeply explored)
      any {
        // Crash at commit edge / surviving cgroup -> QUARANTINED with unsafe debt (retains pin + sleep)
        all {
          a.phase == "HIBERNATING",
          a.paused,
          s' = quarantineOne(s, id, false, "quarantine_commit_edge")
        },

        // Corrupt parent / ambiguous post-resume thaw failure -> QUARANTINED with unsafe debt (retains pin + sleep)
        all {
          a.phase == "THAWING",
          s' = quarantineOne(s, id, false, "quarantine_thaw_corrupt")
        },

        // Absolute TTL expires on a live attempt (monotonic)
        all {
          not(isTerminal(a.phase)),
          a.phase != "COLD",
          not(a.expired),
          s' = putA({ ...s, event: "ttl_expired_marked" }, id, {
            ...a,
            expired: true,
            wake_pending: false
          })
        },

        // DELETE clean reap on non-in-flight non-terminal state (cgroup confirmed empty)
        all {
          not(isTerminal(a.phase)),
          a.phase != "COLD",
          not(a.phase == "HIBERNATING" and a.paused),
          a.phase != "THAWING",
          not(a.demoting),
          s' = reapOne(s, id, "reap_clean", bug)
        },

        // Dirty teardown / default unconfirmed delete on resident attempt -> QUARANTINED with unsafe debt
        all {
          a.active_held,
          Set("WARM_READY", "ACTIVE_EXEC", "THINK_IDLE").contains(a.phase),
          s' = quarantineOne(s, id, false, "quarantine_dirty_teardown")
        }
      }
    }
  }

  action bugInjectionStep(id: int, bug: str): bool = {
    val a = getA(s, id)
    val nextEpoch = a.epoch + 1
    any {
      // Bug injection: dual runnable owner (violates ONLY inv_unique_runnable_owner)
      all {
        bug == "dual_owner",
        a.phase == "ACTIVE_EXEC",
        s' = putA({ ...s, event: "bug_dual_owner" }, id, { ...a, runnable: 2 })
      },

      // Bug injection: accept stale-epoch thaw request (violates ONLY inv_no_stale_thaw)
      all {
        bug == "stale_thaw",
        isHibernated(a.phase),
        not(a.demoting),
        not(a.delete_pending),
        not(a.expired),
        a.epoch > 0,
        a.pin_base,
        s.base_exists,
        s.active_free >= 1,
        s' = putA({
          ...s,
          active_free: s.active_free - 1,
          event: "bug_stale_thaw"
        }, id, {
          ...a,
          phase: "THAWING",
          epoch: nextEpoch,
          active_held: true,
          runnable: 0,
          thaw_target_gen: a.latest_generation,
          last_thaw_req_epoch: a.epoch - 1,
          last_thaw_actual_epoch: a.epoch
        })
      },

      // Bug injection: revive terminal REAPED attempt (violates ONLY inv_terminal_monotonic)
      all {
        bug == "revive_terminal",
        a.phase == "REAPED",
        s.active_free >= 1,
        s.base_exists,
        s' = putA({
          ...s,
          active_free: s.active_free - 1,
          base_refs: s.base_refs + 1,
          event: "bug_revive_terminal"
        }, id, {
          ...a,
          phase: "WARM_READY",
          epoch: nextEpoch,
          runnable: 1,
          active_held: true,
          pin_base: true
        })
      },

      // Bug injection: witness enters HIBERNATING (violates ONLY inv_no_witness_sleep)
      all {
        bug == "witness_sleep",
        a.witness,
        a.phase == "ACTIVE_EXEC",
        s.sleep_free >= 1,
        a.pin_base,
        s.base_exists,
        val nextGen = maxInt(a.latest_generation, a.reserved_gen) + 1
        s' = putA({
          ...s,
          sleep_free: s.sleep_free - 1,
          event: "bug_witness_sleep"
        }, id, {
          ...a,
          phase: "HIBERNATING",
          epoch: nextEpoch,
          sleep_held: a.sleep_held + 1,
          tier: "RAM",
          pending_gen: nextGen,
          reserved_gen: nextGen,
          paused: false
        })
      }
    }
  }

  action hostEnvStep(bug: str): bool = any {
    all { not(s.contender), logicalUsed < LOGICAL_CAP or bug == "overbook",
          s' = {...s, contender: true, event: "admit_cold"} },
    all { s.contender, s' = {...s, contender: false, event: "release_cold"} },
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

  action raceOrHostStep(bug: str): bool = any {
    faultAndRaceStep(1, bug),
    faultAndRaceStep(2, bug),
    hostEnvStep(bug)
  }

  action protocol(bug: str): bool = any {
    progressStep(1, bug),
    progressStep(2, bug),
    raceOrHostStep(bug),
    bugInjectionStep(1, bug),
    bugInjectionStep(2, bug),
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
    attempts.forall(a =>
      a.runnable >= 0 and a.runnable <= 1
      and (a.runnable == 1 implies a.active_held)
      and ((isHibernated(a.phase) or a.phase == "THAWING" or (a.phase == "HIBERNATING" and a.paused))
        implies a.runnable == 0)
      and a.in_flight_ops >= 0
      and ((isSleepPipeline(a.phase) or a.phase == "THINK_IDLE") implies a.in_flight_ops == 0)
    )
    and (s.a1.runnable + s.a2.runnable <= ACTIVE_CAP)

  // The prior_* clauses state that no CAS epoch or generation held by a pruned
  // incarnation can ever match the re-admitted one. The aborted_gen clause states the
  // same for a capture abandoned earlier in this incarnation.
  val inv_no_stale_thaw =
    s.a1.incarnation != s.a2.incarnation
    and attempts.forall(a =>
      a.incarnation < s.next_incarnation
      and a.epoch > a.prior_epoch
      and a.latest_generation >= a.prior_gen
      and (a.pending_gen > 0 implies (a.pending_gen > a.prior_gen and a.pending_gen > a.aborted_gen))
      and a.reserved_gen >= maxInt(a.latest_generation, maxInt(a.pending_gen, a.aborted_gen))
      and a.restored_mem_epoch <= a.latest_generation
      and a.restored_disk_epoch <= a.latest_generation
      and (a.last_thaw_req_epoch == a.last_thaw_actual_epoch)
      and (a.phase == "THAWING" implies (
        a.thaw_target_gen > 0
        and a.thaw_target_gen == a.latest_generation
        and a.thaw_target_gen > a.restored_mem_epoch
      ))
      and ((Set("ACTIVE_EXEC", "THINK_IDLE", "HIBERNATING").contains(a.phase) and a.latest_generation > a.gen_floor)
        implies (a.restored_mem_epoch == a.latest_generation and a.restored_disk_epoch == a.latest_generation))
    )

  val inv_bounded_tokens_and_debt =
    ACTIVE_CAP <= LOGICAL_CAP and LOGICAL_CAP <= ACTIVE_CAP + SLEEP_CAP
    and logicalUsed <= LOGICAL_CAP
    and s.active_free >= 0 and s.active_free <= ACTIVE_CAP
    and s.sleep_free >= 0 and s.sleep_free <= SLEEP_CAP
    and s.active_free + activeHeldCount + s.unsafe_debt_count == ACTIVE_CAP
    and s.sleep_free + sleepHeldCount == SLEEP_CAP
    and s.unsafe_debt_count == debtFlags
    and attempts.forall(a => a.unsafe_debt implies (a.phase == "QUARANTINED" and not(a.active_held)))

  val inv_no_unpinned_dependency =
    s.base_refs == pinCount
    and (pinCount > 0 implies s.base_exists)
    and attempts.forall(a =>
      (needsBasePin(a) implies (a.pin_base and s.base_exists))
      and (not(needsBasePin(a)) implies not(a.pin_base))
    )

  val inv_matched_disk_mem_epoch =
    attempts.forall(a =>
      ((isHibernated(a.phase) or a.phase == "THAWING")
        implies (a.mem_epoch > 0 and a.mem_epoch == a.disk_epoch and a.mem_epoch == a.latest_generation))
      and a.mem_epoch <= a.latest_generation
      and a.disk_epoch <= a.latest_generation
      and ((a.restored_mem_epoch > 0 or a.restored_disk_epoch > 0)
        implies (a.restored_mem_epoch == a.restored_disk_epoch))
    )

  val inv_terminal_monotonic =
    attempts.forall(a =>
      (a.terminal_ever implies isTerminal(a.phase))
      and (isTerminal(a.phase) implies a.terminal_ever)
      and (a.delete_pending implies
        ((a.phase == "HIBERNATING" and a.paused) or a.phase == "THAWING" or a.demoting))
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
  val demoteFenced = s.event == "demote_fenced_reap" and s.a1.phase == "REAPED"
  val readmittedThawing = s.a1.phase == "THAWING" and s.a1.incarnation > 2 and s.a1.prior_gen > 0
  val captureRetriedAfterAbort = s.a1.phase == "HIBERNATING" and s.a1.aborted_gen > s.a1.latest_generation
  val concurrentOps = s.a1.phase == "ACTIVE_EXEC" and s.a1.in_flight_ops == 2
  val thawFencedDeleteOrExpiry = Set("thaw_fenced_reap", "thaw_fenced_quarantine").contains(s.event)
  val nvmeRetryPreserved = s.event == "thaw_retry_pre_resume_nvme" and s.a1.phase == "HIBERNATED_NVME"

  // --- Negative-control Bug-Injection Steps ---
  action buggyLogicalStep = protocol("overbook")
  // Deterministic projection for ITF replay: an unconfirmed close cannot
  // make room for a third admission; the empty-cgroup sweep can.
  action capReplay = any {
    all { s.event == "init", progressStep(1, "fixed") },
    all { s.event == "warm_ready", s' = quarantineOne(s, 1, false, "dirty") },
    all { s.event == "dirty", logicalUsed == LOGICAL_CAP, s' = {...s, event:"refused"} },
    all { s.event == "refused", faultAndRaceStep(1, "fixed") },
    all { s.event == "quarantine_swept", logicalUsed < LOGICAL_CAP,
          s' = {...s, contender:true, event:"admit_cold"} }
  }
  action buggyDualOwnerStep = protocol("dual_owner")
  action buggyStaleThawStep = protocol("stale_thaw")
  action buggyReadmitAbaStep = protocol("readmit_aba")
  action buggyReuseAbortedGenStep = protocol("reuse_aborted_gen")
  action buggyDoubleReleaseStep = protocol("double_release")
  action buggyUnpinBaseStep = protocol("unpin_base")
  action buggyEpochMismatchStep = protocol("epoch_mismatch")
  action buggyReviveTerminalStep = protocol("revive_terminal")
  action buggyWitnessSleepStep = protocol("witness_sleep")
}
