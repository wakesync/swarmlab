// covered_files: src/swarmlab/core/live_gate.py, src/swarmlab/cluster/live_gate.py, src/swarmlab/cluster/fleet_runner.py
// last_checked_digest: 4e1f454fcadff427411e58f5438028dfc19025d99631663f131d1db2ffbd5910
// Independent invocation windows. Git, scanner and verifier facts are inputs.
// Eligibility is not a reservation and a clear target check is not a receipt.
// Model up to two delivered bytes, not kernel sends. fleet_runner_lifecycle
// takes over at stop; the two fallback sites are after independent selection.
module live_gate_lifecycle {
  type Gate = { phase: str, family: str, policy: str, passed: int, cause: str, decision: str }
  var s: Gate
  pure val empty = {phase:"start", family:"", policy:"", passed:0, cause:"", decision:""}
  action init = s' = empty
  pure val families = Set("plain", "fp", "rustPlain", "rustPatch")
  pure val pins = Set("optional", "forced", "rustPin", "staticPin", "cheats", "declared", "required")
  pure val options = Set("node", "host", "strictNode", "strictHost", "disabled", "dedicated")
  pure val checks = Set("guard", "inline", "builtin", "rust", "configured", "base", "patched")
  pure def failures(x: Gate): Set[str] =
    if (x.phase == "guard") Set("guardRejected").union(
      if (Set("rustPatch", "rustPlain").contains(x.family)) Set("length") else Set())
    else if (x.phase == "inline") Set("changed")
    else if (x.phase == "builtin") Set("fpViolation")
    else if (x.phase == "rust") Set("apply", "protected", "rustViolation", "longPath", "unreadable")
    else if (x.phase == "configured") Set("staticViolation")
    else if (x.phase == "base") Set("invalidBase", "unreadable")
    else Set("weakPatch", "unreadable")
  pure def observations(x: Gate): Set[str] =
    if (x.phase == "start") families.union(pins).union(options).union(Set("dispatch"))
    else if (x.phase == "profile") Set("none", "static", "baseOnly", "workspace")
    else if (x.phase == "preflight") Set("ready", "io", "invalid")
    else if (checks.contains(x.phase)) failures(x).union(Set("scan", "ok"))
    else if (x.phase == "primary") Set("usable", "failed")
    else if (x.phase == "output") Set("absent", "matched", "missing")
    else if (x.phase == "dispatch") (if (x.passed < 2) Set("byte", "eof") else Set("eof"))
    else Set()

  pure def begin(e: str, bug: str): Gate = {
    val strict = (e == "strictNode" and bug != "nodeOverride") or (e == "strictHost" and bug != "hostOverride")
    val permit = not(strict) and e != "disabled" and e != "dedicated"
    val mode = if (e == "staticPin") "declaredPin" else if (e == "cheats") "optionalTree"
      else if (e == "declared" or e == "required") "tree" else "pin"
    if (e == "dispatch") empty.with("phase", e)
    else if (families.contains(e)) {...empty, phase:"profile", family:e}
    else if (options.contains(e)) {...empty, phase:"done", family:e, decision:if (permit) "allow" else "deny"}
    else if (e == "optional") {...empty, phase:"done", family:e, policy:"skip", decision:"eligible"}
    else {...empty, phase:"preflight", family:e, policy:mode}
  }
  // Add the bit of the just-completed stage, never of a skipped stage.
  pure def advance(x: Gate, bug: str): Gate = {
    val p = x.phase
    val configured = if (x.policy == "none") "primary" else "configured"
    val needsBase = x.policy == "baseOnly" or x.policy == "workspace"
    val phase = if (p == "guard" and x.family != "plain") "inline"
      else if (p == "inline") "builtin"
      else if (p == "builtin" and x.family == "rustPatch") "rust"
      else if (Set("guard", "builtin", "rust").contains(p)) configured
      else if (p == "configured" and needsBase and bug != "skipBase") "base"
      else if (p == "base" and x.policy == "workspace") "patched"
      else "primary"
    val bit = if (p == "guard") 1 else if (p == "inline") 2 else if (p == "builtin") 4
      else if (p == "rust") 8 else if (p == "configured") 16 else if (p == "base") 32 else 64
    {...x, phase:phase, passed:x.passed + bit}
  }
  pure def reject(e: str, bug: str): str =
    if (e == "length" and bug == "lengthHostile") "hostile"
    else if (e == "apply" and bug == "applyError") "error"
    else if (e == "invalidBase" and bug == "baseVacuous") "vacuous"
    else if ((e == "unreadable" and bug == "ignoreRead") or (e == "scan" and bug == "ignoreScan")) "clear"
    else if (Set("guardRejected", "apply", "protected", "changed").contains(e)) "hostile"
    else if (Set("length", "longPath", "scan", "invalidBase", "unreadable").contains(e)) "error"
    else "vacuous"
  pure def perform(x: Gate, e: str, bug: str): Gate = {
    val finished = {...x, phase:"done", cause:e}
    val force = if (x.passed == 0) bug == "earlyForce" else bug != "noForce"
    if (x.phase == "start") begin(e, bug)
    else if (x.phase == "profile") {...x, phase:"guard", policy:e}
    else if (x.phase == "dispatch") (if (e == "eof") finished
      else {...x, passed:x.passed + 1, decision:if (force) "force" else "grace"})
    else if (x.phase == "preflight") finished.with("decision",
      if (e == "ready" or (e == "invalid" and bug == "admitInvalid")) "eligible"
      else if (e == "io" and bug != "permanentIO") "retry" else "blocked")
    else if (e == "ok") advance(x, bug)
    else if (x.phase == "primary") (if (e == "usable" or bug == "earlyOutput")
      {...x, phase:"output", cause:e, passed:x.passed + 128} else finished.with("decision", "blocked"))
    else if (x.phase == "output") finished.with("decision",
      if (e == "missing" and bug != "ignoreTarget") "vacuous" else "clear")
    else finished.with("decision", reject(e, bug))
  }
  pure def outcome(x: Gate, e: str, bug: str): {accepted: bool, post: Gate} =
    if (observations(x).contains(e)) {accepted:true, post:perform(x,e,bug)} else {accepted:false, post:x}
  // Include a deliberately premature or stale observation at every source.
  pure def events(x: Gate): Set[str] = observations(x).union(Set(if (x.phase == "output") "ok" else "matched"))
  pure def relation(x: Gate, bug: str): Set[{event:str, result:{accepted:bool, post:Gate}}] =
    events(x).map(e => {event:e, result:outcome(x,e,bug)})
  action protocol(bug: str): bool = {
    nondet e = events(s).oneOf()
    nondet family = families.oneOf()
    // Bias toward long successful prefixes without excluding any failure.
    any {
      s' = outcome(s,e,bug).post,
      all { s.phase == "start", s' = outcome(s,family,bug).post },
      all { checks.contains(s.phase), s' = outcome(s,"ok",bug).post }
    }
  }
  action step = protocol("none")

  pure def safety(x: Gate): {preflight:bool, order:bool, verdict:bool, read:bool, output:bool, jail:bool, signal:bool} = {
    val safe_preflight = not(pins.contains(x.family)) or all {
      (x.policy == "skip") == (x.family == "optional"),
      (x.policy == "tree") == Set("declared", "required").contains(x.family),
      (x.policy == "optionalTree") == (x.family == "cheats"),
      (x.policy == "declaredPin") == (x.family == "staticPin"),
      (x.decision == "eligible") == (x.family == "optional" or x.cause == "ready"),
      (x.decision == "retry") == (x.cause == "io"),
      (x.decision == "blocked") == (x.cause == "invalid")
    }
    val prefix = if (x.family == "plain") 1 else if (x.family == "rustPatch") 15 else 7
    val complete = prefix + (if (x.policy == "none") 0 else if (x.policy == "static") 16
      else if (x.policy == "baseOnly") 48 else 112)
    // A rejected patch must retain the prefix before its first failed check.
    val safe_order = not(families.contains(x.family)) or all {
      x.phase != "guard" or x.passed == 0,
      x.phase != "inline" or (x.family != "plain" and x.passed == 1),
      x.phase != "builtin" or x.passed == 3,
      x.phase != "rust" or (x.family == "rustPatch" and x.passed == 7),
      x.phase != "configured" or (x.policy != "none" and x.passed == prefix),
      x.phase != "base" or (Set("baseOnly", "workspace").contains(x.policy) and x.passed == prefix + 16),
      x.phase != "patched" or (x.policy == "workspace" and x.passed == prefix + 48),
      x.phase != "primary" or x.passed == complete,
      not(Set("length", "guardRejected").contains(x.cause)) or x.passed == 0,
      x.cause != "changed" or x.passed == 1,
      x.cause != "fpViolation" or x.passed == 3,
      not(Set("apply", "protected", "rustViolation", "longPath").contains(x.cause)) or x.passed == 7,
      x.cause != "staticViolation" or x.passed == prefix,
      x.cause != "invalidBase" or x.passed == prefix + 16,
      x.cause != "weakPatch" or x.passed == prefix + 48,
      x.cause != "unreadable" or Set(7, prefix + 16, prefix + 48).contains(x.passed),
      x.decision == "" or x.phase == "done"
    }
    val safe_verdict = all {
      not(Set("guardRejected", "changed", "apply", "protected").contains(x.cause)) or x.decision == "hostile",
      not(Set("fpViolation", "rustViolation", "staticViolation", "weakPatch").contains(x.cause)) or x.decision == "vacuous",
      not(Set("length", "longPath", "invalidBase").contains(x.cause)) or x.decision == "error"
    }
    val safe_read = not(Set("unreadable", "scan").contains(x.cause)) or x.decision == "error"
    val safe_output = all {
      x.phase != "output" or (x.cause == "usable" and x.passed == complete + 128),
      x.cause != "failed" or x.decision == "blocked",
      x.cause != "missing" or (x.decision == "vacuous" and x.passed == complete + 128),
      not(Set("matched", "absent").contains(x.cause)) or (x.decision == "clear" and x.passed == complete + 128)
    }
    val safe_jail = not(options.contains(x.family)) or
      x.decision == (if (Set("node", "host").contains(x.family)) "allow" else "deny")
    val safe_signal = not(x.phase == "dispatch" or x.cause == "eof") or
      x.decision == (if (x.passed == 0) "" else if (x.passed == 1) "grace" else "force")
    {preflight:safe_preflight, order:safe_order, verdict:safe_verdict, read:safe_read, output:safe_output, jail:safe_jail, signal:safe_signal}
  }
  val checked = safety(s)
  val inv_preflight = checked.preflight
  val inv_order = checked.order
  val inv_verdict = checked.verdict
  val inv_read = checked.read
  val inv_output = checked.output
  val inv_jail = checked.jail
  val inv_signal = checked.signal

  val skippedPin = s.policy == "skip"
  val checkedPin = s.cause == "ready"
  val transient = s.decision == "retry"
  val invalidPin = s.cause == "invalid"
  val plainOK = s.phase == "primary" and s.passed == 1
  val combinedOK = s.phase == "primary" and s.passed == 127
  val baseOnlyOK = s.phase == "primary" and s.policy == "baseOnly"
  val hostile = s.decision == "hostile"
  val vacuous = s.decision == "vacuous"
  val overlength = s.cause == "length"
  val badBase = s.cause == "invalidBase"
  val unreadable = s.cause == "unreadable"
  val scanFailed = s.cause == "scan"
  val primaryFailed = s.cause == "failed"
  val noTargets = s.cause == "absent"
  val targetsOK = s.cause == "matched"
  val targetsBad = s.cause == "missing"
  val deniedHost = s.family == "strictHost" and s.decision == "deny"
  val deniedNode = s.family == "strictNode" and s.decision == "deny"
  val relaxed = s.decision == "allow"
  val graceful = s.decision == "grace"
  val forced = s.decision == "force"
  val closed = s.cause == "eof"

  action admitInvalid = protocol("admitInvalid")
  action permanentIO = protocol("permanentIO")
  action skipBase = protocol("skipBase")
  action lengthHostile = protocol("lengthHostile")
  action applyError = protocol("applyError")
  action baseVacuous = protocol("baseVacuous")
  action ignoreRead = protocol("ignoreRead")
  action ignoreScan = protocol("ignoreScan")
  action earlyOutput = protocol("earlyOutput")
  action ignoreTarget = protocol("ignoreTarget")
  action nodeOverride = protocol("nodeOverride")
  action hostOverride = protocol("hostOverride")
  action earlyForce = protocol("earlyForce")
  action noForce = protocol("noForce")
}
