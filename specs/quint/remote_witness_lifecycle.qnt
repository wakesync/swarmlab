// covered_files: src/swarmlab/core/remote_witness.py, src/swarmlab/harness/live_agent.py
// last_checked_digest: fc8c451d103742e554c68d405863695916dfd30cc65eaa1581948d1fb2c1bc99
// verify_with_remote_witness in live_agent checks the reducer's phase before the
// primary, a failover, every hostile command and a PASS, and bounds evidence by
// level and eligible. Tested, not modeled: how it maps replies to events, retry
// conditions, and the cap for a witness on the session host after the exchange.
// debug is the same-node override. worker_daemon is not covered. One gated request
// with 0 to 3 Surface C commands, chosen at the start. The reducer only compares
// held with required; Python tests step it with larger counts, this model does not.
// Busy may repeat without limit: deadline and witness supply stay outside, so
// termination is not claimed. Each spare is judged for independence on its own.
// Ed25519 verification, jailed staging and command observations are inputs.
module remote_witness_lifecycle {
  type Replay = { phase: str, event: str, spare: bool, required: int, held: int,
    nonce: int, parent: int, signed: bool, independent: bool, secure: bool, level: int, eligible: bool }
  var s: Replay
  pure val empty = { phase: "health", event: "", spare: false, required: 2, held: 0,
    nonce: 0, parent: 0, signed: true, independent: true, secure: true, level: 0, eligible: false }
  action init = {
    nondet commands = 0.to(3).oneOf()
    s' = { ...empty, required: commands }
  }
  pure def choices(x: Replay): Set[str] =
    if (x.phase == "health") Set("ready", "debug", "changed", "busy", "cancel", "transport", "failed")
      .union(if (x.spare) Set("expired") else Set())
    else if (x.phase == "receipt") Set("trusted", "tampered")
    else if (x.phase == "done") Set("stop")
    else Set("ok", "mirror", "signature", "identity", "replay", "weak", "transport", "cancel")
      .union(if (x.phase == "primary") Set("busy", "lateBusy", "unsigned", "failed")
        else Set("wrongParent", "accepted", "inconclusive"))

  // nonce is a fresh serial; zero denotes no accepted primary yet.
  // replay abstracts a seen nonce, including one from before this attempt.
  pure def advance(x: Replay, e: str, bug: str): Replay = {
    val y = { ...x, event: e }
    val rejected = { ...y, phase: "done" }
    val primary = x.phase == "primary"
    val held = if (primary) 0 else x.held + 1
    val secure = x.secure and e != "weak"
    val signed = x.signed and e != "unsigned"
    val complete = held == x.required
    if (e == "stop") x
    else if (x.phase == "receipt")
      { ...rejected, eligible: x.level == 2 and (e == "trusted" or bug == "receipt") }
    else if (e == "busy") { ...y, spare: true, phase: "health" }
    else if (x.phase == "health")
      if (Set("ready", "debug").contains(e) or (e == "expired" and bug == "deadline")
          or (e == "changed" and bug == "reservation"))
        { ...y, phase: "primary", independent: e != "debug" }
      else rejected
    else if (e == "ok" or (e == "weak" and (primary or not(x.secure))) or e == "unsigned"
      or (e == "mirror" and not(primary) and bug == "mirror") or (e == "signature" and bug == "signature")
      or (e == "wrongParent" and bug == "parent") or (e == "replay" and x.nonce > 0 and bug == "nonce")
      or (e == "accepted" and bug == "hostile"))
      { ...y, phase: if (complete) "receipt" else "hostile", held: held,
        parent: if (primary) x.nonce + 1 else x.parent, nonce: if (e == "replay") x.nonce else x.nonce + 1,
        signed: signed, secure: secure,
        level: if (not(complete)) 0 else if ((signed and secure and x.independent and held > 0) or bug == "cap") 2 else 1 }
    else rejected
  }
  // Simulation weight only. Two draws in three take the likely event, the third
  // takes any enabled one, so every successor stays enabled in every state.
  pure def likely(x: Replay, retry: bool): str =
    if (x.phase == "health") { if (retry and not(x.spare)) "busy" else "ready" }
    else if (x.phase == "receipt") "trusted"
    else if (x.phase == "done") "stop"
    else "ok"
  action protocol(bug: str): bool = {
    nondet candidate = choices(s).oneOf()
    nondet retry = Set(true, false).oneOf()
    nondet draw = 1.to(3).oneOf()
    val e = if (draw < 3) likely(s, retry) else candidate
    s' = advance(s, e, bug)
  }
  action step = protocol("")
  action lateRetry = protocol("deadline")
  action changedHost = protocol("reservation")
  action reuseNonce = protocol("nonce")
  action swapParent = protocol("parent")
  action skipMirror = protocol("mirror")
  action skipSignature = protocol("signature")
  action countAccepted = protocol("hostile")
  action promote = protocol("cap")
  action trustDraft = protocol("receipt")

  val blocked = s.phase == "done" and s.level == 0
  val inv_deadline = not(Set("expired", "lateBusy", "cancel").contains(s.event)) or blocked
  val inv_reservation = not(Set("changed", "identity").contains(s.event)) or blocked
  val inv_nonce = (s.event != "replay" or blocked) and s.nonce == s.parent + s.held
  val inv_parent = (s.event != "wrongParent" or blocked) and (s.held == 0 or s.parent == 1)
  val inv_mirror = s.event != "mirror" or blocked
  val inv_signature = s.event != "signature" or blocked
  val inv_hostile = (not(Set("accepted", "inconclusive").contains(s.event)) or blocked)
    and (s.level == 0 or (s.held == s.required and s.parent == 1))
  val inv_cap = s.level < 2 or (s.signed and s.secure and s.independent and s.required > 0)
  val inv_receipt = not(s.eligible) or (s.event == "trusted" and s.level == 2)
  val recovered = s.spare and s.eligible
  val fenced = s.event == "expired" and blocked
  val capped = s.level == 1
  val hostileDrift = s.event == "mirror" and s.parent > 0 and blocked
  val refusedReplay = s.event == "replay" and s.parent > 0 and blocked
}
