# JobTicket v7 replay and continuity addendum

P2-a: Decision GET and matching terminal replay return the persisted wire without writes when ready. The sole pending_sign exception is W5b: sign the frozen payload and conditionally persist the wire and ready state. Never change the decision, quota, pin, or CREATE authorization.

P2-b: An issuer that observes pin retirement or fork quarantine during a batch sets the batch boolean `fork_quarantined` independently of object results. This includes a matching terminal replay after an earlier `stored`. Keep matching verified terminal ACKs, suppress all CREATE authorization and stop sending until retirement. An open object gets `fork_quarantined` rather than a terminal replay.

Required response field: every HTTP 200 reply with `continuity:"ok"` carries a JSON boolean `fork_quarantined` beside `continuity`, `hw`, `results` and `queries`. It is `true` when the issuer observed pin retirement or fork quarantine at any point in the batch, otherwise `false`. This extends the closed §7.3 HTTP 200 body; it is unsigned and changes no signed payload or vector. The node treats a missing or non-boolean value as a protocol error: it applies nothing, acknowledges nothing, authorizes no `CREATE`, keeps every row eligible with its original bytes and raises. PR B (`feat/jobticket-steward-issuer`) must emit this field on every `continuity:"ok"` reply. `stale_anchor` replies and HTTP 409 refusals do not need it.

Batch size: the node sends at most 16 objects per request (§7.3), commit evidence first, and leaves the remainder for the next request. Within each class the node offers least-offered rows first and counts an offer only after a completed reply, so held rows rotate and every pending row of a class reaches the issuer within ceil(pending/16) completed requests, while a timeout or lost reply resends the identical batch. The counter lives in the local `outbox_offers` table (created on open, absent rows count as zero), never changes stored object bytes and is not journaled.

Settled decision for commit evidence: when E is replayed after settlement, the issuer returns `decided` (or `settled_with_conflict`) with the stored settled D (§7.1). The node retires that E row by matching `D.commit` to the E ID, checks that the local K is finalized or settled with the same exec and a receipt whose ID is `D.evidence`, stores the D bytes and never authorizes `CREATE` from it.

Run `node scripts/jobticket_xcheck.mjs` from the repository root to check the shared test vectors independently. Fixture seeds are public and must never be deployed.
