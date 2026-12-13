# JobTicket v7 replay and continuity addendum

P2-a: Decision GET and matching terminal replay return the persisted wire without writes when ready. The sole pending_sign exception is W5b: sign the frozen payload and conditionally persist the wire and ready state. Never change the decision, quota, pin, or CREATE authorization.

P2-b: An issuer that observes pin retirement or fork quarantine during a batch sets the batch boolean `fork_quarantined` independently of object results. This includes a matching terminal replay after an earlier `stored`. Keep matching verified terminal ACKs, suppress all CREATE authorization and stop sending until retirement. An open object gets `fork_quarantined` rather than a terminal replay.

Run `node scripts/jobticket_xcheck.mjs` from the repository root to check the shared test vectors independently. Fixture seeds are public and must never be deployed.
