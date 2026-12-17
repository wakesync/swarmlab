// rlvr-airgap (FlashProve, compilers, provers, untrusted evals).
// There are deliberately no permits: no TAP, AF_VSOCK only, default deny everywhere.
// The control plane takes outer-boundary actions (job submit, LLM spend,
// post-Witness PR) under its own principal, not under the sandbox's.
// G4 in 00-global-invariants.cedar repeats this as an explicit forbid, so a
// future permit added by mistake cannot open egress for this profile.
