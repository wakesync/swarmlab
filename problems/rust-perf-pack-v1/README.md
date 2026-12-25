# Rust perf pack v1

Only give agents the directory returned by `materialize_task`. Never mount the
pack, adapter, or repository in an agent workspace. The split is an API policy,
not secrecy against readers of this public repository. The Witness uses the
pinned target as the executable specification. The independent reference is a
test witness of headroom, never a grading input or part of the prompt.

Submit complete `target.rs` source, not a diff. Preserve the signature and
semantics in its leading comment. Input length is at most 65535. Use stable
Rust 2021, `core` and the preimported `Vec` and `vec!` only. No dependencies,
imports, modules, attributes, unsafe, strings, characters, block comments,
other macros, or global state. Public inputs are `[]` and `[1,7,0,9,1]`.

Run verification only inside a disposable, offline, resource-limited Linux
Witness guest with trusted `rustc`, linker and `prlimit`. The source subset,
separate no_std crates, process limits and timeouts are defense in depth, not
a sandbox or an attestation. No cargo, build scripts or network are needed.
Local runs are exploratory only. Timing comparisons require the same compiler,
CPU and isolation conditions. Both arms use identical rlib flags and 64-byte
function and loop alignment (tested with `rustc` 1.98.0 with LLVM). The adapter
probes both alignment flags before compiling submissions. A given seed fixes inputs,
order and correctness, but not wall time. Each ABBA row sums 28 individual
call durations per arm, excluding output checks and deallocation. Each half-row
uses a fresh batch from a domain-separated SipHash-2-4 stream. The driver
rejects repeated first words across batches. Both arms share each batch. Improvement requires at least five
rows, median paired speedup >= 1.15 and lower quartile > 1.05. Short smoke
runs never confer improvement. The tree mixers are noncryptographic toys.

`verify_candidate` requires an explicit seed. The named `CALIBRATION_SEED`
is public and for local comparisons only, not protection against precomputed
answers. The Witness must pass a fresh, unpredictable nonzero 32-bit `seed` after
submission, retain `Result.seed` for replay, and not share it ahead of time.
The same seed must be used for both arms. Checks at lengths 4095, 4096, 4097
and 65535 run outside the timer, including seeded data and boundary patterns.
