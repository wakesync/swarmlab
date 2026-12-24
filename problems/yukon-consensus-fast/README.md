# `yukon-consensus-fast`

Offline problem pack for `eigenlabs/consensus-fast`, track `full`: write an asynchronous
consensus protocol in Lean 4, prove it safe and live, and minimize its simulated latency
in nanoseconds. The pack pins `https://github.com/Layr-Labs/consensus-fast-public` at
`4324f3d69b5fc155594e0782e3b9340a6e58491a`. It contains no upstream code.

## What has not been verified

- **No Lean proof has been checked and no simulation has been run for this pack.** Lean is
  not on the build host's PATH. The wrapper has only been run against a fake harness that
  writes reports in the shape the upstream source defines.
- The reference scores below are upstream's claims. They were not reproduced here.
- Running the Docker-based upstream grader inside a Firecracker guest has not been tried.

## Reference scores

| What | Score (ns) | Seeds | Source |
| --- | --- | --- | --- |
| Starter submission, hosted | 942,834,900 | secret | Yukon API `baselineScore` |
| Submission at the pinned commit, hosted best | 121,614,352 | secret | Yukon API `currentBestScore` |
| Starter submission, local | 942,923,028 | public | upstream `BASELINE.json` |

The API values are a snapshot of `https://api.yukon.org/api/challenges` taken at 2026-12-24T19:55:21Z.
The best score will go stale. No score in this table decides whether a candidate passes.
At that time the API scored against the commit pinned here, and it listed the track as
closing at 2026-12-25T01:00:00Z. The submission digests it reports match the digests
computed from the pinned files.

**There is no `baseline_metric`.** The pinned commit already contains the leading
submission. With the starter's score as baseline, an unchanged checkout would earn credit
for the whole gap. Before a campaign, measure the unmodified pinned commit with this
wrapper and use that number.

## What decides a score

1. **Proof first.** Upstream replays the submission in the Lean kernel and audits its
   axioms. Only `propext`, `Classical.choice` and `Quot.sound` are allowed. A latency
   without a `verified` report is rejected.
2. **Then the simulator.** Seven nodes, four fault behaviours, all 21 pairs of faulty
   nodes: 84 executions. The score is the worst latency of each behaviour, weighted
   40/20/20/20 and rounded up once.

The wrapper recomputes the score from the 84 reported latencies. It must equal the number
in the simulation report, the runner's stdout and `scripts/score.json`, and all of them
must carry the digest of the submission that was staged. Duplicate keys, non-integers,
NaN, infinity and anything below upstream's floor of 50,010,000 ns are rejected.

## Determinism

From reading the pinned source, a score depends only on the submission, the profile and
the seeds. The network has a constant delay and no random loss, and compute time comes
from a cost table. Host speed can fail a run through a time limit but does not enter the
latency.

- Local runs, and so this pack, use the public seeds derived from `master_seed` 20261111.
- The hosted leaderboard derives its seeds from a key that is secret until the challenge
  ends. **A local score is not a leaderboard score.** The wrapper accepts public-seed
  reports only.

The wrapper pins upstream's contract and profile digests, plus one digest over all 345
files outside `submission/`.

## Editable files

Only `submission/Solution.lean` and `submission/ConsensusCandidate/**/*.lean`. Everything
else is frozen. PatchGuard ignores case, so a path such as `Submission/Solution.lean` gets
past it. The wrapper then rejects it, because the frozen-tree digest no longer matches.

The wrapper also refuses a short list of words, such as `sorry` and `axiom`, anywhere in a
Lean file, comments included. This is an early filter and proves nothing. **The kernel
replay and the axiom audit are the authority.**

Upstream also bans hard-coded answers and recognition of benchmark cases. No automated
check here detects that, so a person must review a candidate before trusting its score.

## Building the guest image

Not yet done. Upstream needs Linux x86_64, a non-root user with Docker access and 10 GiB of
memory for its containers.

1. Check out the pinned commit at `/srv/consensus-fast`, owned by the grading user. The
   path is fixed: upstream records it during setup and will not grade from another one.
2. With network access, run `PYTHONDONTWRITEBYTECODE=1 bash scripts/setup.sh` there. Stray
   `__pycache__` directories fail the frozen-tree check.
3. Install `verify_wrapper.py` at `/srv/swarmlab-verifier/`, owned by root, and compare its
   digest with `lock.json`.
4. Leave `CONSENSUS_SEED_KEY` and all GitHub and Yukon credentials out of the image.
5. Boot without network and run the wrapper on the unmodified commit, twice. Both runs must
   print the same line.

The checkout must stay writable, because upstream writes its reports there. Only one run
can use it at a time.

## Exit codes

`0` prints one JSON line. `1` means rejected. `3` means upstream could not grade on this
host; the Witness records any nonzero exit as a failed attempt, so check stderr before
blaming the candidate.

## No external submissions

Do not run `yukon submit` or open upstream PRs from SwarmLab. Both need explicit human
approval.
