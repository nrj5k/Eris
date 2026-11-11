---
name: Rust Burn GPU Debug
description: Restart-resilient GPU/upstream-bug diagnosis methodology for Rust ML workspaces on the Burn/cubecl stack (cuda/wgpu/rocm backends) — unmask the real fault behind context-poisoned CUDA errors (cuModuleLoadData 700, "device is poisoned"), isolate with sync-depth A/B, match kernels+offsets under compute-sanitizer, bisect via git worktrees, close the loop with driver forensics, and find feature-surface workarounds. Use when a GPU run dies on an async fault and the question is caller code vs upstream kernel vs environment.
---

# Rust Burn GPU Debug

A repeatable, restart-resilient methodology for diagnosing GPU failures in
Rust ML workspaces built on Burn + cubecl. Validated on the eris Burn 0.22.1
workspace: the burn-cubecl-fusion 0.22.1 fused-matmul autotune OOB on SM86
(RTX 3060), diagnosed 2026-11-10/11 across Probes A/B/C/E; the workaround
(drop `burn/fusion`) verified end-to-end — deterministic smoke pass, 7/7 v6
benchmark collection, full workspace gate green (655/0/55).

## The core discipline: symptom vs mechanism

`cuModuleLoadData error 700` at kernel-load time is a **symptom**, not the
fault. An async kernel-execution OOB earlier in the queue poisons the CUDA
context; every later driver call then fails identically (700, "device is
poisoned"), and the panic surfaces at the **first sync after the enqueue** —
typically the loss `into_data()` read after the first train step. Never debug
from the surfaced panic line; move the error to the real culprit:

```bash
CUDA_LAUNCH_BLOCKING=1 <binary>              # error moves from load-time to the faulting launch
compute-sanitizer --tool memcheck <binary>  # names kernel + instruction offset + OOB address
```

Note which call is the first sync-after-enqueue — it explains why earlier
synced phases (e.g. 64 action-selection iterations) survived and the panic
landed where it did.

Tool quirks seen in the wild: the compute-sanitizer top-level wrapper can be
broken (bad relative exec path) — invoke the `extras/` binary directly; cudarc
`build.rs` may reject a too-new toolkit — `CUDARC_CUDA_VERSION=13040` is the
documented env override to build against an older CUDA minor.

## Phase 0 — Inventory before any probe (restart resilience)

Long campaigns outlive their sessions. Before the first probe, and after ANY
restart:

1. Read prior artifacts FIRST: RESULTS.md, sanitizer logs, run logs, the
   reproducer source. The cheapest probe is the one already run — re-reading
   can pin the mechanism before a single new GPU run.
2. Write the probe plan into RESULTS.md before executing it.
3. **Checkpoint every probe result to RESULTS.md on disk BEFORE starting the
   next probe.** If the session dies, the next session inventory-then-resumes
   from the file instead of redoing work.
4. Sibling/parallel sessions reconcile via the shared RESULTS.md: append-only
   sections, and an explicit reconciliation note when both sessions touched the
   same arm or the same log path (e.g. one overwrote the other's
   `B_8f53890_smoke.log` — the surviving file is whichever run wrote last).
5. Kill stale-plan traps: a prior session's note that builds are "still
   mid-compile" may be wrong (check binary mtimes / dead flock files — flock
   dies with the process). Re-verify, then annotate the correction in
   RESULTS.md.

## Phase 1 — Sync-depth A/B isolation (the decisive probe)

Same tensors + same op sequence; vary ONLY the sync depth:

- **Per-phase device syncs** (heartbeat sync after each phase: q forward,
  target forward, gather, max_dim, Bellman, MSE, backward, optimizer step,
  loss read) → **PASS**.
- **Deep-async enqueue** (no intermediate syncs; first sync = final loss
  read, mirroring production) → **FAIL** with the 700-poison signature.

Reading the result:

- PASS on the synced arm ⇒ the caller's data/shape code is **exonerated**.
  Print tensor forensics during the PASS arm (shapes, dtypes, NaN/inf counts,
  value ranges, out-of-range counts, raw dumps to disk) — this is the proof
  the inputs are sane.
- FAIL only on the deep-async arm ⇒ an **async-path kernel** is at fault.
  Check the host backtrace for the autotune bench thread
  (`cubecl_runtime::tune::tune_benchmark::sample_once/warmup_once -> ...
  ::tune_fused`): the OOB fires inside the AUTOTUNE BENCHMARK, not the
  caller's op.
- Kill the confound: re-run the PASS arm with the forensics readback disabled
  — if it still passes, the readback sync (not the data display) is not the
  differentiator; sync depth alone is.

A third arm worth one run: same hand-rolled ops with ZERO intermediate syncs
(no forensics, no heartbeats). If it fails with the identical signature, the
mechanism is nailed — production's "coordinator interaction" is just "any
caller that enqueues the standard train step without intermediate syncs".

## Phase 2 — Kernel+offset matching under compute-sanitizer

Same kernel name AND instruction offset across reproducer and production ⇒
**same bug, not two** (e.g. `matmul_entry_..._d4fade47+0x5f50` in the
hand-rolled arm vs the original production sanitizer hit). Note the OOB
geometry — a ~12.7 GB global read past a 512-byte allocation is a wild read
that only faults when it lands on unmapped pages. Therefore:

- Pass/fail varies with **VA layout**, not code correctness.
- "It worked last week" is layout luck until proven otherwise — a past pass
  on a wild-reading kernel is not evidence of correct code.

## Phase 3 — Time-travel bisection via git worktrees

Build per commit in `git worktree`s, smoke each with identical flags on
today's machine (fresh autotune DB, GPU idle, no concurrent CUDA):

```bash
git worktree add /tmp/opencode/bisect-<sha> <sha>
cd /tmp/opencode/bisect-<sha>
CUDARC_CUDA_VERSION=13040 cargo build --release --features cuda
./target/release/train_model --model dqn --backend cuda <exact smoke flags>
```

Findings this produces (all validated in the eris case):

- If the **first-failing commit is the dependency migration itself** (8f53890
  = burn 0.21→0.22.1), the team's subsequent refactors are **exonerated** —
  the bug predates them and was latent since the code path arrived.
- The migration commit is where to check what actually changed in the faulting
  path (the burn-cubecl-fusion autotune stack entered the dep tree there).
- **Sandwich rule**: a commit bracketed by two identically-failing neighbors
  with no GPU/op-relevant delta may be left untested (e3e8854 was).
- Worktree smokes may persist NO autotune DB (cubecl base-dir discovery
  rejects worktree layouts, `.git`-as-file) ⇒ they are fresh-DB runs; the
  repo-root `target/environment` DB stays untouched.
- A solo rerun of one arm with the GPU quiet is cheap insurance against
  GPU-contention confounds when siblings overlap.

## Phase 4 — Environment forensics to close the loop

Prove nothing environmental changed in the suspect window:

- **Kernel module**: `/proc/modules` (e.g. `nvidia_uvm "Live ... (PO)"` =
  permanent since load), module build date, machine uptime since boot — no
  reboot ⇒ no module reload in the window.
- **Userspace driver + toolkit install dates**: identify the package system
  FIRST (Slackware: `/var/log/packages` + mtimes, NOT dpkg/apt — those logs
  are empty and would fake "no activity").
- **JIT cache** (`~/.nv/ComputeCache`): heavy smoke activity churns it
  normally; prove it outcome-neutral by clearing and re-running — identical
  result ⇒ cache state is not a variable.

## Phase 5 — Workaround discovery on the feature surface

Grep the dependency tree for the crate owning the faulting path, then check
whether the workspace **opts into it via a cargo feature**:

```bash
cargo tree --features cuda -e normal | grep -i fusion
```

If the faulting crate is feature-gated (here: `burn/fusion` enables
burn-cubecl-fusion), dropping the feature eliminates the entire blast radius
**without patching or vendoring** — justified by the A/B evidence that the
non-fused path is clean. Verify end-to-end before declaring victory:

1. Feature absent at resolve level (`cargo tree` grep: no match).
2. Full rebuild; the previously-100%-fatal smoke invocation now passes
   deterministically (exit 0, trains, loss sane).
3. Precise log greps: `"status 700"`, `"device is poisoned"`, the culprit
   kernel hash family (e.g. `0f5976e8`) — all absent. (A loose bare-`700`
   grep matched 1045 numeric false-positives; be precise.)
4. Full workspace gate (fmt / check / clippy / test) before committing.

Refuted alternatives — do NOT retry (mechanisms recorded):

- **Pre-tune-cache warming**: the deep-async path builds DIFFERENT fusion
  contexts than the shallow-sync path (different num_out_buffers/num_ops ⇒
  different tune keys), so shallow-sync warm steps cannot pre-populate the
  deep path's key set — inherently uncacheable. Probe E refuted it; the deep
  run persisted nothing and crashed during fresh tuning of an uncached key.
- **`CUBECL_AUTOTUNE_LEVEL=minimal`**: no `Off` level exists
  (minimal|balanced|extensive|full) — the autotune bench still runs.
- **Per-phase syncs in prod code**: proven to pass, but perf-distorting and
  benchmark-invalidating; only acceptable as a temporary unblock.

## Phase 6 — Durable record hygiene

When evidence lives in gitignored dirs (`results-*/`, `logs-*/`) or `/tmp`,
the story must survive in tracked artifacts:

- Write the full entry — symptom, root cause, evidence chain, active
  workaround, re-enable conditions, reproduction recipe, ephemeral-artifact
  pointers marked transient — into a **tracked doc**: worked example
  `docs/upstream-bugs.md`.
- Put the story in the **commit message** too (worked example: commit
  84ba694), so `git log` carries it even if docs move.
- Re-enable conditions should name candidate upstream PRs/issues to watch and
  require re-running the smoke after re-enabling.

## Worked example (validated)

eris (Burn 0.22.1, RTX 3060 SM86, driver 595.84): deterministic first-train-
step death — `cuModuleLoadData 700` cascade, panic at the loss read
(`dqn_policy.rs:483`). The chain that closed it:

1. C-series A/B on forensically-sane tensors (per-phase syncs PASS, deep-async
   enqueue FAIL) → caller data exonerated, async-path kernel convicted.
2. C3 sanitizer → same kernel name + instruction offset in both paths, OOB
   launched from the autotune bench thread (~12.7 GB past a 512 B alloc).
3. Probe B worktree bisect → first-fails = 8f53890 (the burn 0.22.1
   migration itself); Nov-10 refactors exonerated; "worked Nov 7" = VA-layout
   luck on a wild read.
4. Probe A → no driver/machine change in the window (Slackware pkg logs,
   uptime since 2026-08-31; JIT cache outcome-neutral).
5. Probe E → pre-tune workaround refuted (deep-async fusion contexts are
   uncacheable).
6. Workaround → `burn/fusion` dropped from backend features; smoke passes
   deterministically, 7/7 v6 collection, gates 655/0/55.

Evidence: `/tmp/opencode/cuda_verify/RESULTS.md`, `docs/upstream-bugs.md`,
commits 84ba694/36e82d4.

## Rules

- Never debug from the surfaced panic line — unmask the faulting launch first
  (`CUDA_LAUNCH_BLOCKING=1`, then compute-sanitizer memcheck).
- Vary ONE variable per probe arm; sync depth is the decisive axis for
  async-poison signatures.
- Same kernel name AND instruction offset = same bug. Say so explicitly when
  they differ.
- Checkpoint every probe result to RESULTS.md before starting the next probe;
  after a restart, inventory-then-resume.
- A wild OOB read's pass/fail varies with VA layout — a past pass is not
  proof of correct code, and a sudden failure is not proof of a recent
  regression. Bisect before blaming recent refactors.
- Check the package system before trusting "no activity" from empty logs
  (Slackware ≠ dpkg/apt).
- Before patching or vendoring an upstream crate, check whether the workspace
  opts into it via a cargo feature — dropping a feature can erase the blast
  radius.
- Record refuted workarounds WITH their mechanisms so they are never retried.
- Log greps must be precise ("status 700", "device is poisoned", kernel hash);
  loose numeric patterns produce thousands of false positives.
- When evidence is ephemeral (gitignored, /tmp), write the story into a
  tracked doc + the commit message.
