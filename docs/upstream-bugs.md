# Known upstream bugs

This file tracks confirmed upstream bugs that affect eris builds and require
workarounds in this repo. Re-review each entry whenever burn/cubecl is updated.

## burn-cubecl-fusion 0.22.1 — fused-matmul autotune candidate OOB on SM86 (workaround: fusion disabled)

### Symptom

Deterministic CUDA failure at the first training step: `cuModuleLoadData failed
with status 700` cascade plus "device is poisoned"; the panic surfaces at the
first post-train-step sync (e.g. `dqn_policy.rs` loss read). CPU and wgpu builds
are unaffected.

### Root cause (verified 2026-11-10/11)

The fused-matmul autotune benchmark in `burn_cubecl_fusion` 0.22.1 (cubek-matmul
0.3.1) launches a candidate (`matmul_entry_lhs_f32_lhs_size_4_rhs_f32_rhs_size_2...`,
family hash `0f5976e8`) that performs an invalid `__global__` read ~12.7 GB past
a 512-byte allocation while being benchmarked. The asynchronous illegal address
poisons the CUDA context, so every later cuModuleLoadData returns 700.

### Evidence chain

- A/B on identical forensically-sane tensors — same operation sequence, per-phase
device syncs PASS, deep-async enqueue FAIL.
- compute-sanitizer: same kernel + instruction offset, launched from the autotune
benchmark thread, on the passing arm's data.
- Bisect: reproduces at the burn 0.21 → 0.22.1 migration commit itself (`8f53890`)
— predates all Nov-10 eris changes.
- Driver forensics: no driver/machine change in the window (Slackware, uptime
since 2026-08-31).
- Pre-tune cache workaround REFUTED: deep-async fusion contexts create
tune keys that shallow syncs cannot pre-populate.
- `CUBECL_AUTOTUNE_LEVEL=minimal` is insufficient; no `Off` level exists.

### Workaround (active)

`"burn/fusion"` is removed from all backend feature lists in `Cargo.toml` (see
the block comment there). The non-fused matmul path is verified clean and is what
v6-era CUDA runs use. Cost: no kernel fusion on wgpu/rocm builds either, until
re-added.

### Re-add conditions

Re-enable per backend only after a burn/cubecl release fixes the autotune-bench
fused-matmul OOB. At the time of writing, candidate references include
burn#6253, #6451, #5352 and cubecl#1531, but none match this exact signature.
After re-enabling, re-run the CUDA smoke.

### Verification artifacts (may be ephemeral)

- Session logs under `logs-v6/smoke/` (gitignored).
- `/tmp/opencode/cuda_verify/` (transient; complete C-series A/B, sanitizer
output, bisect table, and Probe E pre-tune refutation).
- Reproduction recipe: any deep-async first train step with m=256 matmuls, e.g.
`--model dqn --backend cuda --episodes 2 --num-envs 4 --max-steps 200
--batch-size 256 --warmup-batch-size 256` on a fusion-enabled build.

## v6-era benchmark notes

v6 (2026-11-11) collected fusion-free on burn 0.22.1. Era-specific caveats live
in `results-cuda-v6/README.md` (gitignored). The light-loop trio reproduced v5
hit-rates exactly, confirming pipeline determinism across eras; the dqn hit-rate
rose with the honest multi-layer net (decision #3).
