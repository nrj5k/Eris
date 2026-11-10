> **ARCHIVED / SUPERCEDED.** This document is from an earlier era and is
> planned for `docs/archive/`. See `docs/archive/index.md` for the canonical
> doc set.

# AMD Radeon 780M (iGPU) Optimization Guide

This guide provides optimal settings for training on AMD integrated GPUs using the WGPU backend.

## Environment Variables

Set these before running training:

```bash
# WGPU task parallelism - tune based on your CPU cores
export BURN_WGPU_MAX_TASKS=64        # Try: 32, 64, 128

# CubeCL autotuning level (0=off, 1=fast, 2=balanced, 3=exhaustive)
export CUBECL_AUTOTUNE_LEVEL=2

# Enable profiling (optional, for debugging)
# export CUBECL_DEBUG_OPTION=profile

# WGPU backend selection
export WGPU_BACKEND=vulkan
```

## Recommended Batch Sizes

For AMD 780M (12-16GB shared memory):

| Batch Size | Memory | Speed | Recommendation |
|------------|--------|-------|----------------|
| 16K        | ~4GB   | Fast  | ✅ Safe default |
| 32K        | ~8GB   | Good  | ✅ Sweet spot |
| 64K        | ~16GB  | Varies| ⚠️ Test first |
| 128K       | ~32GB  | Slower| ❌ Likely OOM |

**Optimal: 32K-48K** for best throughput without OOM.

## SPIR-V Backend (15-30% speedup)

Enable the SPIR-V backend for significant performance gains on AMD:

```bash
# Build with SPIR-V support
cargo build --release --features wgpu-spirv

# Run with SPIR-V
./target/release/train_model --backend wgpu ...
```

## Loss Sync Frequency

Increase to reduce GPU→CPU stalls:

```rust
// In your trainer config:
TrainingConfig {
    loss_sync_freq: 500,  // Was: 10 or 100
    // ...
}
```

## Performance Checklist

- [ ] Using batch size 32K or higher
- [ ] loss_sync_freq set to 500+
- [ ] BURN_WGPU_MAX_TASKS=64
- [ ] SPIR-V feature enabled
- [ ] Release build (cargo build --release)

## Expected Performance

With all optimizations:
- Training step: 10-30ms (was: 190-3365ms)
- GPU utilization: 70-85%
