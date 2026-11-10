> **ARCHIVED / SUPERCEDED.** This document is from an earlier era and is
> planned for `docs/archive/`. See `docs/archive/index.md` for the canonical
> doc set.

# GPU Diagnostic Guide for DQN Training

**Problem:** DQN training shows 0% GPU utilization

**Most Likely Cause:** The code is defaulting to **NdArray (CPU)** instead of **CUDA**!

---

## Step 1: Verify Backend Selection at Runtime

### Check what backend is actually being used

```bash
# Run with DEBUG logging to see backend selection
RUST_LOG=debug cargo run --bin train_model --features cuda -- --model dqn --backend cuda --episodes 5 2>&1 | grep -E "(Device|Backend|DIAG)" | head -30
```

### What to look for in the output:

**✅ GOOD - CUDA selected:**
```
[STAGE:DIAG] GPU DIAGNOSTIC: Device::Cuda variant selected - CUDA device: ...
Backend type name: eris::backend::Autodiff<burn::backend::Cuda<...>>
```

**❌ BAD - CPU/NdArray selected:**
```
[STAGE:DIAG] GPU DIAGNOSTIC: Device::Cpu variant selected - CPU device: ...
Backend type: Autodiff<NdArray<f32>>
```

**If you see NdArray, that's why GPU is 0% - it's running on CPU!**

---

## Step 2: Check Compiled Features

```bash
# Check what features the binary was compiled with
RUST_LOG=debug cargo run --bin train_model --features cuda -- --model dqn --episodes 1 2>&1 | grep -E "feature.*ENABLED|feature.*DISABLED"
```

### Expected output for CUDA:
```
[STAGE:OK] cuda feature: ENABLED
[STAGE:WARN]  wgpu feature: DISABLED
```

### If you see this, CUDA is NOT compiled in:
```
[STAGE:FAIL] cuda feature: DISABLED (binary compiled without CUDA support!)
```

**Fix:** Always use `--features cuda` when compiling:
```bash
cargo run --features cuda --bin train_model -- ...
```

---

## Step 3: Verify Command Line Arguments

### Check the default backend

Looking at `src/bin/train_model.rs` line 105:

```rust
/// Backend selection at runtime: cpu, wgpu, cuda, rocm
#[arg(long, default_value = "cpu")]  // ← DEFAULTS TO CPU!
backend: String,
```

**CRITICAL:** If you don't specify `--backend cuda`, it defaults to CPU!

### Correct command:
```bash
# WRONG - uses CPU by default!
cargo run --bin train_model -- --model dqn --episodes 10

# CORRECT - explicitly specifies CUDA
cargo run --features cuda --bin train_model -- --model dqn --backend cuda --episodes 10
```

---

## Step 4: Verify Training is Actually Called

Add diagnostic logging to see if `train_step` is reached.

### Check logs for these markers:

```bash
RUST_LOG=debug cargo run --features cuda --bin train_model -- --model dqn --backend cuda --episodes 5 2>&1 | grep -E "(train_step|loss\.backward|STAGE:CRITICAL)"
```

### Expected output:
```
[STAGE:CRITICAL] DQN CUDA PATH ACTIVE
[STAGE:DEBUG] train_step_gpu_native ENTRY...
[STAGE:DEBUG] Calling loss.backward()...
```

**If you DON'T see these, training isn't happening!**

---

## Step 5: Check Buffer Fill Status

Training only happens when the replay buffer has enough samples.

### Check buffer status in logs:

```bash
RUST_LOG=info cargo run --features cuda --bin train_model -- --model dqn --backend cuda --episodes 5 2>&1 | grep -E "(Warming up|Buffer|buffer_len)"
```

### What to look for:

**During warmup (no training yet):**
```
[STAGE:TIME] Warming up: 512/256 samples (200.0%) - training starts at 256
```

**After warmup (training active):**
```
Buffer: 1024/100000
```

**If buffer_len is 0 or very low, training can't happen!**

---

## Step 6: Check Training Frequency

Even with CUDA, if training frequency is too low, GPU will show 0% most of the time.

### Check training frequency in logs:

```bash
RUST_LOG=info cargo run --features cuda --bin train_model -- --model dqn --backend cuda --episodes 5 2>&1 | grep -E "(Train frequency|steps_since_last_train)"
```

### Expected:
```
Train frequency: every 4 steps after warmup
```

**If frequency is 100, training only happens every 100 steps!**
Most time is spent NOT training, so GPU shows 0%.

---

## Step 7: Quick Fix to Force CUDA

If diagnostics show NdArray is being used, force CUDA in the code.

### Temporary fix in `src/bin/train_model.rs` (around line 300):

```rust
// Bypass device selection - force CUDA
#[cfg(feature = "cuda")]
{
    use burn::backend::{Autodiff, Cuda};
    type B = Autodiff<Cuda<f32, i32>>;
    let device = burn::backend::cuda::CudaDevice::default();
    
    // Then call training with explicit types
    run_dqn_training::<B>(args, device, exploration)?;
}
```

---

## Step 8: Run the Full Diagnostic Test

```bash
#!/bin/bash
# Save as gpu_diagnostic.sh

echo "=== GPU DIAGNOSTIC TEST ==="
echo ""

echo "1. Checking compiled features..."
RUST_LOG=debug cargo run --features cuda --bin train_model -- --model dqn --episodes 1 2>&1 | grep -E "feature.*:" | head -5

echo ""
echo "2. Checking device selection..."
RUST_LOG=debug cargo run --features cuda --bin train_model -- --model dqn --backend cuda --episodes 1 2>&1 | grep -E "Device.*variant" | head -2

echo ""
echo "3. Checking backend type..."
RUST_LOG=debug cargo run --features cuda --bin train_model -- --model dqn --backend cuda --episodes 1 2>&1 | grep -E "Backend type" | head -2

echo ""
echo "4. Checking training entry..."
RUST_LOG=debug cargo run --features cuda --bin train_model -- --model dqn --backend cuda --episodes 2 2>&1 | grep -E "(train_step|loss\.backward|CRITICAL)" | head -5

echo ""
echo "5. Checking buffer status..."
RUST_LOG=info cargo run --features cuda --bin train_model -- --model dqn --backend cuda --episodes 2 2>&1 | grep -E "(Warming up|Buffer)" | head -5

echo ""
echo "=== DIAGNOSTIC COMPLETE ==="
```

Run it:
```bash
bash gpu_diagnostic.sh
```

---

## Most Likely Culprits (in order)

### Culprit #1: Running without `--features cuda` ⭐⭐⭐

```bash
# WRONG - compiles with default features (wgpu, not cuda)
cargo run --bin train_model -- --model dqn --backend cuda

# CORRECT - compiles with CUDA support
cargo run --features cuda --bin train_model -- --model dqn --backend cuda
```

**Without `--features cuda`, the CUDA backend code doesn't even compile!**

### Culprit #2: Default backend is CPU ⭐⭐

```rust
// Line 105 in train_model.rs
#[arg(long, default_value = "cpu")]  // ← Defaults to CPU!
backend: String,
```

**If you don't specify `--backend cuda`, it uses CPU!**

### Culprit #3: Buffer is empty ⭐

If buffer has 0 transitions, `train_step` returns early.

Check: `buffer_len: 0` in logs

**Fix:** Let warmup complete (default: 256 samples)

### Culprit #4: Training frequency too low ⭐

If `train_frequency` is 100, training only happens every 100 steps.

**Most time is spent NOT training, so GPU shows 0%!**

### Culprit #5: Tensors created on CPU ⭐

Even with CUDA backend, if tensors are created with `Device::Cpu`, they run on CPU.

Check in code:
```rust
// WRONG - tensor on CPU even with CUDA backend
let tensor = Tensor::from_data(data, &Device::Cpu);

// CORRECT - tensor on CUDA device
let tensor = Tensor::from_data(data, device);  // device is CUDA
```

---

## What to Report Back

When asking for help, provide:

1. **Exact command you're running:**
   ```bash
   cargo run --bin train_model -- --model dqn --episodes 10
   ```

2. **Output from feature check:**
   ```
   cuda feature: ENABLED or DISABLED?
   ```

3. **Device selection log:**
   ```
   Device::Cuda or Device::Cpu?
   ```

4. **Backend type name:**
   ```
   Contains "Cuda" or "NdArray"?
   ```

5. **Buffer status:**
   ```
   buffer_len: ?
   warmup_complete: true or false?
   ```

6. **Training entry logs:**
   ```
   Do you see "train_step_gpu_native ENTRY"?
   Do you see "Calling loss.backward()"?
   ```

---

## Quick Reference: Correct Commands

### For CUDA (NVIDIA GPU):
```bash
cargo run --features cuda --bin train_model -- --model dqn --backend cuda --episodes 100
```

### For WGPU (AMD/Intel GPU):
```bash
cargo run --features wgpu --bin train_model -- --model dqn --backend wgpu --episodes 100
```

### For CPU (no GPU):
```bash
cargo run --features cpu --bin train_model -- --model dqn --backend cpu --episodes 100
```

### With debug logging:
```bash
RUST_LOG=debug cargo run --features cuda --bin train_model -- --model dqn --backend cuda --episodes 5
```

---

## Acceptance Criteria

- [ ] User runs diagnostic commands
- [ ] Identifies if backend is NdArray vs Cuda
- [ ] Identifies if training is actually being called
- [ ] Identifies if loss.backward() is reached
- [ ] Identifies if `--features cuda` is being used
- [ ] Identifies if `--backend cuda` is being used
