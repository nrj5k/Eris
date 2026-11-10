> **ARCHIVED / SUPERCEDED.** This document is from an earlier era and is
> planned for `docs/archive/`. See `docs/archive/index.md` for the canonical
> doc set.

# GPU 0% Utilization - Root Cause Analysis

## Code Analysis Findings

After examining the codebase, I've identified the **exact reasons** why DQN shows 0% GPU utilization.

---

## 🔴 CRITICAL FINDING #1: Default Backend is CPU

**File:** `src/bin/train_model.rs`, Line 105

```rust
/// Backend selection at runtime: cpu, wgpu, cuda, rocm
#[arg(long, default_value = "cpu")]  // ← DEFAULTS TO CPU!
backend: String,
```

**Impact:** If you run the command WITHOUT `--backend cuda`, it uses CPU!

**Wrong command:**
```bash
cargo run --bin train_model -- --model dqn --episodes 100
# ↑ Uses CPU by default!
```

**Correct command:**
```bash
cargo run --features cuda --bin train_model -- --model dqn --backend cuda --episodes 100
# ↑ Explicitly specifies CUDA
```

---

## 🔴 CRITICAL FINDING #2: CUDA Feature Must Be Enabled

**File:** `Cargo.toml`, Lines 24-30

```toml
cuda = [
  "burn/cuda",
  "burn/autodiff",
  "burn/train",
  "burn/dataset",
  "burn/fusion",
]
```

**Impact:** Without `--features cuda`, the CUDA backend code doesn't compile!

The binary will use the default features (`wgpu`, `parallel`), not CUDA.

**Check compiled features:**
```bash
RUST_LOG=debug cargo run --features cuda --bin train_model -- --model dqn --episodes 1 2>&1 | grep "feature"
```

**Expected output:**
```
[STAGE:OK] cuda feature: ENABLED
```

**If you see this, CUDA is NOT compiled:**
```
[STAGE:FAIL] cuda feature: DISABLED (binary compiled without CUDA support!)
```

---

## 🔴 CRITICAL FINDING #3: Dispatch Macro Selects Backend

**File:** `src/utils/macros.rs`, Lines 44-73

The `dispatch_training!` macro matches on the `Device` enum:

```rust
#[macro_export]
macro_rules! dispatch_training {
    ($device:expr, |$backend:ident, $dev:ident| $body:expr) => {
        match $device {
            #[cfg(feature = "cpu")]
            $crate::device::Device::Cpu($dev) => {
                type $backend = Autodiff<NdArray<f32>>;  // ← CPU!
                $body
            }
            #[cfg(feature = "cuda")]
            $crate::device::Device::Cuda($dev) => {
                type $backend = Autodiff<Cuda<f32, i32>>;  // ← CUDA!
                $body
            }
            // ... other backends
        }
    };
}
```

**Impact:** The backend type `B` is determined by which `Device` variant is selected.

If `Device::Cpu` is selected → `B = Autodiff<NdArray<f32>>` → **Runs on CPU!**

---

## 🔴 CRITICAL FINDING #4: Device Selection Happens at Runtime

**File:** `src/device.rs`, Lines 18-29

```rust
pub fn from_str(s: &str) -> Option<Self> {
    match s.to_lowercase().as_str() {
        #[cfg(feature = "cpu")]
        "cpu" => Some(Device::Cpu(burn::backend::ndarray::NdArrayDevice::default())),
        #[cfg(feature = "cuda")]
        "cuda" => Some(Device::Cuda(burn::backend::cuda::CudaDevice::default())),
        // ...
        _ => None,
    }
}
```

**Impact:** The device is selected based on the `--backend` argument.

If `--backend cuda` is NOT provided, it defaults to `"cpu"` (see Finding #1).

---

## 🔴 CRITICAL FINDING #5: Training Only Happens After Warmup

**File:** `src/bin/train_model.rs`, Lines 512-520

```rust
let buffer_len = agent.buffer.len();
let warmup_threshold = agent.warmup_batch_size;
if !agent.warmup_complete && buffer_len < warmup_threshold {
    if total_steps % 100 == 0 {
        tracing::info!(
            "[STAGE:TIME] Warming up: {}/{} samples ({:.1}%) - training starts at {}",
            buffer_len,
            warmup_threshold,
            100.0 * buffer_len as f32 / warmup_threshold as f32,
            warmup_threshold
        );
    }
    continue; // Skip training until we have enough for warmup batch
}
```

**Impact:** During warmup, NO training happens!

If `warmup_batch_size = 256` and you only run 10 episodes with 10 steps each, you only collect 100 samples → **No training!**

**Check warmup status:**
```bash
RUST_LOG=info cargo run --features cuda --bin train_model -- --model dqn --backend cuda --episodes 10 2>&1 | grep "Warming up"
```

---

## 🔴 CRITICAL FINDING #6: Training Frequency Affects GPU Usage

**File:** `src/bin/train_model.rs`, Line 523

```rust
let steps_since_last_train = if agent.warmup_complete { 4 } else { 1 };
```

**Impact:** After warmup, training only happens every 4 steps.

If each step takes 10ms and training takes 100ms:
- 3 steps × 10ms = 30ms (no training)
- 1 training step = 100ms (GPU active)
- **GPU utilization: 100ms / 130ms = 77%**

But if training frequency is 100:
- 99 steps × 10ms = 990ms (no training)
- 1 training step = 100ms (GPU active)
- **GPU utilization: 100ms / 1090ms = 9%**

**If frequency is too high, GPU shows ~0% most of the time!**

---

## 🎯 ROOT CAUSE SUMMARY

The most likely reasons for 0% GPU utilization are:

### 1. Running without `--features cuda` (MOST COMMON) ⭐⭐⭐

```bash
# WRONG - compiles without CUDA support
cargo run --bin train_model -- --model dqn --episodes 10

# CORRECT
cargo run --features cuda --bin train_model -- --model dqn --backend cuda --episodes 10
```

### 2. Running without `--backend cuda` (VERY COMMON) ⭐⭐

```bash
# WRONG - defaults to CPU
cargo run --features cuda --bin train_model -- --model dqn --episodes 10

# CORRECT
cargo run --features cuda --bin train_model -- --model dqn --backend cuda --episodes 10
```

### 3. Warmup not complete (COMMON) ⭐

```bash
# WRONG - too few episodes to complete warmup
cargo run --features cuda --bin train_model -- --model dqn --backend cuda --episodes 2

# CORRECT - enough episodes to collect warmup samples
cargo run --features cuda --bin train_model -- --model dqn --backend cuda --episodes 50
```

### 4. Training frequency too high (LESS COMMON)

Check in code: `train_frequency` in `GpuTrainingCoordinator`

If it's > 10, GPU will show low utilization.

---

## ✅ VERIFICATION STEPS

Run this diagnostic sequence:

```bash
# Step 1: Check features
RUST_LOG=debug cargo run --features cuda --bin train_model -- --model dqn --episodes 1 2>&1 | grep "cuda feature"

# Step 2: Check device selection
RUST_LOG=debug cargo run --features cuda --bin train_model -- --model dqn --backend cuda --episodes 1 2>&1 | grep "Device.*variant"

# Step 3: Check training entry
RUST_LOG=debug cargo run --features cuda --bin train_model -- --model dqn --backend cuda --episodes 10 2>&1 | grep "train_step\|loss\.backward"

# Step 4: Check buffer status
RUST_LOG=info cargo run --features cuda --bin train_model -- --model dqn --backend cuda --episodes 10 2>&1 | grep "Warming up\|Buffer"
```

---

## 📋 CORRECT COMMAND TEMPLATE

```bash
# For NVIDIA GPU:
RUST_LOG=info \
  cargo run --features cuda --bin train_model -- \
    --model dqn \
    --backend cuda \
    --episodes 100 \
    --batch-size 2048 \
    --num-envs 16 \
    --buffer-capacity 100000

# For debugging:
RUST_LOG=debug \
  cargo run --features cuda --bin train_model -- \
    --model dqn \
    --backend cuda \
    --episodes 10
```

---

## 📊 EXPECTED LOG OUTPUT (CUDA ACTIVE)

```
[STAGE:DIAG] GPU DIAGNOSTIC: Compiled features:
  [STAGE:OK] cuda feature: ENABLED
[STAGE:DIAG] GPU DIAGNOSTIC: Device::Cuda variant selected - CUDA device: ...
Using backend: cuda ✓
=== Training Model: dqn ===
Creating 16 parallel environments...
[STAGE:TIME] Warming up: 256/256 samples (100.0%) - training starts at 256
[STAGE:CRITICAL] DQN CUDA PATH ACTIVE
[STAGE:DEBUG] train_step_gpu_native ENTRY...
[STAGE:DEBUG] Calling loss.backward()...
```

---

## 📊 EXPECTED LOG OUTPUT (CPU - WRONG!)

```
[STAGE:DIAG] GPU DIAGNOSTIC: Compiled features:
  [STAGE:FAIL] cuda feature: DISABLED (binary compiled without CUDA support!)
[STAGE:DIAG] GPU DIAGNOSTIC: Device::Cpu variant selected - CPU device: ...
Using backend: cpu ✓
=== Training Model: dqn ===
# No CUDA path active - running on CPU!
```

---

## 🔧 QUICK FIX

If you're seeing 0% GPU, try this command:

```bash
RUST_LOG=debug cargo run --features cuda --bin train_model -- --model dqn --backend cuda --episodes 50 --batch-size 2048 --num-envs 16
```

**Watch for these in the output:**
1. `cuda feature: ENABLED`
2. `Device::Cuda variant selected`
3. `DQN CUDA PATH ACTIVE`
4. `train_step_gpu_native ENTRY`
5. `Calling loss.backward()`

If any of these are missing, that's your problem!
