//! Hybrid CPU/GPU Ring Buffer for Experience Replay
//!
//! This module provides `HybridRingBuffer`, which stores transitions on CPU
//! and converts to GPU tensors only during sampling. This matches Metis's
//! proven pattern and eliminates VRAM leaks from `slice_assign` operations.
//!
//! ## Design
//!
//! - **CPU Storage**: Transitions stored as `Vec<f32>` (no GPU memory)
//! - **GPU Conversion**: Only happens during `sample_batch()` (once per batch)
//! - **O(1) Push**: No GPU allocations during push operations
//! - **No VRAM Leak**: Memory stays constant during training

use crate::utils::backend_diagnostics::{detect_backend, log_backend_info};
use crate::utils::timing::OneTimeDiag;
use burn::tensor::Device;
use burn::tensor::{Tensor, TensorData};
use burnme_rly::buffer::BufferOps;
use burnme_rly::buffer::{TensorTransitionBatch, Transition};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use std::sync::atomic::{AtomicU64, Ordering};
use tracing;

/// Thread-safe global seed used by this buffer's sampling and `fill_random`.
///
/// Defaults to 0. The public setter mirrors the one in `burnme_rly::buffer` so
/// both crates can be seeded independently or with the same value.
static ERIS_SAMPLING_SEED: AtomicU64 = AtomicU64::new(0);

thread_local! {
    /// Per-thread draw counter: each sampling call advances it, making
    /// successive draws differ while staying bit-reproducible run-to-run
    /// (sequential training = deterministic call order).
    static SAMPLING_CALL: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Set the global deterministic seed used by this hybrid buffer.
///
/// Re-exported from `burnme_rly::buffer` is also available; calling either sets
/// the seed for the corresponding crate. Call both in `train_model.rs` with the
/// same CLI seed for full determinism.
pub fn set_sampling_seed(seed: u64) {
    ERIS_SAMPLING_SEED.store(seed, Ordering::Relaxed);
    SAMPLING_CALL.with(|c| c.set(0));
    // Keep burnme-rly buffers consistent when callers use the eris entrypoint.
    burnme_rly::buffer::set_sampling_seed(seed);
}

/// Set the sampling seed for a training run with a seed-0 guard.
///
/// Only seed 0 can produce derived==0 (multiplication by the odd
/// golden-ratio constant is injective on u64), so guard just seed 0 —
/// all nonzero seeds keep their exact derived values.
pub fn set_sampling_seed_for_run(seed: u64) {
    let derived = seed.wrapping_mul(0x9E37_79B9);
    let derived = if derived == 0 { 0x9E37_79B9 } else { derived };
    set_sampling_seed(derived);
}

/// Public accessor used by the CPU-side epsilon-greedy paths in `train_model.rs`
/// so they share the same deterministic sequence as buffer sampling.
#[inline]
pub fn sampling_seed() -> u64 {
    ERIS_SAMPLING_SEED.load(Ordering::Relaxed)
}

/// Advance the draw counter and return an RNG seeded for THIS draw.
///
/// Replaces the per-call `seed_from_u64(sampling_seed())` reseed that
/// froze batch composition once the buffer saturated. The seed-0
/// escape hatch (entropy) is preserved.
#[inline]
fn sampling_rng_advanced() -> StdRng {
    let n = SAMPLING_CALL.with(|c| {
        let v = c.get();
        c.set(v.wrapping_add(1));
        v
    });
    StdRng::seed_from_u64(sampling_seed().wrapping_add(n))
}

/// Create a deterministic RNG seeded from the global sampling seed.
///
/// The returned RNG advances a per-thread draw counter so that successive
/// calls produce distinct (but run-reproducible) samples.
#[inline]
pub fn sampling_rng() -> StdRng {
    sampling_rng_advanced()
}

/// Hybrid buffer: stores transitions on CPU, converts to GPU only on sampling
/// This matches Metis's proven pattern - no VRAM leaks!
pub struct HybridRingBuffer {
    // CPU-side storage (no VRAM leak!)
    states: Vec<Vec<f32>>,
    actions: Vec<usize>,
    rewards: Vec<f32>,
    next_states: Vec<Vec<f32>>,
    dones: Vec<bool>,

    head: usize,
    size: usize,
    capacity: usize,
    state_dim: usize,
}

impl HybridRingBuffer {
    /// Create a new hybrid ring buffer with CPU storage
    ///
    /// # Arguments
    /// * `capacity` - Maximum number of transitions to store
    /// * `state_dim` - Dimension of state vectors
    pub fn new(capacity: usize, state_dim: usize) -> Self {
        // KISS/DRY + invariant-suite finding 1 (2026-11-11): fail fast at construction
        // (was: opaque index-out-of-bounds panic at first push; burnme already guards this).
        assert!(
            capacity > 0,
            "HybridRingBuffer capacity must be > 0 (got {capacity})"
        );
        Self {
            states: Vec::with_capacity(capacity),
            actions: Vec::with_capacity(capacity),
            rewards: Vec::with_capacity(capacity),
            next_states: Vec::with_capacity(capacity),
            dones: Vec::with_capacity(capacity),
            head: 0,
            size: 0,
            capacity,
            state_dim,
        }
    }

    /// Push transition - truly O(1), NO GPU allocations!
    ///
    /// This is the key difference from `TensorRingBuffer`:
    /// - No tensor creation
    /// - No GPU memory allocation
    /// - No slice_assign operations
    ///
    /// # Arguments
    /// * `state` - Current state vector
    /// * `action` - Action index
    /// * `reward` - Reward value
    /// * `next_state` - Next state vector
    /// * `done` - Episode termination flag
    pub fn push(
        &mut self,
        state: Vec<f32>,
        action: usize,
        reward: f32,
        next_state: Vec<f32>,
        done: bool,
    ) {
        if self.states.len() < self.capacity {
            // Buffer not full yet, just append
            self.states.push(state);
            self.actions.push(action);
            self.rewards.push(reward);
            self.next_states.push(next_state);
            self.dones.push(done);
        } else {
            // Circular buffer - overwrite at head
            self.states[self.head] = state;
            self.actions[self.head] = action;
            self.rewards[self.head] = reward;
            self.next_states[self.head] = next_state;
            self.dones[self.head] = done;
        }

        self.head = (self.head + 1) % self.capacity;
        self.size = (self.size + 1).min(self.capacity);
    }

    /// Push a batch of transitions efficiently.
    ///
    /// Since push() is O(1) with CPU Vecs, this is O(batch_size) with zero GPU allocations.
    ///
    /// # Arguments
    /// * `states` - Vector of state vectors
    /// * `actions` - Vector of action indices
    /// * `rewards` - Vector of reward values
    /// * `next_states` - Vector of next state vectors
    /// * `dones` - Vector of episode termination flags
    pub fn push_batch(
        &mut self,
        states: Vec<Vec<f32>>,
        actions: Vec<usize>,
        rewards: Vec<f32>,
        next_states: Vec<Vec<f32>>,
        dones: Vec<bool>,
    ) {
        let batch_size = states.len();
        for i in 0..batch_size {
            self.push(
                states[i].clone(),
                actions[i],
                rewards[i],
                next_states[i].clone(),
                dones[i],
            );
        }
    }

    /// Sample batch - convert to GPU tensors ONLY HERE
    ///
    /// This is where GPU allocation happens - once per batch, not per push.
    /// The conversion cost is amortized over the entire batch.
    ///
    /// # Arguments
    /// * `batch_size` - Number of transitions to sample
    /// * `device` - GPU device for tensor creation
    ///
    /// # Returns
    /// `Some(TensorTransitionBatch)` if enough samples, `None` otherwise
    pub fn sample_batch(
        &self,
        batch_size: usize,
        device: &Device,
    ) -> Option<TensorTransitionBatch> {
        self.sample_batch_with_seed(batch_size, device, None)
    }

    /// Sample a random batch with an explicit per-call seed.
    ///
    /// If `seed` is `Some`, the batch is sampled using a fresh RNG seeded from
    /// that value, independent of the process-global sampling seed. This is
    /// deterministic per call and does not advance any shared draw counter.
    /// If `seed` is `None`, the global sampling seed is used (counter-advanced
    /// for reproducible training runs).
    pub fn sample_batch_with_seed(
        &self,
        batch_size: usize,
        device: &Device,
        seed: Option<u64>,
    ) -> Option<TensorTransitionBatch> {
        tracing::debug!(
            "sample_batch() called: batch_size={}, buffer_len={}",
            batch_size,
            self.size
        );
        tracing::debug!("sample_batch backend: {:?}", detect_backend(device));

        // GPU DIAGNOSTIC: One-time device verification using utility
        static DIAG: OneTimeDiag = OneTimeDiag::new();

        if DIAG.should_print() {
            log_backend_info("HybridRingBuffer::sample_batch", device);
        }

        if self.size < batch_size {
            tracing::debug!(
                "sample_batch returning None: buffer size ({}) < batch_size ({})",
                self.size,
                batch_size
            );
            return None;
        }

        tracing::trace!("Generating random indices for {} samples", batch_size);

        // Random indices using deterministic RNG when seeded, thread entropy otherwise.
        use rand::seq::IteratorRandom;
        let mut rng: Box<dyn Rng> = match seed {
            Some(s) => Box::new(StdRng::seed_from_u64(s)) as Box<dyn Rng>,
            None => {
                if sampling_seed() == 0 {
                    // Tests assume unseeded randomness when no explicit seed is set.
                    Box::new(rand::rng()) as Box<dyn Rng>
                } else {
                    Box::new(sampling_rng_advanced()) as Box<dyn Rng>
                }
            }
        };
        let indices: Vec<usize> = (0..self.size).sample(&mut rng, batch_size);

        tracing::trace!("Got {} random indices, gathering samples", indices.len());

        // Gather samples from CPU storage
        let mut batch_states = Vec::with_capacity(batch_size * self.state_dim);
        let mut batch_actions = Vec::with_capacity(batch_size);
        let mut batch_rewards = Vec::with_capacity(batch_size);
        let mut batch_next_states = Vec::with_capacity(batch_size * self.state_dim);
        let mut batch_dones = Vec::with_capacity(batch_size);

        for &idx in &indices {
            batch_states.extend_from_slice(&self.states[idx]);
            batch_actions.push(self.actions[idx] as i32);
            batch_rewards.push(self.rewards[idx]);
            batch_next_states.extend_from_slice(&self.next_states[idx]);
            batch_dones.push(self.dones[idx]);
        }

        tracing::debug!(
            "Converting to GPU tensors: batch_size={}, state_dim={}",
            batch_size,
            self.state_dim
        );

        // Convert to GPU tensors ONCE per sample (not per push!)
        // Using rank-2 format: [batch_size, 1] for actions/rewards/dones
        let states_tensor = Tensor::from_data(
            TensorData::new(batch_states, [batch_size, self.state_dim]).convert::<f32>(),
            device,
        );
        let actions_tensor = Tensor::from_data(
            TensorData::new(batch_actions, [batch_size, 1]).convert::<i32>(),
            device,
        );
        let rewards_tensor = Tensor::from_data(
            TensorData::new(batch_rewards, [batch_size, 1]).convert::<f32>(),
            device,
        );
        let next_states_tensor = Tensor::from_data(
            TensorData::new(batch_next_states, [batch_size, self.state_dim]).convert::<f32>(),
            device,
        );
        // Convert dones to f32 (1.0 for true, 0.0 for false), shape [batch_size, 1]
        let batch_dones_f32: Vec<f32> = batch_dones
            .iter()
            .map(|&d| if d { 1.0f32 } else { 0.0f32 })
            .collect();
        let dones_tensor = Tensor::from_data(
            TensorData::new(batch_dones_f32, [batch_size, 1]).convert::<f32>(),
            device,
        );

        tracing::debug!(
            "sample_batch SUCCESS: states shape [{}, {}]",
            batch_size,
            self.state_dim
        );

        Some(TensorTransitionBatch {
            states: states_tensor,
            actions: actions_tensor,
            rewards: rewards_tensor,
            next_states: next_states_tensor,
            dones: dones_tensor,
        })
    }

    /// Get buffer length (number of stored transitions)
    pub fn len(&self) -> usize {
        self.size
    }

    /// Check if buffer is empty
    pub fn is_empty(&self) -> bool {
        self.size == 0
    }

    /// Get buffer capacity
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Check if buffer is full
    pub fn is_full(&self) -> bool {
        self.size == self.capacity
    }

    /// Check if buffer has enough samples for a batch
    pub fn can_sample(&self, batch_size: usize) -> bool {
        self.size >= batch_size
    }

    /// Get state dimension
    pub fn state_dim(&self) -> usize {
        self.state_dim
    }

    /// Clear the buffer
    pub fn clear(&mut self) {
        self.head = 0;
        self.size = 0;
        self.states.clear();
        self.actions.clear();
        self.rewards.clear();
        self.next_states.clear();
        self.dones.clear();
    }

    /// Fill the buffer with random transitions for warmup initialization.
    ///
    /// This allows the training loop to start with a pre-filled buffer,
    /// avoiding the slow cold-start phase where the GPU sits idle waiting
    /// for enough samples.
    ///
    /// # Arguments
    /// * `num_transitions` - Number of random transitions to generate
    /// * `action_dim` - Number of possible actions (actions sampled from [0, action_dim))
    /// * `state_dim` - Dimension of state/observation vectors
    ///
    /// # Note
    /// Random transitions have zero reward and are not terminal (done=false).
    /// States and next_states are filled with small random values.
    /// This is standard DQN practice (Mnih et al., 2015).
    pub fn fill_random(&mut self, num_transitions: usize, action_dim: usize, state_dim: usize) {
        use rand::RngExt;
        let mut rng = sampling_rng();
        let count = num_transitions.min(self.capacity - self.size);
        for _ in 0..count {
            let state: Vec<f32> = (0..state_dim)
                .map(|_| rng.random_range(-1.0..1.0))
                .collect();
            let action = rng.random_range(0..action_dim);
            let reward = 0.0; // Zero reward for random warmup
            let next_state: Vec<f32> = (0..state_dim)
                .map(|_| rng.random_range(-1.0..1.0))
                .collect();
            let done = false;
            self.push(state, action, reward, next_state, done);
        }
        tracing::info!(
            "[STAGE:WARMUP] Pre-filled buffer with {} random transitions (action_dim={}, state_dim={})",
            count, action_dim, state_dim
        );
    }
}

impl Clone for HybridRingBuffer {
    fn clone(&self) -> Self {
        Self {
            states: self.states.clone(),
            actions: self.actions.clone(),
            rewards: self.rewards.clone(),
            next_states: self.next_states.clone(),
            dones: self.dones.clone(),
            head: self.head,
            size: self.size,
            capacity: self.capacity,
            state_dim: self.state_dim,
        }
    }
}

// Implement BufferOps trait for burnme-rly coordinator compatibility
impl BufferOps for HybridRingBuffer {
    fn len(&self) -> usize {
        self.len()
    }

    fn can_sample(&self, batch_size: usize) -> bool {
        self.can_sample(batch_size)
    }

    fn fill_random_seeded(
        &mut self,
        num_transitions: usize,
        action_dim: usize,
        state_dim: usize,
        seed: Option<u64>,
    ) {
        // For consistency with the eris-side buffer, the trait's optional seed
        // is mapped to a local method: if a seed is supplied we temporarily
        // override the global seed by seeding the RNG directly, otherwise fall
        // back to the global sampling seed.
        use rand::RngExt;
        let mut rng = seed.map_or_else(sampling_rng, StdRng::seed_from_u64);
        let count = num_transitions.min(self.capacity - self.size);
        for _ in 0..count {
            let state: Vec<f32> = (0..state_dim)
                .map(|_| rng.random_range(-1.0..1.0))
                .collect();
            let action = rng.random_range(0..action_dim);
            let reward = 0.0;
            let next_state: Vec<f32> = (0..state_dim)
                .map(|_| rng.random_range(-1.0..1.0))
                .collect();
            let done = false;
            self.push(state, action, reward, next_state, done);
        }
        tracing::info!(
            "[STAGE:WARMUP] Pre-filled buffer with {} random transitions (action_dim={}, state_dim={})",
            count, action_dim, state_dim
        );
    }

    fn push_batch(&mut self, transitions: Vec<Transition>) {
        // Convert burnme_rly::Transition to internal format and push
        for t in transitions {
            self.push(t.state, t.action, t.reward, t.next_state, t.done);
        }
    }

    fn fill_with_strategy(&mut self, config: &burnme_rly::warmup::WarmupConfig) {
        match &config.strategy {
            burnme_rly::warmup::WarmupStrategy::PureRandom => {
                self.fill_random_seeded(
                    config.strategy.num_transitions(),
                    config.action_dim,
                    config.state_dim,
                    config.seed,
                );
            }
            _ => {
                let transitions = burnme_rly::warmup::generate_all_stratified(config);
                for t in transitions {
                    self.push(t.state, t.action, t.reward, t.next_state, t.done);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_hybrid_buffer_push_basic() {
        let mut buffer = HybridRingBuffer::new(100, 32);

        for i in 0..50 {
            buffer.push(
                vec![i as f32; 32],
                i % 10,
                i as f32,
                vec![(i + 1) as f32; 32],
                false,
            );
        }

        assert_eq!(buffer.len(), 50);
        assert!(!buffer.is_full());
        assert_eq!(buffer.capacity(), 100);
    }

    #[test]
    fn test_hybrid_buffer_wraparound() {
        let mut buffer = HybridRingBuffer::new(10, 4);

        // Push more than capacity
        for i in 0..20 {
            buffer.push(
                vec![i as f32; 4],
                i % 10,
                i as f32,
                vec![(i + 100) as f32; 4],
                i % 3 == 0,
            );
        }

        assert_eq!(buffer.len(), 10);
        assert!(buffer.is_full());
    }

    #[test]
    fn test_hybrid_buffer_sample_batch() {
        let device = Device::flex().autodiff();
        let mut buffer = HybridRingBuffer::new(100, 8);

        // Fill buffer
        for i in 0..50 {
            buffer.push(
                vec![i as f32; 8],
                i % 10,
                i as f32,
                vec![(i + 1) as f32; 8],
                false,
            );
        }

        // Sample batch should work
        let batch = buffer.sample_batch(16, &device);
        assert!(batch.is_some());

        let batch = batch.unwrap();
        assert_eq!(batch.states.dims()[0], 16);
        assert_eq!(batch.states.dims()[1], 8);
        assert_eq!(batch.actions.dims()[0], 16);
        assert_eq!(batch.rewards.dims()[0], 16);
        assert_eq!(batch.next_states.dims()[0], 16);
        assert_eq!(batch.dones.dims()[0], 16);
    }

    #[test]
    fn test_hybrid_buffer_sample_none_when_empty() {
        let device = Device::flex().autodiff();
        let buffer = HybridRingBuffer::new(100, 8);

        assert!(buffer.sample_batch(10, &device).is_none());
    }

    #[test]
    fn test_hybrid_buffer_sample_none_when_insufficient() {
        let device = Device::flex().autodiff();
        let mut buffer = HybridRingBuffer::new(100, 8);

        // Push only 5 items
        for i in 0..5 {
            buffer.push(
                vec![i as f32; 8],
                i,
                i as f32,
                vec![(i + 1) as f32; 8],
                false,
            );
        }

        // Try to sample 10 - should return None
        assert!(buffer.sample_batch(10, &device).is_none());

        // Sample 3 - should work
        let batch = buffer.sample_batch(3, &device);
        assert!(batch.is_some());
    }

    #[test]
    fn test_hybrid_buffer_clear() {
        let mut buffer = HybridRingBuffer::new(100, 8);

        for _ in 0..50 {
            buffer.push(vec![1.0; 8], 0, 1.0, vec![2.0; 8], false);
        }

        assert_eq!(buffer.len(), 50);
        buffer.clear();
        assert_eq!(buffer.len(), 0);
        assert!(buffer.is_empty());
    }

    #[test]
    fn test_hybrid_buffer_o1_push() {
        let mut buffer = HybridRingBuffer::new(10000, 32);

        // Push 50000 transitions - should be O(n), not O(n²)
        for i in 0..50000 {
            buffer.push(
                vec![i as f32; 32],
                i % 10,
                i as f32,
                vec![(i + 1) as f32; 32],
                false,
            );
        }

        // Should only have capacity items
        assert_eq!(buffer.len(), 10000);
        assert!(buffer.is_full());
    }

    #[test]
    fn test_hybrid_buffer_clone() {
        let mut buffer = HybridRingBuffer::new(10, 4);

        for i in 0..5 {
            buffer.push(
                vec![i as f32; 4],
                i,
                i as f32,
                vec![(i + 1) as f32; 4],
                false,
            );
        }

        let cloned = buffer.clone();
        assert_eq!(cloned.len(), 5);
        assert_eq!(cloned.capacity(), 10);
        assert_eq!(cloned.state_dim(), 4);
    }

    #[test]
    fn test_hybrid_buffer_sample_batch_values() {
        let device = Device::flex().autodiff();
        let mut buffer = HybridRingBuffer::new(10, 4);

        // Push known values
        for i in 0..10 {
            buffer.push(
                vec![i as f32; 4],
                i * 10,
                i as f32 * 0.1,
                vec![(i + 100) as f32; 4],
                i == 5,
            );
        }

        // Sample batch
        let batch = buffer.sample_batch(5, &device).unwrap();

        // Verify tensor shapes (rank-2 format for actions/rewards/dones)
        assert_eq!(batch.states.dims(), [5, 4]);
        assert_eq!(batch.actions.dims(), [5, 1]);
        assert_eq!(batch.rewards.dims(), [5, 1]);
        assert_eq!(batch.next_states.dims(), [5, 4]);
        assert_eq!(batch.dones.dims(), [5, 1]);
    }

    #[test]
    fn test_hybrid_buffer_fill_random() {
        let mut buffer = HybridRingBuffer::new(100, 4);
        buffer.fill_random(50, 10, 4);
        assert_eq!(buffer.len(), 50);
        assert!(buffer.can_sample(32));
    }

    #[test]
    fn test_hybrid_buffer_fill_random_caps_at_capacity() {
        let mut buffer = HybridRingBuffer::new(10, 4);
        buffer.fill_random(50, 10, 4);
        assert_eq!(buffer.len(), 10); // Capped at capacity
        assert!(buffer.is_full());
    }

    #[test]
    fn test_sampled_batches_differ_across_calls_when_seeded() {
        // Assert the counter-advance mechanism directly instead of relying on
        // the process-global seed, which other tests race in parallel mode.
        // Two RNGs seeded from the same global seed but with different counter
        // values must produce different first draws.
        use rand::RngExt;

        let mut rng1 = sampling_rng_advanced();
        let mut rng2 = sampling_rng_advanced();

        let draw1: u64 = rng1.random_range(0..1_000_000);
        let draw2: u64 = rng2.random_range(0..1_000_000);

        assert_ne!(
            draw1, draw2,
            "two advanced draws with the same seed must differ (counter advances)"
        );
    }

    #[test]
    fn test_seed_reset_reproduces_draw_sequence() {
        // Explicit-seed variant: no dependency on the process-global seed
        // (other tests' set_sampling_seed calls race it in parallel mode).
        // sample_batch_with_seed is per-call deterministic: two calls with the
        // same explicit seed produce identical batches, while a different seed
        // yields a different batch.
        let device = Device::flex().autodiff();

        let mut buffer = HybridRingBuffer::new(64, 4);
        for i in 0..64 {
            buffer.push(
                vec![i as f32; 4],
                i % 10,
                i as f32,
                vec![(i + 1) as f32; 4],
                false,
            );
        }

        let sample_with = |seed: u64| {
            buffer
                .sample_batch_with_seed(8, &device, Some(seed))
                .expect("Should sample")
                .states
                .into_data()
                .convert::<f32>()
                .try_to_vec::<f32>()
                .unwrap()
        };

        let states_a = sample_with(123);
        let states_b = sample_with(123);
        let states_c = sample_with(124);

        assert_eq!(
            states_a, states_b,
            "same explicit seed must reproduce the batch"
        );
        assert_ne!(
            states_a, states_c,
            "different explicit seeds must produce different batches"
        );
    }

    #[test]
    fn test_seed_zero_guard() {
        set_sampling_seed_for_run(0);
        assert_ne!(
            sampling_seed(),
            0,
            "seed-0 guard must derive a nonzero seed"
        );
        set_sampling_seed(0);
    }

    // ==================== Data-integrity tests (audit 2026-11-11) ====================
    //
    // These pin the data-loss / data-corruption invariants of the hybrid ring
    // buffer: strict FIFO overwrite order, sampled-content fidelity against a
    // shadow oracle, CPU→tensor bit-exact round-trips, the sampling contract,
    // the warmup prefill path, and the cross-crate seed lockstep (review
    // finding B4). They complement the shape/len tests above.

    /// f32 bits (u32) of a slice — f32 `==` would let -0.0 / +0.0 corruption
    /// and partial writes pass unnoticed.
    fn bits(values: &[f32]) -> Vec<u32> {
        values.iter().map(|v| v.to_bits()).collect()
    }

    /// One (state, action, reward, next_state, done) fixture row.
    type TestTransition = (Vec<f32>, usize, f32, Vec<f32>, bool);

    /// Deterministic transition contents derived from a unique id.
    ///
    /// Every field is exactly representable in f32 from small-integer
    /// arithmetic, so expected values can be recomputed and compared with
    /// `to_bits()`. Includes boundary values: action 0 and 9, done=true,
    /// zero / negative rewards, and a -0.0 element probing sign preservation.
    fn make_transition(id: u32) -> (Vec<f32>, usize, f32, Vec<f32>, bool) {
        let state = vec![
            id as f32,
            (id % 97) as f32 * 0.5,
            -(id as f32),
            0.25 + (id % 7) as f32 * 0.5,
        ];
        let action = (id as usize) % 10;
        let reward = match id % 3 {
            0 => 0.0,
            1 => (id % 13) as f32 * 0.5,
            _ => -((id % 11) as f32) * 0.25,
        };
        let next_state = vec![(id as f32) * 0.5, 0.0, -0.0, (id % 5) as f32];
        (state, action, reward, next_state, id.is_multiple_of(5))
    }

    fn push_by_id(buffer: &mut HybridRingBuffer, id: u32) {
        let (state, action, reward, next_state, done) = make_transition(id);
        buffer.push(state, action, reward, next_state, done)
    }

    /// Full decode of a `TensorTransitionBatch` back to CPU, keeping raw f32
    /// bits (u32) so comparisons are bit-exact.
    struct DecodedBatch {
        states: Vec<Vec<u32>>,
        actions: Vec<i32>,
        rewards: Vec<u32>,
        next_states: Vec<Vec<u32>>,
        dones: Vec<u32>,
    }

    fn decode_batch(batch: TensorTransitionBatch) -> DecodedBatch {
        let state_dim = batch.state_dim();
        let flat_states: Vec<f32> = batch
            .states
            .into_data()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .expect("decode states");
        let flat_next_states: Vec<f32> = batch
            .next_states
            .into_data()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .expect("decode next_states");
        let actions: Vec<i32> = batch
            .actions
            .into_data()
            .convert::<i32>()
            .try_to_vec::<i32>()
            .expect("decode actions");
        let rewards: Vec<f32> = batch
            .rewards
            .into_data()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .expect("decode rewards");
        let dones: Vec<f32> = batch
            .dones
            .into_data()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .expect("decode dones");
        let to_bit_rows =
            |flat: Vec<f32>| -> Vec<Vec<u32>> { flat.chunks(state_dim).map(bits).collect() };

        DecodedBatch {
            states: to_bit_rows(flat_states),
            actions,
            rewards: rewards.iter().map(|v| v.to_bits()).collect(),
            next_states: to_bit_rows(flat_next_states),
            dones: dones.iter().map(|v| v.to_bits()).collect(),
        }
    }

    /// Deterministic full read: when batch_size == len, rand's reservoir
    /// sampling keeps every index, so the batch decodes every live slot in
    /// storage order regardless of the seed.
    fn full_read(buffer: &HybridRingBuffer, device: &Device) -> DecodedBatch {
        let batch = buffer
            .sample_batch_with_seed(buffer.len(), device, Some(1))
            .expect("batch == len must always sample");
        decode_batch(batch)
    }

    /// Assert a decoded row equals the canonical transition for `id`.
    fn assert_row_is_live_transition(decoded: &DecodedBatch, row: usize, id: u32) {
        let (state, action, reward, next_state, done) = make_transition(id);
        assert_eq!(decoded.states[row], bits(&state), "state bits id {}", id);
        assert_eq!(decoded.actions[row], action as i32, "action id {}", id);
        assert_eq!(
            decoded.rewards[row],
            reward.to_bits(),
            "reward bits id {}",
            id
        );
        assert_eq!(
            decoded.next_states[row],
            bits(&next_state),
            "next_state bits id {}",
            id
        );
        let expected_done = if done { 1.0f32 } else { 0.0f32 };
        assert_eq!(
            decoded.dones[row],
            expected_done.to_bits(),
            "done id {}",
            id
        );
    }

    /// Invariant (data loss): after pushing past capacity the oldest
    /// transitions are evicted in strict FIFO order — the stored set is
    /// exactly the last `capacity` pushes, at every wrap boundary
    /// (c-1, c, c+1, 2c, 2c+1 pushes).
    #[test]
    fn test_hybrid_overwrite_order_at_wrap_boundaries() {
        let device = Device::flex().autodiff();
        const CAP: usize = 16;

        for &pushes in &[CAP - 1, CAP, CAP + 1, 2 * CAP, 2 * CAP + 1] {
            let mut buffer = HybridRingBuffer::new(CAP, 4);
            for id in 0..pushes as u32 {
                push_by_id(&mut buffer, id);
            }
            assert_eq!(buffer.len(), pushes.min(CAP), "len after {} pushes", pushes);
            assert_eq!(buffer.is_full(), pushes >= CAP);

            let decoded = full_read(&buffer, &device);
            let mut ids: Vec<u32> = decoded
                .states
                .iter()
                .map(|s| f32::from_bits(s[0]) as u32)
                .collect();
            for (row, &id) in ids.iter().enumerate() {
                assert_row_is_live_transition(&decoded, row, id);
            }
            ids.sort_unstable();
            let expected: Vec<u32> = (pushes.saturating_sub(CAP) as u32..pushes as u32).collect();
            assert_eq!(ids, expected, "FIFO survivors, {} pushes", pushes);
        }
    }

    /// Invariant (corruption): against a shadow-`VecDeque` oracle driven by a
    /// seeded RNG through thousands of interleaved push / push_batch / sample
    /// ops, every sampled row must bit-equal a LIVE transition — stale-slot
    /// reads of evicted data, index aliasing, and partial writes all fail.
    #[test]
    fn test_hybrid_oracle_fidelity_interleaved_push_sample() {
        use rand::RngExt;

        let device = Device::flex().autodiff();
        const CAP: usize = 64;
        const BATCH: usize = 8;
        let mut buffer = HybridRingBuffer::new(CAP, 4);
        let mut oracle: std::collections::VecDeque<u32> = std::collections::VecDeque::new();
        let mut rng = StdRng::seed_from_u64(2026_1111);
        let mut next_id: u32 = 0;

        for op in 0..2000u64 {
            let choice: u32 = rng.random_range(0..100);
            if choice < 72 {
                push_by_id(&mut buffer, next_id);
                if oracle.len() == CAP {
                    oracle.pop_front();
                }
                oracle.push_back(next_id);
                next_id += 1;
            } else if choice < 84 {
                let ids = [next_id, next_id + 1, next_id + 2];
                next_id += 3;
                let mut states = Vec::with_capacity(3);
                let mut actions = Vec::with_capacity(3);
                let mut rewards = Vec::with_capacity(3);
                let mut next_states = Vec::with_capacity(3);
                let mut dones = Vec::with_capacity(3);
                for &id in &ids {
                    let (s, a, r, ns, d) = make_transition(id);
                    states.push(s);
                    actions.push(a);
                    rewards.push(r);
                    next_states.push(ns);
                    dones.push(d);
                }
                buffer.push_batch(states, actions, rewards, next_states, dones);
                for &id in &ids {
                    if oracle.len() == CAP {
                        oracle.pop_front();
                    }
                    oracle.push_back(id);
                }
            } else {
                let batch = buffer.sample_batch_with_seed(BATCH, &device, Some(op));
                if oracle.len() < BATCH {
                    // Documented failure mode: None — never a panic or short batch.
                    assert!(
                        batch.is_none(),
                        "sample must be None while len ({}) < batch_size ({})",
                        oracle.len(),
                        BATCH
                    );
                    continue;
                }
                let decoded = decode_batch(batch.expect("oracle len >= batch_size"));
                assert_eq!(decoded.states.len(), BATCH);
                let live: std::collections::HashSet<_> = oracle.iter().copied().collect();
                for row in 0..BATCH {
                    let id = f32::from_bits(decoded.states[row][0]) as u32;
                    assert!(live.contains(&id), "id {} is not live (stale slot?)", id);
                    assert_row_is_live_transition(&decoded, row, id);
                }
            }
            assert_eq!(buffer.len(), oracle.len(), "len mirror at op {}", op);
            assert_eq!(
                buffer.can_sample(BATCH),
                oracle.len() >= BATCH,
                "can_sample mirror at op {}",
                op
            );
        }
        assert!(next_id > 1000, "the interleaved drive must be substantial");
    }

    /// Invariant (sampling contract): `sample_batch` draws WITHOUT
    /// replacement — indices within one batch are distinct — and over enough
    /// seeded draws every stored transition is covered at least once.
    #[test]
    fn test_hybrid_sample_batch_is_without_replacement_and_covers() {
        let device = Device::flex().autodiff();
        const N: usize = 32;
        let mut buffer = HybridRingBuffer::new(N, 4);
        for id in 0..N as u32 {
            push_by_id(&mut buffer, id);
        }

        let mut seen = std::collections::HashSet::new();
        for seed in 0..80u64 {
            let batch = buffer
                .sample_batch_with_seed(N / 2, &device, Some(seed))
                .expect("len >= batch_size");
            let decoded = decode_batch(batch);
            let mut batch_ids: Vec<u32> = decoded
                .states
                .iter()
                .map(|s| f32::from_bits(s[0]) as u32)
                .collect();
            let distinct: std::collections::HashSet<_> = batch_ids.iter().collect();
            assert_eq!(distinct.len(), N / 2, "seed {} drew duplicates", seed);
            for (row, &id) in batch_ids.iter().enumerate() {
                assert_row_is_live_transition(&decoded, row, id);
            }
            seen.extend(batch_ids.drain(..));
        }
        assert_eq!(
            seen.len(),
            N,
            "every transition must be drawn at least once"
        );
    }

    /// Invariant (hybrid core): pushed CPU transitions survive the CPU→tensor
    /// →decode round-trip bit-exactly — including -0.0, the smallest
    /// subnormal, boundary actions 0 / 9, zero / negative / negative-zero
    /// rewards, and done=true — at an odd state_dim.
    #[test]
    fn test_hybrid_cpu_gpu_round_trip_bit_fidelity() {
        let device = Device::flex().autodiff();
        let specials: Vec<TestTransition> = vec![
            (vec![-0.0, 1.0, 2.0], 0, 0.0, vec![0.5, -0.0, 1.5], false),
            (
                vec![f32::from_bits(1), -1.5, 3.25],
                9,
                -0.0,
                vec![-2.5, 0.0, 0.25],
                true,
            ),
            (
                vec![16777216.0, 0.5, -3.5],
                5,
                -7.125,
                vec![0.0, -0.0, 2.0],
                false,
            ),
            (vec![7.0, -0.0, 9.5], 3, 3.5, vec![0.25, 1.25, 2.0], true),
            (
                vec![100.0, -1000.0, 0.0],
                1,
                -2.75,
                vec![3.0, -0.0, 0.5],
                false,
            ),
            (vec![0.0, 0.0, 0.0], 8, 0.0, vec![0.0, 0.0, 0.0], false),
            (
                vec![-1.0, -2.0, -3.0],
                2,
                -0.0,
                vec![-0.5, -1.5, -2.5],
                true,
            ),
            (vec![5.0, 2.25, 0.75], 7, 2.5, vec![1.0, 2.0, 3.0], false),
        ];
        let mut buffer = HybridRingBuffer::new(8, 3); // odd state_dim
        for (s, a, r, ns, d) in specials.clone() {
            buffer.push(s, a, r, ns, d);
        }

        // batch == len: deterministic full read in storage (push) order.
        let decoded = full_read(&buffer, &device);
        for (row, (s, a, r, ns, d)) in specials.iter().enumerate() {
            assert_eq!(decoded.states[row], bits(s), "state bits row {}", row);
            assert_eq!(decoded.actions[row], *a as i32, "action row {}", row);
            assert_eq!(decoded.rewards[row], r.to_bits(), "reward bits row {}", row);
            assert_eq!(
                decoded.next_states[row],
                bits(ns),
                "nstate bits row {}",
                row
            );
            let expected_done = if *d { 1.0f32 } else { 0.0f32 };
            assert_eq!(
                decoded.dones[row],
                expected_done.to_bits(),
                "done row {}",
                row
            );
        }
    }

    /// Invariant (loss): clear() wipes all live data — after clear + refill
    /// (including a further wrap past capacity) only the new transitions are
    /// ever observable; pre-clear data must not resurface.
    #[test]
    fn test_hybrid_clear_reuse_never_resurfaces_old_data() {
        let device = Device::flex().autodiff();
        let mut buffer = HybridRingBuffer::new(8, 4);
        for id in 0..8u32 {
            push_by_id(&mut buffer, id);
        }
        buffer.clear();
        assert_eq!(buffer.len(), 0);
        assert!(buffer.is_empty());
        let batch = buffer.sample_batch_with_seed(1, &device, Some(0));
        assert!(batch.is_none(), "cleared buffer must not sample");

        // 12 pushes into capacity 8: the last 8 survive, all from the new era.
        for id in 100..112u32 {
            push_by_id(&mut buffer, id);
        }
        assert_eq!(buffer.len(), 8);
        assert!(buffer.is_full());
        let decoded = full_read(&buffer, &device);
        let mut ids: Vec<u32> = decoded
            .states
            .iter()
            .map(|s| f32::from_bits(s[0]) as u32)
            .collect();
        for (row, &id) in ids.iter().enumerate() {
            assert!((104..112).contains(&id), "stale id {} resurfaced", id);
            assert_row_is_live_transition(&decoded, row, id);
        }
        ids.sort_unstable();
        assert_eq!(ids, (104..112).collect::<Vec<u32>>());
    }

    /// Invariant (edges): capacity 1 and 2 keep exactly the newest
    /// transition(s); the oldest is evicted as soon as the buffer is full.
    #[test]
    fn test_hybrid_capacity_one_and_two() {
        let device = Device::flex().autodiff();

        let mut one = HybridRingBuffer::new(1, 4);
        assert!(one.is_empty());
        push_by_id(&mut one, 0);
        push_by_id(&mut one, 1);
        assert_eq!(one.len(), 1);
        assert!(one.is_full());
        let decoded = full_read(&one, &device);
        assert_row_is_live_transition(&decoded, 0, 1); // id 0 must be gone

        let mut two = HybridRingBuffer::new(2, 4);
        for id in 0..3u32 {
            push_by_id(&mut two, id);
        }
        assert_eq!(two.len(), 2);
        assert!(two.is_full());
        let decoded = full_read(&two, &device);
        let mut ids: Vec<u32> = decoded
            .states
            .iter()
            .map(|s| f32::from_bits(s[0]) as u32)
            .collect();
        ids.sort_unstable();
        assert_eq!(ids, vec![1, 2], "oldest id 0 must be evicted");
    }

    /// Invariant: the manual `Clone` impl copies every storage vector — a
    /// clone's contents (not just its len) match the original bit-exactly.
    #[test]
    fn test_hybrid_clone_preserves_contents() {
        let device = Device::flex().autodiff();
        let mut buffer = HybridRingBuffer::new(6, 4);
        for id in 0..7u32 {
            push_by_id(&mut buffer, id); // wraps once
        }
        let clone = buffer.clone();
        assert_eq!(clone.len(), buffer.len());
        let original = full_read(&buffer, &device);
        let copied = full_read(&clone, &device);
        assert_eq!(original.states, copied.states);
        assert_eq!(original.actions, copied.actions);
        assert_eq!(original.rewards, copied.rewards);
        assert_eq!(original.next_states, copied.next_states);
        assert_eq!(original.dones, copied.dones);
    }

    /// Invariant (warmup): `fill_random_seeded(Some(seed))` produces exactly N
    /// deterministic, valid transitions — states/next_states within [-1, 1],
    /// action < action_dim, reward == 0.0, done == false.
    #[test]
    fn test_hybrid_fill_random_seeded_contents_valid() {
        let device = Device::flex().autodiff();
        let mut buffer = HybridRingBuffer::new(64, 4);
        buffer.fill_random_seeded(48, 10, 4, Some(777));
        assert_eq!(buffer.len(), 48);
        assert!(buffer.can_sample(48));
        assert!(!buffer.can_sample(49));

        let decoded = full_read(&buffer, &device);
        for row in 0..48 {
            for &v in &decoded.states[row] {
                let value = f32::from_bits(v);
                assert!(
                    (-1.0..=1.0).contains(&value),
                    "state out of range: {}",
                    value
                );
            }
            for &v in &decoded.next_states[row] {
                let value = f32::from_bits(v);
                assert!(
                    (-1.0..=1.0).contains(&value),
                    "nstate out of range: {}",
                    value
                );
            }
            assert!(
                (0..10).contains(&(decoded.actions[row] as usize)),
                "action out of range: {}",
                decoded.actions[row]
            );
            assert_eq!(decoded.rewards[row], 0.0f32.to_bits(), "warmup reward");
            assert_eq!(decoded.dones[row], 0.0f32.to_bits(), "warmup done");
        }
    }

    /// Invariant (warmup): prefill never evicts transitions pushed before the
    /// fill, and caps at the remaining capacity.
    #[test]
    fn test_hybrid_fill_preserves_existing_transitions() {
        let device = Device::flex().autodiff();
        let mut buffer = HybridRingBuffer::new(16, 4);
        for id in 0..5u32 {
            push_by_id(&mut buffer, id);
        }
        buffer.fill_random_seeded(10, 8, 4, Some(321));
        assert_eq!(buffer.len(), 15);

        let decoded = full_read(&buffer, &device);
        // Storage order: the pre-pushed transitions occupy the first 5 slots.
        for row in 0..5u32 {
            assert_row_is_live_transition(&decoded, row as usize, row);
        }
        for row in 5..15 {
            assert_eq!(decoded.rewards[row], 0.0f32.to_bits(), "warmup reward");
            assert_eq!(decoded.dones[row], 0.0f32.to_bits(), "warmup done");
        }

        // An overfill request (10) caps at the single remaining slot.
        buffer.fill_random_seeded(10, 8, 4, Some(999));
        assert_eq!(buffer.len(), 16);
        let decoded = full_read(&buffer, &device);
        for row in 0..5u32 {
            assert_row_is_live_transition(&decoded, row as usize, row);
        }
        assert!(
            decoded.rewards[5..].iter().all(|&r| r == 0.0f32.to_bits()),
            "rows after the pre-pushed block must be warmup fills"
        );
    }

    /// Invariant (production warmup path): `fill_with_strategy` with a seeded
    /// Stratified strategy pushes exactly 8 strata × samples_per_stratum
    /// valid transitions (action < action_dim, done == false, reward ±1.0,
    /// values clamped into [-1, 1]); the default PureRandom strategy is a
    /// documented no-op (its `num_transitions()` is 0).
    #[test]
    fn test_hybrid_fill_with_strategy_contents_valid() {
        let device = Device::flex().autodiff();
        let config = burnme_rly::warmup::WarmupConfig::new(10, 4)
            .with_strategy(burnme_rly::warmup::WarmupStrategy::stratified(6))
            .with_seed(99);
        let mut buffer = HybridRingBuffer::new(64, 4);
        buffer.fill_with_strategy(&config);
        assert_eq!(buffer.len(), 6 * 8);

        let decoded = full_read(&buffer, &device);
        for row in 0..48 {
            assert!(
                (0..10).contains(&(decoded.actions[row] as usize)),
                "stratified action out of range: {}",
                decoded.actions[row]
            );
            assert_eq!(decoded.dones[row], 0.0f32.to_bits(), "stratified done");
            let reward_bits = decoded.rewards[row];
            assert!(
                reward_bits == 1.0f32.to_bits() || reward_bits == (-1.0f32).to_bits(),
                "stratified reward must be ±1.0, bits {:x}",
                reward_bits
            );
            for &v in &decoded.states[row] {
                let value = f32::from_bits(v);
                assert!(
                    (-1.0..=1.0).contains(&value),
                    "state out of range: {}",
                    value
                );
            }
            for &v in &decoded.next_states[row] {
                let value = f32::from_bits(v);
                assert!(
                    (-1.0..=1.0).contains(&value),
                    "nstate out of range: {}",
                    value
                );
            }
        }

        // Documented quirk: PureRandom's num_transitions() == 0 → no-op fill.
        let pure_random = burnme_rly::warmup::WarmupConfig::new(10, 4);
        let mut untouched = HybridRingBuffer::new(64, 4);
        untouched.fill_with_strategy(&pure_random);
        assert_eq!(untouched.len(), 0, "PureRandom fill must be a no-op");
    }

    /// Invariant (cross-crate seed lockstep — review finding B4): eris's
    /// public `set_sampling_seed` must ALSO configure burnme-rly's sampling
    /// machinery; the two crates' RNGs are kept in lockstep by convention
    /// only (the eris setter calls burnme's setter). After seeding via the
    /// eris entrypoint, a fill on an eris buffer and a fill on a burnme
    /// buffer must produce bit-identical transitions (same seed value + both
    /// per-thread draw counters reset ⇒ identical StdRng streams feeding
    /// the identical fill generators). If either side's seed plumbing
    /// diverges, this fails.
    #[test]
    fn test_eris_seed_setter_locksteps_burnme_seed_machinery() {
        let device = Device::flex().autodiff();
        let mut eris_buffer = HybridRingBuffer::new(64, 4);
        let mut burnme_buffer = burnme_rly::buffer::HybridRingBuffer::new(64, 4);

        set_sampling_seed(0x5EED_BEEF);
        // Both fills run on this thread: eris's setter reset BOTH crates'
        // thread-local draw counters to 0, so each fill consumes seed+0.
        // (Concurrent tests re-seed through the same synced path, keeping the
        // two fills in lockstep; only a seed change landing between the two
        // fills could race it — the same window the existing fill tests accept.)
        eris_buffer.fill_random(32, 10, 4);
        burnme_buffer.fill_random(32, 10, 4);
        // Restore the default seed for other tests (also restores burnme's).
        set_sampling_seed(0);

        let eris_fill = full_read(&eris_buffer, &device);
        let burnme_fill = burnme_buffer
            .sample_batch(32, &device)
            .expect("batch == len must always sample");
        let burnme_fill = decode_batch(burnme_fill);
        assert!(
            eris_fill.states.iter().flatten().any(|&v| v != 0),
            "fills must produce data (vacuous-pass guard)"
        );
        assert_eq!(
            eris_fill.states, burnme_fill.states,
            "eris's seed setter must also configure burnme's fill RNG"
        );
        assert_eq!(eris_fill.actions, burnme_fill.actions);
        assert_eq!(eris_fill.rewards, burnme_fill.rewards);
        assert_eq!(eris_fill.next_states, burnme_fill.next_states);
        assert_eq!(eris_fill.dones, burnme_fill.dones);

        // The lockstep fill must be seed-dependent (guards the vacuous case
        // where both crates would ignore the seed entirely).
        let mut other_seed = HybridRingBuffer::new(64, 4);
        other_seed.fill_random_seeded(32, 10, 4, Some(0x5EED_BEEF ^ 0xFFFF));
        let other_fill = full_read(&other_seed, &device);
        assert_ne!(
            eris_fill.states, other_fill.states,
            "different seeds must produce different fills"
        );
    }

    /// Invariant (seed machinery): the sampling seed is process-global — a
    /// fresh thread does NOT re-seed; its first draw replays the same
    /// seed+counter(=0) stream as the setter thread's first draw, pinning
    /// that the seed is global while the draw counter is thread-local.
    #[test]
    fn test_sampling_rng_seed_global_counter_thread_local() {
        use rand::RngExt;

        set_sampling_seed(0x0DD_BA11);
        let main_draws: Vec<u64> = {
            let mut rng = sampling_rng();
            (0..2).map(|_| rng.random_range(0..1_000_000u64)).collect()
        };
        let other_thread_draws = std::thread::spawn(|| {
            let mut rng = sampling_rng();
            (0..2)
                .map(|_| rng.random_range(0..1_000_000u64))
                .collect::<Vec<u64>>()
        })
        .join()
        .expect("sampling thread must not panic");
        // Restore the default seed for other tests.
        set_sampling_seed(0);

        assert_eq!(
            main_draws, other_thread_draws,
            "seed must be process-global; fresh-thread counter starts at 0"
        );
    }

    // Invariant-suite finding 1 (2026-11-11): now guards at construction.
    #[test]
    #[should_panic(expected = "HybridRingBuffer capacity must be > 0")]
    fn test_hybrid_buffer_zero_capacity_push_panics() {
        let _ = HybridRingBuffer::new(0, 4);
    }
}
