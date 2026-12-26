//! Replay buffer types with CPU-side storage and batch GPU conversion.
//!
//! This module implements a dual-layer architecture for experience replay:
//! - **CpuRingBuffer**: Stores transitions on CPU with O(1) push and random sampling
//! - **TensorTransitionBatch**: GPU tensor batch with `from_transitions()` conversion
//! - **HybridRingBuffer**: CPU storage with GPU-native batch sampling
//!
//! # Architecture
//!
//! The design follows the Metis pattern:
//! 1. Store `Transition` structs on CPU in a ring buffer
//! 2. Sample random batches using `rand::thread_rng()`
//! 3. Convert to GPU tensors at training time via `TensorTransitionBatch::from_transitions()`
//!
//! # Example
//!
//! ```rust,ignore
//! use burnme_rly::buffer::{CpuRingBuffer, TensorTransitionBatch, Transition};
//! //!
//! // Create CPU buffer
//! let mut buffer = CpuRingBuffer::new(10_000);
//!
//! // Push transitions (O(1), CPU only)
//! buffer.push(Transition::new(vec![1.0, 2.0], 0, 0.5, vec![1.1, 2.1], false));
//!
//! // Sample random batch
//! if let Some(transitions) = buffer.sample(32) {
//!     // Convert to GPU tensors at training time
//!     let device = Device::flex().autodiff();
//!     let batch = TensorTransitionBatch::from_transitions(
//!         &transitions,
//!         2, // state_dim
//!         &device,
//!     );
//! }
//! ```

use burn::tensor::Device;
use burn::tensor::{Distribution, Int, Tensor, TensorData};
use rand::rngs::StdRng;
use rand::{Rng, RngExt, SeedableRng};
use std::sync::atomic::{AtomicU64, Ordering};

/// Thread-safe global seed used by all buffer sampling / random-fill operations.
///
/// Defaults to 0 so existing code keeps deterministic behaviour once set. Call
/// [`set_sampling_seed`] once per training run with a CLI-derived seed.
static SAMPLING_SEED: AtomicU64 = AtomicU64::new(0);

thread_local! {
    /// Per-thread draw counter: each sampling call advances it, making
    /// successive draws differ while staying bit-reproducible run-to-run
    /// (sequential training = deterministic call order).
    static SAMPLING_CALL: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Set the global deterministic seed used by buffer sampling and `fill_random`.
pub fn set_sampling_seed(seed: u64) {
    SAMPLING_SEED.store(seed, Ordering::Relaxed);
    SAMPLING_CALL.with(|c| c.set(0));
}

/// Read the currently configured sampling seed.
#[inline]
pub fn sampling_seed() -> u64 {
    SAMPLING_SEED.load(Ordering::Relaxed)
}

/// Serializes burnme's own tests that mutate the process-global sampling seed.
// M-3 (2026-12-10): public test-only mutex. (eris's shim test uses a local mutex — the crates'
// test binaries are separate processes and cannot race; see eris src/training/hybrid_buffer.rs.)
#[cfg(test)]
pub static SAMPLING_SEED_TEST_MUTEX: std::sync::Mutex<()> = std::sync::Mutex::new(());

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

/// Common trait for buffer operations used by the coordinator.
/// Implemented by both CpuRingBuffer and HybridRingBuffer.
pub trait BufferOps {
    fn len(&self) -> usize;
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    fn can_sample(&self, batch_size: usize) -> bool;
    fn fill_random(&mut self, num_transitions: usize, action_dim: usize, state_dim: usize) {
        self.fill_random_seeded(num_transitions, action_dim, state_dim, None);
    }
    fn fill_random_seeded(
        &mut self,
        num_transitions: usize,
        action_dim: usize,
        state_dim: usize,
        seed: Option<u64>,
    );
    fn push_batch(&mut self, transitions: Vec<Transition>);

    /// Fill buffer using specified warmup strategy
    ///
    /// This method dispatches to the appropriate fill method based on
    /// the strategy in the config.
    ///
    /// # Arguments
    /// * `config` - Warmup configuration including strategy
    fn fill_with_strategy(&mut self, config: &crate::warmup::WarmupConfig);
}

impl BufferOps for CpuRingBuffer {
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
        self.fill_random_seeded(num_transitions, action_dim, state_dim, seed);
    }

    fn push_batch(&mut self, transitions: Vec<Transition>) {
        self.push_batch(transitions);
    }

    fn fill_with_strategy(&mut self, config: &crate::warmup::WarmupConfig) {
        match &config.strategy {
            crate::warmup::WarmupStrategy::PureRandom => {
                // Use existing fill_random for PureRandom
                self.fill_random_seeded(
                    config.strategy.num_transitions(),
                    config.action_dim,
                    config.state_dim,
                    config.seed,
                );
            }
            _ => {
                // Use stratified fill for other strategies
                self.fill_stratified(config);
            }
        }
    }
}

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
        self.fill_random_seeded(num_transitions, action_dim, state_dim, seed);
    }

    fn push_batch(&mut self, transitions: Vec<Transition>) {
        self.push_batch_transitions(transitions);
    }

    fn fill_with_strategy(&mut self, config: &crate::warmup::WarmupConfig) {
        match &config.strategy {
            crate::warmup::WarmupStrategy::PureRandom => {
                self.fill_random_seeded(
                    config.strategy.num_transitions(),
                    config.action_dim,
                    config.state_dim,
                    config.seed,
                );
            }
            _ => {
                self.fill_stratified(config);
            }
        }
    }
}

/// Single transition tuple (s, a, r, s', done)
#[derive(Debug, Clone, PartialEq)]
pub struct Transition {
    /// Current observation state
    pub state: Vec<f32>,
    /// Action taken (usize for discrete)
    pub action: usize,
    /// Reward received
    pub reward: f32,
    /// Next observation state
    pub next_state: Vec<f32>,
    /// Whether episode is done
    pub done: bool,
}

impl Transition {
    /// Create new transition
    pub fn new(
        state: Vec<f32>,
        action: usize,
        reward: f32,
        next_state: Vec<f32>,
        done: bool,
    ) -> Self {
        Self {
            state,
            action,
            reward,
            next_state,
            done,
        }
    }
}

/// Batch of transitions as GPU tensors
///
/// This is the GPU-native representation used for training.
/// All fields are tensors on the GPU device.
#[derive(Debug, Clone)]
pub struct TensorTransitionBatch {
    /// Batch of states [batch_size, state_dim]
    pub states: Tensor<2>,
    /// Batch of actions [batch_size, 1] - rank-2 for gather()
    pub actions: Tensor<2, Int>,
    /// Batch of rewards [batch_size, 1] - rank-2 for broadcast
    pub rewards: Tensor<2>,
    /// Batch of next states [batch_size, state_dim]
    pub next_states: Tensor<2>,
    /// Batch of done flags [batch_size, 1] - rank-2 for broadcast
    pub dones: Tensor<2>,
}

impl TensorTransitionBatch {
    /// Get batch size
    pub fn batch_size(&self) -> usize {
        self.states.shape()[0]
    }

    /// Get state dimension
    pub fn state_dim(&self) -> usize {
        self.states.shape()[1]
    }

    /// Convert a batch of CPU transitions to GPU tensors.
    ///
    /// This is the batch-convert pattern from Metis's `batch_to_tensors()`.
    /// It creates rank-2 tensors compatible with DQN training operations.
    ///
    /// # Arguments
    ///
    /// * `transitions` - Slice of CPU-side transitions to convert
    /// * `state_dim` - Expected state dimension (states are padded/truncated to match)
    /// * `device` - GPU device for tensor allocation
    ///
    /// # Returns
    ///
    /// A `TensorTransitionBatch` with all tensors on the specified device.
    ///
    /// # Tensor Shapes
    ///
    /// - `states`: [batch_size, state_dim]
    /// - `actions`: [batch_size, 1] (i32 for gather operations)
    /// - `rewards`: [batch_size, 1] (f32 for broadcasting)
    /// - `next_states`: [batch_size, state_dim]
    /// - `dones`: [batch_size, 1] (f32 for broadcasting: 1.0 if done, 0.0 otherwise)
    ///
    /// # Examples
    ///
    /// ```rust,ignore
    ///     /// use burnme_rly::buffer::{Transition, TensorTransitionBatch};
    ///
    /// let transitions = vec![
    ///     Transition::new(vec![1.0, 2.0], 0, 0.5, vec![1.1, 2.1], false),
    ///     Transition::new(vec![3.0, 4.0], 1, -0.3, vec![3.1, 4.1], true),
    /// ];
    ///
    /// let device = Device::flex().autodiff();
    /// let batch = TensorTransitionBatch::from_transitions(
    ///     &transitions,
    ///     2,
    ///     &device,
    /// );
    ///
    /// assert_eq!(batch.batch_size(), 2);
    /// assert_eq!(batch.state_dim(), 2);
    /// ```
    pub fn from_transitions(transitions: &[Transition], state_dim: usize, device: &Device) -> Self {
        use burn::tensor::TensorData;

        let batch_size = transitions.len();

        // Flatten states and next_states
        let mut states_flat = Vec::with_capacity(batch_size * state_dim);
        let mut next_states_flat = Vec::with_capacity(batch_size * state_dim);
        let mut actions = Vec::with_capacity(batch_size);
        let mut rewards = Vec::with_capacity(batch_size);
        let mut dones = Vec::with_capacity(batch_size);

        for t in transitions {
            // Pad or truncate state to match state_dim
            let mut state = t.state.clone();
            state.resize(state_dim, 0.0);
            state.truncate(state_dim);
            states_flat.extend(state);

            actions.push(t.action as i32);
            rewards.push(t.reward);
            dones.push(if t.done { 1.0f32 } else { 0.0f32 });

            let mut next_state = t.next_state.clone();
            next_state.resize(state_dim, 0.0);
            next_state.truncate(state_dim);
            next_states_flat.extend(next_state);
        }

        // Create rank-2 tensors for DQN compatibility
        let states_data = TensorData::new(states_flat, [batch_size, state_dim]);
        let states = Tensor::from_data(states_data.convert::<f32>(), device);

        // actions: [batch_size, 1] rank-2 for gather()
        let actions_data = TensorData::new(actions, [batch_size, 1]);
        let actions = Tensor::from_data(actions_data.convert::<i32>(), device);

        // rewards: [batch_size, 1] rank-2 for broadcasting
        let rewards_data = TensorData::new(rewards, [batch_size, 1]);
        let rewards = Tensor::from_data(rewards_data.convert::<f32>(), device);

        let next_states_data = TensorData::new(next_states_flat, [batch_size, state_dim]);
        let next_states = Tensor::from_data(next_states_data.convert::<f32>(), device);

        // dones: [batch_size, 1] rank-2 for broadcasting
        let dones_data = TensorData::new(dones, [batch_size, 1]);
        let dones = Tensor::from_data(dones_data.convert::<f32>(), device);

        Self {
            states,
            actions,
            rewards,
            next_states,
            dones,
        }
    }
}

/// Core ring buffer state: manages head pointer, size, and capacity.
/// Composed by CpuRingBuffer, HybridRingBuffer, and GpuRingBuffer.
#[derive(Debug, Clone)]
pub struct RingBufferCore {
    head: usize,
    size: usize,
    capacity: usize,
}

impl RingBufferCore {
    pub fn new(capacity: usize) -> Self {
        assert!(capacity > 0, "RingBufferCore capacity must be > 0");
        Self {
            head: 0,
            size: 0,
            capacity,
        }
    }

    pub fn advance(&mut self) {
        self.head = (self.head + 1) % self.capacity;
        self.size = (self.size + 1).min(self.capacity);
    }

    pub fn advance_by(&mut self, count: usize) {
        self.head = (self.head + count) % self.capacity;
        self.size = (self.size + count).min(self.capacity);
    }

    pub fn head(&self) -> usize {
        self.head
    }
    pub fn len(&self) -> usize {
        self.size
    }
    pub fn is_empty(&self) -> bool {
        self.size == 0
    }
    pub fn is_full(&self) -> bool {
        self.size == self.capacity
    }
    pub fn can_sample(&self, batch_size: usize) -> bool {
        self.size >= batch_size
    }
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn reset(&mut self) {
        self.head = 0;
        self.size = 0;
    }
}

/// CPU-side ring buffer for experience replay.
///
/// Stores `Transition` structs on CPU, converts to GPU tensors at training time.
/// This follows the Metis `RingBuffer` pattern with O(1) push and i.i.d. random sampling.
///
/// # Architecture
///
/// - **Storage**: `Vec<Transition>` pre-allocated to capacity
/// - **Head**: Index for next write (circular buffer)
/// - **Size**: Current number of stored transitions
/// - **Capacity**: Maximum number of transitions
///
/// # Performance
///
/// - `push()`: O(1) - no allocation after initial capacity
/// - `sample()`: O(batch_size) - random index generation
/// - Memory: CPU-only, no GPU allocation until training time
///
/// # Examples
///
/// ```rust,ignore
/// use burnme_rly::buffer::{CpuRingBuffer, Transition};
///
/// let mut buffer = CpuRingBuffer::new(10_000);
///
/// // Push transitions (O(1))
/// for i in 0..1000 {
///     buffer.push(Transition::new(
///         vec![i as f32; 32],
///         i % 10,
///         i as f32,
///         vec![(i + 1) as f32; 32],
///         false,
///     ));
/// }
///
/// // Sample random batch
/// if let Some(batch) = buffer.sample(32) {
///     assert_eq!(batch.len(), 32);
/// }
/// ```
#[derive(Debug, Clone)]
pub struct CpuRingBuffer {
    /// Storage vector (pre-allocated to capacity)
    storage: Vec<Transition>,
    /// Core ring buffer state (head, size, capacity)
    core: RingBufferCore,
}

impl CpuRingBuffer {
    /// Create a new CPU ring buffer with specified capacity.
    ///
    /// # Arguments
    ///
    /// * `capacity` - Maximum number of transitions to store
    ///
    /// # Examples
    ///
    /// ```rust,ignore
    /// use burnme_rly::buffer::CpuRingBuffer;
    ///
    /// let buffer = CpuRingBuffer::new(100_000);
    /// assert_eq!(buffer.capacity(), 100_000);
    /// assert_eq!(buffer.len(), 0);
    /// ```
    pub fn new(capacity: usize) -> Self {
        assert!(
            capacity > 0,
            "CpuRingBuffer capacity must be > 0 (got {capacity})"
        );
        Self {
            storage: Vec::with_capacity(capacity),
            core: RingBufferCore::new(capacity),
        }
    }

    /// Push a single transition to the buffer (O(1), CPU only).
    ///
    /// Uses circular buffer semantics:
    /// - If not at capacity: appends to storage
    /// - If at capacity: overwrites oldest transition at head position
    ///
    /// # Arguments
    ///
    /// * `transition` - Transition to store
    ///
    /// # Performance
    ///
    /// - Time: O(1) amortized
    /// - Memory: No allocation after initial capacity
    ///
    /// # Examples
    ///
    /// ```rust,ignore
    /// use burnme_rly::buffer::{CpuRingBuffer, Transition};
    ///
    /// let mut buffer = CpuRingBuffer::new(100);
    ///
    /// // Push 150 transitions
    /// for i in 0..150 {
    ///     buffer.push(Transition::new(
    ///         vec![i as f32],
    ///         i % 10,
    ///         i as f32,
    ///         vec![(i + 1) as f32],
    ///         false,
    ///     ));
    /// }
    ///
    /// // Buffer contains only last 100
    /// assert_eq!(buffer.len(), 100);
    /// ```
    pub fn push(&mut self, transition: Transition) {
        if self.storage.len() < self.core.capacity() {
            self.storage.push(transition);
        } else {
            self.storage[self.core.head()] = transition;
        }

        self.core.advance();
    }

    /// Push a batch of transitions efficiently.
    ///
    /// More efficient than calling `push()` N times due to reduced method call overhead.
    /// For `CpuRingBuffer`, this is primarily for API consistency with `GpuRingBuffer`.
    /// The actual push is still O(1) per transition.
    ///
    /// # Arguments
    ///
    /// * `transitions` - Vector of transitions to push
    ///
    /// # Performance
    ///
    /// - Time: O(n) where n is the number of transitions
    /// - Memory: No extra allocation beyond individual pushes
    ///
    /// # Examples
    ///
    /// ```rust,ignore
    /// use burnme_rly::buffer::{CpuRingBuffer, Transition};
    ///
    /// let mut buffer = CpuRingBuffer::new(1000);
    ///
    /// let transitions = vec![
    ///     Transition::new(vec![1.0, 2.0], 0, 0.5, vec![1.1, 2.1], false),
    ///     Transition::new(vec![3.0, 4.0], 1, -0.3, vec![3.1, 4.1], true),
    /// ];
    ///
    /// buffer.push_batch(transitions);
    /// assert_eq!(buffer.len(), 2);
    /// ```
    pub fn push_batch(&mut self, transitions: Vec<Transition>) {
        let count = transitions.len();
        for transition in transitions {
            self.push(transition);
        }

        log::trace!(
            "[STAGE:DIAG] CpuRingBuffer: Pushed batch of {} transitions",
            count
        );
    }

    /// Sample random i.i.d. batch of transitions using `rand::thread_rng()`.
    ///
    /// Returns `Some(Vec<Transition>)` with `batch_size` randomly sampled transitions.
    /// Returns `None` if buffer has fewer transitions than requested.
    ///
    /// # Arguments
    ///
    /// * `batch_size` - Number of transitions to sample
    ///
    /// # Returns
    ///
    /// * `Some(Vec<Transition>)` - Random batch if enough samples available
    /// * `None` - If `self.size < batch_size`
    ///
    /// # Sampling Strategy
    ///
    /// Uses uniform random sampling with replacement:
    /// - Each sample is independent (i.i.d.)
    /// - Same transition may appear multiple times in batch
    /// - Uses `rand::thread_rng()` for fast thread-local randomness
    ///
    /// # Performance
    ///
    /// - Time: O(batch_size) for index generation + cloning
    /// - Memory: Allocates new Vec for batch
    ///
    /// # Examples
    ///
    /// ```rust,ignore
    /// use burnme_rly::buffer::{CpuRingBuffer, Transition};
    ///
    /// let mut buffer = CpuRingBuffer::new(1000);
    ///
    /// // Fill buffer
    /// for i in 0..500 {
    ///     buffer.push(Transition::new(
    ///         vec![i as f32; 32],
    ///         i % 10,
    ///         i as f32,
    ///         vec![(i + 1) as f32; 32],
    ///         false,
    ///     ));
    /// }
    ///
    /// // Sample random batch
    /// if let Some(batch) = buffer.sample(32) {
    ///     assert_eq!(batch.len(), 32);
    /// }
    ///
    /// // Empty buffer returns None
    /// let empty = CpuRingBuffer::new(100);
    /// assert!(empty.sample(10).is_none());
    /// ```
    pub fn sample(&self, batch_size: usize) -> Option<Vec<Transition>> {
        if self.core.len() < batch_size {
            return None;
        }

        let mut rng: Box<dyn Rng> = if sampling_seed() == 0 {
            // Tests assume unseeded randomness when no explicit seed is set.
            Box::new(rand::rng()) as Box<dyn Rng>
        } else {
            Box::new(sampling_rng_advanced()) as Box<dyn Rng>
        };
        let indices: Vec<usize> = (0..batch_size)
            .map(|_| rng.random_range(0..self.core.len()))
            .collect();

        Some(indices.iter().map(|&i| self.storage[i].clone()).collect())
    }

    /// Sample with a specific RNG for reproducibility.
    ///
    /// Returns `Some(Vec<Transition>)` with `batch_size` randomly sampled transitions
    /// using the provided RNG. Returns `None` if buffer has fewer transitions than requested.
    ///
    /// # Arguments
    ///
    /// * `batch_size` - Number of transitions to sample
    /// * `rng` - Random number generator for reproducible sampling
    ///
    /// # Returns
    ///
    /// * `Some(Vec<Transition>)` - Random batch if enough samples available
    /// * `None` - If `self.size < batch_size`
    ///
    /// # Reproducibility
    ///
    /// Using the same seed with the same RNG will produce identical samples:
    ///
    /// ```rust,ignore
    /// use burnme_rly::buffer::{CpuRingBuffer, Transition};
    /// use rand::{SeedableRng, rngs::StdRng};
    ///
    /// let mut buffer = CpuRingBuffer::new(1000);
    /// // Fill buffer...
    ///
    /// // Same seed gives same samples
    /// let mut rng1 = StdRng::seed_from_u64(42);
    /// let samples1 = buffer.sample_with_rng(32, &mut rng1);
    ///
    /// let mut rng2 = StdRng::seed_from_u64(42);
    /// let samples2 = buffer.sample_with_rng(32, &mut rng2);
    ///
    /// assert_eq!(samples1, samples2);
    /// ```
    pub fn sample_with_rng<R: Rng + ?Sized>(
        &self,
        batch_size: usize,
        rng: &mut R,
    ) -> Option<Vec<Transition>> {
        if self.core.len() < batch_size {
            return None;
        }

        let indices: Vec<usize> = (0..batch_size)
            .map(|_| rng.random_range(0..self.core.len()))
            .collect();

        Some(indices.iter().map(|&i| self.storage[i].clone()).collect())
    }

    /// Get current number of transitions stored.
    pub fn len(&self) -> usize {
        self.core.len()
    }

    /// Check if buffer is empty.
    pub fn is_empty(&self) -> bool {
        self.core.is_empty()
    }

    /// Check if buffer has enough samples for a batch.
    ///
    /// # Arguments
    ///
    /// * `batch_size` - Required batch size
    ///
    /// # Returns
    ///
    /// `true` if `self.core.len() >= batch_size`
    pub fn can_sample(&self, batch_size: usize) -> bool {
        self.core.can_sample(batch_size)
    }

    /// Get maximum capacity.
    pub fn capacity(&self) -> usize {
        self.core.capacity()
    }

    /// Check if buffer is full.
    pub fn is_full(&self) -> bool {
        self.core.is_full()
    }

    /// Clear all transitions from the buffer.
    ///
    /// Resets size and head to 0, clears storage vector.
    pub fn clear(&mut self) {
        self.core.reset();
        self.storage.clear();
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
        self.fill_random_seeded(num_transitions, action_dim, state_dim, None);
    }

    /// Fill the buffer with random transitions for warmup initialization using the provided seed.
    ///
    /// If `seed` is `None`, the global sampling seed (set via [`set_sampling_seed`]) is used.
    pub fn fill_random_seeded(
        &mut self,
        num_transitions: usize,
        action_dim: usize,
        state_dim: usize,
        seed: Option<u64>,
    ) {
        use rand::RngExt;
        let mut rng = seed.map_or_else(sampling_rng, StdRng::seed_from_u64);
        let count = num_transitions.min(self.core.capacity() - self.core.len());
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
            self.push(Transition::new(state, action, reward, next_state, done));
        }
        log::info!(
            "[STAGE:WARMUP] Pre-filled buffer with {} random transitions (action_dim={}, state_dim={})",
            count, action_dim, state_dim
        );
    }

    /// Fill buffer with stratified transitions for better state space coverage
    ///
    /// # Arguments
    /// * `config` - Warmup configuration with strategy
    pub fn fill_stratified(&mut self, config: &crate::warmup::WarmupConfig) {
        use crate::warmup::{
            generate_all_stratified, generate_zipfian_transitions, WarmupStrategy,
        };

        let transitions = match &config.strategy {
            WarmupStrategy::PureRandom => {
                // Should not be called with PureRandom - use fill_random instead
                log::warn!("fill_stratified called with PureRandom strategy, using default");
                return;
            }
            WarmupStrategy::Stratified { .. } => generate_all_stratified(config),
            WarmupStrategy::Zipfian { .. } => generate_zipfian_transitions(config),
        };

        // Push transitions up to capacity
        let capacity_remaining = self.core.capacity().saturating_sub(self.core.len());
        let to_push = transitions.len().min(capacity_remaining);

        for transition in transitions.into_iter().take(to_push) {
            self.push(transition);
        }

        log::info!(
            "[STAGE:WARMUP] Filled buffer with {} stratified transitions (strategy: {:?})",
            to_push,
            config.strategy
        );
    }
}

impl Default for CpuRingBuffer {
    fn default() -> Self {
        Self::new(100_000)
    }
}

#[cfg(test)]
mod ring_core_tests {
    use super::RingBufferCore;

    #[test]
    fn test_new() {
        let core = RingBufferCore::new(100);
        assert_eq!(core.head(), 0);
        assert_eq!(core.len(), 0);
        assert_eq!(core.capacity(), 100);
        assert!(core.is_empty());
        assert!(!core.is_full());
    }

    #[test]
    fn test_advance() {
        let mut core = RingBufferCore::new(10);
        for i in 1..=5 {
            core.advance();
            assert_eq!(core.len(), i);
            assert_eq!(core.head(), i % 10);
        }
    }

    #[test]
    fn test_advance_wraps() {
        let mut core = RingBufferCore::new(3);
        core.advance(); // head=1, size=1
        core.advance(); // head=2, size=2
        core.advance(); // head=0, size=3
        assert_eq!(core.head(), 0);
        assert_eq!(core.len(), 3);
        core.advance(); // head=1, size=3 (capped)
        assert_eq!(core.head(), 1);
        assert_eq!(core.len(), 3);
    }

    #[test]
    fn test_advance_by() {
        let mut core = RingBufferCore::new(100);
        core.advance_by(5);
        assert_eq!(core.head(), 5);
        assert_eq!(core.len(), 5);
        core.advance_by(3);
        assert_eq!(core.head(), 8);
        assert_eq!(core.len(), 8);
    }

    #[test]
    fn test_advance_by_wrap_and_cap() {
        let mut core = RingBufferCore::new(10);
        core.advance_by(8);
        core.advance_by(5);
        assert_eq!(core.head(), 3); // (8+5)%10
        assert_eq!(core.len(), 10); // capped
    }

    #[test]
    fn test_can_sample() {
        let mut core = RingBufferCore::new(10);
        assert!(!core.can_sample(1));
        core.advance_by(5);
        assert!(core.can_sample(5));
        assert!(!core.can_sample(6));
    }

    #[test]
    fn test_reset() {
        let mut core = RingBufferCore::new(10);
        core.advance_by(5);
        core.reset();
        assert_eq!(core.head(), 0);
        assert_eq!(core.len(), 0);
        assert!(core.is_empty());
    }
}

// ==================== HybridRingBuffer: CPU Storage → GPU Batch ====================

/// Hybrid ring buffer: stores transitions on CPU, converts to GPU only on sampling.
///
/// This follows the Metis proven pattern:
/// 1. Store transitions as separate CPU vectors (no GPU memory during push)
/// 2. Convert to GPU tensors only during sample_batch(), outputs rank-2 tensors
/// 3. O(1) push — no GPU allocations during training
/// 4. No VRAM leak — memory stays constant
///
/// # Architecture
///
/// - CPU storage: 5 separate vectors (states, actions, rewards, next_states, dones)
/// - GPU conversion: only in sample_batch(), outputs rank-2 tensors
/// - Ring buffer: overwrites oldest transitions when full
///
/// # Example
///
/// ```rust,ignore
/// use burnme_rly::buffer::HybridRingBuffer;
/// ///
/// let mut buffer = HybridRingBuffer::new(10_000, 32);
///
/// buffer.push(vec![1.0; 32], 0, 0.5, vec![2.0; 32], false);
///
/// if let Some(batch) = buffer.sample_batch(32, &device) {
///     // batch.states: [32, 32], batch.actions: [32, 1], etc.
/// }
/// ```
pub struct HybridRingBuffer {
    states: Vec<Vec<f32>>,
    actions: Vec<usize>,
    rewards: Vec<f32>,
    next_states: Vec<Vec<f32>>,
    dones: Vec<bool>,

    core: RingBufferCore,
    state_dim: usize,
}

impl HybridRingBuffer {
    /// Create a new hybrid ring buffer with CPU storage.
    pub fn new(capacity: usize, state_dim: usize) -> Self {
        // Unification B4 (plan P04b, 2026-11-11): capacity fail-fast message aligned with eris's pinned contract.
        assert!(
            capacity > 0,
            "HybridRingBuffer capacity must be > 0 (got {capacity})"
        );
        // Round-2 review M-10 (2026-12-10): fail-fast parity with GpuRingBuffer.
        assert!(
            state_dim > 0,
            "HybridRingBuffer state_dim must be > 0 (got {state_dim})"
        );
        Self {
            states: Vec::with_capacity(capacity),
            actions: Vec::with_capacity(capacity),
            rewards: Vec::with_capacity(capacity),
            next_states: Vec::with_capacity(capacity),
            dones: Vec::with_capacity(capacity),
            core: RingBufferCore::new(capacity),
            state_dim,
        }
    }

    /// Push a single transition — O(1), no GPU allocations.
    pub fn push(
        &mut self,
        state: Vec<f32>,
        action: usize,
        reward: f32,
        next_state: Vec<f32>,
        done: bool,
    ) {
        if self.states.len() < self.core.capacity() {
            self.states.push(state);
            self.actions.push(action);
            self.rewards.push(reward);
            self.next_states.push(next_state);
            self.dones.push(done);
        } else {
            self.states[self.core.head()] = state;
            self.actions[self.core.head()] = action;
            self.rewards[self.core.head()] = reward;
            self.next_states[self.core.head()] = next_state;
            self.dones[self.core.head()] = done;
        }
        self.core.advance();
    }

    /// Push a batch of transitions efficiently.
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
        log::trace!(
            "[STAGE:DIAG] HybridRingBuffer: Pushed batch of {} transitions",
            batch_size
        );
    }

    /// Push batch of transitions (compatibility with CpuRingBuffer API).
    ///
    /// Decomposes transitions into separate vectors and calls push_batch().
    ///
    /// # Arguments
    ///
    /// * `transitions` - Vector of transitions to push
    ///
    /// # Examples
    ///
    /// ```rust,ignore
    /// use burnme_rly::buffer::{HybridRingBuffer, Transition};
    ///
    /// let mut buffer = HybridRingBuffer::new(10_000, 32);
    ///
    /// let transitions = vec![
    ///     Transition::new(vec![1.0; 32], 0, 0.5, vec![2.0; 32], false),
    ///     Transition::new(vec![3.0; 32], 1, -0.3, vec![4.0; 32], true),
    /// ];
    ///
    /// buffer.push_batch_transitions(transitions);
    /// assert_eq!(buffer.len(), 2);
    /// ```
    pub fn push_batch_transitions(&mut self, transitions: Vec<Transition>) {
        let batch_size = transitions.len();
        let mut states = Vec::with_capacity(batch_size);
        let mut actions = Vec::with_capacity(batch_size);
        let mut rewards = Vec::with_capacity(batch_size);
        let mut next_states = Vec::with_capacity(batch_size);
        let mut dones = Vec::with_capacity(batch_size);

        for t in transitions {
            states.push(t.state);
            actions.push(t.action);
            rewards.push(t.reward);
            next_states.push(t.next_state);
            dones.push(t.done);
        }

        self.push_batch(states, actions, rewards, next_states, dones);
    }

    /// Sample transitions and return as Vec<Transition> (compatibility with CpuRingBuffer API).
    ///
    /// Returns `Some(Vec<Transition>)` with `batch_size` randomly sampled transitions.
    /// Returns `None` if buffer has fewer transitions than requested.
    ///
    /// # Arguments
    ///
    /// * `batch_size` - Number of transitions to sample
    ///
    /// # Returns
    ///
    /// * `Some(Vec<Transition>)` - Random batch if enough samples available
    /// * `None` - If `self.size < batch_size`
    ///
    /// # Examples
    ///
    /// ```rust,ignore
    /// use burnme_rly::buffer::{HybridRingBuffer, Transition};
    ///
    /// let mut buffer = HybridRingBuffer::new(10_000, 32);
    ///
    /// // Fill buffer
    /// for i in 0..100 {
    ///     buffer.push(vec![i as f32; 32], i % 10, i as f32, vec![(i + 1) as f32; 32], false);
    /// }
    ///
    /// // Sample random batch
    /// if let Some(batch) = buffer.sample(32) {
    ///     assert_eq!(batch.len(), 32);
    /// }
    ///
    /// // Empty buffer returns None
    /// let empty = HybridRingBuffer::new(100, 32);
    /// assert!(empty.sample(10).is_none());
    /// ```
    pub fn sample(&self, batch_size: usize) -> Option<Vec<Transition>> {
        if self.core.len() < batch_size {
            return None;
        }

        let mut rng: Box<dyn Rng> = if sampling_seed() == 0 {
            // Tests assume unseeded randomness when no explicit seed is set.
            Box::new(rand::rng()) as Box<dyn Rng>
        } else {
            Box::new(sampling_rng_advanced()) as Box<dyn Rng>
        };
        let indices: Vec<usize> = (0..batch_size)
            .map(|_| rng.random_range(0..self.core.len()))
            .collect();

        Some(
            indices
                .iter()
                .map(|&i| {
                    Transition::new(
                        self.states[i].clone(),
                        self.actions[i],
                        self.rewards[i],
                        self.next_states[i].clone(),
                        self.dones[i],
                    )
                })
                .collect(),
        )
    }

    /// Sample a random batch and convert to GPU tensors.
    ///
    /// Returns `Some(TensorTransitionBatch)` if enough samples, `None` otherwise.
    /// Creates rank-2 tensors: states [batch, state_dim], actions [batch, 1], etc.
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
        if self.core.len() < batch_size {
            return None;
        }

        use rand::seq::IteratorRandom;
        let mut rng: Box<dyn Rng> = match seed {
            Some(s) => Box::new(StdRng::seed_from_u64(s)) as Box<dyn Rng>,
            None => {
                if sampling_seed() == 0 {
                    // Tests / default usage: unseeded randomness.
                    Box::new(rand::rng()) as Box<dyn Rng>
                } else {
                    Box::new(sampling_rng_advanced()) as Box<dyn Rng>
                }
            }
        };
        let indices: Vec<usize> = (0..self.core.len()).sample(&mut rng, batch_size);
        if indices.len() < batch_size {
            return None;
        }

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
            batch_dones.push(if self.dones[idx] { 1.0f32 } else { 0.0f32 });
        }

        // Convert to rank-2 GPU tensors
        let states = Tensor::from_data(
            TensorData::new(batch_states, [batch_size, self.state_dim]).convert::<f32>(),
            device,
        );
        let actions = Tensor::from_data(
            TensorData::new(batch_actions, [batch_size, 1]).convert::<i32>(),
            device,
        );
        let rewards = Tensor::from_data(
            TensorData::new(batch_rewards, [batch_size, 1]).convert::<f32>(),
            device,
        );
        let next_states = Tensor::from_data(
            TensorData::new(batch_next_states, [batch_size, self.state_dim]).convert::<f32>(),
            device,
        );
        let dones = Tensor::from_data(
            TensorData::new(batch_dones, [batch_size, 1]).convert::<f32>(),
            device,
        );

        Some(TensorTransitionBatch {
            states,
            actions,
            rewards,
            next_states,
            dones,
        })
    }

    /// Get buffer length.
    pub fn len(&self) -> usize {
        self.core.len()
    }

    /// Check if buffer is empty.
    pub fn is_empty(&self) -> bool {
        self.core.is_empty()
    }

    /// Get buffer capacity.
    pub fn capacity(&self) -> usize {
        self.core.capacity()
    }

    /// Check if buffer is full.
    pub fn is_full(&self) -> bool {
        self.core.is_full()
    }

    /// Get state dimension.
    pub fn state_dim(&self) -> usize {
        self.state_dim
    }

    /// Check if we have enough samples.
    pub fn can_sample(&self, batch_size: usize) -> bool {
        self.core.can_sample(batch_size)
    }

    /// Clear the buffer.
    pub fn clear(&mut self) {
        self.core.reset();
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
        self.fill_random_seeded(num_transitions, action_dim, state_dim, None);
    }

    /// Fill the buffer with random transitions for warmup initialization using the provided seed.
    ///
    /// If `seed` is `None`, the global sampling seed (set via [`set_sampling_seed`]) is used.
    pub fn fill_random_seeded(
        &mut self,
        num_transitions: usize,
        action_dim: usize,
        state_dim: usize,
        seed: Option<u64>,
    ) {
        use rand::RngExt;
        let mut rng = seed.map_or_else(sampling_rng, StdRng::seed_from_u64);
        let count = num_transitions.min(self.core.capacity() - self.core.len());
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
        log::info!(
            "[STAGE:WARMUP] Pre-filled buffer with {} random transitions (action_dim={}, state_dim={})",
            count, action_dim, state_dim
        );
    }

    /// Fill buffer with stratified transitions for better state space coverage
    ///
    /// # Arguments
    /// * `config` - Warmup configuration with strategy
    pub fn fill_stratified(&mut self, config: &crate::warmup::WarmupConfig) {
        use crate::warmup::{
            generate_all_stratified, generate_zipfian_transitions, WarmupStrategy,
        };

        let transitions = match &config.strategy {
            WarmupStrategy::PureRandom => {
                log::warn!("fill_stratified called with PureRandom strategy, using default");
                return;
            }
            WarmupStrategy::Stratified { .. } => generate_all_stratified(config),
            WarmupStrategy::Zipfian { .. } => generate_zipfian_transitions(config),
        };

        // Push transitions up to capacity
        let capacity_remaining = self.core.capacity().saturating_sub(self.core.len());
        let to_push = transitions.len().min(capacity_remaining);

        for transition in transitions.into_iter().take(to_push) {
            // Decompose Transition into components for HybridRingBuffer::push
            self.push(
                transition.state,
                transition.action,
                transition.reward,
                transition.next_state,
                transition.done,
            );
        }

        log::info!(
            "[STAGE:WARMUP] Filled HybridRingBuffer with {} stratified transitions (strategy: {:?})",
            to_push,
            config.strategy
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
            core: self.core.clone(),
            state_dim: self.state_dim,
        }
    }
}

impl std::fmt::Debug for HybridRingBuffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HybridRingBuffer")
            .field("capacity", &self.core.capacity())
            .field("len", &self.core.len())
            .field("state_dim", &self.state_dim)
            .field("head", &self.core.head())
            .finish_non_exhaustive()
    }
}

// ==================== GpuRingBuffer: GPU-Native Storage ====================

/// GPU-native ring buffer storing tensors directly on device.
///
/// Following Burn's official pattern - no CPU→GPU copies!
/// Uses `select()` for O(1) GPU-side sampling.
///
/// # Architecture
///
/// - All tensors stored directly on GPU device
/// - Lazy allocation on first `push()`
/// - Circular buffer with `slice_assign` for in-place updates
/// - O(1) sampling via `select()` - no CPU→GPU copies
///
/// # Example
///
/// ```rust,ignore
/// /// use burn::tensor::Tensor;
/// use burnme_rly::buffer::GpuRingBuffer;
///
/// let device = Device::flex().autodiff();
/// let mut buffer = GpuRingBuffer::new(10_000, 4, &device);
///
/// // Push transitions (GPU tensors)
/// let state = Tensor::from_floats([[1.0, 2.0, 3.0, 4.0]], &device);
/// let next_state = Tensor::from_floats([[1.1, 2.1, 3.1, 4.1]], &device);
/// buffer.push(&state, 0, 0.5, &next_state, false);
///
/// // Sample batch (GPU-side, O(1))
/// if let Some(batch) = buffer.sample(32) {
///     // batch.states, batch.actions, etc. are all GPU tensors
/// }
/// ```
pub struct GpuRingBuffer {
    /// States tensor [capacity, state_dim] on GPU
    states: Option<Tensor<2>>,
    /// Next states tensor [capacity, state_dim] on GPU
    next_states: Option<Tensor<2>>,
    /// Actions tensor [capacity] on GPU (Int)
    actions: Option<Tensor<1, Int>>,
    /// Rewards tensor [capacity] on GPU
    rewards: Option<Tensor<1>>,
    /// Dones tensor [capacity] on GPU (bool as f32: 1.0=true, 0.0=false)
    dones: Option<Tensor<1>>,
    /// Core ring buffer state (head, size, capacity)
    core: RingBufferCore,
    /// State dimension
    state_dim: usize,
    /// Device (stored to ensure same device for all ops)
    device: Device,
}

/// Batch of transitions as GPU tensors (already on device)
#[derive(Debug, Clone)]
pub struct GpuTransitionBatch {
    /// Batch of states \[batch_size, state_dim\]
    pub states: Tensor<2>,
    /// Batch of actions \[batch_size\]
    pub actions: Tensor<1, Int>,
    /// Batch of rewards \[batch_size\]
    pub rewards: Tensor<1>,
    /// Batch of next states \[batch_size, state_dim\]
    pub next_states: Tensor<2>,
    /// Batch of done flags \[batch_size\]
    pub dones: Tensor<1>,
}

impl GpuTransitionBatch {
    /// Get batch size
    pub fn batch_size(&self) -> usize {
        self.states.shape()[0]
    }

    /// Get state dimension
    pub fn state_dim(&self) -> usize {
        self.states.shape()[1]
    }
}

impl GpuRingBuffer {
    /// Create new GPU ring buffer.
    ///
    /// Note: Tensors are lazily allocated on first push.
    ///
    /// # Arguments
    ///
    /// * `capacity` - Maximum number of transitions to store
    /// * `state_dim` - Dimension of state space
    /// * `device` - GPU device for tensor allocation
    ///
    /// # Examples
    ///
    /// ```rust,ignore
    ///     /// use burnme_rly::buffer::GpuRingBuffer;
    ///
    /// let device = Device::flex().autodiff();
    /// let buffer = GpuRingBuffer::new(10_000, 4, &device);
    /// assert_eq!(buffer.capacity(), 10_000);
    /// assert_eq!(buffer.len(), 0);
    /// ```
    pub fn new(capacity: usize, state_dim: usize, device: &Device) -> Self {
        assert!(capacity > 0, "GpuRingBuffer capacity must be > 0");
        assert!(state_dim > 0, "GpuRingBuffer state_dim must be > 0");
        Self {
            states: None,
            next_states: None,
            actions: None,
            rewards: None,
            dones: None,
            core: RingBufferCore::new(capacity),
            state_dim,
            device: device.clone(),
        }
    }

    /// Push a single transition to the buffer.
    ///
    /// On first push, allocates GPU tensors.
    /// Uses circular buffer overwrite when full.
    ///
    /// # Arguments
    ///
    /// * `state` - Current state [1, state_dim]
    /// * `action` - Action taken (usize for discrete)
    /// * `reward` - Reward received
    /// * `next_state` - Next state [1, state_dim]
    /// * `done` - Whether episode is done
    ///
    /// # Performance
    ///
    /// - First push: O(capacity × state_dim) for allocation
    /// - Subsequent pushes: O(state_dim) for slice_assign
    /// - Memory: GPU-only, allocated once on first push
    ///
    /// # Examples
    ///
    /// ```rust,ignore
    ///     /// use burn::tensor::Tensor;
    /// use burnme_rly::buffer::GpuRingBuffer;
    ///
    /// let device = Device::flex().autodiff();
    /// let mut buffer = GpuRingBuffer::new(100, 4, &device);
    ///
    /// let state = Tensor::from_floats([[1.0, 2.0, 3.0, 4.0]], &device);
    /// let next_state = Tensor::from_floats([[1.1, 2.1, 3.1, 4.1]], &device);
    /// buffer.push(&state, 0, 0.5, &next_state, false);
    ///
    /// assert_eq!(buffer.len(), 1);
    /// ```
    pub fn push(
        &mut self,
        state: &Tensor<2>, // [1, state_dim]
        action: usize,
        reward: f32,
        next_state: &Tensor<2>, // [1, state_dim]
        done: bool,
    ) {
        // Validate shapes
        assert_eq!(
            state.dims(),
            [1, self.state_dim],
            "State tensor shape must be [1, {}], got {:?}",
            self.state_dim,
            state.dims()
        );
        assert_eq!(
            next_state.dims(),
            [1, self.state_dim],
            "Next state tensor shape must be [1, {}], got {:?}",
            self.state_dim,
            next_state.dims()
        );

        // Lazy allocation on first push
        if self.states.is_none() {
            self.allocate_buffers();
        }

        // Get the index to write to
        let idx = self.core.head();

        // Use slice_assign to write at specific index
        // states[idx] = state
        self.states = self
            .states
            .take()
            .map(|s| s.slice_assign([idx..idx + 1, 0..self.state_dim], state.clone()));

        self.next_states = self
            .next_states
            .take()
            .map(|s| s.slice_assign([idx..idx + 1, 0..self.state_dim], next_state.clone()));

        // For scalars, we need to create tensors and assign
        let action_tensor = Tensor::<1, Int>::from_data(
            TensorData::new(vec![action as i32], [1]).convert::<i32>(),
            &self.device,
        );
        self.actions = self.actions.take().map(|a| {
            // Note: slice_assign for 1D tensor - pass range directly, not in array
            a.slice_assign(idx..idx + 1, action_tensor)
        });

        let reward_tensor = Tensor::<1>::from_data(
            TensorData::new(vec![reward], [1]).convert::<f32>(),
            &self.device,
        );
        self.rewards = self
            .rewards
            .take()
            .map(|r| r.slice_assign(idx..idx + 1, reward_tensor));

        let done_tensor = Tensor::<1>::from_data(
            TensorData::new(vec![if done { 1.0f32 } else { 0.0f32 }], [1]).convert::<f32>(),
            &self.device,
        );
        self.dones = self
            .dones
            .take()
            .map(|d| d.slice_assign(idx..idx + 1, done_tensor));

        // Update ring buffer state
        self.core.advance();
    }

    /// Push a batch of transitions efficiently.
    ///
    /// Much faster than calling push() N times - does bulk operations.
    ///
    /// # Arguments
    ///
    /// * `states` - Batch of states \[batch_size, state_dim\]
    /// * `actions` - Batch of actions \[batch_size\]
    /// * `rewards` - Batch of rewards \[batch_size\]
    /// * `next_states` - Batch of next states \[batch_size, state_dim\]
    /// * `dones` - Batch of done flags \[batch_size\]
    ///
    /// # Performance
    ///
    /// - Time: O(batch_size × state_dim) - bulk operations
    /// - Memory: GPU-only, no extra allocations
    ///
    /// # Examples
    ///
    /// ```rust,ignore
    ///     /// use burn::tensor::Tensor;
    /// use burnme_rly::buffer::GpuRingBuffer;
    ///
    /// let device = Device::flex().autodiff();
    /// let mut buffer = GpuRingBuffer::new(1000, 4, &device);
    ///
    /// let states = Tensor::from_floats([[1.0, 2.0, 3.0, 4.0]; 32], &device);
    /// let actions = Tensor::from_data(TensorData::new(vec![0i32; 32], [32]), &device);
    /// let rewards = Tensor::from_floats([0.5f32; 32], &device);
    /// let next_states = Tensor::from_floats([[1.1, 2.1, 3.1, 4.1]; 32], &device);
    /// let dones = Tensor::from_floats([0.0f32; 32], &device);
    ///
    /// buffer.push_batch(&states, &actions, &rewards, &next_states, &dones);
    /// assert_eq!(buffer.len(), 32);
    /// ```
    pub fn push_batch(
        &mut self,
        states: &Tensor<2>,       // [batch_size, state_dim]
        actions: &Tensor<1, Int>, // [batch_size]
        rewards: &Tensor<1>,      // [batch_size]
        next_states: &Tensor<2>,  // [batch_size, state_dim]
        dones: &Tensor<1>,        // [batch_size]
    ) {
        let batch_size = states.dims()[0];
        if batch_size == 0 {
            return;
        }

        // Ensure buffers are allocated
        if self.states.is_none() {
            self.allocate_buffers();
        }

        // Handle wrap-around by splitting into chunks
        let start_idx = self.core.head();
        let end_idx = (start_idx + batch_size).min(self.core.capacity());
        let first_chunk = end_idx - start_idx;

        // Push first chunk
        if first_chunk > 0 {
            self.states = self.states.take().map(|s| {
                s.slice_assign(
                    [start_idx..end_idx, 0..self.state_dim],
                    states.clone().slice([0..first_chunk, 0..self.state_dim]),
                )
            });

            self.next_states = self.next_states.take().map(|s| {
                s.slice_assign(
                    [start_idx..end_idx, 0..self.state_dim],
                    next_states
                        .clone()
                        .slice([0..first_chunk, 0..self.state_dim]),
                )
            });

            self.actions = self
                .actions
                .take()
                .map(|a| a.slice_assign(start_idx..end_idx, actions.clone().slice(0..first_chunk)));
            self.rewards = self
                .rewards
                .take()
                .map(|r| r.slice_assign(start_idx..end_idx, rewards.clone().slice(0..first_chunk)));
            self.dones = self
                .dones
                .take()
                .map(|d| d.slice_assign(start_idx..end_idx, dones.clone().slice(0..first_chunk)));

            self.core.advance_by(first_chunk);
        }

        // Handle wrap-around if needed
        if first_chunk < batch_size {
            let rem_states = states
                .clone()
                .slice([first_chunk..batch_size, 0..self.state_dim]);
            let rem_actions = actions.clone().slice(first_chunk..batch_size);
            let rem_rewards = rewards.clone().slice(first_chunk..batch_size);
            let rem_next = next_states
                .clone()
                .slice([first_chunk..batch_size, 0..self.state_dim]);
            let rem_dones = dones.clone().slice(first_chunk..batch_size);

            self.push_batch(
                &rem_states,
                &rem_actions,
                &rem_rewards,
                &rem_next,
                &rem_dones,
            );
        }
    }

    /// Sample a random batch using GPU operations.
    ///
    /// Uses `select()` for O(1) GPU-side sampling - no CPU→GPU copies!
    ///
    /// # Arguments
    ///
    /// * `batch_size` - Number of transitions to sample
    ///
    /// # Returns
    ///
    /// * `Some(GpuTransitionBatch)` - Random batch if enough samples available
    /// * `None` - If `self.len < batch_size`
    ///
    /// # Performance
    ///
    /// - Time: O(batch_size) for random index generation + O(1) for select()
    /// - Memory: GPU-only, no CPU→GPU copies
    ///
    /// # Examples
    ///
    /// ```rust,ignore
    ///     /// use burn::tensor::Tensor;
    /// use burnme_rly::buffer::GpuRingBuffer;
    ///
    /// let device = Device::flex().autodiff();
    /// let mut buffer = GpuRingBuffer::new(1000, 4, &device);
    ///
    /// // Fill buffer
    /// for i in 0..100 {
    ///     let state = Tensor::from_floats([[i as f32; 4]], &device);
    ///     let next_state = Tensor::from_floats([[(i + 1) as f32; 4]], &device);
    ///     buffer.push(&state, i % 10, i as f32 * 0.1, &next_state, false);
    /// }
    ///
    /// // Sample batch
    /// if let Some(batch) = buffer.sample(32) {
    ///     assert_eq!(batch.batch_size(), 32);
    ///     assert_eq!(batch.state_dim(), 4);
    /// }
    /// ```
    pub fn sample(&self, batch_size: usize) -> Option<GpuTransitionBatch> {
        if self.core.len() < batch_size {
            return None;
        }

        // GPU-native random index generation (no CPU->GPU copy)
        let indices = Tensor::<1, Int>::random(
            [batch_size],
            Distribution::Uniform(0.0, self.core.len() as f64),
            &self.device,
        );

        // Use select() to sample from GPU tensors - O(1)!
        let states = self.states.as_ref()?.clone().select(0, indices.clone());
        let next_states = self
            .next_states
            .as_ref()?
            .clone()
            .select(0, indices.clone());
        let actions = self.actions.as_ref()?.clone().select(0, indices.clone());
        let rewards = self.rewards.as_ref()?.clone().select(0, indices.clone());
        let dones = self.dones.as_ref()?.clone().select(0, indices);

        Some(GpuTransitionBatch {
            states,
            actions,
            rewards,
            next_states,
            dones,
        })
    }

    /// Sample with a specific RNG for reproducibility.
    ///
    /// Returns `Some(GpuTransitionBatch)` with `batch_size` randomly sampled transitions
    /// using the provided RNG. Returns `None` if buffer has fewer transitions than requested.
    ///
    /// # Arguments
    ///
    /// * `batch_size` - Number of transitions to sample
    /// * `rng` - Random number generator for reproducible sampling
    ///
    /// # Returns
    ///
    /// * `Some(GpuTransitionBatch<B>)` - Random batch if enough samples available
    /// * `None` - If `self.len < batch_size`
    ///
    /// # Note
    ///
    /// This method uses CPU-based random index generation for reproducibility.
    /// GPU-native `Distribution::random()` does not support custom RNG seeds.
    /// For reproducible experiments, use this method with a seeded RNG.
    /// For maximum performance, use `sample()` which uses GPU-native random generation.
    ///
    /// # Reproducibility
    ///
    /// Using the same seed with the same RNG will produce identical samples:
    ///
    /// ```rust,ignore
    ///     /// use burnme_rly::buffer::GpuRingBuffer;
    /// use rand::{SeedableRng, rngs::StdRng};
    ///
    /// let device = Device::flex().autodiff();
    /// let buffer = GpuRingBuffer::new(1000, 4, &device);
    /// // Fill buffer...
    ///
    /// // Same seed gives same samples
    /// let mut rng1 = StdRng::seed_from_u64(42);
    /// let samples1 = buffer.sample_with_rng(32, &mut rng1);
    ///
    /// let mut rng2 = StdRng::seed_from_u64(42);
    /// let samples2 = buffer.sample_with_rng(32, &mut rng2);
    ///
    /// assert_eq!(samples1.batch_size(), samples2.batch_size());
    /// ```
    pub fn sample_with_rng<R: Rng + ?Sized>(
        &self,
        batch_size: usize,
        rng: &mut R,
    ) -> Option<GpuTransitionBatch> {
        if self.core.len() < batch_size {
            return None;
        }

        // CPU-based index generation for reproducibility
        // GPU-native Distribution::random() does not support custom RNG seeds
        let indices: Vec<i32> = (0..batch_size)
            .map(|_| rng.random_range(0..self.core.len()) as i32)
            .collect();

        // Create indices tensor
        let indices_tensor = Tensor::<1, Int>::from_data(
            TensorData::new(indices, [batch_size]).convert::<i32>(),
            &self.device,
        );

        // Use select() to sample from GPU tensors - O(1)!
        let states = self
            .states
            .as_ref()?
            .clone()
            .select(0, indices_tensor.clone());
        let next_states = self
            .next_states
            .as_ref()?
            .clone()
            .select(0, indices_tensor.clone());
        let actions = self
            .actions
            .as_ref()?
            .clone()
            .select(0, indices_tensor.clone());
        let rewards = self
            .rewards
            .as_ref()?
            .clone()
            .select(0, indices_tensor.clone());
        let dones = self.dones.as_ref()?.clone().select(0, indices_tensor);

        Some(GpuTransitionBatch {
            states,
            actions,
            rewards,
            next_states,
            dones,
        })
    }

    /// Get current number of transitions
    pub fn len(&self) -> usize {
        self.core.len()
    }

    /// Check if empty
    pub fn is_empty(&self) -> bool {
        self.core.is_empty()
    }

    /// Check if can sample
    pub fn can_sample(&self, batch_size: usize) -> bool {
        self.core.can_sample(batch_size)
    }

    /// Get capacity
    pub fn capacity(&self) -> usize {
        self.core.capacity()
    }

    /// Check if full
    pub fn is_full(&self) -> bool {
        self.core.is_full()
    }

    /// Clear all transitions.
    ///
    /// Note: We keep the allocated tensors, just reset counters.
    pub fn clear(&mut self) {
        self.core.reset();

        // Zero out tensor data to prevent stale data
        if let Some(ref mut s) = self.states {
            *s = Tensor::<2>::zeros([self.core.capacity(), self.state_dim], &self.device);
        }
        if let Some(ref mut ns) = self.next_states {
            *ns = Tensor::<2>::zeros([self.core.capacity(), self.state_dim], &self.device);
        }
        if let Some(ref mut a) = self.actions {
            *a = Tensor::<1, Int>::zeros([self.core.capacity()], &self.device);
        }
        if let Some(ref mut r) = self.rewards {
            *r = Tensor::<1>::zeros([self.core.capacity()], &self.device);
        }
        if let Some(ref mut d) = self.dones {
            *d = Tensor::<1>::zeros([self.core.capacity()], &self.device);
        }
    }

    /// Allocate GPU tensors (called lazily on first push)
    fn allocate_buffers(&mut self) {
        self.states = Some(Tensor::zeros(
            [self.core.capacity(), self.state_dim],
            &self.device,
        ));
        self.next_states = Some(Tensor::zeros(
            [self.core.capacity(), self.state_dim],
            &self.device,
        ));
        self.actions = Some(Tensor::zeros([self.core.capacity()], &self.device));
        self.rewards = Some(Tensor::zeros([self.core.capacity()], &self.device));
        self.dones = Some(Tensor::zeros([self.core.capacity()], &self.device));
    }

    /// Fill buffer with stratified transitions
    ///
    /// Generates stratified transitions on CPU, converts to tensors,
    /// and pushes to GPU buffer.
    ///
    /// # Arguments
    /// * `config` - Warmup configuration
    ///
    /// # Note
    /// This method respects buffer capacity and will not overwrite existing
    /// transitions beyond what's needed to fill the buffer.
    pub fn fill_stratified(&mut self, config: &crate::warmup::WarmupConfig) {
        use crate::warmup::{
            generate_all_stratified, generate_zipfian_transitions, WarmupStrategy,
        };

        // Generate transitions on CPU
        let transitions = match &config.strategy {
            WarmupStrategy::PureRandom => {
                log::warn!("fill_stratified called with PureRandom on GpuRingBuffer");
                return;
            }
            WarmupStrategy::Stratified { .. } => generate_all_stratified(config),
            WarmupStrategy::Zipfian { .. } => generate_zipfian_transitions(config),
        };

        // Calculate how many we can actually push
        let capacity_remaining = self.capacity().saturating_sub(self.len());
        let to_push = transitions.len().min(capacity_remaining);

        if to_push == 0 {
            log::debug!("[STAGE:WARMUP] GpuRingBuffer already full, skipping fill_stratified");
            return;
        }

        // Take only the transitions we can fit
        let transitions_to_push: Vec<_> = transitions.into_iter().take(to_push).collect();

        // Push each transition individually
        for transition in transitions_to_push {
            self.push_transition_cpu(transition);
        }

        log::info!(
            "[STAGE:WARMUP] Filled GpuRingBuffer with {} stratified transitions (strategy: {:?})",
            to_push,
            config.strategy
        );
    }

    /// Helper to push a CPU transition to GPU buffer
    ///
    /// Converts Transition components to GPU tensors and pushes.
    fn push_transition_cpu(&mut self, transition: Transition) {
        // Convert state to tensor [1, state_dim]
        let state_len = transition.state.len();
        let state = Tensor::from_data(
            TensorData::new(transition.state, [1, state_len]).convert::<f32>(),
            &self.device,
        );

        // Convert next_state to tensor [1, state_dim]
        let next_state_len = transition.next_state.len();
        let next_state = Tensor::from_data(
            TensorData::new(transition.next_state, [1, next_state_len]).convert::<f32>(),
            &self.device,
        );

        // Push using existing push method
        self.push(
            &state,
            transition.action,
            transition.reward,
            &next_state,
            transition.done,
        );
    }
}

impl std::fmt::Debug for GpuRingBuffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuRingBuffer")
            .field("capacity", &self.core.capacity())
            .field("len", &self.core.len())
            .field("write_head", &self.core.head())
            .field("state_dim", &self.state_dim)
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Local alias for the shared test mutex that serializes tests mutating the
    /// process-global sampling seed/counter.
    use super::SAMPLING_SEED_TEST_MUTEX as SEED_TEST_MUTEX;

    #[test]
    fn test_transition() {
        let transition = Transition::new(vec![1.0, 2.0, 3.0], 1, 0.5, vec![1.1, 2.1, 3.1], false);
        assert_eq!(transition.state.len(), 3);
        assert_eq!(transition.action, 1);
    }

    // ==================== CpuRingBuffer Tests ====================

    #[test]
    fn test_cpu_ring_buffer_new() {
        let buffer = CpuRingBuffer::new(1000);
        assert_eq!(buffer.capacity(), 1000);
        assert_eq!(buffer.len(), 0);
        assert!(buffer.is_empty());
        assert!(!buffer.can_sample(1));
    }

    #[test]
    fn test_cpu_ring_buffer_push() {
        let mut buffer = CpuRingBuffer::new(100);

        for i in 0..50 {
            buffer.push(Transition::new(
                vec![i as f32],
                i % 10,
                i as f32,
                vec![(i + 1) as f32],
                false,
            ));
        }

        assert_eq!(buffer.len(), 50);
        assert!(!buffer.is_empty());
        assert!(buffer.can_sample(32));
        assert!(!buffer.can_sample(64));
    }

    #[test]
    fn test_cpu_ring_buffer_wrap_around() {
        let mut buffer = CpuRingBuffer::new(10);

        // Push 20 items (wrap around twice)
        for i in 0..20 {
            buffer.push(Transition::new(
                vec![i as f32],
                i,
                i as f32,
                vec![i as f32],
                false,
            ));
        }

        // Should only have last 10
        assert_eq!(buffer.len(), 10);
        assert!(buffer.is_full());
    }

    #[test]
    fn test_cpu_ring_buffer_sample() {
        let mut buffer = CpuRingBuffer::new(100);

        // Fill buffer
        for i in 0..50 {
            buffer.push(Transition::new(
                vec![i as f32; 32],
                i % 10,
                i as f32,
                vec![(i + 1) as f32; 32],
                false,
            ));
        }

        // Sample should work
        let batch = buffer.sample(32);
        assert!(batch.is_some());
        assert_eq!(batch.unwrap().len(), 32);

        // Empty buffer should return None
        let empty = CpuRingBuffer::new(100);
        assert!(empty.sample(10).is_none());

        // Insufficient samples should return None
        let mut small = CpuRingBuffer::new(100);
        for i in 0..5 {
            small.push(Transition::new(
                vec![i as f32],
                i,
                i as f32,
                vec![i as f32],
                false,
            ));
        }
        assert!(small.sample(10).is_none());
    }

    #[test]
    fn test_cpu_ring_buffer_clear() {
        let mut buffer = CpuRingBuffer::new(100);

        // Fill buffer
        for i in 0..50 {
            buffer.push(Transition::new(
                vec![i as f32],
                i,
                i as f32,
                vec![i as f32],
                false,
            ));
        }

        assert_eq!(buffer.len(), 50);

        // Clear
        buffer.clear();

        assert_eq!(buffer.len(), 0);
        assert!(buffer.is_empty());
        assert!(!buffer.can_sample(1));
    }

    #[test]
    fn test_cpu_ring_buffer_o1_push() {
        let mut buffer = CpuRingBuffer::new(10000);

        // Push 50000 transitions - should be O(n), not O(n²)
        for i in 0..50000 {
            buffer.push(Transition::new(
                vec![i as f32; 32],
                i % 10,
                i as f32,
                vec![(i + 1) as f32; 32],
                false,
            ));
        }

        // Should only have capacity items
        assert_eq!(buffer.len(), 10000);
        assert!(buffer.is_full());
    }

    // ==================== TensorTransitionBatch Tests ====================

    #[test]
    fn test_tensor_transition_batch_from_transitions() {
        let device = Device::flex().autodiff();

        let transitions = vec![
            Transition::new(vec![1.0, 2.0], 0, 0.5, vec![1.1, 2.1], false),
            Transition::new(vec![3.0, 4.0], 1, -0.3, vec![3.1, 4.1], true),
            Transition::new(vec![5.0, 6.0], 2, 1.0, vec![5.1, 6.1], false),
        ];

        let batch = TensorTransitionBatch::from_transitions(&transitions, 2, &device);

        assert_eq!(batch.batch_size(), 3);
        assert_eq!(batch.state_dim(), 2);

        // Verify shapes
        assert_eq!(batch.states.dims(), [3, 2]);
        assert_eq!(batch.actions.dims(), [3, 1]);
        assert_eq!(batch.rewards.dims(), [3, 1]);
        assert_eq!(batch.next_states.dims(), [3, 2]);
        assert_eq!(batch.dones.dims(), [3, 1]);

        // Verify values
        let states_data: Vec<f32> = batch
            .states
            .into_data()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .expect("Failed to convert states");
        assert_eq!(states_data, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);

        let actions_data: Vec<i32> = batch
            .actions
            .into_data()
            .convert::<i32>()
            .try_to_vec::<i32>()
            .expect("Failed to convert actions");
        assert_eq!(actions_data, vec![0, 1, 2]);

        let rewards_data: Vec<f32> = batch
            .rewards
            .into_data()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .expect("Failed to convert rewards");
        assert!((rewards_data[0] - 0.5).abs() < 1e-5);
        assert!((rewards_data[1] - (-0.3)).abs() < 1e-5);
        assert!((rewards_data[2] - 1.0).abs() < 1e-5);

        let dones_data: Vec<f32> = batch
            .dones
            .into_data()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .expect("Failed to convert dones");
        assert_eq!(dones_data, vec![0.0, 1.0, 0.0]);
    }

    #[test]
    fn test_tensor_transition_batch_padding() {
        let device = Device::flex().autodiff();

        // Transitions with states smaller than state_dim
        let transitions = vec![
            Transition::new(vec![1.0], 0, 0.5, vec![1.1], false),
            Transition::new(vec![2.0], 1, -0.3, vec![2.1], true),
        ];

        let batch = TensorTransitionBatch::from_transitions(&transitions, 4, &device);

        assert_eq!(batch.batch_size(), 2);
        assert_eq!(batch.state_dim(), 4); // Padded to 4

        // Verify states are padded with zeros
        let states_data: Vec<f32> = batch
            .states
            .into_data()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .expect("Failed to convert states");
        assert_eq!(states_data, vec![1.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn test_tensor_transition_batch_truncation() {
        let device = Device::flex().autodiff();

        // Transitions with states larger than state_dim
        let transitions = vec![
            Transition::new(
                vec![1.0, 2.0, 3.0, 4.0, 5.0],
                0,
                0.5,
                vec![1.1, 2.1, 3.1, 4.1, 5.1],
                false,
            ),
            Transition::new(
                vec![6.0, 7.0, 8.0, 9.0, 10.0],
                1,
                -0.3,
                vec![6.1, 7.1, 8.1, 9.1, 10.1],
                true,
            ),
        ];

        let batch = TensorTransitionBatch::from_transitions(&transitions, 2, &device);

        assert_eq!(batch.batch_size(), 2);
        assert_eq!(batch.state_dim(), 2); // Truncated to 2

        // Verify states are truncated
        let states_data: Vec<f32> = batch
            .states
            .into_data()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .expect("Failed to convert states");
        assert_eq!(states_data, vec![1.0, 2.0, 6.0, 7.0]);
    }

    #[test]
    fn test_cpu_ring_buffer_sample_batch_integration() {
        let device = Device::flex().autodiff();
        let mut buffer = CpuRingBuffer::new(1000);

        // Fill buffer
        for i in 0..100 {
            buffer.push(Transition::new(
                vec![i as f32; 8],
                i % 10,
                i as f32,
                vec![(i + 1) as f32; 8],
                i == 99,
            ));
        }

        // Sample and convert to batch
        if let Some(transitions) = buffer.sample(32) {
            let batch = TensorTransitionBatch::from_transitions(&transitions, 8, &device);

            assert_eq!(batch.batch_size(), 32);
            assert_eq!(batch.state_dim(), 8);
            assert_eq!(batch.states.dims(), [32, 8]);
            assert_eq!(batch.actions.dims(), [32, 1]);
        } else {
            panic!("Should have sampled batch");
        }
    }

    #[test]
    fn test_gather_operation_with_rank2_actions() {
        use burn::tensor::{Tensor, TensorData};

        let device = Device::flex().autodiff();

        // Create Q-values tensor [batch_size, num_actions]
        // Each row represents Q-values for different actions
        let q_values_data = vec![
            1.0, 2.0, 3.0, // Sample 0: Q(s,0)=1, Q(s,1)=2, Q(s,2)=3
            4.0, 5.0, 6.0, // Sample 1: Q(s,0)=4, Q(s,1)=5, Q(s,2)=6
            7.0, 8.0, 9.0, // Sample 2: Q(s,0)=7, Q(s,1)=8, Q(s,2)=9
            10.0, 11.0, 12.0, // Sample 3: Q(s,0)=10, Q(s,1)=11, Q(s,2)=12
        ];
        let q_values: Tensor<2> = Tensor::from_data(
            TensorData::new(q_values_data, [4, 3]).convert::<f32>(),
            &device,
        );

        // Create rank-2 actions tensor [batch_size, 1] for gather operation
        // Actions: [1, 2, 0, 1] - selecting different actions for each sample
        let actions_data = vec![1i32, 2, 0, 1];
        let actions: Tensor<2, Int> = Tensor::from_data(
            TensorData::new(actions_data, [4, 1]).convert::<i32>(),
            &device,
        );

        // Verify actions shape is rank-2 [batch_size, 1]
        assert_eq!(actions.dims(), [4, 1]);

        // Use gather operation to extract Q(s, a) values
        // gather(dim=1, indices=actions) extracts values along dimension 1
        let gathered = q_values.gather(1, actions);

        // Verify output shape is [batch_size, 1]
        assert_eq!(gathered.dims(), [4, 1]);

        // Verify gathered values match expected Q(s, a) values
        // Expected: [Q(s0,a1)=2, Q(s1,a2)=6, Q(s2,a0)=7, Q(s3,a1)=11]
        let gathered_data: Vec<f32> = gathered
            .into_data()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .expect("Failed to convert gathered values");

        assert!(
            (gathered_data[0] - 2.0).abs() < 1e-5,
            "Expected Q(s0,a1)=2.0, got {}",
            gathered_data[0]
        );
        assert!(
            (gathered_data[1] - 6.0).abs() < 1e-5,
            "Expected Q(s1,a2)=6.0, got {}",
            gathered_data[1]
        );
        assert!(
            (gathered_data[2] - 7.0).abs() < 1e-5,
            "Expected Q(s2,a0)=7.0, got {}",
            gathered_data[2]
        );
        assert!(
            (gathered_data[3] - 11.0).abs() < 1e-5,
            "Expected Q(s3,a1)=11.0, got {}",
            gathered_data[3]
        );
    }

    #[test]
    fn test_tensor_batch_gather_compatibility() {
        use burn::tensor::{Tensor, TensorData};

        let device = Device::flex().autodiff();

        // Create transitions with specific actions
        let transitions = vec![
            Transition::new(vec![1.0, 2.0], 0, 0.5, vec![1.1, 2.1], false),
            Transition::new(vec![3.0, 4.0], 2, -0.3, vec![3.1, 4.1], true),
            Transition::new(vec![5.0, 6.0], 1, 1.0, vec![5.1, 6.1], false),
        ];

        // Convert to tensor batch - actions should be rank-2 [3, 1]
        let batch = TensorTransitionBatch::from_transitions(&transitions, 2, &device);

        // Verify actions tensor shape
        assert_eq!(batch.actions.dims(), [3, 1]);

        // Create Q-values for each sample [batch_size, num_actions]
        // Assuming 3 possible actions
        let q_values_data = vec![
            1.0, 2.0, 3.0, // Sample 0
            4.0, 5.0, 6.0, // Sample 1
            7.0, 8.0, 9.0, // Sample 2
        ];
        let q_values: Tensor<2> = Tensor::from_data(
            TensorData::new(q_values_data, [3, 3]).convert::<f32>(),
            &device,
        );

        // Gather Q-values using rank-2 actions tensor
        let gathered = q_values.gather(1, batch.actions.clone());

        // Verify shape
        assert_eq!(gathered.dims(), [3, 1]);

        // Verify values match expected Q(s, a)
        // Actions: [0, 2, 1] -> Expected: [Q(s0,0)=1, Q(s1,2)=6, Q(s2,1)=8]
        let gathered_data: Vec<f32> = gathered
            .into_data()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .expect("Failed to convert gathered values");

        assert!(
            (gathered_data[0] - 1.0).abs() < 1e-5,
            "Expected Q(s0,a0)=1.0, got {}",
            gathered_data[0]
        );
        assert!(
            (gathered_data[1] - 6.0).abs() < 1e-5,
            "Expected Q(s1,a2)=6.0, got {}",
            gathered_data[1]
        );
        assert!(
            (gathered_data[2] - 8.0).abs() < 1e-5,
            "Expected Q(s2,a1)=8.0, got {}",
            gathered_data[2]
        );
    }

    // ==================== Random Sampling Variation Tests ====================

    #[test]
    fn test_cpu_ring_buffer_sample_varied_results() {
        let mut buffer = CpuRingBuffer::new(1000);

        // Fill buffer with distinct transitions
        for i in 0..500 {
            buffer.push(Transition::new(
                vec![i as f32; 16],
                i % 100,
                i as f32 / 100.0,
                vec![(i + 1) as f32; 16],
                i % 50 == 49,
            ));
        }

        // Sample multiple times and verify results are rarely identical
        let sample1 = buffer.sample(32).expect("Should sample batch");
        let sample2 = buffer.sample(32).expect("Should sample batch");
        let sample3 = buffer.sample(32).expect("Should sample batch");

        // With 500 transitions and batch size 32, probability of identical samples is extremely low
        // Check that at least two samples differ
        let samples_equal_1_2 = sample1
            .iter()
            .zip(sample2.iter())
            .all(|(a, b)| a.state == b.state && a.action == b.action && a.reward == b.reward);

        let samples_equal_2_3 = sample2
            .iter()
            .zip(sample3.iter())
            .all(|(a, b)| a.state == b.state && a.action == b.action && a.reward == b.reward);

        // At least one pair should differ (probability of all identical is ~10^-50)
        assert!(
            !samples_equal_1_2 || !samples_equal_2_3,
            "Random samples should produce varied results across multiple calls"
        );
    }

    #[test]
    fn test_cpu_ring_buffer_sample_diversity_across_calls() {
        let mut buffer = CpuRingBuffer::new(1000);

        // Fill buffer with unique transitions
        for i in 0..800 {
            buffer.push(Transition::new(
                vec![i as f32; 8],
                i % 10,
                i as f32,
                vec![(i + 1) as f32; 8],
                false,
            ));
        }

        // Collect unique states from multiple samples
        // Use u32 representation to avoid f32 Hash/Eq issues
        let mut all_unique_states = std::collections::HashSet::new();

        for _ in 0..10 {
            if let Some(batch) = buffer.sample(64) {
                for transition in batch {
                    // Use first element of state as identifier (convert to u32 bits for Hash)
                    all_unique_states.insert(transition.state[0].to_bits());
                }
            }
        }

        // With 800 transitions and 10 samples of 64, we should see significant diversity
        // Expected unique states: much more than 64 (single sample size)
        assert!(
            all_unique_states.len() > 200,
            "Random sampling should produce diverse results across multiple calls, got {} unique states",
            all_unique_states.len()
        );
    }

    #[test]
    fn test_cpu_ring_buffer_sample_statistical_variation() {
        let mut buffer = CpuRingBuffer::new(1000);

        // Fill buffer with transitions having varying rewards
        for i in 0..500 {
            buffer.push(Transition::new(
                vec![i as f32; 4],
                i % 5,
                (i % 100) as f32 / 10.0, // Rewards from 0.0 to 9.9
                vec![(i + 1) as f32; 4],
                false,
            ));
        }

        // Sample multiple times and compute mean reward for each sample
        let mut sample_means = Vec::new();

        for _ in 0..20 {
            if let Some(batch) = buffer.sample(100) {
                let mean_reward: f32 = batch.iter().map(|t| t.reward).sum::<f32>() / 100.0;
                sample_means.push(mean_reward);
            }
        }

        // Verify there's variation in sample means (they shouldn't all be identical)
        let min_mean = sample_means.iter().cloned().fold(f32::INFINITY, f32::min);
        let max_mean = sample_means
            .iter()
            .cloned()
            .fold(f32::NEG_INFINITY, f32::max);

        assert!(
            (max_mean - min_mean) > 0.1,
            "Sample means should vary across calls (range: {} to {})",
            min_mean,
            max_mean
        );
    }

    // ==================== Reproducibility Tests ====================

    #[test]
    fn test_sampled_batches_differ_across_calls_when_seeded() {
        let _guard = SEED_TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());

        // Assert the counter-advance mechanism directly instead of relying on
        // the process-global seed, which other tests race in parallel mode.
        // Two RNGs seeded from the same global seed but with different counter
        // values must produce different first draws.
        let mut rng1 = sampling_rng_advanced();
        let mut rng2 = sampling_rng_advanced();

        let draw1 = rng1.random_range(0..1_000_000_u64);
        let draw2 = rng2.random_range(0..1_000_000_u64);

        assert_ne!(
            draw1, draw2,
            "two advanced draws with the same seed must differ (counter advances)"
        );
    }

    #[test]
    fn test_seed_reset_reproduces_draw_sequence() {
        // Explicit-seed variant: no dependency on the process-global seed
        // (other tests' set_sampling_seed calls race it in parallel mode).
        // The sample_with_rng API is per-call deterministic: two calls with the
        // same fresh StdRng produce identical batches, while a different seed
        // yields a different batch.
        use rand::{rngs::StdRng, SeedableRng};

        let mut buffer = CpuRingBuffer::new(64);
        for i in 0..64 {
            buffer.push(Transition::new(
                vec![i as f32; 4],
                i % 10,
                i as f32,
                vec![(i + 1) as f32; 4],
                false,
            ));
        }

        let sample_with = |seed: u64| {
            let mut rng = StdRng::seed_from_u64(seed);
            buffer
                .sample_with_rng(8, &mut rng)
                .expect("Should sample")
                .iter()
                .flat_map(|t| t.state.clone())
                .collect::<Vec<f32>>()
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
    fn test_cpu_ring_buffer_sample_with_rng_reproducible() {
        use rand::{rngs::StdRng, SeedableRng};

        let mut buffer = CpuRingBuffer::new(1000);

        // Fill buffer with distinct transitions
        for i in 0..500 {
            buffer.push(Transition::new(
                vec![i as f32; 8],
                i % 10,
                i as f32 / 100.0,
                vec![(i + 1) as f32; 8],
                i % 50 == 49,
            ));
        }

        // Sample with same seed twice
        let mut rng1 = StdRng::seed_from_u64(42);
        let samples1 = buffer
            .sample_with_rng(32, &mut rng1)
            .expect("Should sample");

        let mut rng2 = StdRng::seed_from_u64(42);
        let samples2 = buffer
            .sample_with_rng(32, &mut rng2)
            .expect("Should sample");

        // Same seed should give identical samples
        assert_eq!(samples1.len(), samples2.len());
        for (s1, s2) in samples1.iter().zip(samples2.iter()) {
            assert_eq!(s1.state, s2.state);
            assert_eq!(s1.action, s2.action);
            assert_eq!(s1.reward, s2.reward);
            assert_eq!(s1.next_state, s2.next_state);
            assert_eq!(s1.done, s2.done);
        }
    }

    #[test]
    fn test_cpu_ring_buffer_sample_with_rng_different_seeds() {
        use rand::{rngs::StdRng, SeedableRng};

        let mut buffer = CpuRingBuffer::new(1000);

        // Fill buffer with distinct transitions
        for i in 0..500 {
            buffer.push(Transition::new(
                vec![i as f32; 8],
                i % 10,
                i as f32 / 100.0,
                vec![(i + 1) as f32; 8],
                false,
            ));
        }

        // Sample with different seeds
        let mut rng1 = StdRng::seed_from_u64(42);
        let samples1 = buffer
            .sample_with_rng(32, &mut rng1)
            .expect("Should sample");

        let mut rng2 = StdRng::seed_from_u64(123);
        let samples2 = buffer
            .sample_with_rng(32, &mut rng2)
            .expect("Should sample");

        // Different seeds should likely give different samples
        // (probability of identical samples is extremely low)
        let all_identical = samples1
            .iter()
            .zip(samples2.iter())
            .all(|(a, b)| a.state == b.state && a.action == b.action);

        assert!(
            !all_identical,
            "Different seeds should produce different samples"
        );
    }

    #[test]
    fn test_cpu_ring_buffer_sample_with_rng_insufficient_samples() {
        use rand::{rngs::StdRng, SeedableRng};

        let mut buffer = CpuRingBuffer::new(100);

        // Push only 5 transitions
        for i in 0..5 {
            buffer.push(Transition::new(
                vec![i as f32],
                i,
                i as f32,
                vec![i as f32],
                false,
            ));
        }

        let mut rng = StdRng::seed_from_u64(42);

        // Should return None when insufficient samples
        assert!(buffer.sample_with_rng(10, &mut rng).is_none());

        // But 5 should work
        assert!(buffer.sample_with_rng(5, &mut rng).is_some());
    }

    #[test]
    fn test_gpu_ring_buffer_sample_with_rng_reproducible() {
        use rand::{rngs::StdRng, SeedableRng};

        let device = Device::flex().autodiff();
        let mut buffer = GpuRingBuffer::new(1000, 4, &device);

        // Fill buffer with distinct transitions
        for i in 0..500 {
            let state = Tensor::from_floats([[i as f32; 4]], &device);
            let next_state = Tensor::from_floats([[(i + 1) as f32; 4]], &device);
            buffer.push(&state, i % 100, i as f32 / 100.0, &next_state, i % 50 == 49);
        }

        // Sample with same seed twice
        let mut rng1 = StdRng::seed_from_u64(42);
        let batch1 = buffer
            .sample_with_rng(32, &mut rng1)
            .expect("Should sample");

        let mut rng2 = StdRng::seed_from_u64(42);
        let batch2 = buffer
            .sample_with_rng(32, &mut rng2)
            .expect("Should sample");

        // Same seed should give identical batches
        assert_eq!(batch1.batch_size(), batch2.batch_size());
        assert_eq!(batch1.state_dim(), batch2.state_dim());

        // Compare tensor data
        let states1: Vec<f32> = batch1
            .states
            .into_data()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .expect("Failed to convert states1");
        let states2: Vec<f32> = batch2
            .states
            .into_data()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .expect("Failed to convert states2");
        assert_eq!(states1, states2);

        let actions1: Vec<i32> = batch1
            .actions
            .into_data()
            .convert::<i32>()
            .try_to_vec::<i32>()
            .expect("Failed to convert actions1");
        let actions2: Vec<i32> = batch2
            .actions
            .into_data()
            .convert::<i32>()
            .try_to_vec::<i32>()
            .expect("Failed to convert actions2");
        assert_eq!(actions1, actions2);
    }

    #[test]
    fn test_gpu_ring_buffer_sample_with_rng_different_seeds() {
        use rand::{rngs::StdRng, SeedableRng};

        let device = Device::flex().autodiff();
        let mut buffer = GpuRingBuffer::new(1000, 4, &device);

        // Fill buffer with distinct transitions
        for i in 0..500 {
            let state = Tensor::from_floats([[i as f32; 4]], &device);
            let next_state = Tensor::from_floats([[(i + 1) as f32; 4]], &device);
            buffer.push(&state, i % 100, i as f32 / 100.0, &next_state, false);
        }

        // Sample with different seeds
        let mut rng1 = StdRng::seed_from_u64(42);
        let batch1 = buffer
            .sample_with_rng(32, &mut rng1)
            .expect("Should sample");

        let mut rng2 = StdRng::seed_from_u64(123);
        let batch2 = buffer
            .sample_with_rng(32, &mut rng2)
            .expect("Should sample");

        // Different seeds should likely give different samples
        assert_eq!(batch1.batch_size(), 32);
        assert_eq!(batch2.batch_size(), 32);

        // Compare state data - should differ
        let states1: Vec<f32> = batch1
            .states
            .into_data()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .expect("Failed to convert states1");
        let states2: Vec<f32> = batch2
            .states
            .into_data()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .expect("Failed to convert states2");

        // Very unlikely to be identical with different seeds
        assert_ne!(
            states1, states2,
            "Different seeds should produce different samples"
        );
    }

    #[test]
    fn test_gpu_ring_buffer_sample_with_rng_insufficient_samples() {
        use rand::{rngs::StdRng, SeedableRng};

        let device = Device::flex().autodiff();
        let mut buffer = GpuRingBuffer::new(100, 4, &device);

        // Push only 5 transitions
        for i in 0..5 {
            let state = Tensor::from_floats([[i as f32; 4]], &device);
            let next_state = Tensor::from_floats([[(i + 1) as f32; 4]], &device);
            buffer.push(&state, i, i as f32, &next_state, false);
        }

        let mut rng = StdRng::seed_from_u64(42);

        // Should return None when insufficient samples
        assert!(buffer.sample_with_rng(10, &mut rng).is_none());

        // But 5 should work
        assert!(buffer.sample_with_rng(5, &mut rng).is_some());
    }

    // ==================== CPU Storage Tests ====================

    // ==================== GpuRingBuffer Tests ====================

    #[test]
    fn test_gpu_ring_buffer_creation() {
        let device = Device::flex().autodiff();
        let buffer = GpuRingBuffer::new(100, 4, &device);
        assert_eq!(buffer.capacity(), 100);
        assert_eq!(buffer.len(), 0);
        assert!(buffer.is_empty());
        assert!(!buffer.can_sample(1));
    }

    #[test]
    fn test_gpu_ring_buffer_push() {
        let device = Device::flex().autodiff();
        let mut buffer = GpuRingBuffer::new(100, 4, &device);

        // Create sample tensors
        let state = Tensor::from_floats([[1.0, 2.0, 3.0, 4.0]], &device);
        let next_state = Tensor::from_floats([[1.1, 2.1, 3.1, 4.1]], &device);

        buffer.push(&state, 0, 0.5, &next_state, false);

        assert_eq!(buffer.len(), 1);
        assert!(!buffer.is_empty());
        assert!(buffer.can_sample(1));
    }

    #[test]
    fn test_gpu_ring_buffer_sample() {
        let device = Device::flex().autodiff();
        let mut buffer = GpuRingBuffer::new(100, 4, &device);

        // Push multiple transitions
        for i in 0..50 {
            let state = Tensor::from_floats([[i as f32; 4]], &device);
            let next_state = Tensor::from_floats([[(i + 1) as f32; 4]], &device);
            buffer.push(&state, i % 10, i as f32 * 0.1, &next_state, i % 5 == 0);
        }

        // Sample batch
        let batch = buffer.sample(32).expect("Should sample");
        assert_eq!(batch.batch_size(), 32); // batch_size
        assert_eq!(batch.state_dim(), 4); // state_dim

        // Verify tensor shapes
        assert_eq!(batch.states.dims(), [32, 4]);
        assert_eq!(batch.actions.dims(), [32]);
        assert_eq!(batch.rewards.dims(), [32]);
        assert_eq!(batch.next_states.dims(), [32, 4]);
        assert_eq!(batch.dones.dims(), [32]);
    }

    #[test]
    fn test_gpu_ring_buffer_circular() {
        // Test that buffer wraps around correctly
        let device = Device::flex().autodiff();
        let mut buffer = GpuRingBuffer::new(10, 4, &device);

        // Fill beyond capacity
        for i in 0..15 {
            let state = Tensor::from_floats([[i as f32; 4]], &device);
            let next_state = Tensor::from_floats([[(i + 1) as f32; 4]], &device);
            buffer.push(&state, i % 10, i as f32 * 0.1, &next_state, false);
        }

        // Should still work and have 10 items
        assert_eq!(buffer.len(), 10);
        assert!(buffer.is_full());

        // Can still sample
        let batch = buffer.sample(5).expect("Should sample");
        assert_eq!(batch.batch_size(), 5);
        assert_eq!(batch.state_dim(), 4);
    }

    #[test]
    fn test_gpu_ring_buffer_clear() {
        let device = Device::flex().autodiff();
        let mut buffer = GpuRingBuffer::new(100, 4, &device);

        // Fill buffer
        for i in 0..50 {
            let state = Tensor::from_floats([[i as f32; 4]], &device);
            let next_state = Tensor::from_floats([[(i + 1) as f32; 4]], &device);
            buffer.push(&state, i, i as f32, &next_state, false);
        }

        assert_eq!(buffer.len(), 50);

        // Clear
        buffer.clear();

        assert_eq!(buffer.len(), 0);
        assert!(buffer.is_empty());
        assert!(!buffer.can_sample(1));
    }

    #[test]
    fn test_gpu_ring_buffer_insufficient_samples() {
        let device = Device::flex().autodiff();
        let mut buffer = GpuRingBuffer::new(100, 4, &device);

        // Push only 5 transitions
        for i in 0..5 {
            let state = Tensor::from_floats([[i as f32; 4]], &device);
            let next_state = Tensor::from_floats([[(i + 1) as f32; 4]], &device);
            buffer.push(&state, i, i as f32, &next_state, false);
        }

        // Try to sample more than available
        assert!(buffer.sample(10).is_none());

        // But sampling 5 should work
        let batch = buffer.sample(5);
        assert!(batch.is_some());
    }

    #[test]
    fn test_gpu_ring_buffer_sample_varied_results() {
        let device = Device::flex().autodiff();
        let mut buffer = GpuRingBuffer::new(1000, 4, &device);

        // Fill buffer with distinct transitions
        for i in 0..500 {
            let state = Tensor::from_floats([[i as f32; 4]], &device);
            let next_state = Tensor::from_floats([[(i + 1) as f32; 4]], &device);
            buffer.push(&state, i % 100, i as f32 / 100.0, &next_state, i % 50 == 49);
        }

        // Sample multiple times
        let batch1 = buffer.sample(32).expect("Should sample");
        let batch2 = buffer.sample(32).expect("Should sample");

        // Batches should have correct shape
        assert_eq!(batch1.batch_size(), 32);
        assert_eq!(batch2.batch_size(), 32);
    }

    #[test]
    fn test_gpu_ring_buffer_lazy_allocation() {
        let device = Device::flex().autodiff();
        let mut buffer = GpuRingBuffer::new(100, 4, &device);

        // Before first push, tensors are not allocated
        // (We can't directly test this, but we can verify it works after push)

        // After first push, everything should work
        let state = Tensor::from_floats([[1.0, 2.0, 3.0, 4.0]], &device);
        let next_state = Tensor::from_floats([[1.1, 2.1, 3.1, 4.1]], &device);
        buffer.push(&state, 0, 0.5, &next_state, false);

        assert_eq!(buffer.len(), 1);
        let batch = buffer.sample(1).expect("Should sample");
        assert_eq!(batch.batch_size(), 1);
    }

    #[test]
    fn test_gpu_ring_buffer_done_flags() {
        let device = Device::flex().autodiff();
        let mut buffer = GpuRingBuffer::new(100, 4, &device);

        // Push transitions with specific done flags
        let state = Tensor::from_floats([[1.0, 2.0, 3.0, 4.0]], &device);
        let next_state = Tensor::from_floats([[1.1, 2.1, 3.1, 4.1]], &device);

        buffer.push(&state, 0, 0.5, &next_state, false); // not done
        buffer.push(&state, 1, 0.3, &next_state, true); // done
        buffer.push(&state, 2, 0.7, &next_state, false); // not done

        let batch = buffer.sample(3).expect("Should sample");

        // Verify dones tensor shape
        assert_eq!(batch.dones.dims(), [3]);
    }

    #[test]
    fn test_gpu_ring_buffer_actions_int_type() {
        let device = Device::flex().autodiff();
        let mut buffer = GpuRingBuffer::new(100, 4, &device);

        // Push transitions with different actions
        for i in 0..10 {
            let state = Tensor::from_floats([[i as f32; 4]], &device);
            let next_state = Tensor::from_floats([[(i + 1) as f32; 4]], &device);
            buffer.push(&state, i % 5, i as f32, &next_state, false);
        }

        let batch = buffer.sample(10).expect("Should sample");

        // Verify actions tensor has Int type (compile-time check)
        // and correct shape
        assert_eq!(batch.actions.dims(), [10]);
    }

    #[test]
    fn test_gpu_ring_buffer_capacity_boundary() {
        let device = Device::flex().autodiff();
        let mut buffer = GpuRingBuffer::new(10, 4, &device);

        // Fill exactly to capacity
        for i in 0..10 {
            let state = Tensor::from_floats([[i as f32; 4]], &device);
            let next_state = Tensor::from_floats([[(i + 1) as f32; 4]], &device);
            buffer.push(&state, i, i as f32, &next_state, i == 9);
        }

        assert_eq!(buffer.len(), 10);
        assert!(buffer.is_full());

        // Sample full batch
        let batch = buffer.sample(10).expect("Should sample");
        assert_eq!(batch.batch_size(), 10);
    }

    #[test]
    fn test_cpu_ring_buffer_no_gpu_allocation() {
        // This test verifies that CpuRingBuffer operations don't require GPU device
        // The buffer should work entirely on CPU without any Backend dependency

        let mut buffer = CpuRingBuffer::new(1000);

        // Push transitions without any GPU device
        for i in 0..100 {
            buffer.push(Transition::new(
                vec![i as f32; 32],
                i % 10,
                i as f32,
                vec![(i + 1) as f32; 32],
                i % 20 == 19,
            ));
        }

        // Verify buffer state
        assert_eq!(buffer.len(), 100);
        assert!(!buffer.is_full());
        assert!(buffer.can_sample(50));

        // Sample without GPU
        let batch = buffer.sample(32).expect("Should sample");
        assert_eq!(batch.len(), 32);

        // Verify all transitions are intact (CPU storage)
        for transition in &batch {
            assert_eq!(transition.state.len(), 32);
            assert_eq!(transition.next_state.len(), 32);
        }
    }

    #[test]
    fn test_cpu_ring_buffer_cpu_only_lifecycle() {
        // Test complete lifecycle without GPU involvement
        let mut buffer = CpuRingBuffer::new(500);

        // Phase 1: Fill buffer on CPU
        for i in 0..600 {
            // Wrap around will occur
            buffer.push(Transition::new(
                vec![i as f32; 16],
                i % 20,
                (i * 2) as f32,
                vec![(i + 1) as f32; 16],
                i % 100 == 99,
            ));
        }

        // Verify capacity constraint (CPU memory management)
        assert_eq!(buffer.len(), 500);
        assert!(buffer.is_full());

        // Phase 2: Sample on CPU
        let samples = buffer.sample(128).expect("Should sample");
        assert_eq!(samples.len(), 128);

        // Phase 3: Clear on CPU
        buffer.clear();
        assert_eq!(buffer.len(), 0);
        assert!(buffer.is_empty());

        // Phase 4: Reuse buffer on CPU
        for i in 0..50 {
            buffer.push(Transition::new(
                vec![i as f32; 8],
                i,
                i as f32,
                vec![(i + 1) as f32; 8],
                false,
            ));
        }
        assert_eq!(buffer.len(), 50);
    }

    // ==================== Enhanced Tensor Shape Tests ====================

    #[test]
    fn test_tensor_transition_batch_all_tensor_shapes() {
        let device = Device::flex().autodiff();

        let transitions = vec![
            Transition::new(vec![1.0, 2.0, 3.0], 0, 0.5, vec![1.1, 2.1, 3.1], false),
            Transition::new(vec![4.0, 5.0, 6.0], 1, -0.3, vec![4.1, 5.1, 6.1], true),
        ];

        let batch = TensorTransitionBatch::from_transitions(
            &transitions,
            3, // state_dim
            &device,
        );

        // Verify all tensor shapes explicitly
        assert_eq!(
            batch.states.dims(),
            [2, 3],
            "states should be [batch_size, state_dim]"
        );
        assert_eq!(
            batch.actions.dims(),
            [2, 1],
            "actions should be [batch_size, 1] for gather()"
        );
        assert_eq!(
            batch.rewards.dims(),
            [2, 1],
            "rewards should be [batch_size, 1] for broadcast"
        );
        assert_eq!(
            batch.next_states.dims(),
            [2, 3],
            "next_states should be [batch_size, state_dim]"
        );
        assert_eq!(
            batch.dones.dims(),
            [2, 1],
            "dones should be [batch_size, 1] for broadcast"
        );

        // Verify rank (number of dimensions)
        assert_eq!(batch.states.shape().num_dims(), 2);
        assert_eq!(batch.actions.shape().num_dims(), 2);
        assert_eq!(batch.rewards.shape().num_dims(), 2);
        assert_eq!(batch.next_states.shape().num_dims(), 2);
        assert_eq!(batch.dones.shape().num_dims(), 2);
    }

    #[test]
    fn test_tensor_transition_batch_single_element_batch() {
        let device = Device::flex().autodiff();

        let transitions = vec![Transition::new(
            vec![7.0, 8.0],
            3,
            1.5,
            vec![7.1, 8.1],
            true,
        )];

        let batch = TensorTransitionBatch::from_transitions(&transitions, 2, &device);

        // Verify single-element batch shapes
        assert_eq!(batch.batch_size(), 1);
        assert_eq!(batch.states.dims(), [1, 2]);
        assert_eq!(batch.actions.dims(), [1, 1]);
        assert_eq!(batch.rewards.dims(), [1, 1]);
        assert_eq!(batch.next_states.dims(), [1, 2]);
        assert_eq!(batch.dones.dims(), [1, 1]);

        // Verify values
        let states_data: Vec<f32> = batch
            .states
            .into_data()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .expect("Failed to convert states");
        assert_eq!(states_data, vec![7.0, 8.0]);

        let dones_data: Vec<f32> = batch
            .dones
            .into_data()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .expect("Failed to convert dones");
        assert_eq!(dones_data, vec![1.0]); // true -> 1.0
    }

    #[test]
    fn test_tensor_transition_batch_large_batch() {
        let device = Device::flex().autodiff();

        // Create a larger batch
        let transitions: Vec<Transition> = (0..256)
            .map(|i| {
                Transition::new(
                    vec![i as f32; 64],
                    i % 10,
                    i as f32 / 256.0,
                    vec![(i + 1) as f32; 64],
                    i % 50 == 49,
                )
            })
            .collect();

        let batch = TensorTransitionBatch::from_transitions(&transitions, 64, &device);

        // Verify large batch shapes
        assert_eq!(batch.batch_size(), 256);
        assert_eq!(batch.state_dim(), 64);
        assert_eq!(batch.states.dims(), [256, 64]);
        assert_eq!(batch.actions.dims(), [256, 1]);
        assert_eq!(batch.rewards.dims(), [256, 1]);
        assert_eq!(batch.next_states.dims(), [256, 64]);
        assert_eq!(batch.dones.dims(), [256, 1]);
    }

    // ==================== HybridRingBuffer Tests ====================

    #[test]
    fn test_hybrid_buffer_push_and_len() {
        let mut buffer = HybridRingBuffer::new(100, 4);
        buffer.push(
            vec![1.0, 2.0, 3.0, 4.0],
            0,
            0.5,
            vec![1.1, 2.1, 3.1, 4.1],
            false,
        );
        buffer.push(
            vec![5.0, 6.0, 7.0, 8.0],
            1,
            -0.3,
            vec![5.1, 6.1, 7.1, 8.1],
            true,
        );
        assert_eq!(buffer.len(), 2);
        assert_eq!(buffer.state_dim(), 4);
        assert!(!buffer.is_full());
    }

    #[test]
    fn test_hybrid_buffer_wraparound() {
        let mut buffer = HybridRingBuffer::new(10, 4);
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
        let mut buffer = HybridRingBuffer::new(100, 4);
        for i in 0..50 {
            buffer.push(
                vec![i as f32; 4],
                i % 10,
                i as f32,
                vec![(i + 1) as f32; 4],
                false,
            );
        }
        let batch = buffer.sample_batch(16, &device);
        assert!(batch.is_some());
        let batch = batch.unwrap();
        assert_eq!(batch.batch_size(), 16);
        assert_eq!(batch.state_dim(), 4);
        // Check shapes are rank-2
        assert_eq!(batch.states.dims(), [16, 4]);
        assert_eq!(batch.actions.dims(), [16, 1]);
    }

    #[test]
    fn test_hybrid_buffer_sample_none_when_empty() {
        let device = Device::flex().autodiff();
        let buffer = HybridRingBuffer::new(100, 4);
        assert!(buffer.sample_batch(10, &device).is_none());
    }

    #[test]
    fn test_hybrid_buffer_clear() {
        let mut buffer = HybridRingBuffer::new(100, 4);
        for i in 0..50 {
            buffer.push(
                vec![i as f32; 4],
                i,
                i as f32,
                vec![(i + 1) as f32; 4],
                false,
            );
        }
        assert_eq!(buffer.len(), 50);
        buffer.clear();
        assert_eq!(buffer.len(), 0);
        assert!(buffer.is_empty());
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

    // ==================== Buffer Fill Stratified Tests (Task 05b) ====================

    #[test]
    fn test_cpu_ring_buffer_fill_stratified() {
        use crate::warmup::{WarmupConfig, WarmupStrategy};

        let mut buffer = CpuRingBuffer::new(100);
        let config = WarmupConfig::new(10, 20).with_strategy(WarmupStrategy::stratified(10));

        buffer.fill_stratified(&config);

        // Should have 80 transitions (8 strata * 10 samples)
        assert_eq!(buffer.len(), 80);

        // Sample a transition and verify structure
        let batch = buffer.sample(1).unwrap();
        assert_eq!(batch.len(), 1);
        assert_eq!(batch[0].state.len(), 20);
    }

    #[test]
    fn test_hybrid_ring_buffer_fill_stratified() {
        use crate::warmup::{WarmupConfig, WarmupStrategy};

        let mut buffer = HybridRingBuffer::new(100, 20);
        let config = WarmupConfig::new(10, 20).with_strategy(WarmupStrategy::stratified(10));

        buffer.fill_stratified(&config);

        // Should have 80 transitions (8 strata * 10 samples)
        assert_eq!(buffer.len(), 80);
    }

    #[test]
    fn test_fill_stratified_respects_capacity() {
        use crate::warmup::{WarmupConfig, WarmupStrategy};

        let mut buffer = CpuRingBuffer::new(50); // Small capacity
        let config = WarmupConfig::new(10, 20).with_strategy(WarmupStrategy::stratified(10));

        buffer.fill_stratified(&config);

        // Should be capped at capacity (50), since 80 > 50
        assert_eq!(buffer.len(), 50);

        // Test with even smaller capacity
        let mut buffer2 = CpuRingBuffer::new(20); // Very small capacity
        buffer2.fill_stratified(&config);

        // Should be capped at capacity (20)
        assert_eq!(buffer2.len(), 20);
    }

    #[test]
    fn test_fill_random_still_works() {
        let mut buffer = CpuRingBuffer::new(100);
        // Use fill_random directly (not via fill_with_strategy with PureRandom)
        // since PureRandom's num_transitions() returns 0
        buffer.fill_random(50, 10, 20);

        // Should have transitions (fill_random generates them)
        assert_eq!(buffer.len(), 50);
    }

    #[test]
    fn test_fill_stratified_all_strata_present() {
        use crate::warmup::{WarmupConfig, WarmupStrategy};

        let mut buffer = CpuRingBuffer::new(200);
        let config = WarmupConfig::new(10, 20).with_strategy(WarmupStrategy::stratified(20));

        buffer.fill_stratified(&config);

        // Sample multiple transitions and verify variety
        let batch = buffer.sample(50).unwrap();

        // Calculate variance in states - should be diverse
        let states: Vec<f32> = batch.iter().flat_map(|t| t.state.iter().cloned()).collect();

        let mean: f32 = states.iter().sum::<f32>() / states.len() as f32;
        let variance: f32 =
            states.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / states.len() as f32;

        // High variance indicates diverse samples from different strata
        assert!(
            variance > 0.01,
            "States should be diverse (variance: {})",
            variance
        );
    }

    // ==================== Data-integrity tests (audit 2026-11-11) ====================
    //
    // These pin the data-loss / data-corruption invariants: strict FIFO
    // overwrite order, sampled-content fidelity, CPU→tensor bit-exact
    // round-trips, each sampling path's replacement policy, and the warmup
    // prefill path. They complement the shape/len tests above.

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
    fn make_transition(id: u32) -> Transition {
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
        Transition::new(state, action, reward, next_state, id.is_multiple_of(5))
    }

    fn push_by_id(buffer: &mut HybridRingBuffer, id: u32) {
        let t = make_transition(id);
        buffer.push(t.state, t.action, t.reward, t.next_state, t.done);
    }

    /// Assert a sampled `Transition` equals the canonical transition for its
    /// id, bit-exactly.
    fn assert_transition_matches(transition: &Transition, id: u32) {
        let expected = make_transition(id);
        assert_eq!(
            bits(&transition.state),
            bits(&expected.state),
            "state bits id {}",
            id
        );
        assert_eq!(transition.action, expected.action, "action id {}", id);
        assert_eq!(
            transition.reward.to_bits(),
            expected.reward.to_bits(),
            "reward bits id {}",
            id
        );
        assert_eq!(
            bits(&transition.next_state),
            bits(&expected.next_state),
            "next_state bits id {}",
            id
        );
        assert_eq!(transition.done, expected.done, "done id {}", id);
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
            .sample_batch(buffer.len(), device)
            .expect("batch == len must always sample");
        decode_batch(batch)
    }

    /// Assert a decoded row equals the canonical transition for `id`.
    fn assert_row_matches(decoded: &DecodedBatch, row: usize, id: u32) {
        let t = make_transition(id);
        assert_eq!(decoded.states[row], bits(&t.state), "state bits id {}", id);
        assert_eq!(decoded.actions[row], t.action as i32, "action id {}", id);
        assert_eq!(
            decoded.rewards[row],
            t.reward.to_bits(),
            "reward bits id {}",
            id
        );
        assert_eq!(
            decoded.next_states[row],
            bits(&t.next_state),
            "next_state bits id {}",
            id
        );
        let expected_done = if t.done { 1.0f32 } else { 0.0f32 };
        assert_eq!(
            decoded.dones[row],
            expected_done.to_bits(),
            "done id {}",
            id
        );
    }

    /// Invariant (lifecycle): len/is_full track the exact wrap boundaries
    /// (c-1, c, c+1, 2c, 2c+1 pushes into capacity c).
    #[test]
    fn test_cpu_ring_buffer_len_at_wrap_boundaries() {
        for (cap, pushes) in [(8, 7), (8, 8), (8, 9), (8, 16), (8, 17)] {
            let mut buffer = CpuRingBuffer::new(cap);
            for id in 0..pushes as u32 {
                buffer.push(make_transition(id));
            }
            assert_eq!(
                buffer.len(),
                pushes.min(cap),
                "len after {} pushes into capacity {}",
                pushes,
                cap
            );
            assert_eq!(
                buffer.is_full(),
                pushes >= cap,
                "is_full at {} pushes",
                pushes
            );
            assert_eq!(
                buffer.is_empty(),
                pushes == 0,
                "is_empty at {} pushes",
                pushes
            );
        }
    }

    /// Invariant (data loss): pushing capacity + k evicts the OLDEST k —
    /// evicted ids never resurface in samples, every survivor is observed,
    /// and each sampled transition bit-matches its canonical content.
    #[test]
    fn test_cpu_ring_buffer_overwrite_order_survivors() {
        const CAP: usize = 16;
        let mut buffer = CpuRingBuffer::new(CAP);
        for id in 0..24u32 {
            buffer.push(make_transition(id));
        }
        assert_eq!(buffer.len(), CAP);
        assert!(buffer.is_full());

        let mut seen = std::collections::HashSet::new();
        let mut rng = StdRng::seed_from_u64(7);
        for _ in 0..60 {
            let batch = buffer.sample_with_rng(CAP, &mut rng).expect("len == batch");
            for t in &batch {
                let id = t.state[0] as u32;
                assert!((8..24).contains(&id), "evicted id {} resurfaced", id);
                assert_transition_matches(t, id);
                seen.insert(id);
            }
        }
        assert_eq!(seen.len(), CAP, "all survivors must be sampled");
    }

    /// Invariant (edges): capacity 1 keeps only the newest transition; capacity 2
    /// keeps the newest two.
    #[test]
    fn test_cpu_ring_buffer_capacity_one_and_two() {
        let mut one = CpuRingBuffer::new(1);
        one.push(make_transition(0));
        one.push(make_transition(1));
        assert_eq!(one.len(), 1);
        assert!(one.is_full());
        let mut rng = StdRng::seed_from_u64(1);
        assert!(one.sample_with_rng(2, &mut rng).is_none(), "batch > len");
        let batch = one.sample_with_rng(1, &mut rng).expect("len == batch");
        assert_transition_matches(&batch[0], 1); // id 0 must be gone

        let mut two = CpuRingBuffer::new(2);
        for id in 0..3u32 {
            two.push(make_transition(id));
        }
        assert_eq!(two.len(), 2);
        assert!(two.is_full());
        let mut seen = std::collections::HashSet::new();
        for _ in 0..40 {
            let batch = two.sample_with_rng(2, &mut rng).expect("len == batch");
            for t in &batch {
                let id = t.state[0] as u32;
                assert!((1..3).contains(&id), "evicted id {} resurfaced", id);
                assert_transition_matches(t, id);
                seen.insert(id);
            }
        }
        assert_eq!(seen.len(), 2);
    }

    /// Invariant (loss): after clear() + refill, pre-clear transitions must
    /// never resurface; only newly pushed data is observable.
    #[test]
    fn test_cpu_ring_buffer_clear_reuse_no_stale_data() {
        let mut buffer = CpuRingBuffer::new(16);
        for id in 0..16u32 {
            buffer.push(make_transition(id));
        }
        buffer.clear();
        assert_eq!(buffer.len(), 0);
        assert!(buffer.is_empty());
        let mut rng = StdRng::seed_from_u64(1);
        assert!(
            buffer.sample_with_rng(1, &mut rng).is_none(),
            "cleared buffer"
        );

        for id in 100..110u32 {
            buffer.push(make_transition(id));
        }
        assert_eq!(buffer.len(), 10);
        let mut seen = std::collections::HashSet::new();
        for _ in 0..100 {
            let batch = buffer.sample_with_rng(10, &mut rng).expect("len == batch");
            for t in &batch {
                let id = t.state[0] as u32;
                assert!((100..110).contains(&id), "stale id {} resurfaced", id);
                assert_transition_matches(t, id);
                seen.insert(id);
            }
        }
        assert_eq!(seen.len(), 10, "all new transitions must be sampled");
    }

    /// Invariant (sampling contract): `sample`/`sample_with_rng` sample i.i.d.
    /// WITH replacement (as documented for CpuRingBuffer) — duplicates within
    /// a batch are expected, unlike the distinct-index `sample_batch` path.
    #[test]
    fn test_cpu_ring_buffer_sample_with_replacement_policy() {
        const N: usize = 64;
        let mut buffer = CpuRingBuffer::new(N);
        for id in 0..N as u32 {
            buffer.push(make_transition(id));
        }
        let mut rng = StdRng::seed_from_u64(42);
        let batch = buffer.sample_with_rng(N, &mut rng).expect("len == batch");
        assert_eq!(batch.len(), N);
        let distinct: std::collections::HashSet<_> =
            batch.iter().map(|t| t.state[0].to_bits()).collect();
        // P(64 i.i.d. draws from 64 are all distinct) = 64!/64^64 ≈ e^-61 —
        // duplicates here are a certainty, pinning the replacement policy.
        assert!(
            distinct.len() < N,
            "with-replacement sampling must produce duplicates in a 64-of-64 draw"
        );
        for t in &batch {
            let id = t.state[0] as u32;
            assert_transition_matches(t, id);
        }
    }

    /// Invariant (warmup): `fill_random_seeded(Some(seed))` produces exactly N
    /// deterministic, valid transitions (states within [-1, 1], action <
    /// action_dim, reward == 0.0, done == false) without evicting pre-existing
    /// data.
    #[test]
    fn test_cpu_ring_buffer_fill_random_seeded_contents_valid() {
        let mut buffer = CpuRingBuffer::new(64);
        // Pre-existing id-5 transition must survive the warmup fill
        // (state[0] == 5.0 can never come from fills, which draw [-1, 1)).
        buffer.push(make_transition(5));
        buffer.fill_random_seeded(47, 10, 4, Some(777));
        assert_eq!(buffer.len(), 48);

        let mut distinct = std::collections::HashSet::new();
        let mut rng = StdRng::seed_from_u64(21);
        for _ in 0..100 {
            let batch = buffer.sample_with_rng(48, &mut rng).expect("len == batch");
            for t in &batch {
                distinct.insert(bits(&t.state));
                if t.state[0] == 5.0 {
                    assert_transition_matches(t, 5);
                } else {
                    assert_eq!(t.state.len(), 4, "fill state dim");
                    assert!(
                        t.state.iter().all(|v| (-1.0..=1.0).contains(v)),
                        "fill state out of range"
                    );
                    assert!(
                        t.next_state.iter().all(|v| (-1.0..=1.0).contains(v)),
                        "fill next_state out of range"
                    );
                    assert!(t.action < 10, "fill action out of range");
                    assert_eq!(t.reward.to_bits(), 0.0f32.to_bits(), "fill reward");
                    assert!(!t.done, "fill done");
                }
            }
        }
        assert_eq!(distinct.len(), 48, "every transition must be observed");
    }

    /// Invariant (sampling contract, Vec path): `HybridRingBuffer::sample`
    /// returns None while len < batch_size and otherwise returns transitions
    /// that bit-match live storage. Policy pin: this path samples WITH
    /// replacement (i.i.d.) — duplicates within a batch are expected, unlike
    /// the distinct-index `sample_batch` tensor path.
    #[test]
    fn test_hybrid_buffer_sample_vec_contract_and_contents() {
        let mut buffer = HybridRingBuffer::new(64, 4);
        assert!(buffer.sample(8).is_none(), "empty buffer must not sample");
        for id in 0..5u32 {
            push_by_id(&mut buffer, id);
        }
        assert!(buffer.sample(6).is_none(), "len < batch_size must be None");
        let batch = buffer.sample(5).expect("len == batch");
        assert_eq!(batch.len(), 5);
        for t in &batch {
            let id = t.state[0] as u32;
            assert!((0..5).contains(&id), "sampled id {} out of range", id);
            assert_transition_matches(t, id);
        }

        // Fill to 64 distinct transitions; a 64-of-64 draw must contain
        // duplicates with probability 1 - 64!/64^64 (seeded or entropy source
        // alike), pinning the with-replacement policy of this path.
        for id in 5..64u32 {
            push_by_id(&mut buffer, id);
        }
        let full = buffer.sample(64).expect("len == batch");
        assert_eq!(full.len(), 64);
        let distinct: std::collections::HashSet<_> =
            full.iter().map(|t| t.state[0].to_bits()).collect();
        assert!(
            distinct.len() < 64,
            "with-replacement sampling must produce duplicates in a 64-of-64 draw"
        );
        for t in &full {
            let id = t.state[0] as u32;
            assert_transition_matches(t, id);
        }
    }

    /// Invariant (data loss): at the exact wrap boundaries the stored set is
    /// exactly the last `capacity` pushes in FIFO order — the oldest k are
    /// gone. Rows are read deterministically (batch == len keeps every index).
    #[test]
    fn test_hybrid_buffer_wrap_boundary_contents_and_len() {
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
                assert_row_matches(&decoded, row, id);
            }
            ids.sort_unstable();
            let expected: Vec<u32> = (pushes.saturating_sub(CAP) as u32..pushes as u32).collect();
            assert_eq!(ids, expected, "FIFO survivors, {} pushes", pushes);
        }
    }

    /// Invariant (hybrid core): pushed transitions survive the CPU→tensor
    /// →decode round-trip bit-exactly — including -0.0, the smallest
    /// subnormal, boundary actions 0 / 9, zero / negative / negative-zero
    /// rewards, and done=true — at an odd state_dim.
    #[test]
    fn test_hybrid_buffer_sample_batch_round_trip_bit_fidelity() {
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

    /// Invariant (sampling contract, tensor path): `sample_batch` draws
    /// distinct transitions (WITHOUT replacement) and over many draws covers
    /// every stored one.
    #[test]
    fn test_hybrid_buffer_sample_batch_distinct_and_covers() {
        let device = Device::flex().autodiff();
        const N: usize = 32;
        let mut buffer = HybridRingBuffer::new(N, 4);
        for id in 0..N as u32 {
            push_by_id(&mut buffer, id);
        }

        let mut seen = std::collections::HashSet::new();
        for _ in 0..60 {
            let batch = buffer.sample_batch(N / 2, &device).expect("len >= batch");
            let decoded = decode_batch(batch);
            let mut batch_ids: Vec<u32> = decoded
                .states
                .iter()
                .map(|s| f32::from_bits(s[0]) as u32)
                .collect();
            let distinct: std::collections::HashSet<_> = batch_ids.iter().collect();
            assert_eq!(
                distinct.len(),
                N / 2,
                "sample_batch must be without replacement"
            );
            for (row, &id) in batch_ids.iter().enumerate() {
                assert_row_matches(&decoded, row, id);
            }
            seen.extend(batch_ids.drain(..));
        }
        assert_eq!(
            seen.len(),
            N,
            "every transition must be drawn at least once"
        );
    }

    /// Invariant (loss): clear() wipes all live data — after clear + refill
    /// (including a further wrap past capacity) only the new transitions are
    /// ever observable; pre-clear data must not resurface.
    #[test]
    fn test_hybrid_buffer_clear_reuse_no_stale_data() {
        let device = Device::flex().autodiff();
        let mut buffer = HybridRingBuffer::new(8, 4);
        for id in 0..8u32 {
            push_by_id(&mut buffer, id);
        }
        buffer.clear();
        assert_eq!(buffer.len(), 0);
        assert!(buffer.is_empty());
        assert!(buffer.sample_batch(1, &device).is_none(), "cleared buffer");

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
            assert_row_matches(&decoded, row, id);
        }
        ids.sort_unstable();
        assert_eq!(ids, (104..112).collect::<Vec<u32>>());
    }

    /// Invariant (warmup): `fill_random_seeded(Some(seed))` fills exactly N
    /// valid transitions (states within [-1, 1], action < action_dim,
    /// reward == 0.0, done == false) and preserves pre-existing data.
    #[test]
    fn test_hybrid_buffer_fill_random_seeded_contents_valid() {
        let device = Device::flex().autodiff();
        let mut buffer = HybridRingBuffer::new(16, 4);
        // Pre-existing id-5 transition must survive the warmup fill
        // (state[0] == 5.0 can never come from fills, which draw [-1, 1)).
        push_by_id(&mut buffer, 5);
        buffer.fill_random_seeded(10, 8, 4, Some(321));
        assert_eq!(buffer.len(), 11);

        let decoded = full_read(&buffer, &device);
        assert_row_matches(&decoded, 0, 5);
        for row in 1..11 {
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
                (0..8).contains(&(decoded.actions[row] as usize)),
                "action out of range: {}",
                decoded.actions[row]
            );
            assert_eq!(decoded.rewards[row], 0.0f32.to_bits(), "warmup reward");
            assert_eq!(decoded.dones[row], 0.0f32.to_bits(), "warmup done");
        }
    }

    /// Invariant (production warmup path): `fill_with_strategy` with a seeded
    /// Stratified strategy pushes exactly 8 strata × samples_per_stratum
    /// valid transitions (action < action_dim, done == false, reward ±1.0,
    /// values clamped into [-1, 1]).
    #[test]
    fn test_hybrid_buffer_fill_with_strategy_contents_valid() {
        use crate::warmup::{WarmupConfig, WarmupStrategy};

        let device = Device::flex().autodiff();
        let config = WarmupConfig::new(10, 4)
            .with_strategy(WarmupStrategy::stratified(6))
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
    }

    /// Invariant: `from_transitions` pads short states with +0.0 and truncates
    /// long ones, preserving every retained f32 bit-exactly — including -0.0
    /// and the smallest subnormal — at an odd state_dim.
    #[test]
    fn test_tensor_transition_batch_round_trip_bit_fidelity_odd_dim() {
        let device = Device::flex().autodiff();
        let transitions = vec![
            Transition::new(vec![-0.0], 0, -0.0, vec![f32::from_bits(1)], false),
            Transition::new(vec![1.0, -0.0, 2.5], 4, 3.5, vec![0.5, -0.0], true),
            Transition::new(
                vec![7.0, -0.0, 9.5, 100.0, -1000.0],
                9,
                -2.75,
                vec![0.25, 1.25, 2.0, 3.0],
                false,
            ),
        ];
        let batch = TensorTransitionBatch::from_transitions(&transitions, 3, &device);
        assert_eq!(batch.batch_size(), 3);
        assert_eq!(batch.state_dim(), 3);
        let decoded = decode_batch(batch);

        // Row 0: len-1 state padded to [-0.0, +0.0, +0.0] — the -0.0 bit
        // survives and the padding itself is +0.0.
        assert_eq!(decoded.states[0], bits(&[-0.0, 0.0, 0.0]));
        assert_eq!(decoded.next_states[0], bits(&[f32::from_bits(1), 0.0, 0.0]));
        // Row 1: len-3 state kept as-is; len-2 next_state padded with +0.0.
        assert_eq!(decoded.states[1], bits(&[1.0, -0.0, 2.5]));
        assert_eq!(decoded.next_states[1], bits(&[0.5, -0.0, 0.0]));
        // Row 2: len-5 state and len-4 next_state truncated to the first 3
        // elements, preserving -0.0 exactly.
        assert_eq!(decoded.states[2], bits(&[7.0, -0.0, 9.5]));
        assert_eq!(decoded.next_states[2], bits(&[0.25, 1.25, 2.0]));
        // Scalar fields are bit-exact, including boundary actions 0 / 9.
        assert_eq!(decoded.actions, vec![0, 4, 9]);
        assert_eq!(
            decoded.rewards,
            vec![(-0.0f32).to_bits(), 3.5f32.to_bits(), (-2.75f32).to_bits()]
        );
        assert_eq!(
            decoded.dones,
            vec![0.0f32.to_bits(), 1.0f32.to_bits(), 0.0f32.to_bits()]
        );
    }

    // ==================== Unification B4 (plan P04b, 2026-11-11) ====================
    //
    // Invariants ported from eris's hybrid_buffer.rs to burnme-rly so the later
    // eris → burnme switch is a one-file change. All tests reference only
    // burnme-local APIs and reuse the data-integrity helpers above.

    /// Invariant (capacity): constructing a HybridRingBuffer with zero
    /// capacity fails fast with the same message as eris's pinned contract.
    #[test]
    #[should_panic(expected = "HybridRingBuffer capacity must be > 0")]
    fn test_hybrid_buffer_zero_capacity_push_panics() {
        let _ = HybridRingBuffer::new(0, 4);
    }

    /// Invariant (O(1) push): pushing far past capacity stays linear and the
    /// buffer retains exactly the last `capacity` transitions.
    #[test]
    fn test_hybrid_buffer_o1_push() {
        let mut buffer = HybridRingBuffer::new(10000, 32);

        for i in 0..50000 {
            buffer.push(
                vec![i as f32; 32],
                i % 10,
                i as f32,
                vec![(i + 1) as f32; 32],
                false,
            );
        }

        assert_eq!(buffer.len(), 10000);
        assert!(buffer.is_full());
    }

    /// Invariant (sampling contract): `sample_batch` returns None when the
    /// buffer has fewer transitions than requested, and Some otherwise.
    #[test]
    fn test_hybrid_buffer_sample_none_when_insufficient() {
        let device = Device::flex().autodiff();
        let mut buffer = HybridRingBuffer::new(100, 4);

        for i in 0..5 {
            buffer.push(
                vec![i as f32; 4],
                i,
                i as f32,
                vec![(i + 1) as f32; 4],
                false,
            );
        }

        assert!(buffer.sample_batch(10, &device).is_none());
        let batch = buffer.sample_batch(3, &device);
        assert!(batch.is_some());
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
        let decoded = decode_batch(
            one.sample_batch_with_seed(one.len(), &device, Some(1))
                .expect("batch == len must always sample"),
        );
        assert_row_matches(&decoded, 0, 1); // id 0 must be gone

        let mut two = HybridRingBuffer::new(2, 4);
        for id in 0..3u32 {
            push_by_id(&mut two, id);
        }
        assert_eq!(two.len(), 2);
        assert!(two.is_full());
        let decoded = decode_batch(
            two.sample_batch_with_seed(two.len(), &device, Some(1))
                .expect("batch == len must always sample"),
        );
        let mut ids: Vec<u32> = decoded
            .states
            .iter()
            .map(|s| f32::from_bits(s[0]) as u32)
            .collect();
        ids.sort_unstable();
        assert_eq!(ids, vec![1, 2], "oldest id 0 must be evicted");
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
                    let t = make_transition(id);
                    states.push(t.state);
                    actions.push(t.action);
                    rewards.push(t.reward);
                    next_states.push(t.next_state);
                    dones.push(t.done);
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
                    assert_row_matches(&decoded, row, id);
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
        assert_eq!(clone.capacity(), buffer.capacity());
        assert_eq!(clone.state_dim(), buffer.state_dim());

        let original = decode_batch(
            buffer
                .sample_batch_with_seed(buffer.len(), &device, Some(1))
                .expect("batch == len must always sample"),
        );
        let copied = decode_batch(
            clone
                .sample_batch_with_seed(clone.len(), &device, Some(1))
                .expect("batch == len must always sample"),
        );
        assert_eq!(original.states, copied.states);
        assert_eq!(original.actions, copied.actions);
        assert_eq!(original.rewards, copied.rewards);
        assert_eq!(original.next_states, copied.next_states);
        assert_eq!(original.dones, copied.dones);
    }

    /// Invariant (warmup): prefill never evicts transitions pushed before the
    /// fill, and caps at the remaining capacity.
    #[test]
    fn test_hybrid_buffer_fill_preserves_existing_transitions() {
        let device = Device::flex().autodiff();
        let mut buffer = HybridRingBuffer::new(16, 4);
        for id in 0..5u32 {
            push_by_id(&mut buffer, id);
        }
        buffer.fill_random_seeded(10, 8, 4, Some(321));
        assert_eq!(buffer.len(), 15);

        let decoded = decode_batch(
            buffer
                .sample_batch_with_seed(buffer.len(), &device, Some(1))
                .expect("batch == len must always sample"),
        );
        for row in 0..5u32 {
            assert_row_matches(&decoded, row as usize, row);
        }
        for row in 5..15 {
            assert_eq!(decoded.rewards[row], 0.0f32.to_bits(), "warmup reward");
            assert_eq!(decoded.dones[row], 0.0f32.to_bits(), "warmup done");
        }

        buffer.fill_random_seeded(10, 8, 4, Some(999));
        assert_eq!(buffer.len(), 16);
        let decoded = decode_batch(
            buffer
                .sample_batch_with_seed(buffer.len(), &device, Some(1))
                .expect("batch == len must always sample"),
        );
        for row in 0..5u32 {
            assert_row_matches(&decoded, row as usize, row);
        }
        assert!(
            decoded.rewards[5..].iter().all(|&r| r == 0.0f32.to_bits()),
            "rows after the pre-pushed block must be warmup fills"
        );
    }

    /// Invariant (seed machinery): re-setting the same global seed and running
    /// the identical fill+sample sequence on a fresh buffer reproduces the
    /// previous sequence bit-exactly; a different seed yields different data.
    #[test]
    fn test_seed_reset_reproduces_fill_sequence() {
        let _guard = SEED_TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());

        let device = Device::flex().autodiff();
        const S: u64 = 0x5EED_BEEF;

        let run_with_seed = |seed: u64| {
            set_sampling_seed(seed);
            let mut buffer = HybridRingBuffer::new(64, 4);
            buffer.fill_random(48, 10, 4);
            let batch = buffer
                .sample_batch(48, &device)
                .expect("batch == len must always sample");
            let states: Vec<f32> = batch
                .states
                .into_data()
                .convert::<f32>()
                .try_to_vec::<f32>()
                .expect("decode states");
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
            let next_states: Vec<f32> = batch
                .next_states
                .into_data()
                .convert::<f32>()
                .try_to_vec::<f32>()
                .expect("decode next_states");
            let dones: Vec<f32> = batch
                .dones
                .into_data()
                .convert::<f32>()
                .try_to_vec::<f32>()
                .expect("decode dones");
            (states, actions, rewards, next_states, dones)
        };

        let first = run_with_seed(S);
        let second = run_with_seed(S);
        let different = run_with_seed(S ^ 0xFFFF);

        assert_eq!(
            first, second,
            "same global seed must reproduce the fill+sample sequence"
        );
        assert_ne!(
            first, different,
            "different seeds must produce different fill+sample sequences"
        );

        // Restore the default seed for other tests.
        set_sampling_seed(0);
    }

    /// Invariant (seed machinery): the sampling seed is process-global — a
    /// fresh thread does NOT re-seed; its first draw replays the same
    /// seed+counter(=0) stream as the setter thread's first draw, pinning
    /// that the seed is global while the draw counter is thread-local.
    #[test]
    fn test_sampling_rng_seed_global_counter_thread_local() {
        let _guard = SEED_TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());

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
}
