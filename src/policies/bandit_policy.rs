//! # Standalone Bandit Policy - Neural Contextual Bandit
//!
//! This module provides a standalone contextual bandit policy for cache tier
//! optimization. Unlike combined approaches (e.g., METIS), this uses only the
//! bandit network for importance scoring and tier selection.
//!
//! ## Architecture
//!
//! The bandit policy consists of:
//! 1. **Feature Extraction Network**: Processes state features
//! 2. **Importance Scoring**: Outputs importance scores in [0, 1]
//! 3. **Tier Mapping**: Converts importance → tier index
//! 4. **Exploration Strategy**: Applies ThompsonSampling/UCB/EGreedy
//!
//! ## Key Differences from DQN
//!
//! | Aspect          | Bandit Policy                                | DQN Policy         |
//! |-----------------|----------------------------------------------|--------------------|
//! | Learning        | `update()` no-op; coordinator batch (replay) | Batch (replay)     |
//! | Q-function      | No                 | Yes                |
//! | Target network  | No                 | Yes                |
//! | Memory usage    | Low                | High               |
//! | Training speed  | Fast               | Medium             |
//! | Exploration     | Thompson/UCB       | Epsilon-greedy     |
//!
//! ## Usage Example
//!
//! ### Basic Setup
//!
//! ```rust,ignore
//! use eris::policies::{BanditPolicy, BanditPolicyConfig};
//! use eris::config::BanditConfig;
//! use eris::policies::exploration::ExplorationConfig;
//! //! //!
//! // Create bandit network configuration
//! let bandit_config = BanditConfig::builder()
//!     .input_dim(15)              // State dimension
//!     .hidden_layers(vec![64, 128])  // Hidden layers
//!     .feature_dim(20)            // Feature representation size
//!     .build()
//!     .expect("Valid bandit config");
//!
//! // Thompson Sampling works best for bandits
//! let exploration = ExplorationConfig::ThompsonSampling {
//!     prior_mean: 0.0,
//!     prior_std: 1.0,
//! };
//!
//! // Create policy configuration
//! let config = BanditPolicyConfig::new(
//!     bandit_config,
//!     exploration,
//!     0.01,   // Higher learning rate for online learning
//!     5,      // Number of cache tiers
//! );
//!
//! // Initialize policy
//! let device = Device::flex().autodiff();
//! let policy = BanditPolicy::new(config, &device);
//! ```
//!
//! ### Action Selection and Importance Scoring
//!
//! ```rust,ignore
//! use eris::policies::policy::{CachePolicy, State};
//!
//! // Create state from features
//! let state = State::Features(vec![
//!     1.0,   // access_frequency
//!     0.5,   // blob_size_normalized
//!     0.8,   // tier_capacity_fraction,
//!     tier_utilization_0,
//!     tier_utilization_1,
//!     tier_utilization_2,
//!     tier_utilization_3,
//!     tier_utilization_4,
//!     hotness_score,
//!     // ... more features
//! ]);
//!
//! // Get importance score (0.0 to 1.0)
//! let importance = policy.get_importance(&state);
//! println!("Importance: {:.3}", importance);
//!
//! // Select action with exploration
//! let action = policy.select_action(&state);
//! match action {
//!     Action::Discrete(idx) => {
//!         let tier = idx / 2;          // 0-4
//!         let operation = idx % 2;      // 0=read, 1=write
//!         println!("Tier: {}, Operation: {}", tier, operation);
//!     }
//! }
//! ```
//!
//! ### Light-loop `CachePolicy::update`
//!
//! ```rust,ignore
//! use eris::policies::policy::{CachePolicy, OnlinePolicy, Transition, Action};
//!
//! for step in 0..1000 {
//!     let state = env.get_state();
//!     let action = policy.select_action(&state);
//!
//!     // Take action in environment
//!     let (next_state, reward, done) = env.step(&action);
//!
//!     // `CachePolicy::update` is intentionally a no-op for the bandit.
//!     // Bandit trains only through the coordinator batch path
//!     // (`train_step_gpu_impl`), not from single transitions here.
//!     let transition = Transition {
//!         state: state.clone(),
//!         action,
//!         reward,
//!         next_state,
//!         done,
//!     };
//!     let _loss = policy.update(&transition); // always 0.0
//!
//!     // Learning rate is still mutable for coordinator-path training.
//!     if step % 100 == 0 {
//!         policy.set_learning_rate(0.01 * (1.0 - step as f32 / 1000.0));
//!     }
//! }
//! ```
//!
//! ### Exploration Strategies
//!
//! ```rust,ignore
//! // Thompson Sampling (recommended for bandits)
//! let thompson = ExplorationConfig::ThompsonSampling {
//!     prior_mean: 0.0,
//!     prior_std: 1.0,  // Higher = more exploration initially
//! };
//!
//! // UCB (theoretically optimal for stationary bandits)
//! let ucb = ExplorationConfig::UCB {
//!     c: 2.0,  // Exploration constant
//! };
//!
//! // Epsilon-Greedy (baseline, but suboptimal for bandits)
//! let egreedy = ExplorationConfig::EpsilonGreedy {
//!     epsilon_start: 1.0,
//!     epsilon_end: 0.01,
//!     epsilon_decay: 0.995,
//! };
//!
//! // Create policies with different strategies
//! let policy_ts = BanditPolicy::new(
//!     BanditPolicyConfig::new(bandit_config.clone(), thompson, 0.01, 5),
//!     &device
//! );
//! ```
//!
//! ## Importance Score Interpretation
//!
//! The bandit network outputs importance scores in [0, 1]:
//! - **0.0**: Least important, place on slowest tier (Tapes)
//! - **0.5**: Moderately important, middle tiers (SSD/HDD)
//! - **1.0**: Most important, place on fastest tier (Memory/NVMe)
//!
//! This is mapped to tiers by:
//! ```text
//! tier_index = floor(importance * num_tiers)
//! ```
//!
//! For example, with 5 tiers and importance = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
//! ```text
//! importance = 0.0  → tier = 0  (Memory)
//! importance = 0.2  → tier = 1  (NVMe)
//! importance = 0.4  → tier = 2  (SSD)
//! importance = 0.6  → tier = 3  (HDD)
//! importance = 0.8  → tier = 4  (Tapes)
//! importance = 1.0  → tier = 4  (Tapes, clamped)
//! ```
//!
//! ## When to Use Bandit vs DQN/METIS
//!
//! **Use Bandit when:**
//! - ✓ You need fast online adaptation
//! - ✓ Memory is constrained
//! - ✓ Real-time tier selection required
//! - ✓ Non-stationary workloads (importance changes over time)
//!
//! **Use DQN when:**
//! - ✓ You want to learn optimal Q-values
//! - ✓ You have enough memory for replay buffer
//! - ✓ Environment is stationary
//!
//! **Use METIS when:**
//! - ✓ You want best overall performance
//! - ✓ You can afford bandit + DQN memory
//! - ✓ You need both feature extraction and Q-learning
//!
//! ## Training Tips
//!
//! 1. **Higher learning rate**: Use 0.01-0.001 (vs 0.0001 for DQN)
//! 2. **Thompson Sampling or UCB**: Better than epsilon-greedy for bandits
//! 3. **Smaller network**: 64-128 hidden units suffice (vs 256+ for DQN)
//! 4. **Monitor importance scores**: Check tier distribution during training
//! 5. **Feature normalization**: Ensure state features are normalized [0, 1]
//!
//! ## Performance Characteristics
//!
//! - **Convergence**: Fast (100-500 episodes)
//! - **Memory**: O(state_dim * hidden) - no replay buffer
//! - **Inference speed**: Fast (single forward pass)
//! - **Sample efficiency**: Lower than DQN/METIS
//! - **Adaptability**: High (online learning)
//!
//! ## References
//!
//! - [Li et al., 2010] - A contextual-bandit approach to personalized news article recommendation
//! - [Agrawal & Goyal, 2013] - Thompson Sampling for contextual bandits

use super::exploration::ExplorationConfig;
use super::policy::{Action, CachePolicy, OnlinePolicy, PolicyType, State, Transition};
use super::tensor_utils::state_to_tensor;
use crate::config::BanditConfig;
use crate::models::ContextualBandit;
use crate::training::HybridRingBuffer;
use burn::module::Module;
use burn::optim::ModuleOptimizer;
use burn::optim::{AdamConfig, GradientsParams};
use burn::tensor::Device;
use burn::tensor::{Distribution, Int, Tensor, TensorData};
use burnme_rly::buffer::TensorTransitionBatch;
use burnme_rly::traits::BatchedActionSelector;
use burnme_rly::traits::GpuTrainable;
use serde::{Deserialize, Serialize};
use std::error::Error;
use std::path::Path;

/// Configuration for BanditPolicy
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BanditPolicyConfig {
    /// Bandit network configuration (as serializable format)
    pub bandit_config: BanditConfig,
    /// Exploration strategy configuration
    pub exploration: ExplorationConfig,
    /// Learning rate for online updates
    pub learning_rate: f64,
    /// Number of tiers for action mapping
    pub num_tiers: usize,
    /// Replay buffer capacity for coordinator-path training
    pub buffer_capacity: usize,
    /// Training batch size
    pub batch_size: usize,
    /// Warmup batch size (before full training)
    pub warmup_batch_size: usize,
}

impl BanditPolicyConfig {
    /// Create a new BanditPolicyConfig
    pub fn new(
        bandit_config: BanditConfig,
        exploration: ExplorationConfig,
        learning_rate: f64,
        num_tiers: usize,
    ) -> Self {
        Self {
            bandit_config,
            exploration,
            learning_rate,
            num_tiers,
            buffer_capacity: 100_000,
            batch_size: 2048,
            warmup_batch_size: 256,
        }
    }

    pub fn with_buffer_capacity(mut self, capacity: usize) -> Self {
        self.buffer_capacity = capacity;
        self
    }
    pub fn with_batch_size(mut self, size: usize) -> Self {
        self.batch_size = size;
        self
    }
    pub fn with_warmup_batch_size(mut self, size: usize) -> Self {
        self.warmup_batch_size = size;
        self
    }
}

/// Standalone contextual bandit policy for tier selection
///
/// This policy uses only the bandit network (no DQN) to:
/// 1. Extract features from state
/// 2. Compute importance score for tier selection
/// 3. Select tier based on importance * num_tiers
/// 4. Apply exploration strategy
///
/// # Type Parameters
///
/// * `B` - Burn autodiff backend (e.g., `NdArray`, `Wgpu`)
///
/// # Examples
///
/// ```rust,ignore
/// use eris::policies::{BanditPolicy, BanditPolicyConfig};
/// use eris::policies::policy::{State, Action};
/// ///
/// let device = Device::flex().autodiff();
/// let policy = BanditPolicy::<NdArray>::new(config, &device);
///
/// // Select action for a state
/// let state = State::Features(vec![1.0, 2.0, 3.0]);
/// let action = policy.select_action(&state);
///
/// // Update policy with transition
/// let transition = Transition {
///     state: state.clone(),
///     action: action.clone(),
///     reward: 1.0,
///     next_state: state,
///     done: false,
/// };
/// let loss = policy.update(&transition);
/// ```
pub struct BanditPolicy {
    /// Contextual bandit network
    bandit: ContextualBandit,
    /// Exploration strategy
    explorer: Box<dyn super::exploration::ExplorationStrategy>,
    /// Configuration
    config: BanditPolicyConfig,
    /// Device for tensor operations
    device: Device,
    /// Learning rate for updates
    learning_rate: f64,
    /// Persistent Adam optimizer for coordinator-path training
    /// (fixes M2: the old update() re-initialized Adam every step)
    pub optimizer: ModuleOptimizer,
    /// Replay buffer for coordinator-path training (GPU transitions)
    pub gpu_buffer: HybridRingBuffer,
    /// Training step count (coordinator path)
    pub step_count: usize,
    /// Current exploration rate (coordinator path)
    pub epsilon: f32,
    /// Warmup phase complete flag (coordinator path)
    pub warmup_complete: bool,
}

impl BanditPolicy {
    /// Create a new BanditPolicy
    ///
    /// # Arguments
    /// * `config` - Policy configuration
    /// * `device` - Device for tensor operations
    ///
    /// # Returns
    /// Initialized BanditPolicy with random weights
    pub fn new(config: BanditPolicyConfig, device: &Device) -> Self {
        // Initialize bandit network
        let bandit = config.bandit_config.init(device);

        // Build exploration strategy
        // For standalone bandit, action_dim equals num_tiers
        let explorer = config.exploration.build(config.num_tiers);

        // Persistent Adam optimizer (fixes M2: old update() re-init per step)
        let optimizer = AdamConfig::new()
            .with_beta_1(0.9)
            .with_beta_2(0.999)
            .with_epsilon(1e-8)
            .init();

        let gpu_buffer =
            HybridRingBuffer::new(config.buffer_capacity, config.bandit_config.input_dim);

        Self {
            bandit,
            explorer,
            config: config.clone(),
            device: device.clone(),
            learning_rate: config.learning_rate,
            optimizer,
            gpu_buffer,
            step_count: 0,
            epsilon: 1.0,
            warmup_complete: false,
        }
    }

    /// Forward pass with gradient tracking
    ///
    /// # Arguments
    /// * `state` - Input state tensor [batch_size, state_dim] with gradients
    ///
    /// # Returns
    /// Importance score tensor [batch_size, 1] in range [0, 1]
    pub fn forward_train(&self, state: Tensor<2>) -> Tensor<2> {
        let (_features, importance) = self.bandit.forward(state);
        importance
    }

    // REMOVED: state_to_tensor method - now use tensor_utils::state_to_tensor

    /// Map importance score to tier action
    ///
    /// Converts importance [0, 1] to discrete tier index by scaling.
    ///
    /// # Arguments
    /// * `importance` - Importance score in range [0, 1]
    ///
    /// # Returns
    /// Tier index (0 to num_tiers-1)
    pub fn importance_to_tier(&self, importance: f32) -> usize {
        // Clamp importance to [0, 1]
        let clamped = importance.clamp(0.0, 1.0);

        // Map to tier: importance * num_tiers gives [0, num_tiers]
        // Use floor to get discrete tier
        let tier = (clamped * self.config.num_tiers as f32).floor() as usize;

        // Ensure tier is in valid range [0, num_tiers - 1]
        tier.min(self.config.num_tiers - 1)
    }

    /// Get importance score for a state (inference mode, no gradients)
    ///
    /// # Arguments
    /// * `state` - State to evaluate
    ///
    /// # Returns
    /// Importance score in range [0, 1]
    pub fn get_importance(&self, state: &State) -> f32 {
        let state_tensor =
            state_to_tensor(state, self.config.bandit_config.input_dim, &self.device);

        // Forward pass for inference - detach gradients
        let importance = {
            let (_features, imp) = self.bandit.forward(state_tensor.detach());
            imp
        };

        // Extract scalar importance
        importance
            .into_data()
            .try_to_vec::<f32>()
            .unwrap_or_default()
            .first()
            .copied()
            .unwrap_or(0.5)
    }

    /// ONE batched importance-MSE training step (coordinator path).
    ///
    /// Fixes M2: uses the persistent Adam optimizer field instead of
    /// re-initializing per step. The training target is per-batch
    /// min-max normalized rewards (mirroring MetisV2's bandit head):
    ///     normalized = (rewards - min) / (max - min + 1e-8)
    /// NOT the old (reward+1)/2 target, which could never learn below
    /// 0.25 given env rewards of [0,1] for hits, -0.5 for misses,
    /// 0.0 for writes.
    ///
    /// Constant-batch artifact: when all rewards in a batch are equal,
    /// normalized targets collapse to 0 (disclosed in ENV_SEMANTICS §10).
    pub fn train_step_gpu_impl(&mut self, batch: &TensorTransitionBatch) -> f32 {
        // 1. Forward pass: importance scores for the batch states
        let (_features, importance) = self.bandit.forward(batch.states.clone());

        // 2. Per-batch min-max reward normalization (MetisV2 pattern)
        let rewards = batch.rewards.clone();
        let min_reward = rewards.clone().min().reshape([1, 1]);
        let max_reward = rewards.clone().max().reshape([1, 1]);
        let reward_range = max_reward - min_reward.clone();
        let eps = Tensor::<2>::full([1, 1], 1e-8, &self.device);
        let normalized_rewards = (rewards.clone() - min_reward) / (reward_range + eps);

        // 3. Importance-MSE loss
        let bandit_loss = (importance - normalized_rewards).powf_scalar(2.0).mean();

        // 4. Get loss value before backward
        let loss_val: f32 = bandit_loss
            .clone()
            .into_data()
            .convert::<f32>()
            .as_slice()
            .unwrap()[0];

        // 5. Backward + PERSISTENT optimizer step (the M2 fix)
        let grads = bandit_loss.backward();
        let grads_params = GradientsParams::from_grads(grads, &self.bandit);
        self.bandit = self
            .optimizer
            .step(self.learning_rate, self.bandit.clone(), grads_params);

        // 6. Increment step count
        self.step_count += 1;

        loss_val
    }

    /// Decay epsilon by the coordinator-managed schedule
    /// (MetisV2Config defaults: 1.0 → 0.01, ×0.995 per train step)
    pub fn decay_epsilon(&mut self) {
        self.epsilon = (self.epsilon * 0.995).max(0.01);
    }
}

// ============================================================================
// burnme_rly::traits::GpuTrainable Implementation
// ============================================================================

impl burnme_rly::traits::GpuTrainable for BanditPolicy {
    fn buffer_mut(&mut self) -> &mut HybridRingBuffer {
        &mut self.gpu_buffer
    }

    fn buffer(&self) -> &HybridRingBuffer {
        &self.gpu_buffer
    }

    fn train_step_gpu(&mut self, batch: &TensorTransitionBatch) -> f32 {
        self.train_step_gpu_impl(batch)
    }

    fn train_step_gpu_native(
        &mut self,
        _steps_since_last_train: usize,
        device: &Device,
    ) -> Option<f32> {
        use burnme_rly::traits::GpuTrainableExt;

        let batch_size = self.effective_batch_size();
        let batch = self.gpu_buffer.sample_batch(batch_size, device)?;
        let loss = self.train_step_gpu(&batch);
        Some(loss)
    }

    fn is_warmup_complete(&self) -> bool {
        self.warmup_complete
    }

    fn set_warmup_complete(&mut self, complete: bool) {
        self.warmup_complete = complete;
    }

    fn step_count(&self) -> usize {
        self.step_count
    }

    fn increment_step_count(&mut self) {
        self.step_count += 1;
    }

    fn epsilon(&self) -> f32 {
        self.epsilon
    }

    fn decay_exploration(&mut self) {
        self.decay_epsilon();
    }

    fn target_update_freq(&self) -> usize {
        // The bandit has no target network (single head, contextual bandit),
        // so the coordinator will never call update_target_network.
        usize::MAX
    }

    fn update_target_network(&mut self) {
        // No-op: the bandit has a single network head and no target network.
    }

    fn batch_size(&self) -> usize {
        self.config.batch_size
    }

    fn warmup_batch_size(&self) -> usize {
        self.config.warmup_batch_size
    }

    fn device(&self) -> &Device {
        &self.device
    }

    fn state_dim(&self) -> usize {
        self.config.bandit_config.input_dim
    }

    fn buffer_len(&self) -> usize {
        self.gpu_buffer.len()
    }

    fn learning_rate(&self) -> f32 {
        self.learning_rate as f32
    }

    fn gamma(&self) -> f32 {
        // The bandit is a ONE-STEP learner; it does not bootstrap from next states.
        0.0
    }

    fn save_checkpoint(&self, path: &str) -> Result<(), Box<dyn std::error::Error>> {
        let checkpoint_dir = std::path::Path::new(path);
        std::fs::create_dir_all(checkpoint_dir)?;

        // Save model weights (burn 0.22 burnpack; .bpk appended)
        self.bandit
            .clone()
            .save_file(checkpoint_dir.join("model"))?;

        // Save scalar training state
        let metadata = serde_json::json!({
            "policy": "bandit",
            "step_count": self.step_count,
            "epsilon": self.epsilon,
        });
        let meta_path = checkpoint_dir.join("metadata.json");
        std::fs::write(&meta_path, serde_json::to_string_pretty(&metadata)?)?;

        Ok(())
    }

    fn load_checkpoint(&mut self, path: &str) -> Result<(), Box<dyn std::error::Error>> {
        let checkpoint_dir = std::path::Path::new(path);

        // Load model weights (burn 0.22 burnpack; onto the model's device)
        self.bandit = self
            .bandit
            .clone()
            .try_load_file(checkpoint_dir.join("model"))?;

        // Restore scalar training state if metadata exists.
        // Optimizer internal state is intentionally not serialized; a training step
        // will rebuild first/second moment estimates from scratch.
        let meta_path = checkpoint_dir.join("metadata.json");
        if meta_path.exists() {
            let metadata: serde_json::Value =
                serde_json::from_str(&std::fs::read_to_string(&meta_path)?)?;
            if let Some(step) = metadata.get("step_count").and_then(|v| v.as_u64()) {
                self.step_count = step as usize;
            }
            if let Some(eps) = metadata.get("epsilon").and_then(|v| v.as_f64()) {
                self.epsilon = eps as f32;
            }
        }

        log::warn!(
            "BanditPolicy load_checkpoint: optimizer state is not serialized; the persistent Adam optimizer will be re-initialized and first/second moment estimates will rebuild from scratch on the next training step."
        );

        Ok(())
    }
}

impl CachePolicy for BanditPolicy {
    fn select_action(&self, state: &State) -> Action {
        // Convert state to tensor
        let state_tensor =
            state_to_tensor(state, self.config.bandit_config.input_dim, &self.device);

        // Get importance score from bandit network (detach for inference)
        let importance = {
            let (_features, imp) = self.bandit.forward(state_tensor.detach());
            imp
        };

        // Create Q-values tensor for exploration strategy
        // For bandit, we use importance scores as pseudo-Q-values
        // Shape: [batch_size=1, action_dim=num_tiers]
        let importance_value = importance
            .into_data()
            .try_to_vec::<f32>()
            .unwrap_or_default()
            .first()
            .copied()
            .unwrap_or(0.5);

        // Create pseudo-Q-values based on distance from each tier's ideal importance
        let mut q_values = Vec::with_capacity(self.config.num_tiers);
        for tier in 0..self.config.num_tiers {
            // Ideal importance for this tier
            let ideal_importance = (tier as f32 + 0.5) / self.config.num_tiers as f32;
            // Q-value is higher when current importance is closer to ideal
            let q_value = 1.0 - (importance_value - ideal_importance).abs();
            q_values.push(q_value);
        }

        let q_tensor_data = TensorData::new(q_values, [1, self.config.num_tiers]);
        let q_tensor = Tensor::from_data(q_tensor_data.convert::<f32>(), &self.device);

        // Use exploration strategy to select tier
        let exploration_action = self
            .explorer
            .select_action(&q_tensor, self.config.num_tiers);

        // Extract the tier from exploration result
        let tier_action: Vec<i32> = exploration_action
            .into_data()
            .convert::<i32>()
            .try_to_vec::<i32>()
            .unwrap_or_default();

        let tier = tier_action.first().copied().unwrap_or(0) as usize;

        // The env derives the operation from the trace record (forced-op
        // semantics); this action encodes tier selection only, so the op-bit
        // is redundant. tier * 2 is the canonical tier action.
        let action = tier * 2;

        Action::Discrete(action)
    }

    fn update(&mut self, _transition: &Transition) -> f32 {
        // KISS/DRY review (2026-11) finding A6: light-loop learning removed —
        // bandit trains only via the coordinator (see train_step_gpu_impl);
        // the old (reward+1)/2 + per-step Adam re-init path was the M2 bug class.
        //
        // This mirrors CatcherPolicy::update: DDPG uses batch updates via
        // train_step, and the bandit uses batch updates via train_step_gpu_impl.
        0.0
    }

    fn save(&self, path: &Path) -> Result<(), Box<dyn Error>> {
        // Round-2 review J-4b (2026-12-10): delegates to the weight-preserving checkpoint path (was config-only — a weight-destroying save).
        BanditPolicy::save_checkpoint(self, path.to_str().unwrap_or(""))
    }

    fn load(&mut self, path: &Path) -> Result<(), Box<dyn std::error::Error>> {
        // Round-2 review J-4b (2026-12-10): delegates to the weight-preserving checkpoint path (was config-only — a weight-destroying load).
        BanditPolicy::load_checkpoint(self, path.to_str().unwrap_or(""))
    }

    fn policy_type(&self) -> PolicyType {
        PolicyType::Bandit
    }

    fn action_dim(&self) -> usize {
        // Total actions = num_tiers * 2 (read/write operations)
        self.config.num_tiers * 2
    }
}

impl OnlinePolicy for BanditPolicy {
    fn learning_rate(&self) -> f64 {
        self.learning_rate
    }

    fn set_learning_rate(&mut self, lr: f64) {
        self.learning_rate = lr;
    }
}

// ============================================================================
// BatchedActionSelector Implementation for BanditPolicy
// ============================================================================

impl BatchedActionSelector for BanditPolicy {
    fn select_actions_batched(
        &self,
        observations: &[Vec<f64>],
        device: &Device,
        action_dim: usize,
        epsilon: f32,
    ) -> Vec<usize> {
        let batch_size = observations.len();
        if batch_size == 0 {
            return Vec::new();
        }

        // Convert observations to tensor
        let obs_data: Vec<f32> = observations
            .iter()
            .flat_map(|obs| obs.iter().map(|&x| x as f32))
            .collect();
        let state_dim = observations[0].len();
        let states: Tensor<2> =
            Tensor::from_data(TensorData::new(obs_data, [batch_size, state_dim]), device);

        // Inference on the inner (non-autodiff) backend: no graph construction.
        let inner_model = self.bandit.valid();
        let inner_states = states.inner();
        let (_features, importance_inner) = inner_model.forward(inner_states);
        let importance = Tensor::<2>::from_inner(importance_inner);

        // Extract importance values to CPU
        let importance_vals: Vec<f32> = importance
            .into_data()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .expect("Failed to convert importance scores");

        // Greedy: importance -> tier -> action = tier * 2 (canonical even action)
        let greedy_actions: Vec<i64> = importance_vals
            .iter()
            .map(|&imp| self.importance_to_tier(imp) as i64 * 2)
            .collect();
        let greedy_actions: Tensor<1, Int> = Tensor::from_data(
            TensorData::new(greedy_actions, [batch_size]).convert::<i64>(),
            device,
        );

        // Epsilon-greedy per-environment
        let random_vals =
            Tensor::<1>::random([batch_size], Distribution::Uniform(0.0, 1.0), device);

        let random_actions_float = Tensor::<1>::random(
            [batch_size],
            Distribution::Uniform(0.0, action_dim as f64),
            device,
        );
        let random_actions: Tensor<1, Int> = random_actions_float.int();

        let explore_mask = random_vals.lower_elem(epsilon as f64);
        let explore_int: Tensor<1, Int> = explore_mask.int();

        // Select actions: where explore_int == 0, use greedy; else use random
        let selected = random_actions.mask_where(explore_int.equal_elem(0), greedy_actions);

        // Convert to Vec<usize>
        let actions_data = selected.into_data().convert::<i64>();
        let actions_slice: &[i64] = actions_data.as_slice().unwrap();
        actions_slice.iter().map(|&x| x as usize).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::Activation;
    use crate::policies::policy::OnlinePolicy;
    use burnme_rly::traits::BatchedActionSelector;

    use burnme_rly::buffer::Transition as BurnmeTransition;
    use burnme_rly::traits::GpuTrainable;

    fn create_test_config() -> BanditPolicyConfig {
        let bandit_config = BanditConfig::builder()
            .input_dim(15)
            .hidden_layers(vec![64])
            .feature_dim(20)
            .activation(Activation::Sigmoid)
            .build()
            .expect("Valid bandit config");

        BanditPolicyConfig::new(
            bandit_config,
            ExplorationConfig::EpsilonGreedy {
                epsilon_start: 0.5,
                epsilon_end: 0.01,
                epsilon_decay: 0.995,
            },
            0.001,
            5, // num_tiers
        )
    }

    #[test]
    fn test_bandit_policy_creation() {
        let config = create_test_config();
        let device = Device::flex().autodiff();
        let policy = BanditPolicy::new(config, &device);

        assert_eq!(policy.action_dim(), 10); // 5 tiers * 2 operations
        assert_eq!(OnlinePolicy::learning_rate(&policy), 0.001);
    }

    #[test]
    fn test_importance_to_tier_mapping() {
        let config = create_test_config();
        let device = Device::flex().autodiff();
        let policy = BanditPolicy::new(config, &device);

        // Test boundary conditions
        assert_eq!(policy.importance_to_tier(0.0), 0);
        assert_eq!(policy.importance_to_tier(0.1), 0);
        assert_eq!(policy.importance_to_tier(0.2), 1);
        assert_eq!(policy.importance_to_tier(0.5), 2);
        assert_eq!(policy.importance_to_tier(0.8), 4);
        assert_eq!(policy.importance_to_tier(1.0), 4);
    }

    #[test]
    fn test_state_to_tensor_features() {
        let config = create_test_config();
        let device = Device::flex().autodiff();

        let state = State::Features(vec![1.0, 2.0, 3.0, 4.0, 5.0]);
        let tensor = state_to_tensor(&state, config.bandit_config.input_dim, &device);

        let dims = tensor.dims();
        assert_eq!(dims[0], 1); // batch size
        assert!(dims[1] > 0); // state dimension
    }

    #[test]
    fn test_state_to_tensor_raw() {
        let config = create_test_config();
        let device = Device::flex().autodiff();

        let state = State::Raw(vec![1.0, 2.0, 3.0]);
        let tensor = state_to_tensor(&state, config.bandit_config.input_dim, &device);

        let dims = tensor.dims();
        assert_eq!(dims[0], 1); // batch size
        assert!(dims[1] > 0); // state dimension
    }

    #[test]
    fn test_state_to_tensor_empty() {
        let config = create_test_config();
        let device = Device::flex().autodiff();

        let state = State::Empty;
        let tensor = state_to_tensor(&state, config.bandit_config.input_dim, &device);

        // Should return zeros with input_dim shape
        let dims = tensor.dims();
        assert_eq!(dims[0], 1);
        assert_eq!(dims[1], config.bandit_config.input_dim);
    }

    #[test]
    fn test_select_action() {
        let config = create_test_config();
        let device = Device::flex().autodiff();
        let policy = BanditPolicy::new(config, &device);

        let state = State::Features(vec![0.5; 15]);
        let action = policy.select_action(&state);

        // Action should be discrete
        match action {
            Action::Discrete(idx) => {
                // Action should be in valid range [0, num_tiers * 2)
                assert!(idx < 10);
            }
            _ => panic!("Expected discrete action"),
        }
    }

    #[test]
    fn test_policy_type() {
        let config = create_test_config();
        let device = Device::flex().autodiff();
        let policy = BanditPolicy::new(config, &device);

        assert_eq!(policy.policy_type(), PolicyType::Bandit);
    }

    #[test]
    fn test_learning_rate_management() {
        let config = create_test_config();
        let device = Device::flex().autodiff();
        let mut policy = BanditPolicy::new(config, &device);

        assert_eq!(OnlinePolicy::learning_rate(&policy), 0.001);

        policy.set_learning_rate(0.01);
        assert_eq!(OnlinePolicy::learning_rate(&policy), 0.01);

        policy.set_learning_rate(0.0001);
        assert_eq!(OnlinePolicy::learning_rate(&policy), 0.0001);
    }

    #[test]
    fn test_importance_extraction() {
        let config = create_test_config();
        let device = Device::flex().autodiff();
        let policy = BanditPolicy::new(config, &device);

        let state = State::Features(vec![0.5; 15]);
        let importance = policy.get_importance(&state);

        // Importance should be in range [0, 1] due to Sigmoid activation
        assert!((0.0..=1.0).contains(&importance));
    }

    #[test]
    fn test_update_is_no_op_canary() {
        // Regression guard for finding A6: update() must NOT learn from a single
        // transition. If it reintroduces a network step, the importance score
        // for a fixed state will change after calling update().
        let config = create_test_config();
        let device = Device::flex().autodiff();
        let mut policy = BanditPolicy::new(config, &device);

        let state = State::Features(vec![0.5; 15]);
        let importance_before = policy.get_importance(&state);

        let transition = Transition {
            state: state.clone(),
            action: Action::Discrete(0), // tier 0, read operation
            reward: 1.0,
            next_state: state.clone(),
            done: false,
        };

        let loss = policy.update(&transition);

        // No-op contract: zero loss, no network change.
        assert_eq!(loss, 0.0, "update() must return 0.0 (no-op contract)");
        assert_eq!(
            policy.get_importance(&state),
            importance_before,
            "update() must not change bandit network weights"
        );
    }

    #[test]
    fn test_forward_pass() {
        let config = create_test_config();
        let device = Device::flex().autodiff();
        let policy = BanditPolicy::new(config, &device);

        // Create batch of states
        let state_data: Vec<f32> = vec![0.5; 15];
        let tensor_data = TensorData::new(state_data, [1, 15]);
        let state_tensor = Tensor::<2>::from_data(tensor_data.convert::<f32>(), &device);

        let importance = policy.forward_train(state_tensor);

        // Importance should have shape [batch_size, 1]
        let dims = importance.dims();
        assert_eq!(dims, [1, 1]);

        // Values should be in [0, 1] range
        let values: Vec<f32> = importance
            .into_data()
            .try_to_vec::<f32>()
            .unwrap_or_default();
        for v in values {
            assert!((0.0..=1.0).contains(&v));
        }
    }

    #[test]
    fn test_multiple_tier_selections() {
        let config = create_test_config();
        let device = Device::flex().autodiff();
        let policy = BanditPolicy::new(config, &device);

        // Create different states and check actions are valid
        for i in 0..5 {
            let state_vec: Vec<f32> = (0..15).map(|j| (i + j) as f32 / 20.0).collect();
            let state = State::Features(state_vec);
            let action = policy.select_action(&state);

            match action {
                Action::Discrete(idx) => {
                    assert!(idx < 10, "Action {} should be < 10", idx);
                }
                _ => panic!("Expected discrete action"),
            }
        }
    }

    #[test]
    fn test_gpu_fields_initialized() {
        // GPU-path fields exist with correct defaults after construction
        let device = burn::tensor::Device::flex().autodiff();
        let policy = BanditPolicy::new(create_test_config(), &device);
        assert_eq!(policy.step_count, 0);
        assert_eq!(policy.epsilon, 1.0);
        assert!(!policy.warmup_complete);
        assert_eq!(policy.gpu_buffer.len(), 0);
    }

    #[test]
    fn test_batched_select_sigma_zero_all_even() {
        let device = Device::flex().autodiff();
        let policy = BanditPolicy::new(create_test_config(), &device);
        let action_dim = policy.action_dim();
        let observations: Vec<Vec<f64>> = (0..32).map(|_| vec![0.5; 15]).collect();

        let actions = policy.select_actions_batched(&observations, &device, action_dim, 0.0);

        assert_eq!(actions.len(), 32);
        for &action in &actions {
            assert!(action < action_dim, "action {} out of range", action);
            assert_eq!(
                action % 2,
                0,
                "greedy action {} must be even (tier*2)",
                action
            );
        }
    }

    #[test]
    fn test_batched_select_explores() {
        let device = Device::flex().autodiff();
        let policy = BanditPolicy::new(create_test_config(), &device);
        let action_dim = policy.action_dim();
        let observations: Vec<Vec<f64>> = (0..100).map(|_| vec![0.5; 15]).collect();

        let actions = policy.select_actions_batched(&observations, &device, action_dim, 1.0);

        assert_eq!(actions.len(), 100);
        assert!(
            actions.iter().any(|&a| a % 2 == 1),
            "expected at least one odd action when exploring"
        );
        for &action in &actions {
            assert!(action < action_dim, "action {} out of range", action);
        }
    }

    fn make_batch_with_rewards(rewards: &[f32], device: &Device) -> TensorTransitionBatch {
        let state_dim = 15;
        let transitions: Vec<BurnmeTransition> = rewards
            .iter()
            .map(|&reward| {
                BurnmeTransition::new(vec![0.5; state_dim], 0, reward, vec![0.5; state_dim], false)
            })
            .collect();
        TensorTransitionBatch::from_transitions(&transitions, state_dim, device)
    }

    #[test]
    fn test_train_step_persistent_adam_canary() {
        // After TWO training steps on the SAME batch, both losses must be
        // finite and the second must differ from the first — i.e., the single
        // persistent optimizer steps repeatedly without re-initialization between
        // calls (a per-step re-init on these evolved weights could also produce a
        // differing loss — this test proves the optimizer steps without re-construction,
        // not that its moment estimates persisted).
        let device = Device::flex().autodiff();
        let mut policy = BanditPolicy::new(create_test_config(), &device);

        let batch = make_batch_with_rewards(&[0.0, 1.0, 0.5, -0.5], &device);

        // Step 1
        let loss1 = policy.train_step_gpu_impl(&batch);
        // Step 2 on the SAME batch
        let loss2 = policy.train_step_gpu_impl(&batch);

        assert!(loss1.is_finite(), "first loss must be finite");
        assert!(loss2.is_finite(), "second loss must be finite");
        assert!(
            loss2 != loss1,
            "second loss must differ from first loss when the persistent optimizer takes two steps on the same batch"
        );

        // Prove step_count incremented
        assert_eq!(policy.step_count, 2);
    }

    #[test]
    fn test_constant_batch_normalizes_to_zero() {
        // The constant-batch artifact: all rewards equal -> targets all 0
        // (disclosed; the loss is still finite)
        let device = Device::flex().autodiff();
        let mut policy = BanditPolicy::new(create_test_config(), &device);

        let batch = make_batch_with_rewards(&[0.5, 0.5, 0.5, 0.5], &device);

        let loss = policy.train_step_gpu_impl(&batch);
        assert!(loss.is_finite(), "loss must be finite on constant batch");
        assert_eq!(policy.step_count, 1);
    }

    fn create_multilayer_test_config() -> BanditPolicyConfig {
        let bandit_config = BanditConfig::builder()
            .input_dim(15)
            .hidden_layers(vec![32, 64, 32])
            .feature_dim(20)
            .activation(Activation::Sigmoid)
            .build()
            .expect("Valid multi-layer bandit config");

        BanditPolicyConfig::new(
            bandit_config,
            ExplorationConfig::EpsilonGreedy {
                epsilon_start: 0.5,
                epsilon_end: 0.01,
                epsilon_decay: 0.995,
            },
            0.001,
            5, // num_tiers
        )
    }

    #[test]
    fn test_bandit_save_load_checkpoint_roundtrip() {
        let device = Device::flex().autodiff();
        let mut policy = BanditPolicy::new(create_multilayer_test_config(), &device);

        // Take one training step so step_count and weights differ from a fresh init.
        let batch = make_batch_with_rewards(&[0.0, 1.0, 0.5, -0.5], &device);
        let _loss = policy.train_step_gpu_impl(&batch);
        let saved_step_count = policy.step_count;
        assert!(
            saved_step_count > 0,
            "step_count should be > 0 after training"
        );

        // Capture deterministic outputs for a fixed observation batch.
        let observations: Vec<Vec<f64>> = (0..8).map(|i| vec![0.1 * i as f64; 15]).collect();
        let action_dim = policy.action_dim();
        let saved_actions = policy.select_actions_batched(&observations, &device, action_dim, 0.0);

        let checkpoint_dir = tempfile::tempdir().expect("tempdir should succeed");
        let checkpoint_path = checkpoint_dir.path().join("bandit_checkpoint");

        policy
            .save_checkpoint(checkpoint_path.to_str().unwrap())
            .expect("BanditPolicy::save_checkpoint should succeed");

        assert!(checkpoint_path.join("model.bpk").exists());
        assert!(checkpoint_path.join("metadata.json").exists());

        let mut fresh_policy = BanditPolicy::new(create_multilayer_test_config(), &device);
        fresh_policy
            .load_checkpoint(checkpoint_path.to_str().unwrap())
            .expect("BanditPolicy::load_checkpoint should succeed");

        assert_eq!(
            fresh_policy.step_count, saved_step_count,
            "step_count should be restored"
        );

        let loaded_actions = fresh_policy.select_actions_batched(
            &observations,
            &device,
            fresh_policy.action_dim(),
            0.0,
        );
        assert_eq!(
            loaded_actions, saved_actions,
            "loaded policy must produce identical batched actions"
        );

        // Single-state importance check with tolerance matching catcher.
        let state = State::Features(vec![0.5; 15]);
        let saved_importance = policy.get_importance(&state);
        let loaded_importance = fresh_policy.get_importance(&state);
        assert!(
            (saved_importance - loaded_importance).abs() < 1e-6,
            "importance score must round-trip within 1e-6: saved={}, loaded={}",
            saved_importance,
            loaded_importance
        );
    }

    #[test]
    fn test_cache_policy_save_load_delegation() {
        // Round-2 review J-4b: CachePolicy::save/load for BanditPolicy must
        // delegate to the weight-preserving checkpoint path, not the old
        // config-only save that reinitialized the model on load.
        let device = Device::flex().autodiff();
        let mut policy = BanditPolicy::new(create_multilayer_test_config(), &device);

        // Train so the weights are not fresh-init weights.
        let batch = make_batch_with_rewards(&[0.0, 1.0, 0.5, -0.5], &device);
        let _loss = policy.train_step_gpu_impl(&batch);
        assert!(policy.step_count > 0);

        // Capture deterministic outputs for a fixed observation batch.
        let observations: Vec<Vec<f64>> = (0..8).map(|i| vec![0.1 * i as f64; 15]).collect();
        let action_dim = policy.action_dim();
        let saved_actions = policy.select_actions_batched(&observations, &device, action_dim, 0.0);

        let checkpoint_dir = tempfile::tempdir().expect("tempdir should succeed");
        let checkpoint_path = checkpoint_dir.path().join("bandit_checkpoint");

        CachePolicy::save(&policy, &checkpoint_path)
            .expect("CachePolicy::save should delegate to save_checkpoint");

        assert!(checkpoint_path.join("model.bpk").exists());
        assert!(checkpoint_path.join("metadata.json").exists());

        let mut fresh_policy = BanditPolicy::new(create_multilayer_test_config(), &device);
        CachePolicy::load(&mut fresh_policy, &checkpoint_path)
            .expect("CachePolicy::load should delegate to load_checkpoint");

        let loaded_actions = fresh_policy.select_actions_batched(
            &observations,
            &device,
            fresh_policy.action_dim(),
            0.0,
        );
        assert_eq!(
            loaded_actions, saved_actions,
            "CachePolicy::load must restore weights, not reinitialize"
        );
        assert_eq!(fresh_policy.step_count, policy.step_count);
    }

    #[test]
    fn test_native_path_increments_step_count_once() {
        // THE phantom-catcher, bandit edition (mirrors metis_v2_policy.rs
        // test_native_path_increments_step_count): drives the REAL coordinator
        // entry path (train_step_gpu_native), not the helper directly. A prior
        // draft incremented step_count BOTH inside train_step_gpu_impl AND
        // explicitly in train_step_gpu_native — every native step would have
        // counted as 2. This test pins one increment per native train step.
        let device = Device::flex().autodiff();
        let mut config = create_test_config();
        config.batch_size = 4;
        config.warmup_batch_size = 4;
        config.buffer_capacity = 16;
        let mut policy = BanditPolicy::new(config, &device);

        // --- No-op case: empty buffer must NOT increment (no phantom steps). ---
        assert_eq!(policy.step_count(), 0);
        let loss = policy.train_step_gpu_native(0, &device);
        assert!(loss.is_none(), "empty buffer must not train");
        assert_eq!(
            policy.step_count(),
            0,
            "a no-op native step must not increment step_count (phantom-catcher)"
        );

        // --- Fill the buffer with 4 diverse transitions (state_dim = 15). ---
        let state_dim = 15;
        let rewards = [0.0f32, 1.0, 0.5, -0.5];
        for (i, &r) in rewards.iter().enumerate() {
            let state = vec![0.25f32 + i as f32; state_dim];
            let next_state = vec![0.5f32 + i as f32; state_dim];
            policy
                .gpu_buffer
                .push(state, (i % 5) * 2, r, next_state, false);
        }
        assert_eq!(policy.buffer_len(), 4);

        // --- Main case: 3 native steps, step_count must be EXACTLY 3. ---
        for i in 0..3 {
            let loss = policy.train_step_gpu_native(i, &device);
            assert!(
                loss.map(|l| l.is_finite()).unwrap_or(false),
                "native step {} must train and return a finite loss",
                i
            );
        }
        assert_eq!(
            policy.step_count(),
            3,
            "step_count must be 3 after 3 native steps (one per gradient step, not 2x)"
        );
    }
}
