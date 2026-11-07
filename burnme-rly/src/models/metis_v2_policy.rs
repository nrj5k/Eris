//! MetisV2Policy: clean policy around the fused MetisV2Model.
//!
//! Replaces the adapter/SequentialCompose implementation (3 successive
//! VRAM leaks in its hand-written Module/AutodiffModule seams). The
//! fused model is a plain #[derive(Module)] struct — valid()/from_inner()
//! come from Burn for free, so there are no seams to leak.
//!
//! ARCHITECTURAL DELTA (approved): importance now comes from the model's
//! own sigmoid(bandit_score_head) instead of the old tanh(mean(features))
//! closure — the score head is learnable and part of the joint loss.

use crate::buffer::{HybridRingBuffer, TensorTransitionBatch};
use crate::models::metis_v2_model::MetisV2Model;
use burn::grad_clipping::GradientClippingConfig;
use burn::module::{AutodiffModule, Module};
use burn::optim::adaptor::OptimizerAdaptor;
use burn::optim::{Adam, AdamConfig, GradientsParams, Optimizer};
use burn::tensor::backend::AutodiffBackend;
use burn::tensor::{Distribution, Int, Tensor, TensorData};

/// Configuration for MetisV2Policy
#[derive(Debug, Clone)]
pub struct MetisV2Config {
    /// Weight for bandit loss in joint training (default: 0.5)
    /// The joint loss = dqn_loss + bandit_loss_weight * bandit_loss
    pub bandit_loss_weight: f32,

    /// Maximum gradient norm for gradient clipping (default: 1.0)
    pub max_gradient_norm: f32,

    /// Learning rate for Adam optimizer
    pub learning_rate: f64,

    /// Discount factor for Q-learning
    pub gamma: f32,

    /// Starting epsilon for exploration
    pub epsilon_start: f32,

    /// Ending epsilon for exploration
    pub epsilon_end: f32,

    /// Epsilon decay rate
    pub epsilon_decay: f32,

    /// Batch size for training
    pub batch_size: usize,

    /// Warmup batch size (before full training)
    pub warmup_batch_size: usize,

    /// Replay buffer capacity
    pub buffer_capacity: usize,

    /// Target network update frequency (in steps)
    pub target_update_freq: usize,
}

impl Default for MetisV2Config {
    fn default() -> Self {
        Self {
            bandit_loss_weight: 0.5,
            max_gradient_norm: 1.0,
            learning_rate: 0.0001,
            gamma: 0.99,
            epsilon_start: 1.0,
            epsilon_end: 0.01,
            epsilon_decay: 0.995,
            batch_size: 2048,
            warmup_batch_size: 256,
            buffer_capacity: 100000,
            target_update_freq: 100,
        }
    }
}

impl MetisV2Config {
    /// Validate configuration
    pub fn validate(&self) -> Result<(), String> {
        if self.bandit_loss_weight < 0.0 {
            return Err("bandit_loss_weight must be >= 0".to_string());
        }
        if self.max_gradient_norm <= 0.0 {
            return Err("max_gradient_norm must be > 0".to_string());
        }
        if self.learning_rate <= 0.0 {
            return Err("learning_rate must be > 0".to_string());
        }
        if self.batch_size == 0 {
            return Err("batch_size must be > 0".to_string());
        }
        Ok(())
    }

    /// Builder pattern: with_bandit_loss_weight
    pub fn with_bandit_loss_weight(mut self, weight: f32) -> Self {
        self.bandit_loss_weight = weight;
        self
    }

    /// Builder pattern: with_max_gradient_norm
    pub fn with_max_gradient_norm(mut self, norm: f32) -> Self {
        self.max_gradient_norm = norm;
        self
    }

    /// Builder pattern: with_warmup_batch_size
    pub fn with_warmup_batch_size(mut self, size: usize) -> Self {
        self.warmup_batch_size = size;
        self
    }

    /// Builder pattern: with_batch_size
    pub fn with_batch_size(mut self, size: usize) -> Self {
        self.batch_size = size;
        self
    }

    /// Builder pattern: with_buffer_capacity
    pub fn with_buffer_capacity(mut self, capacity: usize) -> Self {
        self.buffer_capacity = capacity;
        self
    }
}

pub struct MetisV2Policy<B: AutodiffBackend>
where
    MetisV2Model<B>: burn::module::AutodiffModule<B, InnerModule = MetisV2Model<B::InnerBackend>>,
    B::InnerBackend: burn::tensor::backend::Backend,
{
    /// Fused bandit + DQN model (flat, derived Module)
    pub model: MetisV2Model<B>,
    /// Frozen target copy
    pub target_model: MetisV2Model<B>,
    /// Adam optimizer with gradient clipping
    pub optimizer: OptimizerAdaptor<Adam, MetisV2Model<B>, B>,
    /// Replay buffer (CPU-side storage)
    pub buffer: HybridRingBuffer<B>,
    /// Configuration
    pub config: MetisV2Config,
    /// Training step count
    pub step_count: usize,
    /// Current exploration rate
    pub epsilon: f32,
    /// Device
    pub device: B::Device,
    /// Warmup phase complete flag
    pub warmup_complete: bool,
}

impl<B: AutodiffBackend> MetisV2Policy<B>
where
    MetisV2Model<B>: burn::module::AutodiffModule<B, InnerModule = MetisV2Model<B::InnerBackend>>,
    B::InnerBackend: burn::tensor::backend::Backend,
{
    /// Create a new MetisV2 policy around the fused model.
    ///
    /// # Arguments
    /// * `model` - Initialized fused MetisV2Model
    /// * `config` - Policy configuration
    /// * `device` - Compute device
    #[allow(dead_code)]
    pub fn new(
        model: MetisV2Model<B>,
        config: MetisV2Config,
        device: B::Device,
    ) -> Result<Self, String> {
        config.validate()?;

        // Materialize params BEFORE cloning the target (burn 0.21 lazy
        // init): the model arrives freshly constructed from the runner,
        // and a clone of un-materialized params materializes the two
        // copies independently — target would silently differ from online
        // until the first hard update (review WP-2.1/R3; the same latent
        // bug was found in DQN/Catcher where the target was an independent
        // random init outright).
        let warm = Tensor::<B, 2>::zeros([1, model.state_dim], &device);
        let _ = model.valid().forward(warm.inner());
        let target_model = model.clone();
        let optimizer = AdamConfig::new()
            .with_beta_1(0.9)
            .with_beta_2(0.999)
            .with_epsilon(1e-8)
            .with_grad_clipping(Some(GradientClippingConfig::Norm(config.max_gradient_norm)))
            .init();
        let buffer = HybridRingBuffer::<B>::new(config.buffer_capacity, model.state_dim);
        let epsilon = config.epsilon_start;

        Ok(Self {
            model,
            target_model,
            optimizer,
            buffer,
            config,
            step_count: 0,
            epsilon,
            device,
            warmup_complete: false,
        })
    }

    /// Decay exploration (epsilon)
    #[allow(dead_code)]
    fn decay_exploration(&mut self) {
        self.epsilon = (self.epsilon * self.config.epsilon_decay).max(self.config.epsilon_end);
    }

    /// Maybe update target network (clone-based hard update).
    ///
    /// Round-trip through the inner backend so the cloned target network
    /// contains exactly the same weights as the policy network. Cloning the
    /// Autodiff wrapper directly can produce tiny numeric deviations on some
    /// backends, which breaks deterministic target-network assertions.
    #[allow(dead_code)]
    fn maybe_update_target(&mut self) {
        if self.step_count > 0
            && self
                .step_count
                .is_multiple_of(self.config.target_update_freq)
        {
            self.target_model = AutodiffModule::<B>::from_inner(self.model.valid());
        }
    }

    /// Effective batch size (warmup vs full)
    #[allow(dead_code)]
    fn effective_batch_size(&self) -> usize {
        if self.warmup_complete {
            self.config.batch_size
        } else {
            self.config.warmup_batch_size.min(self.config.batch_size)
        }
    }

    /// Joint training step: DQN TD loss + bandit loss_weight * bandit loss.
    ///
    /// ONE autodiff graph per step (the training forward). Double-DQN action
    /// selection and target evaluation run on the inner (non-autodiff) backend.
    pub fn train_step_gpu_impl(&mut self, batch: &TensorTransitionBatch<B>) -> f32 {
        let batch_size = batch.states.shape()[0];

        // 1. Single fused forward: (features, importance, q_values).
        //    features are detached INSIDE the model (bandit/DQN grad boundary).
        let (_features, importance, q_values) = self.model.forward(batch.states.clone());

        // 2. Gather Q(s, a) for taken actions
        let current_q = q_values.gather(1, batch.actions.clone());

        // 3. Double-DQN on the inner backend — no autodiff graph:
        //    action selection (argmax) via policy net, evaluation via target net.
        let next_states = batch.next_states.clone();
        let next_q_policy = self.model.valid().forward(next_states.clone().inner()).2;
        let best_actions = next_q_policy.argmax(1).reshape([batch_size, 1]);

        let next_q_target = self.target_model.valid().forward(next_states.inner()).2;
        let max_next_q = Tensor::<B, 2>::from_inner(next_q_target.gather(1, best_actions));

        // 4. TD target: r + gamma * max_next_q * (1 - done)
        let rewards = batch.rewards.clone();
        let target_q = rewards.clone()
            + Tensor::<B, 2>::full_like(&rewards, self.config.gamma)
                * max_next_q
                * (Tensor::<B, 2>::ones_like(&batch.dones) - batch.dones.clone());

        // 5. DQN loss: MSE
        let dqn_loss = (current_q - target_q).powf_scalar(2.0).mean();

        // 6. Bandit loss: MSE(importance, rewards normalized to [0,1])
        let min_reward = rewards.clone().min().reshape([1, 1]);
        let max_reward = rewards.clone().max().reshape([1, 1]);
        let reward_range = max_reward - min_reward.clone();
        let eps = Tensor::<B, 2>::full([1, 1], 1e-8, &self.device);
        let normalized_rewards = (rewards.clone() - min_reward) / (reward_range + eps);

        let bandit_loss = (importance - normalized_rewards).powf_scalar(2.0).mean();

        // 7. Joint loss
        let joint_loss = dqn_loss + self.config.bandit_loss_weight * bandit_loss;

        // 8. Backward + optimizer step
        let grads = joint_loss.backward();
        let grads_params = GradientsParams::from_grads(grads, &self.model);
        self.model =
            self.optimizer
                .step(self.config.learning_rate, self.model.clone(), grads_params);

        // 9. Warmup completion
        if !self.warmup_complete && self.buffer.len() >= self.config.batch_size {
            self.warmup_complete = true;
        }

        // 10. Return the TRUE per-step loss (canonical: CleanRL/SB3 log per-step
        // loss and average scalars CPU-side; the coordinator averages returns).
        // Sync cost ~100µs/step is negligible; windowed returns diluted the
        // coordinator's average ~500x and saved zero syncs.
        let loss_scalar: f32 = joint_loss
            .detach()
            .into_data()
            .convert::<f32>()
            .as_slice()
            .unwrap()[0];
        loss_scalar
    }
}

// ============================================================================
// GpuTrainable Trait Implementation
// ============================================================================

impl<B: AutodiffBackend> crate::traits::GpuTrainable<B, HybridRingBuffer<B>> for MetisV2Policy<B>
where
    MetisV2Model<B>: burn::module::AutodiffModule<B, InnerModule = MetisV2Model<B::InnerBackend>>,
    B::InnerBackend: burn::tensor::backend::Backend,
{
    fn buffer_mut(&mut self) -> &mut HybridRingBuffer<B> {
        &mut self.buffer
    }

    fn buffer(&self) -> &HybridRingBuffer<B> {
        &self.buffer
    }

    fn train_step_gpu(&mut self, batch: &TensorTransitionBatch<B>) -> f32 {
        self.train_step_gpu_impl(batch)
    }

    fn train_step_gpu_native(
        &mut self,
        _steps_since_last_train: usize,
        device: &B::Device,
    ) -> Option<f32> {
        let batch_size = self.effective_batch_size();
        let batch = self.buffer.sample_batch(batch_size, device)?;
        let loss = self.train_step_gpu(&batch);
        self.increment_step_count();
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
        self.decay_exploration();
    }

    fn target_update_freq(&self) -> usize {
        self.config.target_update_freq
    }

    fn update_target_network(&mut self) {
        self.maybe_update_target();
    }

    fn batch_size(&self) -> usize {
        self.config.batch_size
    }

    fn warmup_batch_size(&self) -> usize {
        self.config.warmup_batch_size
    }

    fn device(&self) -> &B::Device {
        &self.device
    }

    fn state_dim(&self) -> usize {
        self.model.state_dim
    }

    fn buffer_len(&self) -> usize {
        self.buffer.len()
    }

    fn learning_rate(&self) -> f32 {
        self.config.learning_rate as f32
    }

    fn gamma(&self) -> f32 {
        self.config.gamma
    }

    fn save_checkpoint(&self, path: &str) -> Result<(), Box<dyn std::error::Error>> {
        use burn::record::{FullPrecisionSettings, NamedMpkFileRecorder};

        // NOTE (burn 0.21 semantics): params initialize lazily on first
        // val(). Every production save happens after training (params long
        // materialized), so the file holds the trained weights; but saving
        // a never-forwarded model would materialize the clone's params at
        // the save-time RNG position — see the forward-equivalence
        // round-trip test for the pinned details.
        let checkpoint_dir = std::path::Path::new(path);
        std::fs::create_dir_all(checkpoint_dir)?;

        // Save model
        let model_path = checkpoint_dir.join("model.mpk");
        let recorder = NamedMpkFileRecorder::<FullPrecisionSettings>::new();
        self.model.clone().save_file(&model_path, &recorder)?;

        // Save target model
        let target_path = checkpoint_dir.join("target_model.mpk");
        self.target_model
            .clone()
            .save_file(&target_path, &recorder)?;

        // Save metadata
        use crate::Checkpointable as _;
        let metadata = self.checkpoint_metadata();
        let meta_path = checkpoint_dir.join("metadata.json");
        std::fs::write(&meta_path, serde_json::to_string_pretty(&metadata)?)?;

        Ok(())
    }

    fn load_checkpoint(&mut self, path: &str) -> Result<(), Box<dyn std::error::Error>> {
        use burn::record::{FullPrecisionSettings, NamedMpkFileRecorder};

        let checkpoint_dir = std::path::Path::new(path);

        // Load model
        let model_path = checkpoint_dir.join("model.mpk");
        let recorder = NamedMpkFileRecorder::<FullPrecisionSettings>::new();
        self.model = self
            .model
            .clone()
            .load_file(&model_path, &recorder, &self.device)?;

        // Load target model
        let target_path = checkpoint_dir.join("target_model.mpk");
        self.target_model =
            self.target_model
                .clone()
                .load_file(&target_path, &recorder, &self.device)?;

        // Restore scalar training state if metadata exists.
        // Optimizer internal state is reset; a training step will rebuild
        // first/second moment estimates from scratch.
        let meta_path = checkpoint_dir.join("metadata.json");
        if meta_path.exists() {
            let metadata: crate::CheckpointMetadata =
                serde_json::from_str(&std::fs::read_to_string(&meta_path)?)?;
            self.step_count = metadata.step_count;
            self.epsilon = metadata.epsilon;
        } else {
            // Legacy checkpoint dir without metadata.json: schedule state
            // (epsilon, step_count) is NOT restored and keeps its init
            // values (epsilon = epsilon_start, step_count = 0). Resume runs
            // must not silently believe the runner's "epsilon restored
            // from checkpoint metadata" message.
            log::warn!(
                "MetisV2Policy load_checkpoint: no metadata.json in {} — epsilon/step_count NOT restored (epsilon stays at its init value, step_count at 0)",
                checkpoint_dir.display()
            );
        }

        log::warn!(
            "MetisV2Policy load_checkpoint: optimizer state is not serialized; persistent Adam optimizer will be re-initialized and first/second moment estimates will rebuild from scratch on the next training step."
        );

        Ok(())
    }
}

// ============================================================================
// Checkpointable Trait Implementation
// ============================================================================

impl<B: AutodiffBackend> crate::Checkpointable<B> for MetisV2Policy<B>
where
    MetisV2Model<B>: burn::module::AutodiffModule<B, InnerModule = MetisV2Model<B::InnerBackend>>,
    B::InnerBackend: burn::tensor::backend::Backend,
{
    fn checkpoint_name(&self) -> &str {
        "metis_v2"
    }

    fn checkpoint_metadata(&self) -> crate::CheckpointMetadata {
        let mut metadata = crate::CheckpointMetadata::new_with_dims(
            self.checkpoint_name().to_string(),
            self.step_count,
            self.model.state_dim,
            self.model.action_dim,
            self.model.feature_dim,
        );
        metadata.step_count = self.step_count;
        metadata.epsilon = self.epsilon;
        metadata
    }

    fn model(&self) -> &impl burn::module::Module<B> {
        &self.model
    }
}

// ============================================================================
// BatchedActionSelector Trait Implementation
// ============================================================================

impl<B: AutodiffBackend> crate::traits::BatchedActionSelector<B> for MetisV2Policy<B>
where
    MetisV2Model<B>: burn::module::AutodiffModule<B, InnerModule = MetisV2Model<B::InnerBackend>>,
    B::InnerBackend: burn::tensor::backend::Backend,
{
    fn select_actions_batched(
        &self,
        observations: &[Vec<f64>],
        device: &B::Device,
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
        let states: Tensor<B, 2> =
            Tensor::from_data(TensorData::new(obs_data, [batch_size, state_dim]), device);

        // Inference on the inner (non-autodiff) backend: no graph construction.
        let inner_model = self.model.valid();
        let inner_states = states.inner();
        let (_features, _importance, q_values) = inner_model.forward(inner_states);
        let q_values = Tensor::<B, 2>::from_inner(q_values);

        // Epsilon-greedy selection using GPU-native approach
        let random_vals =
            Tensor::<B, 1>::random([batch_size], Distribution::Uniform(0.0, 1.0), device);

        // Get greedy actions: argmax of Q-values
        let greedy_actions_2d = q_values.argmax(1); // [batch_size, 1]
        let greedy_actions: Tensor<B, 1, Int> = greedy_actions_2d.reshape([batch_size]); // [batch_size]

        // Generate random actions on GPU [batch_size] with values in [0, action_dim)
        let random_float = Tensor::<B, 1>::random(
            [batch_size],
            Distribution::Uniform(0.0, action_dim as f64),
            device,
        );
        let random_actions: Tensor<B, 1, Int> = random_float.int(); // [batch_size]

        // Create explore mask: random_vals < epsilon
        let explore_mask = random_vals.lower_elem(epsilon as f64); // Tensor<B, 1, Bool>
        let explore_int: Tensor<B, 1, Int> = explore_mask.int(); // 1 for explore, 0 for exploit

        // Select actions: where explore_int == 1, use random; else use greedy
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
    use crate::traits::{BatchedActionSelector, GpuTrainable};
    use crate::warmup::train_step_with_warmup;
    use burn::backend::autodiff::Autodiff;
    use burn::backend::ndarray::NdArrayDevice;
    use burn::backend::NdArray;

    type TestBackend = Autodiff<NdArray>;

    fn make_test_batch(device: &NdArrayDevice) -> TensorTransitionBatch<TestBackend> {
        let batch_size = 4;
        let state_dim = 8;
        let states = Tensor::<TestBackend, 2>::random(
            [batch_size, state_dim],
            Distribution::Default,
            device,
        );
        let next_states = Tensor::<TestBackend, 2>::random(
            [batch_size, state_dim],
            Distribution::Default,
            device,
        );
        let actions = Tensor::<TestBackend, 2, Int>::from_data(
            TensorData::new(vec![0i64, 1, 2, 0], [batch_size, 1]).convert::<i64>(),
            device,
        );
        let rewards =
            Tensor::<TestBackend, 2>::random([batch_size, 1], Distribution::Default, device);
        let dones = Tensor::<TestBackend, 2>::zeros([batch_size, 1], device);

        TensorTransitionBatch {
            states,
            actions,
            rewards,
            next_states,
            dones,
        }
    }

    #[test]
    fn test_default_config() {
        let config = MetisV2Config::default();
        assert!((config.bandit_loss_weight - 0.5).abs() < 1e-6);
        assert!((config.max_gradient_norm - 1.0).abs() < 1e-6);
        assert_eq!(config.batch_size, 2048);
    }

    #[test]
    fn test_validate_passes() {
        let config = MetisV2Config::default();
        assert!(config.validate().is_ok());
    }

    #[test]
    fn test_validate_fails_negative_weight() {
        let config = MetisV2Config::default().with_bandit_loss_weight(-1.0);
        assert!(config.validate().is_err());
    }

    #[test]
    fn test_train_step_finite_loss() {
        let device = Default::default();
        let model = MetisV2Model::<TestBackend>::new(8, 4, 3, &device);
        let mut config = MetisV2Config::default();
        config.batch_size = 4;
        config.warmup_batch_size = 2;

        let mut policy = MetisV2Policy::<TestBackend>::new(model, config, device.clone()).unwrap();

        let batch = make_test_batch(&device);

        for _ in 0..3 {
            let loss = policy.train_step_gpu_impl(&batch);
            assert!(loss.is_finite(), "reported loss must be finite");
            assert!(loss > 0.0, "reported loss must be positive, got {}", loss);
        }
    }

    #[test]
    fn test_policy_creation_dims() {
        let device: NdArrayDevice = Default::default();
        let model = MetisV2Model::<TestBackend>::new(8, 4, 3, &device);
        let config = MetisV2Config::default();
        let expected_epsilon = config.epsilon_start;
        let expected_buffer_capacity = config.buffer_capacity;

        let policy = MetisV2Policy::<TestBackend>::new(model, config, device).unwrap();

        assert_eq!(policy.model.state_dim, 8);
        assert_eq!(policy.epsilon, expected_epsilon);
        assert_eq!(policy.buffer.capacity(), expected_buffer_capacity);
        assert_eq!(policy.target_model.action_dim, 3);
    }

    #[test]
    fn test_invalid_config_rejected() {
        let device: NdArrayDevice = Default::default();
        let model = MetisV2Model::<TestBackend>::new(8, 4, 3, &device);
        let mut config = MetisV2Config::default();
        config.bandit_loss_weight = -0.5;

        let result = MetisV2Policy::<TestBackend>::new(model, config, device);
        assert!(result.is_err());
        let err = result.err().unwrap();
        assert!(!err.is_empty(), "validation error must be non-empty");
    }

    #[test]
    fn test_select_actions_bounds() {
        let device: NdArrayDevice = Default::default();
        let model = MetisV2Model::<TestBackend>::new(8, 4, 3, &device);
        let config = MetisV2Config::default();
        let policy = MetisV2Policy::<TestBackend>::new(model, config, device.clone()).unwrap();

        let observations: Vec<Vec<f64>> = (0..8)
            .map(|i| (0..8).map(|j| ((i * 8 + j) as f64) / 64.0).collect())
            .collect();

        // Pure greedy: deterministic and in bounds.
        let greedy1 = policy.select_actions_batched(&observations, &device, 3, 0.0);
        let greedy2 = policy.select_actions_batched(&observations, &device, 3, 0.0);
        assert_eq!(greedy1.len(), 8);
        assert!(greedy1.iter().all(|&a| a < 3));
        assert_eq!(greedy1, greedy2);

        // Pure random: still in bounds.
        let random = policy.select_actions_batched(&observations, &device, 3, 1.0);
        assert_eq!(random.len(), 8);
        assert!(random.iter().all(|&a| a < 3));
    }

    #[test]
    fn test_warmup_completion_flips() {
        let device: NdArrayDevice = Default::default();
        let model = MetisV2Model::<TestBackend>::new(8, 4, 3, &device);
        let mut config = MetisV2Config::default();
        config.batch_size = 4;
        config.warmup_batch_size = 4;
        config.buffer_capacity = 16;

        let mut policy = MetisV2Policy::<TestBackend>::new(model, config, device.clone()).unwrap();
        assert!(!policy.warmup_complete);

        let state = vec![0.0f32; 8];
        let next_state = vec![0.0f32; 8];
        for i in 0..4 {
            policy
                .buffer
                .push(state.clone(), i % 3, 1.0f32, next_state.clone(), false);
        }
        assert_eq!(policy.buffer.len(), 4);

        let batch = make_test_batch(&device);
        let _loss = policy.train_step_gpu_impl(&batch);
        assert!(policy.warmup_complete);
    }

    #[test]
    fn test_target_update_clones_model() {
        let device: NdArrayDevice = Default::default();
        let model = MetisV2Model::<TestBackend>::new(8, 4, 3, &device);
        let config = MetisV2Config::default();
        let mut policy = MetisV2Policy::<TestBackend>::new(model, config, device.clone()).unwrap();

        policy.step_count = policy.config.target_update_freq;
        policy.update_target_network();

        let x = Tensor::<TestBackend, 2>::zeros([1, 8], &device);
        let model_q = policy.model.valid().forward(x.clone().inner()).2;
        let target_q = policy.target_model.valid().forward(x.inner()).2;

        let model_vec = model_q
            .into_data()
            .convert::<f32>()
            .to_vec::<f32>()
            .unwrap();
        let target_vec = target_q
            .into_data()
            .convert::<f32>()
            .to_vec::<f32>()
            .unwrap();

        assert_eq!(model_vec.len(), target_vec.len());
        for (&m, &t) in model_vec.iter().zip(target_vec.iter()) {
            assert!(
                (m - t).abs() < 1e-5,
                "target q-values must match model q-values within 1e-5: got {} vs {}",
                m,
                t
            );
        }
    }

    /// Review T1/WP-1.6: the Aneris frozen-weights experiment depends on
    /// load_checkpoint restoring WEIGHTS bit-compatibly — the existing
    /// test_checkpoint_roundtrip pins schedule state (epsilon/step_count)
    /// but never asserts outputs. This pins forward equivalence: a fresh
    /// policy must produce different Q-values before the load (independent
    /// random init) and IDENTICAL Q-values after it, for a fixed input.
    #[test]
    fn test_checkpoint_roundtrip_forward_equivalence() {
        let device: NdArrayDevice = Default::default();
        let model = MetisV2Model::<TestBackend>::new(8, 4, 3, &device);
        let config = MetisV2Config::default();
        let policy = MetisV2Policy::<TestBackend>::new(model, config, device.clone()).unwrap();

        // Materialize params BEFORE saving. Burn 0.21 initializes params
        // lazily (first val()): saving a never-forwarded model materializes
        // the CLONE's params at the save-time RNG position, which then
        // differ from the weights the original materializes on its first
        // real forward. Production saves always happen after training
        // (params long materialized), so this is a test-order concern only
        // — pinned here so nobody reintroduces it silently.
        let warm = Tensor::<TestBackend, 2>::zeros([1, 8], &device);
        let _ = policy.model.valid().forward(warm.inner());

        let checkpoint_path = std::env::temp_dir().join("metis_v2_policy_roundtrip_fwd");
        let path_str = checkpoint_path.to_str().unwrap();
        let _ = std::fs::remove_dir_all(&checkpoint_path);

        policy
            .save_checkpoint(path_str)
            .expect("save_checkpoint should succeed");

        // Fixed input; Q-values of the ORIGINAL policy.
        let x = Tensor::<TestBackend, 2>::from_floats(
            [[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]],
            &device,
        );
        let q_original = policy
            .model
            .valid()
            .forward(x.clone().inner())
            .2
            .into_data()
            .convert::<f32>()
            .to_vec::<f32>()
            .unwrap();

        // A fresh policy is an independent random init: outputs differ.
        let fresh_model = MetisV2Model::<TestBackend>::new(8, 4, 3, &device);
        let mut fresh_policy =
            MetisV2Policy::<TestBackend>::new(fresh_model, MetisV2Config::default(), device)
                .unwrap();
        let q_fresh_pre = fresh_policy
            .model
            .valid()
            .forward(x.clone().inner())
            .2
            .into_data()
            .convert::<f32>()
            .to_vec::<f32>()
            .unwrap();
        assert_ne!(
            q_original, q_fresh_pre,
            "sanity: an independent random init must produce different Q-values"
        );

        fresh_policy
            .load_checkpoint(path_str)
            .expect("load_checkpoint should succeed");

        let q_loaded = fresh_policy
            .model
            .valid()
            .forward(x.inner())
            .2
            .into_data()
            .convert::<f32>()
            .to_vec::<f32>()
            .unwrap();
        assert_eq!(
            q_original, q_loaded,
            "loaded weights must reproduce the original policy's Q-values exactly"
        );
    }

    #[test]
    fn test_checkpoint_roundtrip() {
        let device: NdArrayDevice = Default::default();
        let model = MetisV2Model::<TestBackend>::new(8, 4, 3, &device);
        let config = MetisV2Config::default();
        let policy = MetisV2Policy::<TestBackend>::new(model, config, device.clone()).unwrap();

        let checkpoint_path = std::env::temp_dir().join("metis_v2_policy_test");
        let path_str = checkpoint_path.to_str().unwrap();
        let _ = std::fs::remove_dir_all(&checkpoint_path);

        policy
            .save_checkpoint(path_str)
            .expect("save_checkpoint should succeed");

        assert!(checkpoint_path.join("model.mpk").exists());
        assert!(checkpoint_path.join("target_model.mpk").exists());
        assert!(checkpoint_path.join("metadata.json").exists());

        let fresh_model = MetisV2Model::<TestBackend>::new(8, 4, 3, &device);
        let fresh_config = MetisV2Config::default();
        let mut fresh_policy =
            MetisV2Policy::<TestBackend>::new(fresh_model, fresh_config, device).unwrap();

        // Mutate scalar state before saving so we can verify restoration.
        let saved_step_count = 42usize;
        let saved_epsilon = 0.123f32;
        {
            let meta_path = checkpoint_path.join("metadata.json");
            let mut metadata: crate::CheckpointMetadata =
                serde_json::from_str(&std::fs::read_to_string(&meta_path).unwrap()).unwrap();
            metadata.step_count = saved_step_count;
            metadata.epsilon = saved_epsilon;
            std::fs::write(&meta_path, serde_json::to_string_pretty(&metadata).unwrap()).unwrap();
        }

        let load_result = fresh_policy.load_checkpoint(path_str);
        assert!(
            load_result.is_ok(),
            "load_checkpoint should succeed: {:?}",
            load_result
        );

        assert_eq!(
            fresh_policy.step_count, saved_step_count,
            "load_checkpoint should restore step_count from metadata"
        );
        assert!(
            (fresh_policy.epsilon - saved_epsilon).abs() < 1e-6,
            "load_checkpoint should restore epsilon from metadata; got {} expected {}",
            fresh_policy.epsilon,
            saved_epsilon
        );
    }

    #[test]
    fn test_save_checkpoint_populates_metadata() {
        let device: NdArrayDevice = Default::default();
        let model = MetisV2Model::<TestBackend>::new(8, 4, 3, &device);
        let config = MetisV2Config::default();
        let mut policy = MetisV2Policy::<TestBackend>::new(model, config, device.clone()).unwrap();

        let checkpoint_path = std::env::temp_dir().join("metis_v2_policy_metadata_test");
        let path_str = checkpoint_path.to_str().unwrap();
        let _ = std::fs::remove_dir_all(&checkpoint_path);

        policy.step_count = 1234;
        policy.epsilon = 0.05;

        policy
            .save_checkpoint(path_str)
            .expect("save_checkpoint should succeed");

        let meta_path = checkpoint_path.join("metadata.json");
        let metadata: crate::CheckpointMetadata =
            serde_json::from_str(&std::fs::read_to_string(&meta_path).unwrap()).unwrap();

        assert_eq!(
            metadata.step_count, 1234,
            "metadata should persist step_count"
        );
        assert!(
            (metadata.epsilon - 0.05).abs() < 1e-6,
            "metadata should persist epsilon"
        );
        assert_eq!(
            metadata.state_dim,
            Some(8),
            "metadata should persist state_dim"
        );
        assert_eq!(
            metadata.action_dim,
            Some(3),
            "metadata should persist action_dim"
        );
        assert_eq!(
            metadata.feature_dim,
            Some(4),
            "metadata should persist feature_dim"
        );

        let _ = std::fs::remove_dir_all(&checkpoint_path);
    }

    #[test]
    fn test_train_step_returns_true_loss_every_step() {
        let device: NdArrayDevice = Default::default();
        let model = MetisV2Model::<TestBackend>::new(8, 4, 3, &device);
        let mut config = MetisV2Config::default();
        config.batch_size = 4;
        config.warmup_batch_size = 4;

        let mut policy = MetisV2Policy::<TestBackend>::new(model, config, device.clone()).unwrap();
        let batch = make_test_batch(&device);

        for step in 0..6 {
            let loss = policy.train_step_gpu_impl(&batch);
            assert!(
                loss.is_finite() && loss > 0.0,
                "step {} must report finite nonzero true loss, got {}",
                step,
                loss
            );
        }
    }

    #[test]
    fn test_native_path_increments_step_count() {
        // THE phantom-catcher: a prior fix claimed to increment step_count but
        // only did so inside train_step_gpu_impl; tests calling that helper
        // directly stayed green while the coordinator entry path
        // (train_step_gpu_native via warmup::train_step_with_warmup) never
        // incremented. This test drives the REAL entry path.
        let device: NdArrayDevice = Default::default();
        let model = MetisV2Model::<TestBackend>::new(8, 4, 3, &device);
        let mut config = MetisV2Config::default();
        config.batch_size = 4;
        config.warmup_batch_size = 4;
        config.buffer_capacity = 16;
        config.target_update_freq = 4;

        let mut policy = MetisV2Policy::<TestBackend>::new(model, config, device.clone()).unwrap();

        // Fill the buffer with 4 diverse transitions (state_dim = 8) so the
        // model actually learns and target updates become detectable.
        for i in 0..4 {
            let state: Vec<f32> = (0..8).map(|j| ((i * 8 + j) as f32) / 32.0).collect();
            let next_state: Vec<f32> = (0..8).map(|j| ((i * 8 + j + 1) as f32) / 32.0).collect();
            policy.buffer.push(state, i % 3, 1.0f32, next_state, false);
        }
        assert_eq!(policy.buffer.len(), 4);

        // Helper: read deterministic target q-values on a zero input.
        let target_q_snapshot = |policy: &MetisV2Policy<TestBackend>| {
            let x = Tensor::<TestBackend, 2>::zeros([1, 8], &device);
            policy
                .target_model
                .valid()
                .forward(x.inner())
                .2
                .into_data()
                .convert::<f32>()
                .to_vec::<f32>()
                .unwrap()
        };

        let initial_target_q = target_q_snapshot(&policy);

        // Run 3 native steps. step_count should become 3, which is NOT a
        // multiple of target_update_freq (4) when checked by the guard
        // `step_count > 0 && step_count.is_multiple_of(freq)`, so a manual
        // update_target_network call must be a no-op.
        for i in 0..3 {
            let loss = train_step_with_warmup(&mut policy, i, &device);
            assert!(
                loss.is_some(),
                "native step {} should train (buffer has enough samples)",
                i
            );
        }
        assert_eq!(
            policy.step_count(),
            3,
            "step_count must be 3 after 3 native steps"
        );

        let target_q_after_3 = target_q_snapshot(&policy);
        policy.update_target_network();
        let target_q_after_manual_at_3 = target_q_snapshot(&policy);
        assert!(
            target_q_after_3
                .iter()
                .zip(target_q_after_manual_at_3.iter())
                .all(|(a, b)| (a - b).abs() < 1e-6),
            "manual update_target_network at step_count=3 must be a no-op"
        );

        // Run 1 more native step to cross the target_update_freq=4 boundary.
        let loss = train_step_with_warmup(&mut policy, 3, &device);
        assert!(loss.is_some(), "native step 3 should train");
        assert_eq!(
            policy.step_count(),
            4,
            "step_count must be 4 after 4 native steps"
        );

        // At step_count=4, a manual update must hard-update the target.
        let target_q_before_manual_at_4 = target_q_snapshot(&policy);
        policy.update_target_network();
        let target_q_after_manual_at_4 = target_q_snapshot(&policy);
        assert!(
            target_q_before_manual_at_4
                .iter()
                .zip(target_q_after_manual_at_4.iter())
                .any(|(a, b)| (a - b).abs() >= 1e-6),
            "manual update at step_count=4 must change target q-values"
        );
        assert!(
            initial_target_q
                .iter()
                .zip(target_q_after_manual_at_4.iter())
                .any(|(a, b)| (a - b).abs() >= 1e-6),
            "target must have changed from the initial clone after a real update"
        );

        // Continue to 7 total steps and assert the final step_count.
        for i in 4..7 {
            let loss = train_step_with_warmup(&mut policy, i, &device);
            assert!(loss.is_some(), "native step {} should train", i);
        }
        assert_eq!(
            policy.step_count(),
            7,
            "step_count must be 7 after 7 native steps (phantom-catcher)"
        );
    }
}
