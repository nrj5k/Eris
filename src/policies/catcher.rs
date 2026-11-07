//! Catcher policy - DDPG Actor-Critic for continuous cache control
//!
//! Implements Deep Deterministic Policy Gradient (DDPG) with:
//! - Actor network: State → Continuous action (cache importance score in [-1, 1])
//! - Critic network: (State, Action) → Q-value
//! - Experience replay with target networks
//! - Soft target updates (τ parameter)

use super::policy::*;
use crate::training::checkpoint::{CheckpointMetadata, CheckpointMetadataExt, Checkpointable};
use crate::training::gpu_trainable::GpuTrainable;
use crate::training::HybridRingBuffer;
use burn::config::Config;
use burn::module::{AutodiffModule, Module, Param, ParamId};
use burn::nn::{Linear, LinearConfig, Relu, Tanh};
use burn::optim::adaptor::OptimizerAdaptor;
use burn::optim::{Adam, AdamConfig, GradientsParams, Optimizer};
use burn::tensor::backend::AutodiffBackend;
use burn::tensor::backend::Backend;
use burn::tensor::{Distribution, Tensor, TensorData};
use burnme_rly::buffer::TensorTransitionBatch;
use std::error::Error;
use std::path::Path;

// ============================================================================
// Actor Network
// ============================================================================

/// Actor network: determines which data to cache
///
/// Maps state (128 address history) to continuous action (cache importance score)
/// Output is bounded to [-1, 1] using tanh activation
#[derive(Module, Debug)]
pub struct Actor<B: Backend> {
    layer_1: Linear<B>,
    layer_2: Linear<B>,
    layer_3: Linear<B>,
    activation: Relu,
    output_activation: Tanh,
}

#[derive(Config, Debug)]
pub struct ActorConfig {
    /// Input dimension (address history size)
    #[config(default = 128)]
    pub state_dim: usize,
    /// Hidden layer 1 dimension
    #[config(default = 256)]
    pub hidden_dim_1: usize,
    /// Hidden layer 2 dimension
    #[config(default = 128)]
    pub hidden_dim_2: usize,
    /// Output dimension (always 1 for continuous action)
    #[config(default = 1)]
    pub action_dim: usize,
    #[config(default = true)]
    pub bias: bool,
}

impl ActorConfig {
    pub fn init<B: Backend>(&self, device: &B::Device) -> Actor<B> {
        Actor {
            layer_1: LinearConfig::new(self.state_dim, self.hidden_dim_1)
                .with_bias(self.bias)
                .init(device),
            layer_2: LinearConfig::new(self.hidden_dim_1, self.hidden_dim_2)
                .with_bias(self.bias)
                .init(device),
            layer_3: LinearConfig::new(self.hidden_dim_2, self.action_dim)
                .with_bias(self.bias)
                .init(device),
            activation: Relu::new(),
            output_activation: Tanh::new(),
        }
    }
}

impl<B: Backend> Actor<B> {
    /// Forward pass: state → action
    ///
    /// # Arguments
    /// * `state` - Input tensor [batch_size, state_dim]
    ///
    /// # Returns
    /// * Action tensor [batch_size, action_dim] in range [-1, 1]
    pub fn forward(&self, state: Tensor<B, 2>) -> Tensor<B, 2> {
        let x = self.layer_1.forward(state);
        let x = self.activation.forward(x);
        let x = self.layer_2.forward(x);
        let x = self.activation.forward(x);
        let x = self.layer_3.forward(x);
        self.output_activation.forward(x)
    }

    /// Polyak soft update of one Actor toward another.
    ///
    /// θ_target' ← τ·θ_online + (1 - τ)·θ_target
    fn soft_update(&self, online: &Self, tau: f64) -> Self {
        Self {
            layer_1: soft_update_linear(&self.layer_1, &online.layer_1, tau),
            layer_2: soft_update_linear(&self.layer_2, &online.layer_2, tau),
            layer_3: soft_update_linear(&self.layer_3, &online.layer_3, tau),
            activation: Relu::new(),
            output_activation: Tanh::new(),
        }
    }
}

// ============================================================================
// Critic Network
// ============================================================================

/// Critic network: evaluates state-action pairs
///
/// Estimates Q(s, a) = expected return for taking action a in state s
#[derive(Module, Debug)]
pub struct Critic<B: Backend> {
    state_layer: Linear<B>,
    action_layer: Linear<B>,
    hidden: Linear<B>,
    output: Linear<B>,
    activation: Relu,
}

#[derive(Config, Debug)]
pub struct CriticConfig {
    /// State dimension
    #[config(default = 128)]
    pub state_dim: usize,
    /// Action dimension
    #[config(default = 1)]
    pub action_dim: usize,
    /// Hidden layer dimension
    #[config(default = 128)]
    pub hidden_dim: usize,
    #[config(default = true)]
    pub bias: bool,
}

impl CriticConfig {
    pub fn init<B: Backend>(&self, device: &B::Device) -> Critic<B> {
        // State and action are processed separately then concatenated
        // Combined: state_features (128) + action_features (128) = 256
        Critic {
            state_layer: LinearConfig::new(self.state_dim, self.hidden_dim)
                .with_bias(self.bias)
                .init(device),
            action_layer: LinearConfig::new(self.action_dim, self.hidden_dim)
                .with_bias(self.bias)
                .init(device),
            hidden: LinearConfig::new(self.hidden_dim * 2, self.hidden_dim)
                .with_bias(self.bias)
                .init(device),
            output: LinearConfig::new(self.hidden_dim, 1)
                .with_bias(self.bias)
                .init(device),
            activation: Relu::new(),
        }
    }
}

impl<B: Backend> Critic<B> {
    /// Forward pass: (state, action) → Q-value
    ///
    /// # Arguments
    /// * `state` - State tensor [batch_size, state_dim]
    /// * `action` - Action tensor [batch_size, action_dim]
    ///
    /// # Returns
    /// * Q-value tensor [batch_size, 1]
    pub fn forward(&self, state: Tensor<B, 2>, action: Tensor<B, 2>) -> Tensor<B, 2> {
        // Process state and action separately, then combine
        let state_features = self.state_layer.forward(state);
        let action_features = self.action_layer.forward(action);

        // Concatenate along feature dimension
        let combined = Tensor::cat(vec![state_features, action_features], 1);

        let x = self.hidden.forward(combined);
        let x = self.activation.forward(x);
        self.output.forward(x)
    }

    /// Polyak soft update of one Critic toward another.
    ///
    /// θ_target' ← τ·θ_online + (1 - τ)·θ_target
    fn soft_update(&self, online: &Self, tau: f64) -> Self {
        Self {
            state_layer: soft_update_linear(&self.state_layer, &online.state_layer, tau),
            action_layer: soft_update_linear(&self.action_layer, &online.action_layer, tau),
            hidden: soft_update_linear(&self.hidden, &online.hidden, tau),
            output: soft_update_linear(&self.output, &online.output, tau),
            activation: Relu::new(),
        }
    }
}

// ============================================================================
// CatcherPolicy
// ============================================================================

/// DDPG-based cache eviction policy
///
/// Uses actor-critic architecture with:
/// - Deterministic policy (Actor) for continuous actions
/// - Q-learning (Critic) for value estimation
/// - Experience replay for stability
/// - Soft target network updates
pub struct CatcherPolicy<B: AutodiffBackend> {
    // Networks
    actor: Actor<B>,
    critic: Critic<B>,
    target_actor: Actor<B>,
    target_critic: Critic<B>,

    // Persistent Adam optimizers (stateful, one per network)
    actor_optimizer: OptimizerAdaptor<Adam, Actor<B>, B>,
    critic_optimizer: OptimizerAdaptor<Adam, Critic<B>, B>,

    // Hyperparameters
    /// Discount factor for future rewards
    gamma: f32,
    /// Soft update coefficient for target networks (τ)
    pub tau: f32,
    /// Batch size for training
    batch_size: usize,
    /// Learning rate for actor
    actor_lr: f64,
    /// Learning rate for critic
    critic_lr: f64,

    // Exploration
    /// Standard deviation for exploration noise
    noise_std: f64,

    // GPU Replay Buffer (NEW - replaces Vec<Transition>)
    /// GPU-native replay buffer for zero-copy training
    gpu_buffer: HybridRingBuffer<B>,

    // Warmup configuration (NEW)
    /// Warmup batch size (smaller batch during warmup phase)
    warmup_batch_size: usize,
    /// Whether warmup phase is complete
    warmup_complete: bool,

    // State
    device: B::Device,
    /// State dimension (address history size)
    state_dim: usize,
    /// Action dimension (always 1 for continuous)
    action_dim: usize,
    /// Step counter for delayed updates
    step_count: usize,
    /// Target network update frequency
    target_update_freq: usize,
}

impl<B: AutodiffBackend> CatcherPolicy<B> {
    /// Get mutable reference to the actor optimizer (for tests / checkpointing).
    #[cfg(test)]
    pub fn actor_optimizer(&mut self) -> &mut OptimizerAdaptor<Adam, Actor<B>, B> {
        &mut self.actor_optimizer
    }

    /// Get mutable reference to the critic optimizer (for tests / checkpointing).
    #[cfg(test)]
    pub fn critic_optimizer(&mut self) -> &mut OptimizerAdaptor<Adam, Critic<B>, B> {
        &mut self.critic_optimizer
    }

    /// Save checkpoint using the burnme-rly convention:
    /// `path/actor.mpk`, `path/critic.mpk`, `path/target_actor.mpk`,
    /// `path/target_critic.mpk`, and `path/metadata.json`.
    pub fn save_checkpoint(&self, path: &str) -> Result<(), Box<dyn Error>> {
        use burn::record::{FullPrecisionSettings, NamedMpkFileRecorder};

        let checkpoint_dir = std::path::Path::new(path);
        std::fs::create_dir_all(checkpoint_dir)?;

        let recorder = NamedMpkFileRecorder::<FullPrecisionSettings>::new();

        // Save online networks
        self.actor
            .clone()
            .save_file(&checkpoint_dir.join("actor.mpk"), &recorder)?;
        self.critic
            .clone()
            .save_file(&checkpoint_dir.join("critic.mpk"), &recorder)?;

        // Save target networks
        self.target_actor
            .clone()
            .save_file(&checkpoint_dir.join("target_actor.mpk"), &recorder)?;
        self.target_critic
            .clone()
            .save_file(&checkpoint_dir.join("target_critic.mpk"), &recorder)?;

        // Save metadata with hyperparameters and scalar training state.
        // Optimizer internal state is NOT serialized; on load the persistent
        // Adam optimizers are re-initialized (matching MetisV2 behavior).
        let mut metadata = CheckpointMetadata::new_with_dims(
            "CatcherPolicy".to_string(),
            self.step_count,
            self.state_dim,
            self.action_dim,
            self.state_dim,
        )
        .with_training_state(self.step_count, 0, self.noise_std as f32, 0.0);
        metadata.model_config = Some(serde_json::json!({ "tau": self.tau }));
        let meta_path = checkpoint_dir.join("metadata.json");
        std::fs::write(&meta_path, serde_json::to_string_pretty(&metadata)?)?;

        Ok(())
    }

    /// Load checkpoint written by [`CatcherPolicy::save_checkpoint`].
    pub fn load_checkpoint(&mut self, path: &str) -> Result<(), Box<dyn Error>> {
        use burn::record::{FullPrecisionSettings, NamedMpkFileRecorder};

        let checkpoint_dir = std::path::Path::new(path);
        let recorder = NamedMpkFileRecorder::<FullPrecisionSettings>::new();

        // Load online networks
        self.actor = self.actor.clone().load_file(
            &checkpoint_dir.join("actor.mpk"),
            &recorder,
            &self.device,
        )?;
        self.critic = self.critic.clone().load_file(
            &checkpoint_dir.join("critic.mpk"),
            &recorder,
            &self.device,
        )?;

        // Load target networks
        self.target_actor = self.target_actor.clone().load_file(
            &checkpoint_dir.join("target_actor.mpk"),
            &recorder,
            &self.device,
        )?;
        self.target_critic = self.target_critic.clone().load_file(
            &checkpoint_dir.join("target_critic.mpk"),
            &recorder,
            &self.device,
        )?;

        // Restore scalar training state if metadata exists.
        // Optimizer internal state is reset; a training step will rebuild
        // first/second moment estimates from scratch.
        log::warn!(
            "CatcherPolicy load_checkpoint: optimizer state is not serialized; persistent Adam optimizers will be re-initialized and first/second moment estimates will rebuild from scratch on the next training step."
        );
        let meta_path = checkpoint_dir.join("metadata.json");
        if meta_path.exists() {
            let metadata: CheckpointMetadata =
                serde_json::from_str(&std::fs::read_to_string(&meta_path)?)?;
            self.step_count = metadata.step_count;
            self.noise_std = metadata.epsilon as f64;
            if let Some(config) = metadata.model_config {
                if let Some(tau) = config.get("tau").and_then(|v| v.as_f64()) {
                    self.tau = tau as f32;
                }
            }
        }

        Ok(())
    }

    /// Create new Catcher DDPG policy
    pub fn new(device: B::Device, state_dim: usize) -> Self {
        let actor_config = ActorConfig::new().with_state_dim(state_dim);
        let critic_config = CriticConfig::new().with_state_dim(state_dim);

        // DDPG init (Lillicrap et al., Alg. 1): targets start as clones of
        // the online networks — NOT independent random inits (review
        // WP-2.1/R3). Burn 0.21 initializes params lazily, so the networks
        // are materialized with zeros-input forwards BEFORE cloning — a
        // clone of un-materialized params would materialize independently
        // and silently reintroduce target != online.
        let actor = actor_config.init(&device);
        let critic = critic_config.init(&device);
        let warm_state = Tensor::<B, 2>::zeros([1, state_dim], &device);
        let warm_action = actor.forward(warm_state.clone());
        let _ = critic.forward(warm_state, warm_action);
        let target_actor = actor.clone();
        let target_critic = critic.clone();

        // Catcher-specific defaults: batch sizes for training
        let batch_size = 64;
        let warmup_batch_size = batch_size; // Catcher uses same size for warmup and full training

        // Persistent Adam optimizers with canonical DDPG betas (Lillicrap 2016)
        let actor_optimizer = AdamConfig::new().with_beta_1(0.9).with_beta_2(0.999).init();
        let critic_optimizer = AdamConfig::new().with_beta_1(0.9).with_beta_2(0.999).init();

        Self {
            actor,
            critic,
            target_actor,
            target_critic,
            actor_optimizer,
            critic_optimizer,
            gamma: 0.99,
            tau: 0.005,
            batch_size,
            actor_lr: 1e-4,
            critic_lr: 1e-3,
            noise_std: 0.1,
            gpu_buffer: HybridRingBuffer::new(100_000, state_dim),
            warmup_batch_size,
            warmup_complete: false,
            device,
            state_dim,
            action_dim: 1,
            step_count: 0,
            target_update_freq: 100,
        }
    }

    /// Create new Catcher DDPG policy with custom configuration
    pub fn with_config(
        device: B::Device,
        buffer_capacity: usize,
        state_dim: usize,
        action_dim: usize,
        target_update_freq: usize,
        batch_size: usize,
        warmup_batch_size: usize,
    ) -> Self {
        let actor_config = ActorConfig::new().with_state_dim(state_dim);
        let critic_config = CriticConfig::new().with_state_dim(state_dim);

        // DDPG init (Lillicrap et al., Alg. 1): targets start as clones of
        // the online networks — NOT independent random inits (review
        // WP-2.1/R3). Burn 0.21 initializes params lazily, so the networks
        // are materialized with zeros-input forwards BEFORE cloning — a
        // clone of un-materialized params would materialize independently
        // and silently reintroduce target != online.
        let actor = actor_config.init(&device);
        let critic = critic_config.init(&device);
        let warm_state = Tensor::<B, 2>::zeros([1, state_dim], &device);
        let warm_action = actor.forward(warm_state.clone());
        let _ = critic.forward(warm_state, warm_action);
        let target_actor = actor.clone();
        let target_critic = critic.clone();

        // Persistent Adam optimizers with canonical DDPG betas (Lillicrap 2016)
        let actor_optimizer = AdamConfig::new().with_beta_1(0.9).with_beta_2(0.999).init();
        let critic_optimizer = AdamConfig::new().with_beta_1(0.9).with_beta_2(0.999).init();

        Self {
            actor,
            critic,
            target_actor,
            target_critic,
            actor_optimizer,
            critic_optimizer,
            gamma: 0.99,
            tau: 0.005,
            batch_size,
            actor_lr: 1e-4,
            critic_lr: 1e-3,
            noise_std: 0.1,
            gpu_buffer: HybridRingBuffer::new(buffer_capacity, state_dim),
            warmup_batch_size,
            warmup_complete: false,
            device,
            state_dim,
            action_dim,
            step_count: 0,
            target_update_freq,
        }
    }

    /// Get state dimension
    pub fn state_dim(&self) -> usize {
        self.state_dim
    }

    /// Get action dimension
    pub fn action_dim(&self) -> usize {
        self.action_dim
    }

    /// Select action with optional exploration noise
    ///
    /// # Arguments
    /// * `state` - Current environment state
    /// * `add_noise` - Whether to add exploration noise
    ///
    /// # Returns
    /// * Continuous action in range [-1, 1]
    pub fn select_action_with_noise(&self, state: &State, add_noise: bool) -> Action {
        let state_tensor = state_to_tensor::<B>(state, &self.device);

        // Actor forward pass (deterministic)
        let action = self.actor.forward(state_tensor);

        let action = if add_noise {
            // Add Gaussian exploration noise
            let noise = Tensor::random(
                [1, self.action_dim],
                Distribution::Normal(0.0, self.noise_std),
                &self.device,
            );
            let noisy = action + noise;
            // Clamp to [-1, 1]
            noisy.clamp(-1.0, 1.0)
        } else {
            action
        };

        // Extract scalar value
        let action_data = action.into_data().convert::<f32>();
        let action_val = action_data.as_slice().unwrap()[0];
        Action::Continuous(vec![action_val])
    }

    /// DDPG training step
    ///
    /// # Arguments
    /// * `states` - Batch of states [batch_size, state_dim]
    /// * `actions` - Batch of actions [batch_size, action_dim]
    /// * `rewards` - Batch of rewards [batch_size]
    /// * `next_states` - Batch of next states [batch_size, state_dim]
    /// * `dones` - Batch of done flags [batch_size]
    ///
    /// # Returns
    /// * (critic_loss, actor_loss) tuple
    pub fn train_ddpg(
        &mut self,
        states: Tensor<B, 2>,
        actions: Tensor<B, 2>,
        rewards: Tensor<B, 1>,
        next_states: Tensor<B, 2>,
        dones: Tensor<B, 1>,
    ) -> (f32, f32) {
        // Update critic
        let critic_loss = self.update_critic(
            states.clone(),
            actions.clone(),
            rewards,
            next_states.clone(),
            dones,
        );

        // Update actor (every other step for stability)
        let actor_loss = if self.step_count.is_multiple_of(2) {
            self.update_actor(states)
        } else {
            0.0
        };

        // Soft update target networks
        self.soft_update_targets();

        self.step_count += 1;

        (critic_loss, actor_loss)
    }

    /// Update critic network
    ///
    /// Minimizes TD error: (Q(s,a) - y)^2
    /// where y = r + γ * Q'(s', π'(s'))
    fn update_critic(
        &mut self,
        states: Tensor<B, 2>,
        actions: Tensor<B, 2>,
        rewards: Tensor<B, 1>,
        next_states: Tensor<B, 2>,
        dones: Tensor<B, 1>,
    ) -> f32 {
        // Compute target Q: y = r + γ * Q'(s', π'(s'))
        let next_actions = self.target_actor.forward(next_states.clone());
        let target_q = self.target_critic.forward(next_states, next_actions);
        let target_q_1d: Tensor<B, 1> = target_q.squeeze();

        // y = r + (1 - done) * gamma * Q'(s', a')
        let ones = Tensor::<B, 1>::ones([rewards.shape()[0]], &self.device);
        let not_dones = ones - dones;
        let target = rewards
            + not_dones * target_q_1d * Tensor::from_floats([self.gamma as f64], &self.device);

        // Current Q
        let current_q: Tensor<B, 1> = self.critic.forward(states, actions).squeeze();

        // Critic loss: MSE
        let loss = (current_q.clone() - target.detach())
            .powf_scalar(2.0)
            .mean();

        // Get loss value before backward
        let loss_val = loss
            .clone()
            .into_data()
            .convert::<f32>()
            .as_slice()
            .unwrap()[0];

        // Backprop
        let grads = loss.backward();
        let grads_params = GradientsParams::from_grads(grads, &self.critic);
        self.critic = self
            .critic_optimizer
            .step(self.critic_lr, self.critic.clone(), grads_params);

        loss_val
    }

    /// Update actor network
    ///
    /// Maximizes expected Q-value: -Q(s, π(s))
    fn update_actor(&mut self, states: Tensor<B, 2>) -> f32 {
        // Actor loss: -mean(Q(s, actor(s)))
        let actions = self.actor.forward(states.clone());
        let q_values = self.critic.forward(states, actions);
        let loss = -q_values.mean();

        // Get loss value before backward
        let loss_val = loss
            .clone()
            .into_data()
            .convert::<f32>()
            .as_slice()
            .unwrap()[0];

        // Backprop
        let grads = loss.backward();
        let grads_params = GradientsParams::from_grads(grads, &self.actor);
        self.actor = self
            .actor_optimizer
            .step(self.actor_lr, self.actor.clone(), grads_params);

        loss_val
    }

    /// Soft update target networks (Polyak averaging)
    ///
    /// θ' ← τθ + (1 - τ)θ' every train step (Lillicrap et al. 2016, Alg. 1).
    /// Uses the inner (non-autodiff) backend so no graph refs are retained.
    fn soft_update_targets(&mut self) {
        let tau = self.tau as f64;
        let online_actor = self.actor.valid();
        let target_actor = self.target_actor.valid();
        self.target_actor =
            AutodiffModule::<B>::from_inner(target_actor.soft_update(&online_actor, tau));
        let online_critic = self.critic.valid();
        let target_critic = self.target_critic.valid();
        self.target_critic =
            AutodiffModule::<B>::from_inner(target_critic.soft_update(&online_critic, tau));
    }
}

// ============================================================================
// CachePolicy Implementation
// ============================================================================

impl<B: AutodiffBackend> CachePolicy for CatcherPolicy<B> {
    fn select_action(&self, state: &State) -> Action {
        // During training, add exploration noise
        self.select_action_with_noise(state, true)
    }

    fn update(&mut self, _transition: &Transition) -> f32 {
        // DDPG uses batch updates via train_step
        // This method is for single-step online updates
        // Return 0.0 and handle updates in train_step
        0.0
    }

    fn save(&self, path: &Path) -> Result<(), Box<dyn Error>> {
        // Delegate to the burnme-rly-style save_checkpoint implementation
        // (saves actor/critic/target_*.mpk + metadata.json under `path`).
        CatcherPolicy::save_checkpoint(self, path.to_str().unwrap_or(""))
    }

    fn load(&mut self, path: &Path) -> Result<(), Box<dyn Error>> {
        // Delegate to the burnme-rly-style load_checkpoint implementation.
        CatcherPolicy::load_checkpoint(self, path.to_str().unwrap_or(""))
    }

    fn policy_type(&self) -> PolicyType {
        PolicyType::Catcher
    }

    fn action_dim(&self) -> usize {
        self.action_dim
    }
}

// ============================================================================
// ReplayPolicy Implementation
// ============================================================================

impl<B: AutodiffBackend> ReplayPolicy for CatcherPolicy<B> {
    fn train_step(&mut self, batch: &[Transition]) -> f32 {
        if batch.is_empty() {
            return 0.0;
        }

        // Convert batch to tensors
        let (states, actions, rewards, next_states, dones) =
            batch_to_tensors::<B>(batch, &self.device);

        let (critic_loss, actor_loss) =
            self.train_ddpg(states, actions, rewards, next_states, dones);

        critic_loss + actor_loss
    }

    fn batch_size(&self) -> usize {
        self.batch_size
    }

    fn update_target(&mut self) {
        // Catcher uses Polyak soft updates every train step inside train_step_gpu;
        // the periodic target_update_freq gate is kept harmlessly as a no-op.
    }
}

// ============================================================================
// GpuTrainable Implementation
// ============================================================================

impl<B: AutodiffBackend> GpuTrainable<B> for CatcherPolicy<B> {
    fn gpu_buffer_mut(&mut self) -> &mut HybridRingBuffer<B> {
        &mut self.gpu_buffer
    }

    fn gpu_buffer(&self) -> &HybridRingBuffer<B> {
        &self.gpu_buffer
    }

    fn full_batch_size(&self) -> usize {
        self.batch_size
    }

    fn warmup_batch_size(&self) -> usize {
        self.warmup_batch_size
    }

    fn is_warmup_complete(&self) -> bool {
        self.warmup_complete
    }

    fn set_warmup_complete(&mut self, complete: bool) {
        self.warmup_complete = complete;
    }

    fn target_update_freq(&self) -> usize {
        self.target_update_freq
    }

    fn step_count(&self) -> usize {
        self.step_count
    }

    fn epsilon(&self) -> f32 {
        // Catcher uses deterministic policy with Gaussian noise
        // Return noise_std as a proxy for exploration
        self.noise_std as f32
    }

    fn update_epsilon(&mut self) {
        // Decay exploration noise (similar to epsilon decay in DQN)
        // Decay towards minimum noise of 0.01
        self.noise_std = (self.noise_std * 0.995).max(0.01);
    }

    fn train_step_gpu(&mut self, batch: &TensorTransitionBatch<B>) -> f32 {
        // Catcher-specific GPU training logic (DDPG)

        // Forward pass through actor and critic
        let features = batch.states.clone();

        // Convert actions from Int to Float for critic (actions are continuous in [-1, 1])
        // For Catcher, actions are stored as discrete tier indices (0-9)
        // We need to convert them back to continuous values in [-1, 1] for DDPG training
        // Map [0, 9] -> [-1, 1]: continuous = (index / 9.0) * 2.0 - 1.0
        // Batch actions are now rank-2 [batch_size, 1] with i32 type
        let actions_2d: Tensor<B, 2> = batch
            .actions
            .clone()
            .float()
            .div_scalar(9.0)
            .mul_scalar(2.0)
            .sub_scalar(1.0);

        let _q_values = self.critic.forward(features.clone(), actions_2d.clone());

        // Compute target Q-values
        let next_features = batch.next_states.clone();
        let next_actions = self.target_actor.forward(next_features.clone());
        let next_q_values = self.target_critic.forward(next_features, next_actions);
        let max_next_q: Tensor<B, 1> = next_q_values.squeeze();

        // TD target: y = r + (1 - done) * gamma * Q'(s', a')
        // Batch dones is rank-2 [batch_size, 1], squeeze to rank-1
        let dones_1d: Tensor<B, 1> = batch.dones.clone().squeeze();
        let not_done = dones_1d.clone().neg().add_scalar(1.0f32);
        let gamma_tensor = Tensor::from_data(
            TensorData::new(vec![self.gamma], [1]).convert::<f32>(),
            &self.device,
        );
        // Batch rewards is rank-2 [batch_size, 1], squeeze to rank-1
        let rewards_1d: Tensor<B, 1> = batch.rewards.clone().squeeze();
        let target_q = rewards_1d
            .add(max_next_q.mul(not_done).mul(gamma_tensor))
            .detach();

        // Current Q-values for actions taken
        let current_q: Tensor<B, 1> = self.critic.forward(features, actions_2d).squeeze();

        // Compute critic loss (MSE)
        let critic_loss = current_q.sub(target_q).powf_scalar(2.0).mean();

        // Get critic loss value before backward
        let critic_loss_val: f32 = critic_loss
            .clone()
            .into_data()
            .convert::<f32>()
            .as_slice::<f32>()
            .unwrap()[0];

        // Backward pass and optimize critic
        let grads = critic_loss.backward();
        let grads_params = GradientsParams::from_grads(grads, &self.critic);
        self.critic = self
            .critic_optimizer
            .step(self.critic_lr, self.critic.clone(), grads_params);

        // Update actor (every other step for stability)
        let actor_loss = if self.step_count.is_multiple_of(2) {
            // Actor loss: -mean(Q(s, actor(s)))
            let actor_actions = self.actor.forward(batch.states.clone());
            let actor_q_values = self.critic.forward(batch.states.clone(), actor_actions);
            let actor_loss = -actor_q_values.mean();

            let actor_loss_val: f32 = actor_loss
                .clone()
                .into_data()
                .convert::<f32>()
                .as_slice::<f32>()
                .unwrap()[0];

            // Backward pass and optimize actor
            let grads = actor_loss.backward();
            let grads_params = GradientsParams::from_grads(grads, &self.actor);
            self.actor = self
                .actor_optimizer
                .step(self.actor_lr, self.actor.clone(), grads_params);

            actor_loss_val
        } else {
            0.0f32
        };

        // Soft update target networks
        self.soft_update_targets();

        // Loss reported to the coordinator = critic MSE only (comparable with
        // DQN/Metis losses, always >= 0). The actor loss is -mean(Q) and is
        // negative once the critic learns positive values — not a loss metric.
        log::debug!("catcher actor_loss: {:.6}", actor_loss);
        critic_loss_val
    }

    fn maybe_update_target(&mut self, _step_count: usize) {
        // Catcher uses Polyak soft updates every train step inside train_step_gpu;
        // the periodic target_update_freq gate is kept harmlessly as a no-op.
    }

    fn train_step_gpu_native_with_prefetch(
        &mut self,
        steps_since_last_train: usize,
        device: &B::Device,
        warmup_batch_size: usize,
        full_batch_size: usize,
        prebuilt_batch: Option<TensorTransitionBatch<B>>,
    ) -> Option<f32> {
        // Check training frequency using lib's canonical should_train
        let should_train = crate::training::should_train(
            self.is_warmup_complete(),
            steps_since_last_train,
            4, // train_frequency
        );

        if !should_train {
            return None;
        }

        // Get the batch: either use the prefetched one or sample internally
        let effective_batch_size = if self.is_warmup_complete() {
            full_batch_size
        } else {
            let effective = warmup_batch_size.min(full_batch_size);
            let buffer_len: usize = self.gpu_buffer().len();
            if buffer_len >= full_batch_size {
                self.set_warmup_complete(true);
            }
            effective
        };

        let batch = match prebuilt_batch {
            Some(batch) => batch,
            None => {
                match self
                    .gpu_buffer_mut()
                    .sample_batch(effective_batch_size, device)
                {
                    Some(batch) => batch,
                    None => {
                        log::trace!("[STAGE:DIAG] train_step_gpu_native_with_prefetch: Not enough samples (have {}, need {}), skipping",
                            self.gpu_buffer().len(), effective_batch_size);
                        return None;
                    }
                }
            }
        };

        // Train on the batch (same path as train_step_gpu)
        let loss = self.train_step_gpu(&batch);
        crate::training::GpuTrainable::increment_step_count(self);
        self.maybe_update_target(self.step_count());
        self.update_epsilon();
        Some(loss)
    }

    fn increment_step_count(&mut self) {
        self.step_count += 1;
    }
}

// ============================================================================
// burnme_rly::traits::GpuTrainable Implementation
// ============================================================================

impl<B: AutodiffBackend> burnme_rly::traits::GpuTrainable<B, HybridRingBuffer<B>>
    for CatcherPolicy<B>
{
    fn buffer_mut(&mut self) -> &mut HybridRingBuffer<B> {
        &mut self.gpu_buffer
    }

    fn buffer(&self) -> &HybridRingBuffer<B> {
        &self.gpu_buffer
    }

    fn train_step_gpu_native(
        &mut self,
        _steps_since_last_train: usize,
        device: &B::Device,
    ) -> Option<f32> {
        // Determine effective batch size based on warmup state
        let effective_batch_size = if self.warmup_complete {
            self.batch_size // full batch size
        } else {
            // During warmup, use smaller batch size
            let effective = self.warmup_batch_size.min(self.batch_size);
            // Check if we should complete warmup
            let buffer_len = self.gpu_buffer.len();
            if buffer_len >= self.batch_size {
                self.warmup_complete = true;
                println!(
                    "[WARMUP] Complete! Buffer has {} samples, switching to full batch size {}",
                    buffer_len, self.batch_size
                );
            }
            effective
        };

        // Sample from buffer using effective batch size
        let batch = self.gpu_buffer.sample_batch(effective_batch_size, device)?;

        // Train on batch
        let loss = burnme_rly::traits::GpuTrainable::train_step_gpu(self, &batch);
        burnme_rly::traits::GpuTrainable::increment_step_count(self);
        Some(loss)
    }

    fn train_step_gpu(&mut self, batch: &TensorTransitionBatch<B>) -> f32 {
        // Catcher-specific GPU training logic (DDPG)

        // Forward pass through actor and critic
        let features = batch.states.clone();

        // Convert actions from Int to Float for critic (actions are continuous in [-1, 1])
        // For Catcher, actions are stored as discrete tier indices (0-9)
        // We need to convert them back to continuous values in [-1, 1] for DDPG training
        // Map [0, 9] -> [-1, 1]: continuous = (index / 9.0) * 2.0 - 1.0
        // Batch actions are now rank-2 [batch_size, 1] with i32 type
        let actions_2d: Tensor<B, 2> = batch
            .actions
            .clone()
            .float()
            .div_scalar(9.0)
            .mul_scalar(2.0)
            .sub_scalar(1.0);

        let _q_values = self.critic.forward(features.clone(), actions_2d.clone());

        // Compute target Q-values
        let next_features = batch.next_states.clone();
        let next_actions = self.target_actor.forward(next_features.clone());
        let next_q_values = self.target_critic.forward(next_features, next_actions);
        let max_next_q: Tensor<B, 1> = next_q_values.squeeze();

        // TD target: y = r + (1 - done) * gamma * Q'(s', a')
        // Batch dones is rank-2 [batch_size, 1], squeeze to rank-1
        let dones_1d: Tensor<B, 1> = batch.dones.clone().squeeze();
        let not_done = dones_1d.clone().neg().add_scalar(1.0f32);
        let gamma_tensor = Tensor::from_data(
            TensorData::new(vec![self.gamma], [1]).convert::<f32>(),
            &self.device,
        );
        // Batch rewards is rank-2 [batch_size, 1], squeeze to rank-1
        let rewards_1d: Tensor<B, 1> = batch.rewards.clone().squeeze();
        let target_q = rewards_1d
            .add(max_next_q.mul(not_done).mul(gamma_tensor))
            .detach();

        // Current Q-values for actions taken
        let current_q: Tensor<B, 1> = self.critic.forward(features, actions_2d).squeeze();

        // Compute critic loss (MSE)
        let critic_loss = current_q.sub(target_q).powf_scalar(2.0).mean();

        // Get critic loss value before backward
        let critic_loss_val: f32 = critic_loss
            .clone()
            .into_data()
            .convert::<f32>()
            .as_slice::<f32>()
            .unwrap()[0];

        // Backward pass and optimize critic
        let grads = critic_loss.backward();
        let grads_params = GradientsParams::from_grads(grads, &self.critic);
        self.critic = self
            .critic_optimizer
            .step(self.critic_lr, self.critic.clone(), grads_params);

        // Update actor (every other step for stability)
        let actor_loss = if self.step_count.is_multiple_of(2) {
            // Actor loss: -mean(Q(s, actor(s)))
            let actor_actions = self.actor.forward(batch.states.clone());
            let actor_q_values = self.critic.forward(batch.states.clone(), actor_actions);
            let actor_loss = -actor_q_values.mean();

            let actor_loss_val: f32 = actor_loss
                .clone()
                .into_data()
                .convert::<f32>()
                .as_slice::<f32>()
                .unwrap()[0];

            // Backward pass and optimize actor
            let grads = actor_loss.backward();
            let grads_params = GradientsParams::from_grads(grads, &self.actor);
            self.actor = self
                .actor_optimizer
                .step(self.actor_lr, self.actor.clone(), grads_params);

            actor_loss_val
        } else {
            0.0f32
        };

        // Soft update target networks
        self.soft_update_targets();

        // Loss reported to the coordinator = critic MSE only (comparable with
        // DQN/Metis losses, always >= 0). The actor loss is -mean(Q) and is
        // negative once the critic learns positive values — not a loss metric.
        log::debug!("catcher actor_loss: {:.6}", actor_loss);
        critic_loss_val
    }

    fn device(&self) -> &B::Device {
        &self.device
    }

    fn state_dim(&self) -> usize {
        self.state_dim
    }

    fn buffer_len(&self) -> usize {
        self.gpu_buffer.len()
    }

    fn warmup_batch_size(&self) -> usize {
        self.warmup_batch_size
    }

    fn is_warmup_complete(&self) -> bool {
        self.warmup_complete
    }

    fn set_warmup_complete(&mut self, complete: bool) {
        self.warmup_complete = complete;
    }

    fn epsilon(&self) -> f32 {
        // Catcher uses deterministic policy with Gaussian noise
        // Return noise_std as a proxy for exploration
        self.noise_std as f32
    }

    fn step_count(&self) -> usize {
        self.step_count
    }

    fn batch_size(&self) -> usize {
        self.batch_size
    }

    fn target_update_freq(&self) -> usize {
        self.target_update_freq
    }

    fn learning_rate(&self) -> f32 {
        // Catcher has actor_lr and critic_lr, return actor_lr as primary
        self.actor_lr as f32
    }

    fn gamma(&self) -> f32 {
        self.gamma
    }

    fn decay_exploration(&mut self) {
        // Decay exploration noise (similar to epsilon decay in DQN)
        // Decay towards minimum noise of 0.01
        self.noise_std = (self.noise_std * 0.995).max(0.01);
    }

    fn update_target_network(&mut self) {
        // Catcher uses Polyak soft updates every train step inside train_step_gpu;
        // the coordinator's periodic target_update_freq gate is kept harmlessly
        // as a no-op to avoid double-blending on boundary steps.
    }

    fn increment_step_count(&mut self) {
        self.step_count += 1;
    }

    fn save_checkpoint(&self, path: &str) -> Result<(), Box<dyn Error>> {
        CatcherPolicy::save_checkpoint(self, path)
    }

    fn load_checkpoint(&mut self, path: &str) -> Result<(), Box<dyn Error>> {
        CatcherPolicy::load_checkpoint(self, path)
    }
}

// ============================================================================
// Checkpointable Implementation
// ============================================================================

impl<B: AutodiffBackend> Checkpointable<B> for CatcherPolicy<B> {
    fn checkpoint_name(&self) -> &str {
        "catcher_policy"
    }

    fn checkpoint_metadata(&self) -> CheckpointMetadata {
        CheckpointMetadata::new_with_dims(
            "CatcherPolicy".to_string(),
            self.step_count,
            self.state_dim,
            self.action_dim,
            self.state_dim, // feature_dim = state_dim for catcher
        )
        .with_training_state(self.step_count, 0, self.noise_std as f32, 0.0)
    }

    fn model(&self) -> &impl Module<B> {
        &self.actor
    }
}

// ============================================================================
// BatchedActionSelector Implementation
// ============================================================================

impl<B: AutodiffBackend> burnme_rly::traits::BatchedActionSelector<B> for CatcherPolicy<B> {
    fn select_actions_batched(
        &self,
        observations: &[Vec<f64>],
        device: &B::Device,
        action_dim: usize,
        epsilon: f32,
    ) -> Vec<usize> {
        use burn::tensor::{Distribution, Int, Tensor};

        // Degenerate action space: only index 0 is valid.
        if action_dim <= 1 {
            return vec![0; observations.len()];
        }

        // Use shared utility for tensor conversion - NO MORE DUPLICATION!
        let states_tensor =
            crate::training::batched_action_utils::observations_to_tensor(observations, device);

        // Policy-specific: Actor network forward pass (continuous actions in [-1, 1]).
        let continuous_actions = self.actor.forward(states_tensor);

        // Add exploration noise in continuous space before quantizing.
        let actions_explored = if epsilon > 0.0 {
            let batch_size = observations.len();
            let noise = Tensor::<B, 2>::random(
                [batch_size, 1],
                Distribution::Normal(0.0, epsilon as f64),
                device,
            );
            (continuous_actions + noise).clamp(-1.0, 1.0)
        } else {
            continuous_actions
        };

        // Catcher-specific: quantize continuous [-1, 1] to discrete tier indices [0, action_dim).
        // This uses divisor (action_dim - 1), the exact inverse of train_step_gpu's mapping
        // `(idx / 9.0) * 2.0 - 1.0`.
        let max_index = (action_dim - 1) as f64;
        let indices_f = actions_explored
            .add_scalar(1.0)
            .div_scalar(2.0)
            .mul_scalar(max_index);

        // Round to nearest integer index, then clamp to the valid range.
        // Burn 0.21 does not expose Tensor::round(), so we use the exact
        // `add_scalar(0.5).int()` fallback: mapped values are >= 0, so this is
        // equivalent to round-half-up for non-negative values.
        let actions_int: Tensor<B, 1, Int> = indices_f
            .add_scalar(0.5)
            .clamp(0.0, max_index)
            .int()
            .squeeze();

        // Convert to Vec<usize>
        actions_int
            .into_data()
            .convert::<i64>()
            .as_slice::<i64>()
            .unwrap()
            .iter()
            .map(|&x| x as usize)
            .collect()
    }
}

// ============================================================================
// Helper Functions
// ============================================================================

/// Convert State to tensor
///
/// # Arguments
/// * `state` - Policy state (Raw for address history)
/// * `device` - Compute device
///
/// # Returns
/// * Tensor of shape [1, state_dim]
fn state_to_tensor<B: Backend>(state: &State, device: &B::Device) -> Tensor<B, 2> {
    match state {
        State::Raw(data) => {
            // Pad or truncate to 128 elements
            let mut vec: Vec<f32> = data.iter().map(|&x| x as f32).collect();

            if vec.len() < 128 {
                vec.extend(std::iter::repeat_n(0.0, 128 - vec.len()));
            } else if vec.len() > 128 {
                vec.truncate(128);
            }

            let data = TensorData::new(vec, [1, 128]).convert::<f32>();
            Tensor::from_data(data, device)
        }
        State::Features(feat) => {
            // Use features as state (pad/truncate to 128)
            let mut vec = feat.clone();
            if vec.len() < 128 {
                vec.extend(std::iter::repeat_n(0.0, 128 - vec.len()));
            } else if vec.len() > 128 {
                vec.truncate(128);
            }

            let data = TensorData::new(vec, [1, 128]).convert::<f32>();
            Tensor::from_data(data, device)
        }
        State::Empty => Tensor::zeros([1, 128], device),
    }
}

/// Blend one target parameter toward an online parameter using Polyak averaging.
///
/// θ' ← τ·θ_online + (1 - τ)·θ_target
fn soft_update_param<B2: Backend, const D: usize>(
    target: &Param<Tensor<B2, D>>,
    online: &Param<Tensor<B2, D>>,
    tau: f64,
) -> Param<Tensor<B2, D>> {
    let blended = target.val() * (1.0 - tau) + online.val() * tau;
    Param::initialized(ParamId::new(), blended)
}

/// Blend one target Linear layer toward an online layer using Polyak averaging.
fn soft_update_linear<B2: Backend>(
    target: &Linear<B2>,
    online: &Linear<B2>,
    tau: f64,
) -> Linear<B2> {
    Linear {
        weight: soft_update_param(&target.weight, &online.weight, tau),
        bias: match (&target.bias, &online.bias) {
            (Some(target_bias), Some(online_bias)) => {
                Some(soft_update_param(target_bias, online_bias, tau))
            }
            _ => None,
        },
    }
}

/// Tuple of tensors returned by `batch_to_tensors`.
type TensorBatch<B> = (
    Tensor<B, 2>,
    Tensor<B, 2>,
    Tensor<B, 1>,
    Tensor<B, 2>,
    Tensor<B, 1>,
);

/// Convert batch of transitions to tensors
///
/// # Arguments
/// * `batch` - Slice of transitions
/// * `device` - Compute device
///
/// # Returns
/// * (states, actions, rewards, next_states, dones) tensors
fn batch_to_tensors<B: Backend>(batch: &[Transition], device: &B::Device) -> TensorBatch<B> {
    let batch_size = batch.len();

    // Collect data
    let mut states_flat = Vec::with_capacity(batch_size * 128);
    let mut actions_flat = Vec::with_capacity(batch_size);
    let mut rewards_flat = Vec::with_capacity(batch_size);
    let mut next_states_flat = Vec::with_capacity(batch_size * 128);
    let mut dones_flat = Vec::with_capacity(batch_size);

    for transition in batch {
        // State
        let state_vec = match &transition.state {
            State::Raw(d) => d.iter().map(|&x| x as f32).collect::<Vec<_>>(),
            State::Features(f) => f.clone(),
            State::Empty => vec![0.0; 128],
        };
        for i in 0..128 {
            states_flat.push(if i < state_vec.len() {
                state_vec[i]
            } else {
                0.0
            });
        }

        // Action (continuous, extract scalar)
        let action_val = match &transition.action {
            Action::Continuous(v) => v.first().copied().unwrap_or(0.0),
            Action::Discrete(_) => 0.0, // Should not happen for Catcher
        };
        actions_flat.push(action_val);

        // Reward
        rewards_flat.push(transition.reward);

        // Next state
        let next_state_vec = match &transition.next_state {
            State::Raw(d) => d.iter().map(|&x| x as f32).collect::<Vec<_>>(),
            State::Features(f) => f.clone(),
            State::Empty => vec![0.0; 128],
        };
        for i in 0..128 {
            next_states_flat.push(if i < next_state_vec.len() {
                next_state_vec[i]
            } else {
                0.0
            });
        }

        // Done
        dones_flat.push(if transition.done { 1.0 } else { 0.0 });
    }

    // Create tensors
    let states = Tensor::from_data(
        TensorData::new(states_flat, [batch_size, 128]).convert::<f32>(),
        device,
    );
    let actions = Tensor::from_data(
        TensorData::new(actions_flat, [batch_size, 1]).convert::<f32>(),
        device,
    );
    let rewards = Tensor::from_data(
        TensorData::new(rewards_flat, [batch_size]).convert::<f32>(),
        device,
    );
    let next_states = Tensor::from_data(
        TensorData::new(next_states_flat, [batch_size, 128]).convert::<f32>(),
        device,
    );
    let dones = Tensor::from_data(
        TensorData::new(dones_flat, [batch_size]).convert::<f32>(),
        device,
    );

    (states, actions, rewards, next_states, dones)
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use burnme_rly::traits::BatchedActionSelector;
    use burn::backend::{Autodiff, NdArray};

    // Test backend with autodiff for policy tests
    type TestBackend = Autodiff<NdArray>;

    #[test]
    fn test_actor_forward() {
        let device = Default::default();
        let config = ActorConfig::new();
        let actor: Actor<NdArray> = config.init(&device);

        // Create dummy state [batch=1, state_dim=128]
        let state = Tensor::zeros([1, 128], &device);
        let action = actor.forward(state);

        assert_eq!(action.dims(), [1, 1]);

        // Should be in [-1, 1] due to tanh
        let val: f32 = action
            .into_data()
            .convert::<f32>()
            .as_slice::<f32>()
            .unwrap()[0];
        assert!(val >= -1.0 && val <= 1.0, "Action {} not in [-1, 1]", val);
    }

    #[test]
    fn test_critic_forward() {
        let device = Default::default();
        let config = CriticConfig::new();
        let critic: Critic<NdArray> = config.init(&device);

        // Create dummy inputs
        let state = Tensor::zeros([1, 128], &device);
        let action = Tensor::zeros([1, 1], &device);

        let q_value = critic.forward(state, action);

        assert_eq!(q_value.dims(), [1, 1]);

        // Q-value should be a finite scalar
        let val: f32 = q_value
            .into_data()
            .convert::<f32>()
            .as_slice::<f32>()
            .unwrap()[0];
        assert!(val.is_finite());
    }

    #[test]
    fn test_catcher_policy_creation() {
        let device = Default::default();
        let policy: CatcherPolicy<TestBackend> = CatcherPolicy::new(device, 128);

        assert_eq!(policy.state_dim, 128);
        assert_eq!(policy.action_dim, 1);
        assert_eq!(policy.gamma, 0.99);
        assert_eq!(policy.tau, 0.005);
        assert_eq!(policy.batch_size, 64);
    }

    #[test]
    fn test_action_selection() {
        let device = Default::default();
        let policy: CatcherPolicy<TestBackend> = CatcherPolicy::new(device, 128);

        // Test with Features state
        let state = State::Features(vec![1.0; 128]);
        let action = policy.select_action(&state);

        match action {
            Action::Continuous(v) => {
                assert_eq!(v.len(), 1);
                assert!(
                    v[0] >= -1.0 && v[0] <= 1.0,
                    "Action {} not in [-1, 1]",
                    v[0]
                );
            }
            Action::Discrete(_) => panic!("Expected continuous action"),
        }

        // Test with Raw state (for address history)
        let raw_state = State::Raw(vec![100.0; 128]);
        let action = policy.select_action(&raw_state);

        match action {
            Action::Continuous(v) => {
                assert_eq!(v.len(), 1);
                assert!(
                    v[0] >= -1.0 && v[0] <= 1.0,
                    "Action {} not in [-1, 1]",
                    v[0]
                );
            }
            Action::Discrete(_) => panic!("Expected continuous action"),
        }
    }

    #[test]
    fn test_action_selection_no_noise() {
        let device = Default::default();
        let policy: CatcherPolicy<TestBackend> = CatcherPolicy::new(device, 128);

        let state = State::Features(vec![0.5; 128]);
        let action = policy.select_action_with_noise(&state, false);

        // Deterministic action should be consistent
        let action2 = policy.select_action_with_noise(&state, false);

        assert_eq!(action, action2);
    }

    #[test]
    fn test_state_to_tensor_conversion() {
        let device = Default::default();

        // Test Raw state conversion
        let raw_state = State::Raw(vec![1.0; 100]); // Shorter than 128
        let tensor = state_to_tensor::<NdArray>(&raw_state, &device);
        assert_eq!(tensor.dims(), [1, 128]);

        // Test Features state conversion
        let feat_state = State::Features(vec![0.5; 200]); // Longer than 128
        let tensor = state_to_tensor::<NdArray>(&feat_state, &device);
        assert_eq!(tensor.dims(), [1, 128]);

        // Test Empty state
        let empty_state = State::Empty;
        let tensor = state_to_tensor::<NdArray>(&empty_state, &device);
        assert_eq!(tensor.dims(), [1, 128]);
    }

    #[test]
    fn test_policy_type() {
        let device = Default::default();
        let policy: CatcherPolicy<TestBackend> = CatcherPolicy::new(device, 128);

        assert_eq!(policy.policy_type(), PolicyType::Catcher);
        assert_eq!(policy.action_dim(), 1);
    }

    #[test]
    fn test_soft_update_moves_target() {
        let device = Default::default();
        let mut policy: CatcherPolicy<TestBackend> = CatcherPolicy::new(device, 128);

        // Snapshot a target actor weight before the soft update.
        let target_before: f32 = policy
            .target_actor
            .layer_1
            .weight
            .val()
            .clone()
            .into_data()
            .convert::<f32>()
            .as_slice::<f32>()
            .unwrap()[0];

        // Snapshot the corresponding online weight.
        let online_before: f32 = policy
            .actor
            .layer_1
            .weight
            .val()
            .clone()
            .into_data()
            .convert::<f32>()
            .as_slice::<f32>()
            .unwrap()[0];

        // Sanity (review WP-2.1/R3): targets are initialized as CLONES of
        // the online networks (standard DDPG), so they must start equal.
        // The pre-review version of this assertion encoded the bug it was
        // supposed to catch ("should start with different weights").
        assert!(
            (target_before - online_before).abs() <= f32::EPSILON,
            "target and online must start identical (target := online at init)"
        );

        // Simulate one gradient step on the online actor: bump a weight.
        let old_w = policy.actor.layer_1.weight.val();
        let id = policy.actor.layer_1.weight.id;
        policy.actor.layer_1.weight = burn::module::Param::initialized(id, old_w + 1.0);
        let online_after: f32 = policy
            .actor
            .layer_1
            .weight
            .val()
            .clone()
            .into_data()
            .convert::<f32>()
            .as_slice::<f32>()
            .unwrap()[0];
        assert!(
            (online_after - online_before - 1.0).abs() < 1e-5,
            "online weight must have moved by the simulated step"
        );

        // Perform one Polyak soft update: target' = tau*online + (1-tau)*target.
        let tau = policy.tau;
        policy.soft_update_targets();

        let target_after: f32 = policy
            .target_actor
            .layer_1
            .weight
            .val()
            .clone()
            .into_data()
            .convert::<f32>()
            .as_slice::<f32>()
            .unwrap()[0];

        // Exact Polyak arithmetic: from equal starts the target must move
        // by exactly tau * delta toward the new online weight.
        let moved = (target_after - target_before).abs();
        assert!(
            (moved - tau).abs() < 1e-5,
            "target must move by exactly tau*delta: moved={moved}, tau={tau}"
        );
        assert!(
            (target_after - online_after).abs() < (target_before - online_after).abs(),
            "target must move toward the online weight"
        );
        assert!(
            (target_after - online_after).abs() > f32::EPSILON,
            "one soft update must not close the gap entirely"
        );
    }

    #[test]
    fn test_catcher_save_load_checkpoint_roundtrip() {
        use burn::backend::ndarray::NdArrayDevice;

        let device: NdArrayDevice = Default::default();
        let mut policy: CatcherPolicy<TestBackend> = CatcherPolicy::new(device.clone(), 32);

        // Take one training step so step_count and weights differ from a fresh init.
        let states = Tensor::<TestBackend, 2>::zeros([4, 32], &device);
        let actions = Tensor::<TestBackend, 2>::zeros([4, 1], &device);
        let rewards = Tensor::<TestBackend, 1>::zeros([4], &device);
        let next_states = Tensor::<TestBackend, 2>::zeros([4, 32], &device);
        let dones = Tensor::<TestBackend, 1>::zeros([4], &device);
        policy.train_ddpg(states, actions, rewards, next_states, dones);
        let saved_step_count = policy.step_count;
        assert!(
            saved_step_count > 0,
            "step_count should be > 0 after train_ddpg"
        );

        // Explicitly set non-default scalar state so we can verify round-trip.
        policy.noise_std = 0.42;
        let saved_noise_std = policy.noise_std;
        policy.tau = 0.123;
        let saved_tau = policy.tau;

        let checkpoint_path = std::env::temp_dir().join("catcher_policy_checkpoint_test");
        let _ = std::fs::remove_dir_all(&checkpoint_path);
        policy
            .save_checkpoint(checkpoint_path.to_str().unwrap())
            .expect("CatcherPolicy::save_checkpoint should succeed");

        assert!(checkpoint_path.join("actor.mpk").exists());
        assert!(checkpoint_path.join("critic.mpk").exists());
        assert!(checkpoint_path.join("target_actor.mpk").exists());
        assert!(checkpoint_path.join("target_critic.mpk").exists());
        assert!(checkpoint_path.join("metadata.json").exists());

        let mut fresh_policy: CatcherPolicy<TestBackend> = CatcherPolicy::new(device, 32);
        fresh_policy
            .load_checkpoint(checkpoint_path.to_str().unwrap())
            .expect("CatcherPolicy::load_checkpoint should succeed");

        assert_eq!(
            fresh_policy.step_count, saved_step_count,
            "step_count should be restored"
        );
        assert!(
            (fresh_policy.noise_std - saved_noise_std).abs() < 1e-6,
            "noise_std should be restored: got {} expected {}",
            fresh_policy.noise_std,
            saved_noise_std
        );
        assert!(
            (fresh_policy.tau - saved_tau).abs() < 1e-6,
            "tau should be restored: got {} expected {}",
            fresh_policy.tau,
            saved_tau
        );
    }

    #[test]
    fn test_batched_select_sigma_zero_deterministic() {
        let device: burn::backend::ndarray::NdArrayDevice = Default::default();
        let policy: CatcherPolicy<TestBackend> = CatcherPolicy::new(device.clone(), 128);
        let observations: Vec<Vec<f64>> = vec![vec![0.5; 128]; 8];
        let action_dim = 10usize;

        let a = policy.select_actions_batched(&observations, &device, action_dim, 0.0);
        let b = policy.select_actions_batched(&observations, &device, action_dim, 0.0);
        assert_eq!(a, b, "sigma=0 selection must be deterministic");
        assert_eq!(a.len(), observations.len());

        // Expected: round(((actor_out + 1)/2) * (action_dim-1)), clamped to [0, action_dim-1]
        let states =
            crate::training::batched_action_utils::observations_to_tensor(&observations, &device);
        let raw = policy.actor.forward(states);
        let raw: Vec<f32> = raw
            .into_data()
            .convert::<f32>()
            .as_slice::<f32>()
            .unwrap()
            .to_vec();
        let expected: Vec<usize> = raw
            .iter()
            .map(|&v| {
                let idx = (((v as f64) + 1.0) / 2.0) * ((action_dim - 1) as f64);
                (idx.round() as i64).clamp(0, (action_dim - 1) as i64) as usize
            })
            .collect();
        assert_eq!(
            a, expected,
            "sigma=0 selection must match the canonical round mapping"
        );
    }

    #[test]
    fn test_batched_select_sigma_explores() {
        use std::collections::HashSet;

        let device: burn::backend::ndarray::NdArrayDevice = Default::default();
        let policy: CatcherPolicy<TestBackend> = CatcherPolicy::new(device.clone(), 128);
        let observations: Vec<Vec<f64>> = vec![vec![0.5; 128]; 8];
        let action_dim = 10usize;

        // With epsilon = 2.0, repeated batches must visit more than one quantized bucket.
        let mut distinct_indices: HashSet<usize> = HashSet::new();
        for _ in 0..30 {
            for idx in policy.select_actions_batched(&observations, &device, action_dim, 2.0) {
                distinct_indices.insert(idx);
            }
        }
        assert!(
            distinct_indices.len() > 1,
            "epsilon=2.0 should flip more than one quantized bucket, got {:?}",
            distinct_indices
        );

        // At least one of the 30 noisy batches must differ from the epsilon=0 selection.
        let greedy = policy.select_actions_batched(&observations, &device, action_dim, 0.0);
        let any_differs = (0..30).any(|_| {
            policy.select_actions_batched(&observations, &device, action_dim, 2.0) != greedy
        });
        assert!(
            any_differs,
            "at least one of 30 epsilon=2.0 batches should differ from the greedy selection"
        );
    }

    #[test]
    fn test_batched_select_bounds() {
        let device: burn::backend::ndarray::NdArrayDevice = Default::default();
        let policy: CatcherPolicy<TestBackend> = CatcherPolicy::new(device.clone(), 128);
        let observations: Vec<Vec<f64>> = vec![vec![0.5; 128]; 64];
        let action_dim = 10usize;

        for epsilon in [0.0f32, 0.3f32] {
            let actions =
                policy.select_actions_batched(&observations, &device, action_dim, epsilon);
            assert_eq!(
                actions.len(),
                observations.len(),
                "epsilon={} must return one action per observation",
                epsilon
            );
            assert!(
                actions.iter().all(|&idx| idx < action_dim),
                "epsilon={} produced out-of-bounds indices: {:?}",
                epsilon,
                actions
            );
        }
    }

    #[test]
    fn test_train_step_gpu_actor_path_no_type_panic() {
        // Regression (v2.1 CUDA panic): actor_loss_val inferred f64 after the
        // critic-MSE-only change -> as_slice::<f64> on F32 data -> TypeMismatch
        // panic on the first actor update. Drive train_step_gpu directly with
        // step_count = 0 (0 % 2 == 0 -> actor branch runs) and assert it returns
        // a finite critic MSE.
        use burnme_rly::buffer::Transition;

        let device: burn::backend::ndarray::NdArrayDevice = Default::default();
        let mut policy: CatcherPolicy<TestBackend> = CatcherPolicy::new(device.clone(), 128);

        // Build a small batch of padded/zero transitions with state_dim 128.
        let transitions: Vec<Transition> = (0..4)
            .map(|i| {
                Transition::new(
                    vec![0.0f32; 128],
                    (i % 10) as usize,
                    0.0f32,
                    vec![0.0f32; 128],
                    false,
                )
            })
            .collect();
        let batch = burnme_rly::buffer::TensorTransitionBatch::<TestBackend>::from_transitions(
            &transitions,
            128,
            &device,
        );

        assert_eq!(policy.step_count, 0);

        // First call hits the actor branch (step_count == 0 is a multiple of 2).
        let loss = burnme_rly::traits::GpuTrainable::train_step_gpu(&mut policy, &batch);
        assert!(
            loss.is_finite(),
            "train_step_gpu must return finite critic MSE, got {}",
            loss
        );
        assert!(loss >= 0.0, "critic MSE must be >= 0, got {}", loss);

        // Second call exercises the eris trait site on the non-actor branch.
        let loss2 = crate::training::GpuTrainable::train_step_gpu(&mut policy, &batch);
        assert!(
            loss2.is_finite(),
            "eris train_step_gpu must return finite critic MSE, got {}",
            loss2
        );
        assert!(loss2 >= 0.0, "critic MSE must be >= 0, got {}", loss2);
    }
}
