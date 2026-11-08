//! GPU training coordinator extracted from Metis VecEnv pattern

use crate::{
    buffer::{BufferOps, Transition},
    traits::{BatchedActionSelector, GpuTrainable, VecEnvironment},
    warmup,
};
use burn::tensor::backend::AutodiffBackend;
use std::error::Error;

/// Configuration for GPU training coordinator.
#[derive(Debug, Clone)]
pub struct TrainingConfig {
    /// Number of training episodes
    pub episodes: usize,
    /// Maximum steps per episode
    pub max_steps: usize,
    /// Full batch size for training
    pub batch_size: usize,
    /// Initial batch size during warmup
    pub warmup_batch_size: usize,
    /// How often to save checkpoints (in total env steps across all envs)
    pub checkpoint_interval: usize,
    /// Training frequency (train every N steps after warmup)
    pub train_frequency: usize,
    /// How often to log progress (in steps). Default: 1000
    pub progress_interval: usize,
    /// Whether to use parallel environment stepping (default: false, sequential fallback)
    pub use_parallel: bool,
    /// Warmup strategy for initial buffer filling
    pub warmup_strategy: crate::warmup::WarmupStrategy,
    /// Optional deterministic seed for random warmup generation.
    pub seed: Option<u64>,
    /// Frozen evaluation mode: when true, the coordinator performs NO training, NO buffer pushes, NO ε decay, NO target updates, and NO checkpoint saves — the loop only steps environments with the (loaded) policy and collects metrics. Serves frozen-weights evaluations (deployed policy with all online updates disabled).
    pub frozen: bool,
}

impl TrainingConfig {
    /// Create new training configuration.
    pub fn new(episodes: usize, max_steps: usize, batch_size: usize) -> Self {
        Self {
            episodes,
            max_steps,
            batch_size,
            warmup_batch_size: 256.min(batch_size),
            checkpoint_interval: 50_000,
            train_frequency: 4,
            progress_interval: 1000,
            use_parallel: false,
            warmup_strategy: crate::warmup::WarmupStrategy::PureRandom,
            seed: None,
            frozen: false,
        }
    }

    /// Set warmup batch size.
    pub fn with_warmup_batch_size(mut self, size: usize) -> Self {
        self.warmup_batch_size = size.min(self.batch_size);
        self
    }

    /// Set checkpoint interval (in total env steps across all envs).
    pub fn with_checkpoint_interval(mut self, interval: usize) -> Self {
        self.checkpoint_interval = interval;
        self
    }

    /// Set training frequency.
    pub fn with_train_frequency(mut self, frequency: usize) -> Self {
        self.train_frequency = frequency;
        self
    }

    /// Set progress interval (how often to log in steps).
    pub fn with_progress_interval(mut self, interval: usize) -> Self {
        self.progress_interval = interval;
        self
    }

    /// Enable parallel environment stepping.
    pub fn with_parallel(mut self) -> Self {
        self.use_parallel = true;
        self
    }

    /// Set warmup strategy.
    pub fn with_warmup_strategy(mut self, strategy: crate::warmup::WarmupStrategy) -> Self {
        self.warmup_strategy = strategy;
        self
    }

    /// Set deterministic seed for warmup generation and buffer filling.
    pub fn with_seed(mut self, seed: Option<u64>) -> Self {
        self.seed = seed;
        self
    }

    /// Set frozen evaluation mode.
    pub fn with_frozen(mut self, frozen: bool) -> Self {
        self.frozen = frozen;
        self
    }

    /// Create WarmupConfig from TrainingConfig.
    ///
    /// # Arguments
    ///
    /// * `action_dim` - Dimension of the action space
    /// * `state_dim` - Dimension of the state space
    pub fn warmup_config(
        &self,
        action_dim: usize,
        state_dim: usize,
    ) -> crate::warmup::WarmupConfig {
        crate::warmup::WarmupConfig {
            strategy: self.warmup_strategy.clone(),
            action_dim,
            state_dim,
            seed: self.seed,
        }
    }

    /// Validate training configuration.
    pub fn validate(&self) -> Result<(), String> {
        if self.episodes == 0 {
            return Err("episodes must be > 0".to_string());
        }
        if self.max_steps == 0 {
            return Err("max_steps must be > 0".to_string());
        }
        if self.batch_size == 0 {
            return Err("batch_size must be > 0".to_string());
        }
        if self.checkpoint_interval == 0 {
            return Err("checkpoint_interval must be > 0".to_string());
        }
        if self.train_frequency == 0 {
            return Err("train_frequency must be > 0".to_string());
        }
        if self.progress_interval == 0 {
            return Err("progress_interval must be > 0".to_string());
        }
        Ok(())
    }
}

/// Training metrics returned after training completes.
#[derive(Debug, Clone, Default)]
pub struct TrainingMetrics {
    /// Total training steps across all episodes
    pub total_steps: usize,
    /// Total episodes completed
    pub total_episodes: usize,
    /// Average reward per episode
    pub avg_reward: f64,
    /// Final average loss
    pub final_loss: f32,
    /// Total training time (if measured)
    pub training_time_secs: Option<f64>,
    /// Throughput metric: steps per second (if measured)
    pub steps_per_second: Option<f64>,
    /// Best single-episode reward seen during training
    pub best_reward: f64,
}

/// Generic GPU training coordinator based on Metis VecEnv implementation.
///
/// This coordinator extracts the training loop pattern from Metis and makes it
/// reusable across different policy types (DQN, Bandit, Catcher, etc.).
///
/// # Example
/// ```rust,ignore
/// use burnme_rly::{GpuTrainingCoordinator, TrainingConfig};
/// use burn::backend::Cuda;
///
/// let config = TrainingConfig::new(1000, 500, 512);
/// let coordinator = GpuTrainingCoordinator::new(config);
/// let metrics = coordinator.run_training(
///     &mut agent, &mut env, &device, "checkpoints"
/// )?;
/// ```
pub struct GpuTrainingCoordinator {
    /// Training configuration
    pub config: TrainingConfig,
}

impl GpuTrainingCoordinator {
    /// Create new coordinator with configuration.
    pub fn new(config: TrainingConfig) -> Self {
        Self { config }
    }

    /// Run training with the given agent and environment.
    ///
    /// This method implements the Metis VecEnv training pattern:
    /// 1. Initialize tracking
    /// 2. Episode loop with batched action selection
    /// 3. Parallel environment stepping
    /// 4. CPU buffer storage (O(1) push, no GPU allocation)
    /// 5. Training with warmup (batch conversion at train time)
    /// 6. Checkpointing and metrics
    ///
    /// # Type Parameters
    /// * `A` - Agent type implementing GpuTrainable and BatchedActionSelector
    /// * `E` - Environment type implementing VecEnvironment
    /// * `B` - Burn backend (CUDA, WGPU, etc.)
    ///
    /// # Arguments
    /// * `agent` - The learning agent
    /// * `env` - Vectorized environment
    /// * `device` - GPU device for tensor operations
    /// * `checkpoint_prefix` - Prefix for checkpoint filenames
    ///
    /// # Returns
    /// Training metrics on success
    pub fn run_training<A, E, B, Buf>(
        &self,
        agent: &mut A,
        env: &mut E,
        device: &B::Device,
        checkpoint_prefix: &str,
    ) -> Result<TrainingMetrics, Box<dyn Error>>
    where
        A: GpuTrainable<B, Buf> + BatchedActionSelector<B>,
        E: VecEnvironment,
        B: AutodiffBackend,
        Buf: BufferOps,
    {
        // Validate config first
        self.config.validate().map_err(|e| {
            Box::new(std::io::Error::new(std::io::ErrorKind::InvalidInput, e)) as Box<dyn Error>
        })?;

        // Initialize tracking
        let mut episode_count = 0usize;
        let mut total_steps = 0usize;
        let mut episode_rewards: Vec<f64> = Vec::new();
        let mut best_reward: f64 = f64::NEG_INFINITY;
        let mut total_loss = 0.0f32;
        let mut train_steps = 0usize;
        let mut steps_since_last_train: usize = 0;

        // Initialize per-environment tracking
        let num_envs = env.num_envs();
        let mut env_cumulative_rewards: Vec<f64> = vec![0.0; num_envs];
        let mut env_steps: Vec<usize> = vec![0; num_envs];

        // Threshold-based checkpoint scheduling. total_steps advances in
        // multiples of num_envs, so a plain `is_multiple_of(interval)` gate
        // can fire at lcm(num_envs, interval) instead of at interval.
        let mut next_checkpoint_step = self.config.checkpoint_interval;
        // Same failure mode applies to the progress log: at num_envs=32
        // and interval=1000 the old gate fired every lcm(32,1000)=4000
        // steps, not 1000 (review WP-1.5 — the checkpoint gate had already
        // been fixed with exactly this threshold pattern; the progress log
        // had not).
        let mut next_progress_step = self.config.progress_interval;

        // Reset all environments
        let mut observations = env.reset_all()?;

        log::info!("Starting training: {} episodes", self.config.episodes);

        // Pre-fill buffer using the configured warmup strategy. NOTE: the
        // pinned production strategy is PureRandom, whose num_transitions()
        // is 0 — nothing is pushed and the buffer starts empty; warmup then
        // proceeds from real experience (TRAINING_REGIMES §3, review C2).
        // The log reports the ACTUAL delta so it can never claim a fill
        // that did not happen. Frozen runs never pre-fill (review §3.9/C6:
        // "no buffer pushes" is part of the frozen contract, and a
        // non-PureRandom strategy would otherwise push synthetic
        // transitions into a frozen run's buffer).
        let buffer_len = agent.buffer().len();
        if !self.config.frozen && buffer_len < self.config.warmup_batch_size {
            let action_dim = env.action_space().n;
            let state_dim = env.observation_dim();

            // Create warmup config from training config
            let warmup_config = self.config.warmup_config(action_dim, state_dim);

            agent.buffer_mut().fill_with_strategy(&warmup_config);
            let added = agent.buffer().len().saturating_sub(buffer_len);
            if added > 0 {
                log::info!(
                    "[STAGE:WARMUP] Strategy {:?} pre-filled {} transitions (buffer {} -> {})",
                    self.config.warmup_strategy,
                    added,
                    buffer_len,
                    agent.buffer().len()
                );
            } else {
                log::info!(
                    "[STAGE:WARMUP] Strategy {:?} contributes no synthetic transitions — buffer starts empty, warmup proceeds from real experience",
                    self.config.warmup_strategy
                );
            }
        }

        // Episode loop
        while episode_count < self.config.episodes && total_steps < self.config.max_steps {
            let action_dim = env.action_space().n();

            // Batched action selection (single forward pass). Frozen-eval
            // contract (review §3.9/C5): a frozen run evaluates — selection
            // is forced greedy HERE, structurally, rather than relying on
            // every runner to remember to zero the policy's epsilon.
            let selection_epsilon = if self.config.frozen {
                0.0
            } else {
                agent.epsilon()
            };
            let actions =
                agent.select_actions_batched(&observations, device, action_dim, selection_epsilon);

            // Environment stepping
            let step_results = if self.config.use_parallel {
                env.step_all_parallel(actions)?
            } else {
                env.step_all(actions)?
            };

            // Reset done environments
            let reset_obs = env.reset_done_environments(&step_results)?;

            // Batch-collect transitions for push_batch
            let mut transitions = Vec::with_capacity(num_envs);
            for (i, result) in step_results.iter().enumerate() {
                let clipped_reward = result.reward.clamp(-1.0, 1.0);

                // Use reset observation if environment was reset, otherwise use current observation
                // reset_obs[i] is Some(obs) if env i was reset, None otherwise
                let next_state = reset_obs
                    .get(i)
                    .and_then(|opt| opt.as_ref())
                    .map(|obs| obs.iter().map(|&x| x as f32).collect::<Vec<_>>())
                    .unwrap_or_else(|| result.observation.iter().map(|&x| x as f32).collect());

                transitions.push(Transition {
                    state: observations[i].iter().map(|&x| x as f32).collect(),
                    action: result.action,
                    reward: clipped_reward as f32,
                    next_state,
                    done: result.done,
                });
            }
            if !self.config.frozen {
                agent.buffer_mut().push_batch(transitions);
            }

            // Update observations for next step - get fresh observations after resets
            observations = env.get_current_observations(&step_results, &reset_obs)?;

            // Accumulate per-environment rewards for METRICS. These feed
            // TrainingMetrics.avg_reward/best_reward, so they must measure
            // the same signal the agent is trained on: the transition loop
            // above clamps to [-1, 1] before the buffer push (binding only
            // on the env's -10000 total-write-failure reward), and one raw
            // -10000 here would otherwise poison an entire episode's
            // reported reward (review WP-1.4).
            for (i, result) in step_results.iter().enumerate() {
                env_cumulative_rewards[i] += result.reward.clamp(-1.0, 1.0);
                env_steps[i] += 1;
            }

            // Determine if we should train
            let should_train = warmup::should_train(
                agent.is_warmup_complete(),
                steps_since_last_train,
                self.config.train_frequency,
            );

            if !self.config.frozen && should_train {
                // Use warmup-aware training function to properly handle warmup completion
                // This ensures is_warmup_complete is set to true when buffer has enough samples
                if let Some(loss) =
                    crate::warmup::train_step_with_warmup(agent, steps_since_last_train, device)
                {
                    // Only accumulate loss when it's synced from GPU
                    total_loss += loss;
                    train_steps += 1;
                    // Decay exploration after each training step
                    agent.decay_exploration();

                    // Update target network periodically for Double DQN
                    if agent.step_count() % agent.target_update_freq() == 0 {
                        agent.update_target_network();
                    }
                }
                steps_since_last_train = 0;
            }

            // Only count episodes when environment is done
            for (i, result) in step_results.iter().enumerate() {
                if result.done {
                    episode_count += 1;
                    episode_rewards.push(env_cumulative_rewards[i]);
                    if env_cumulative_rewards[i] > best_reward {
                        best_reward = env_cumulative_rewards[i];
                    }
                    env_cumulative_rewards[i] = 0.0;
                    env_steps[i] = 0;
                }
            }
            total_steps += num_envs;
            steps_since_last_train += num_envs;

            // Step-keyed checkpoints (canonical: SB3 save_freq counts env steps;
            // episode-keying never fires with lockstep VecEnv since episode_count
            // only moves in multiples of num_envs). Use a threshold accumulator so
            // checkpoints fire as close as possible to the configured interval even
            // when total_steps advances in num_envs-sized jumps.
            if !self.config.frozen && total_steps >= next_checkpoint_step {
                let checkpoint_path = format!("{}_step_{}", checkpoint_prefix, total_steps);
                match agent.save_checkpoint(&checkpoint_path) {
                    Ok(_) => log::info!("Saved checkpoint: {}", checkpoint_path),
                    Err(e) => log::error!("Failed to save checkpoint: {}", e),
                }
                next_checkpoint_step += self.config.checkpoint_interval;
            }

            // Progress logging (threshold accumulator — see note above)
            if total_steps > 0 && total_steps >= next_progress_step {
                // Live cache metrics when the environment exposes them (default off)
                let cache_part = match env.live_cache_metrics() {
                    Some((reads, hit_rate, backend_frac, not_found)) => format!(
                        " | reads: {} | hit_rate: {:.4} | backend: {:.4} | not_found: {}",
                        reads, hit_rate, backend_frac, not_found
                    ),
                    None => String::new(),
                };
                log::info!(
                    "[STAGE:STATS] Steps: {} | Episodes: {} | Best reward: {:.2} | Avg loss: {:.4} | Epsilon: {:.3}{}",
                    total_steps,
                    episode_count,
                    best_reward,
                    if train_steps > 0 { total_loss / train_steps as f32 } else { 0.0 },
                    agent.epsilon(),
                    cache_part
                );
                next_progress_step += self.config.progress_interval;
            }
        }

        // Calculate final metrics
        let avg_reward = if episode_rewards.is_empty() {
            0.0
        } else {
            episode_rewards.iter().sum::<f64>() / episode_rewards.len() as f64
        };
        let final_loss = if train_steps > 0 {
            total_loss / train_steps as f32
        } else {
            0.0
        };

        log::info!("Training complete!");
        log::info!(
            "Episodes: {} | Steps: {} | Avg Reward: {:.2} | Final Loss: {:.4}",
            episode_count,
            total_steps,
            avg_reward,
            final_loss
        );

        Ok(TrainingMetrics {
            total_steps,
            total_episodes: episode_count,
            avg_reward,
            final_loss,
            training_time_secs: None,
            steps_per_second: None,
            best_reward,
        })
    }

    /// Run training with timing, returning metrics including steps_per_second.
    ///
    /// Wraps `run_training()` with `std::time::Instant` measurement.
    /// Populates both `training_time_secs` and `steps_per_second` fields.
    ///
    /// # Arguments
    /// Same as `run_training()`.
    ///
    /// # Returns
    /// Training metrics with timing information populated.
    pub fn run_training_timed<A, E, B, Buf>(
        &self,
        agent: &mut A,
        env: &mut E,
        device: &B::Device,
        checkpoint_prefix: &str,
    ) -> Result<TrainingMetrics, Box<dyn Error>>
    where
        A: GpuTrainable<B, Buf> + BatchedActionSelector<B>,
        E: VecEnvironment,
        B: AutodiffBackend,
        Buf: BufferOps,
    {
        let start = std::time::Instant::now();
        let mut metrics = self.run_training(agent, env, device, checkpoint_prefix)?;
        let elapsed = start.elapsed().as_secs_f64();

        metrics.training_time_secs = Some(elapsed);
        if elapsed > 0.0 {
            metrics.steps_per_second = Some(metrics.total_steps as f64 / elapsed);
        }

        Ok(metrics)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_training_config() {
        let config = TrainingConfig::new(100, 500, 256);
        assert_eq!(config.episodes, 100);
        assert_eq!(config.max_steps, 500);
        assert_eq!(config.batch_size, 256);
        assert_eq!(config.warmup_batch_size, 256); // Min of 256 and 256
        assert_eq!(config.checkpoint_interval, 50_000);
        assert_eq!(config.train_frequency, 4);
    }

    #[test]
    fn test_training_metrics() {
        let metrics = TrainingMetrics {
            total_steps: 1000,
            total_episodes: 10,
            avg_reward: 15.5,
            final_loss: 0.25,
            training_time_secs: Some(60.0),
            steps_per_second: None,
            best_reward: 0.0,
        };

        assert_eq!(metrics.total_steps, 1000);
        assert_eq!(metrics.total_episodes, 10);
        assert!((metrics.avg_reward - 15.5).abs() < 0.001);
    }

    #[test]
    fn test_training_config_builder() {
        let config = TrainingConfig::new(100, 500, 512)
            .with_warmup_batch_size(128)
            .with_checkpoint_interval(5)
            .with_train_frequency(2);

        assert_eq!(config.episodes, 100);
        assert_eq!(config.max_steps, 500);
        assert_eq!(config.batch_size, 512);
        assert_eq!(config.warmup_batch_size, 128);
        assert_eq!(config.checkpoint_interval, 5);
        assert_eq!(config.train_frequency, 2);
    }

    #[test]
    fn test_training_config_warmup_cap() {
        // Test that warmup_batch_size is capped at batch_size
        let config = TrainingConfig::new(100, 500, 128).with_warmup_batch_size(512);

        assert_eq!(config.warmup_batch_size, 128); // Capped at batch_size
    }

    #[test]
    fn test_training_config_validate_success() {
        let config = TrainingConfig::new(100, 500, 256);
        assert!(config.validate().is_ok());
    }

    #[test]
    fn test_training_config_validate_episodes_zero() {
        let config = TrainingConfig::new(0, 500, 256);
        let result = config.validate();
        assert!(result.is_err());
        assert_eq!(result.unwrap_err(), "episodes must be > 0");
    }

    #[test]
    fn test_training_config_validate_max_steps_zero() {
        let config = TrainingConfig::new(100, 0, 256);
        let result = config.validate();
        assert!(result.is_err());
        assert_eq!(result.unwrap_err(), "max_steps must be > 0");
    }

    #[test]
    fn test_training_config_validate_batch_size_zero() {
        let config = TrainingConfig::new(100, 500, 0);
        let result = config.validate();
        assert!(result.is_err());
        assert_eq!(result.unwrap_err(), "batch_size must be > 0");
    }

    #[test]
    fn test_training_config_validate_checkpoint_interval_zero() {
        let config = TrainingConfig::new(100, 500, 256).with_checkpoint_interval(0);
        let result = config.validate();
        assert!(result.is_err());
        assert_eq!(result.unwrap_err(), "checkpoint_interval must be > 0");
    }

    #[test]
    fn test_training_config_validate_train_frequency_zero() {
        let config = TrainingConfig::new(100, 500, 256).with_train_frequency(0);
        let result = config.validate();
        assert!(result.is_err());
        assert_eq!(result.unwrap_err(), "train_frequency must be > 0");
    }

    #[test]
    fn test_training_metrics_default() {
        let metrics = TrainingMetrics::default();

        assert_eq!(metrics.total_steps, 0);
        assert_eq!(metrics.total_episodes, 0);
        assert!((metrics.avg_reward - 0.0).abs() < 0.001);
        assert!((metrics.final_loss - 0.0).abs() < 0.001);
        assert!(metrics.training_time_secs.is_none());
    }

    #[test]
    fn test_coordinator_creation() {
        let config = TrainingConfig::new(100, 500, 256);
        let coordinator = GpuTrainingCoordinator::new(config.clone());

        assert_eq!(coordinator.config.episodes, config.episodes);
        assert_eq!(coordinator.config.max_steps, config.max_steps);
        assert_eq!(coordinator.config.batch_size, config.batch_size);
    }

    #[test]
    fn test_training_config_frozen_default_false() {
        let config = TrainingConfig::new(100, 500, 256);
        assert!(!config.frozen);
    }

    #[test]
    fn test_training_config_with_frozen_builder() {
        let config = TrainingConfig::new(100, 500, 256).with_frozen(true);
        assert!(config.frozen);

        let config = config.with_frozen(false);
        assert!(!config.frozen);
    }
}

#[cfg(test)]
mod integration_tests {
    use super::*;
    use crate::buffer::CpuRingBuffer;
    use crate::env::{Info, StepResult};
    use crate::space::DiscreteSpace;
    use crate::traits::{BatchedActionSelector, GpuTrainable, VecEnvironment};
    use burn::backend::{Autodiff, NdArray};

    type TestBackend = Autodiff<NdArray>;

    // Simple toy agent for testing
    struct ToyAgent {
        buffer: CpuRingBuffer,
        warmup_complete: bool,
        step_count: usize,
        epsilon: f32,
        epsilon_end: f32,
        epsilon_decay: f32,
        device: <NdArray as burn::tensor::backend::BackendTypes>::Device,
        state_dim: usize,
    }

    impl ToyAgent {
        fn new() -> Self {
            Self {
                buffer: CpuRingBuffer::new(1000),
                warmup_complete: false,
                step_count: 0,
                epsilon: 1.0,
                epsilon_end: 0.01,
                epsilon_decay: 0.995,
                device: Default::default(),
                state_dim: 4,
            }
        }
    }

    impl GpuTrainable<TestBackend, CpuRingBuffer> for ToyAgent {
        fn buffer_mut(&mut self) -> &mut CpuRingBuffer {
            &mut self.buffer
        }

        fn buffer(&self) -> &CpuRingBuffer {
            &self.buffer
        }

        fn device(&self) -> &<TestBackend as burn::tensor::backend::BackendTypes>::Device {
            &self.device
        }

        fn state_dim(&self) -> usize {
            self.state_dim
        }

        fn buffer_len(&self) -> usize {
            self.buffer.len()
        }

        fn train_step_gpu_native(
            &mut self,
            _steps: usize,
            _device: &<TestBackend as burn::tensor::backend::BackendTypes>::Device,
        ) -> Option<f32> {
            // Mock training: just return a fake loss
            self.step_count += 1;
            Some(0.5)
        }

        fn train_step_gpu(
            &mut self,
            _batch: &crate::buffer::TensorTransitionBatch<TestBackend>,
        ) -> f32 {
            self.step_count += 1;
            0.5
        }

        fn warmup_batch_size(&self) -> usize {
            32
        }

        fn is_warmup_complete(&self) -> bool {
            self.warmup_complete
        }

        fn set_warmup_complete(&mut self, complete: bool) {
            self.warmup_complete = complete;
        }

        fn epsilon(&self) -> f32 {
            self.epsilon
        }

        fn step_count(&self) -> usize {
            self.step_count
        }

        fn increment_step_count(&mut self) {
            self.step_count += 1;
        }

        fn batch_size(&self) -> usize {
            64
        }

        fn target_update_freq(&self) -> usize {
            10
        }

        fn learning_rate(&self) -> f32 {
            0.001
        }

        fn gamma(&self) -> f32 {
            0.99
        }

        fn decay_exploration(&mut self) {
            self.epsilon = (self.epsilon * self.epsilon_decay).max(self.epsilon_end);
        }

        fn update_target_network(&mut self) {
            // Mock: just increment step count to track calls
            self.step_count += 1;
        }

        fn save_checkpoint(&self, _path: &str) -> Result<(), Box<dyn std::error::Error>> {
            Ok(())
        }

        fn load_checkpoint(&mut self, _path: &str) -> Result<(), Box<dyn std::error::Error>> {
            Ok(())
        }
    }

    impl BatchedActionSelector<TestBackend> for ToyAgent {
        fn select_actions_batched(
            &self,
            _observations: &[Vec<f64>],
            _device: &<TestBackend as burn::tensor::backend::BackendTypes>::Device,
            action_dim: usize,
            _epsilon: f32,
        ) -> Vec<usize> {
            // Return random actions
            use rand::RngExt;
            let mut rng = rand::rng();
            (0.._observations.len())
                .map(|_| rng.random_range(0..action_dim))
                .collect()
        }
    }

    // Simple toy environment
    struct ToyEnv {
        num_envs: usize,
        observations: Vec<Vec<f64>>,
        step_count: Vec<usize>,
        action_space: DiscreteSpace,
    }

    impl ToyEnv {
        fn new(num_envs: usize) -> Self {
            Self {
                num_envs,
                observations: vec![vec![0.0; 4]; num_envs],
                step_count: vec![0; num_envs],
                action_space: DiscreteSpace::new(2),
            }
        }
    }

    impl VecEnvironment for ToyEnv {
        fn num_envs(&self) -> usize {
            self.num_envs
        }

        fn action_space(&self) -> &DiscreteSpace {
            &self.action_space
        }

        fn observation_dim(&self) -> usize {
            4
        }

        fn reset_all(&mut self) -> Result<Vec<Vec<f64>>, Box<dyn std::error::Error>> {
            self.observations = vec![vec![0.0; 4]; self.num_envs];
            self.step_count = vec![0; self.num_envs];
            Ok(self.observations.clone())
        }

        fn step_all(
            &mut self,
            actions: Vec<usize>,
        ) -> Result<Vec<StepResult>, Box<dyn std::error::Error>> {
            let mut results = Vec::new();
            for (i, action) in actions.iter().enumerate() {
                self.step_count[i] += 1;
                // Simple environment: reward = action as f64, done after 10 steps
                let reward = *action as f64;
                let done = self.step_count[i] >= 10;
                self.observations[i] = vec![self.step_count[i] as f64; 4];
                results.push(StepResult {
                    action: *action,
                    observation: self.observations[i].clone(),
                    reward,
                    done,
                    info: Info::default(),
                });
            }
            Ok(results)
        }

        fn reset_done_environments(
            &mut self,
            results: &[StepResult],
        ) -> Result<Vec<Option<Vec<f64>>>, Box<dyn std::error::Error>> {
            let mut reset_obs = Vec::new();
            for (i, result) in results.iter().enumerate() {
                if result.done {
                    self.step_count[i] = 0;
                    self.observations[i] = vec![0.0; 4];
                    reset_obs.push(Some(self.observations[i].clone()));
                } else {
                    reset_obs.push(None);
                }
            }
            Ok(reset_obs)
        }

        fn get_current_observations(
            &self,
            results: &[StepResult],
            reset_obs: &[Option<Vec<f64>>],
        ) -> Result<Vec<Vec<f64>>, Box<dyn std::error::Error>> {
            let mut observations = Vec::with_capacity(results.len());
            for (i, result) in results.iter().enumerate() {
                if let Some(obs) = &reset_obs[i] {
                    observations.push(obs.clone());
                } else {
                    observations.push(result.observation.clone());
                }
            }
            Ok(observations)
        }
    }

    #[test]
    fn test_full_training_loop_completes() {
        // Use a step interval larger than total_steps so the mock agent's
        // save_checkpoint is never invoked by the coordinator (it would be a
        // no-op anyway, but this keeps the test focused on loop completion).
        let config = TrainingConfig::new(5, 20, 32).with_checkpoint_interval(100);
        let coordinator = GpuTrainingCoordinator::new(config);
        let mut agent = ToyAgent::new();
        let mut env = ToyEnv::new(2);
        let device = Default::default();

        let result =
            coordinator.run_training(&mut agent, &mut env, &device, "/tmp/test_checkpoint");

        assert!(result.is_ok(), "Training should complete without errors");
        let metrics = result.unwrap();
        assert!(
            metrics.total_episodes > 0,
            "Should complete at least 1 episode"
        );
    }

    #[test]
    fn test_exploration_decays() {
        let mut agent = ToyAgent::new();
        let initial_epsilon = agent.epsilon();

        // Decay exploration multiple times
        for _ in 0..100 {
            agent.decay_exploration();
        }

        assert!(
            agent.epsilon() < initial_epsilon,
            "Epsilon should decay over time"
        );
        assert!(
            agent.epsilon() >= agent.epsilon_end,
            "Epsilon should not go below epsilon_end"
        );
    }

    #[test]
    fn test_target_network_updates() {
        let mut agent = ToyAgent::new();
        let initial_steps = agent.step_count();

        // Call update_target_network
        agent.update_target_network();

        assert!(
            agent.step_count() > initial_steps,
            "Target network update should be called"
        );
    }

    /// Mock that does NOT self-increment step_count — mimics a policy that
    /// "forgot" the increment (the f1e6514e phantom-fix class of bug).
    /// update_target_network ONLY counts calls; it must NOT touch step_count
    /// (contrast with ToyAgent, which conflates the two).
    struct TargetTrackingAgent {
        buffer: CpuRingBuffer,
        warmup_complete: bool,
        step_count: usize,
        train_calls: usize,
        update_calls: usize,
        save_calls: std::cell::Cell<usize>,
        epsilon: f32,
        epsilon_end: f32,
        epsilon_decay: f32,
        device: <NdArray as burn::tensor::backend::BackendTypes>::Device,
        state_dim: usize,
        target_update_freq: usize,
        auto_increment: bool,
    }

    impl TargetTrackingAgent {
        fn new(auto_increment: bool) -> Self {
            Self {
                buffer: CpuRingBuffer::new(1000),
                warmup_complete: false,
                step_count: 0,
                train_calls: 0,
                update_calls: 0,
                save_calls: std::cell::Cell::new(0),
                epsilon: 1.0,
                epsilon_end: 0.01,
                epsilon_decay: 0.995,
                device: Default::default(),
                state_dim: 4,
                target_update_freq: 4,
                auto_increment,
            }
        }

        fn train_calls(&self) -> usize {
            self.train_calls
        }

        fn update_calls(&self) -> usize {
            self.update_calls
        }
    }

    impl GpuTrainable<TestBackend, CpuRingBuffer> for TargetTrackingAgent {
        fn buffer_mut(&mut self) -> &mut CpuRingBuffer {
            &mut self.buffer
        }

        fn buffer(&self) -> &CpuRingBuffer {
            &self.buffer
        }

        fn device(&self) -> &<TestBackend as burn::tensor::backend::BackendTypes>::Device {
            &self.device
        }

        fn state_dim(&self) -> usize {
            self.state_dim
        }

        fn buffer_len(&self) -> usize {
            self.buffer.len()
        }

        fn train_step_gpu_native(
            &mut self,
            _steps: usize,
            _device: &<TestBackend as burn::tensor::backend::BackendTypes>::Device,
        ) -> Option<f32> {
            self.train_calls += 1;
            if self.auto_increment {
                self.step_count += 1;
            }
            Some(0.5)
        }

        fn train_step_gpu(
            &mut self,
            _batch: &crate::buffer::TensorTransitionBatch<TestBackend>,
        ) -> f32 {
            self.train_calls += 1;
            if self.auto_increment {
                self.step_count += 1;
            }
            0.5
        }

        fn warmup_batch_size(&self) -> usize {
            32
        }

        fn is_warmup_complete(&self) -> bool {
            self.warmup_complete
        }

        fn set_warmup_complete(&mut self, complete: bool) {
            self.warmup_complete = complete;
        }

        fn epsilon(&self) -> f32 {
            self.epsilon
        }

        fn step_count(&self) -> usize {
            self.step_count
        }

        fn increment_step_count(&mut self) {
            self.step_count += 1;
        }

        fn batch_size(&self) -> usize {
            32
        }

        fn target_update_freq(&self) -> usize {
            self.target_update_freq
        }

        fn learning_rate(&self) -> f32 {
            0.001
        }

        fn gamma(&self) -> f32 {
            0.99
        }

        fn decay_exploration(&mut self) {
            self.epsilon = (self.epsilon * self.epsilon_decay).max(self.epsilon_end);
        }

        fn update_target_network(&mut self) {
            // ONLY count calls — never touch step_count.
            self.update_calls += 1;
        }

        fn save_checkpoint(&self, _path: &str) -> Result<(), Box<dyn std::error::Error>> {
            self.save_calls.set(self.save_calls.get() + 1);
            Ok(())
        }

        fn load_checkpoint(&mut self, _path: &str) -> Result<(), Box<dyn std::error::Error>> {
            Ok(())
        }
    }

    impl BatchedActionSelector<TestBackend> for TargetTrackingAgent {
        fn select_actions_batched(
            &self,
            _observations: &[Vec<f64>],
            _device: &<TestBackend as burn::tensor::backend::BackendTypes>::Device,
            action_dim: usize,
            _epsilon: f32,
        ) -> Vec<usize> {
            use rand::RngExt;
            let mut rng = rand::rng();
            (0.._observations.len())
                .map(|_| rng.random_range(0..action_dim))
                .collect()
        }
    }

    #[test]
    fn test_target_update_cadence_exact_division() {
        // Cadence contract: the coordinator calls update_target_network
        // exactly when step_count % target_update_freq == 0. A policy that
        // forgets to increment (step_count stuck at 0) makes the gate fire
        // EVERY step; a policy that increments correctly makes it fire only
        // at multiples. This test catches BOTH failure modes.
        // Buffer needs enough transitions to sample the first batch. The coordinator
        // pre-fills via PureRandom before the loop; 32 warmup_batch_size + 1 env.
        let config = TrainingConfig::new(5, 40, 32)
            .with_train_frequency(1)
            .with_warmup_batch_size(32)
            .with_checkpoint_interval(100);
        let coordinator = GpuTrainingCoordinator::new(config);
        // Agent whose train_step_gpu_native INCREMENTS step_count (the fixed behavior).
        let mut agent = TargetTrackingAgent::new(true);
        let mut env = ToyEnv::new(1);
        let device = Default::default();

        let result = coordinator.run_training(&mut agent, &mut env, &device, "/tmp/test_cadence");

        assert!(result.is_ok(), "Training should complete without errors");
        let train_calls = agent.train_calls();
        let update_calls = agent.update_calls();
        assert!(
            train_calls >= 4,
            "Should have performed enough training steps to hit a cadence multiple"
        );
        // Exact cadence: update_calls == train_calls / target_update_freq.
        assert_eq!(
            update_calls,
            train_calls / agent.target_update_freq(),
            "update_target_network should fire exactly on cadence multiples"
        );
    }

    #[test]
    fn test_target_update_cadence_catches_missing_increment() {
        // Negative-proof: when the policy's train_step_gpu_native does NOT
        // increment step_count, the coordinator gate (step_count % freq == 0)
        // fires on every train step because step_count stays at 0.
        let config = TrainingConfig::new(5, 40, 32)
            .with_train_frequency(1)
            .with_warmup_batch_size(32)
            .with_checkpoint_interval(100);
        let coordinator = GpuTrainingCoordinator::new(config);
        // Agent that forgets to increment step_count (phantom-fix bug class).
        let mut agent = TargetTrackingAgent::new(false);
        let mut env = ToyEnv::new(1);
        let device = Default::default();

        let result = coordinator.run_training(&mut agent, &mut env, &device, "/tmp/test_phantom");

        assert!(result.is_ok(), "Training should complete without errors");
        let train_calls = agent.train_calls();
        let update_calls = agent.update_calls();
        assert!(
            train_calls >= 4,
            "Should have performed enough training steps to hit a cadence multiple"
        );
        // Document the buggy failure signature: update happens every train step.
        assert_eq!(
            update_calls, train_calls,
            "when step_count is never incremented, target update should fire every step"
        );
    }

    #[test]
    fn test_checkpoint_threshold_fires_at_interval() {
        // Coordinator advances total_steps by num_envs each iteration. With
        // num_envs=4 and checkpoint_interval=6, an `is_multiple_of` gate would
        // never fire (4 never reaches a multiple of 6). The threshold
        // accumulator should fire at total_steps=8 (first jump past 6) and again
        // at total_steps=12 (past 12), giving >= 2 saves while the old gate
        // gives 0.
        let config = TrainingConfig::new(5, 40, 32)
            .with_train_frequency(1)
            .with_warmup_batch_size(32)
            .with_checkpoint_interval(6);
        let coordinator = GpuTrainingCoordinator::new(config);
        let mut agent = TargetTrackingAgent::new(true);
        let mut env = ToyEnv::new(4);
        let device = Default::default();

        let result = coordinator.run_training(&mut agent, &mut env, &device, "/tmp/test_threshold");

        assert!(result.is_ok(), "Training should complete without errors");
        assert!(
            agent.save_calls.get() >= 2,
            "threshold checkpoint gate should fire at least twice with num_envs=4, interval=6; old is_multiple_of gate would fire 0 times"
        );
    }

    #[test]
    fn test_frozen_run_no_training_no_checkpoints() {
        // Frozen evaluation mode must disable all online updates: no training,
        // no target updates, no checkpoint saves, and no epsilon decay.
        let config = TrainingConfig::new(5, 40, 32)
            .with_train_frequency(1)
            .with_warmup_batch_size(32)
            .with_checkpoint_interval(6)
            .with_frozen(true);
        let coordinator = GpuTrainingCoordinator::new(config);
        let mut agent = TargetTrackingAgent::new(true);
        let mut env = ToyEnv::new(4);
        let device = Default::default();

        let result = coordinator.run_training(&mut agent, &mut env, &device, "/tmp/test_frozen");

        assert!(result.is_ok(), "Frozen run should complete without errors");
        let metrics = result.unwrap();
        assert!(
            metrics.total_episodes > 0,
            "Frozen run should still step environments and complete episodes"
        );
        assert_eq!(
            agent.train_calls(),
            0,
            "Frozen run must not perform any training steps"
        );
        assert_eq!(
            agent.update_calls(),
            0,
            "Frozen run must not update target network"
        );
        assert_eq!(
            agent.save_calls.get(),
            0,
            "Frozen run must not save checkpoints"
        );
        let initial_epsilon = 1.0f32;
        assert!(
            (agent.epsilon() - initial_epsilon).abs() < 1e-6,
            "Frozen run must not decay epsilon"
        );
    }

    #[test]
    fn test_non_frozen_run_trains() {
        // Mirror of test_frozen_run_no_training_no_checkpoints: a non-frozen
        // run with identical hyperparameters must actually perform training.
        let config = TrainingConfig::new(5, 40, 32)
            .with_train_frequency(1)
            .with_warmup_batch_size(32)
            .with_checkpoint_interval(100)
            .with_frozen(false);
        let coordinator = GpuTrainingCoordinator::new(config);
        let mut agent = TargetTrackingAgent::new(true);
        let mut env = ToyEnv::new(4);
        let device = Default::default();

        let result =
            coordinator.run_training(&mut agent, &mut env, &device, "/tmp/test_non_frozen");

        assert!(
            result.is_ok(),
            "Non-frozen run should complete without errors"
        );
        assert!(
            agent.train_calls() > 0,
            "Non-frozen run must perform training steps"
        );
    }
}
