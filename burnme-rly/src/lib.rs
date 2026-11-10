//! # burnme-rly
//!
//! Optimized GPU training pipeline for Burn-based reinforcement learning.
//!
//! ## Features
//!
//! - **GPU-native**: Zero-allocation experience replay with CpuRingBuffer + TensorTransitionBatch
//! - **Backend-agnostic**: Works with CUDA, WGPU, CPU (NdArray)
//! - **Vectorized environments**: Train multiple environments in parallel
//! - **Warmup handling**: Automatic batch size ramp-up for stable training
//! - **Metis-based**: Extracted from proven high-performance training patterns
//!
//! ## Example
//!
//! ```rust,ignore
//! use burnme_rly::{
//!     GpuTrainingCoordinator, TrainingConfig, GpuTrainable,
//!     BatchedActionSelector, VecEnvironment
//! };
//! use burn::backend::Cuda;
//!
//! // Implement traits for your policy
//! impl GpuTrainable<B> for MyPolicy<B> { ... }
//! impl BatchedActionSelector<B> for MyPolicy<B> { ... }
//!
//! // Configure and run training
//! let config = TrainingConfig::new(1000, 500, 512)
//!     .with_warmup_batch_size(256);
//! let coordinator = GpuTrainingCoordinator::new(config);
//! let metrics = coordinator.run_training(
//!     &mut agent, &mut env, &device, "checkpoints"
//! )?;
//!
//! println!("Training complete! Avg reward: {}", metrics.avg_reward);
//! ```

pub mod buffer;
pub mod checkpoint;
pub mod coordinator;
pub mod diagnostics;
pub mod env;
pub mod loss;
pub mod models;
pub mod prefetch;
pub mod space;
pub mod trainers;
pub mod traits;
pub mod warmup;

// Re-export main types for convenient use
pub use buffer::{
    CpuRingBuffer, GpuRingBuffer, GpuTransitionBatch, HybridRingBuffer, RingBufferCore,
    TensorTransitionBatch, Transition,
};
pub use checkpoint::{
    load_checkpoint, save_checkpoint, CheckpointMetadata, CheckpointMetadataExt, Checkpointable,
    CHECKPOINT_VERSION,
};
pub use coordinator::{GpuTrainingCoordinator, TrainingConfig, TrainingMetrics};
pub use diagnostics::{log_backend_info, SimpleTimer};
pub use env::{Info, StepResult};
pub use loss::{compute_double_dqn_loss, compute_td_loss, compute_td_target};
pub use models::{MetisV2Config, MetisV2Policy};
// SWEEP (2026-11-10, decision #5): disabled — review finding D6 (bench-only PPO model; only consumer was ppo_trainer)
// pub use models::{PpoModel, PpoModelConfig};
pub use prefetch::PrefetchBuffer;
pub use space::DiscreteSpace;
pub use trainers::{TrainerConfig, TrainerConfigBase};
// SWEEP (2026-11-10, decision #5): disabled — review finding D6 (bench-only trainer family; no production consumers)
// pub use trainers::{
//     DQNTrainer, DQNTrainerConfig, MetisTrainer, MetisTrainerConfig, PpoTrainer, PpoTrainerConfig,
// };
pub use traits::{BatchedActionSelector, GpuTrainable, GpuTrainableExt, VecEnvironment};
// Export warmup module and types
pub use warmup::{
    should_train, train_step_with_warmup, train_step_with_warmup_config, AccessPattern,
    StratumConfig, WarmupConfig, WarmupStrategy, WarmupStratum,
};

// Version info
pub const VERSION: &str = "0.1.0";

/// Initialize the logging backend for burnme-rly.
///
/// Call this once at program start to enable `RUST_LOG`-based filtering.
///
/// # Examples
///
/// ```no_run
/// // In your main.rs:
/// burnme_rly::init_logging();
/// // ... rest of your code
/// ```
///
/// Then run with:
/// ```bash
/// RUST_LOG=debug cargo run
/// RUST_LOG=burnme_rly=trace cargo run
/// ```
///
/// If not called, `log::info!` / `log::debug!` etc. are silent no-ops
/// (the default `log` crate behavior without a backend).
pub fn init_logging() {
    // Default filter is Error-only in env_logger::init(), which silently
    // suppressed INFO-level progress lines ([STAGE:WARMUP]/[STAGE:STATS]).
    // Show INFO and above unless RUST_LOG overrides.
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();
}
