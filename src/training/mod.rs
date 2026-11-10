// AsyncDQNDataLoader removed - using Burn's MultiThreadDataLoader instead
// pub mod async_dataloader;
pub mod batched_action_utils;
// SWEEP (2026-11-10, decision #5): disabled — review finding F7 (no consumer post-Learner-deletion)
// pub mod burn_metrics;
pub mod checkpoint;
// REMOVED (2026-11-10, decision #4 / finding A3): eris GpuTrainable deleted — burnme_rly::traits::GpuTrainable is the single trait (libdocs/dual-trait-consolidation-plan.md Option 1 completed)
// pub mod gpu_trainable;
pub mod hybrid_buffer;
pub mod mock_env;
pub mod replay_buffer;
pub mod trainer;
// SWEEP (2026-11-10, decision #5, finding B3): module disabled — only consumers were the burnme re-export; TransitionBatcher itself has zero users (verified 2026-11-10)
// pub mod transition_batcher;

// pub use async_dataloader::AsyncDQNDataLoader;
pub use batched_action_utils::{epsilon_greedy_select, observations_to_tensor};
// SWEEP (2026-11-10, decision #5): disabled — review finding F7 (no consumer post-Learner-deletion)
// pub use burn_metrics::{
//     EpsilonInput, EpsilonMetric, MeanQInput, MeanQMetric, RewardInput, RewardMetric, TierInput,
//     TierMetric, TierUtilizationInput, TierUtilizationMetric,
// };
pub use checkpoint::CheckpointMetadata;
// NOTE (review P3/R6): eris's own gpu_coordinator was a divergent fork of
// burnme-rly's coordinator that never advanced epsilon/step_count/target
// state and is deleted. The live coordinator is burnme_rly::coordinator::
// GpuTrainingCoordinator; the batched-selection/env traits are
// burnme_rly::traits::{BatchedActionSelector, VecEnvironment}.
pub use hybrid_buffer::{
    sampling_rng, set_sampling_seed, set_sampling_seed_for_run, HybridRingBuffer,
};
pub use mock_env::{
    create_dummy_transition, create_dummy_transition_with_dims, fill_buffer, MockEnv,
};

// Deprecated buffer types - allow deprecated to avoid warnings for consumers
#[allow(deprecated)]
pub use replay_buffer::{ReplayBuffer, Transition, TransitionBatch};

pub use trainer::{CombinedAgent, TrainingConfig};
// SWEEP (2026-11-10, decision #5, finding B3): re-export disabled — TensorTransitionBatch importers now use burnme_rly::buffer::TensorTransitionBatch directly
// pub use transition_batcher::{TensorTransitionBatch, TransitionBatcher};
