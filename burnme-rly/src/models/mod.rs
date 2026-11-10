//! Neural network models for reinforcement learning.

pub mod combined;
pub mod metis_v2_model;
pub mod metis_v2_policy;
// SWEEP (2026-11-10, decision #5): disabled — review finding D6 (bench-only PPO model; only consumer was ppo_trainer)
// pub mod ppo_model;

pub use combined::{CombinedModel, CombinedModelConfig};
pub use metis_v2_policy::{MetisV2Config, MetisV2Policy};
// SWEEP (2026-11-10, decision #5): disabled — review finding D6 (bench-only PPO model; only consumer was ppo_trainer)
// pub use ppo_model::{PpoModel, PpoModelConfig};
