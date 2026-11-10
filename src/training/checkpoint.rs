//! Burn-compatible checkpoint utilities for DQN models.
//!
//! Provides checkpoint functionality with DQN-specific metadata (epsilon, step_count).

// KISS/DRY review (2026-11) finding B5: re-export burnme checkpoint fns;
// DQNCheckpointHelper removed (its .mpk delete() was a silent no-op post-0.22).

/// Current checkpoint format version.
/// Re-exported from burnme-rly for DRY.
pub use burnme_rly::CHECKPOINT_VERSION;

/// Trait for models that can be checkpointed.
/// Re-exported from burnme-rly for DRY.
pub use burnme_rly::Checkpointable;

/// Extension trait for updating checkpoint metadata with training state.
/// Re-exported from burnme-rly for DRY.
pub use burnme_rly::CheckpointMetadataExt;

/// Unified checkpoint metadata for all policy types.
/// Re-exported from burnme-rly for DRY (struct definition is identical, serde-compatible).
pub use burnme_rly::CheckpointMetadata;

/// Generic save function for any Burn module.
/// Re-exported from burnme-rly for DRY.
pub use burnme_rly::save_checkpoint;

/// Generic load function for any Burn module.
/// Re-exported from burnme-rly for DRY.
pub use burnme_rly::load_checkpoint;
