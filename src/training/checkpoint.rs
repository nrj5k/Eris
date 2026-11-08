//! Burn-compatible checkpoint utilities for DQN models.
//!
//! Provides checkpoint functionality with DQN-specific metadata (epsilon, step_count).

use burn::module::Module;
use std::path::Path;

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
pub fn save_checkpoint<M>(
    model: &M,
    directory: impl AsRef<Path>,
    name: &str,
    epoch: usize,
    metadata: &CheckpointMetadata,
) -> Result<std::path::PathBuf, Box<dyn std::error::Error>>
where
    M: Module + Clone,
{
    let directory = directory.as_ref();
    validate_checkpoint_path(directory, name)?;
    std::fs::create_dir_all(directory)?;

    // burn 0.22: burnpack record (the .bpk extension is appended; the
    // legacy .mpk recorder formats no longer exist).
    let model_path = directory.join(format!("{}-{}", name, epoch));
    let meta_path = directory.join(format!("{}-{}.json", name, epoch));

    model.clone().save_file(&model_path)?;
    std::fs::write(&meta_path, serde_json::to_string_pretty(metadata)?)?;

    if !model_path.with_extension("bpk").exists() {
        return Err(format!(
            "Model file not created: {}",
            model_path.with_extension("bpk").display()
        )
        .into());
    }
    if !meta_path.exists() {
        return Err(format!("Metadata file not created: {}", meta_path.display()).into());
    }

    log::info!(
        "[STAGE:checkpoint_saved] {} (epoch {})",
        model_path.display(),
        epoch
    );

    Ok(model_path)
}

/// Validate checkpoint path for security.
fn validate_checkpoint_path(
    directory: &Path,
    name: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    if directory
        .components()
        .any(|c| matches!(c, std::path::Component::ParentDir))
    {
        return Err("Checkpoint directory contains '..' (path traversal not allowed)".into());
    }

    if name.contains("..") || name.contains('/') || name.contains('\\') {
        return Err("Checkpoint name contains invalid characters".into());
    }

    Ok(())
}

/// Load a checkpoint for any Burn module.
pub fn load_checkpoint<M>(
    directory: impl AsRef<Path>,
    name: &str,
    epoch: usize,
    config: impl FnOnce() -> M,
) -> Result<(M, CheckpointMetadata), Box<dyn std::error::Error>>
where
    M: Module,
{
    let directory = directory.as_ref();
    validate_checkpoint_path(directory, name)?;

    let model_path = directory.join(format!("{}-{}", name, epoch));
    let meta_path = directory.join(format!("{}-{}.json", name, epoch));

    if !model_path.with_extension("bpk").exists() {
        return Err(format!(
            "Checkpoint not found: {}",
            model_path.with_extension("bpk").display()
        )
        .into());
    }

    // burn 0.22: weights load onto the model's own device (the config
    // closure constructs it there); the .bpk extension is appended.
    let model = config().try_load_file(&model_path)?;

    let metadata: CheckpointMetadata = if meta_path.exists() {
        serde_json::from_str(&std::fs::read_to_string(&meta_path)?)?
    } else {
        log::warn!(
            "[STAGE:checkpoint_warning] Metadata not found for epoch {}, using defaults",
            epoch
        );
        CheckpointMetadata::default()
    };

    log::info!(
        "[STAGE:checkpoint_loaded] {} (epoch {})",
        model_path.display(),
        epoch
    );

    Ok((model, metadata))
}

/// Helper functions for checkpoint management using Burn's recorders.
pub struct DQNCheckpointHelper;

impl DQNCheckpointHelper {
    /// Save model with metadata using Burn's recorder.
    #[deprecated(since = "0.1.0", note = "Use save_checkpoint() instead")]
    pub fn save<M: Module>(
        model: &M,
        directory: impl AsRef<Path>,
        name: &str,
        epoch: usize,
        metadata: &CheckpointMetadata,
    ) -> Result<(), Box<dyn std::error::Error>> {
        save_checkpoint(model, directory, name, epoch, metadata)?;
        Ok(())
    }

    /// Load model with metadata using Burn's recorder.
    #[deprecated(since = "0.1.0", note = "Use load_checkpoint() instead")]
    pub fn load<M: Module>(
        directory: impl AsRef<Path>,
        name: &str,
        epoch: usize,
        config: impl FnOnce() -> M,
    ) -> Result<(M, CheckpointMetadata), Box<dyn std::error::Error>> {
        load_checkpoint(directory, name, epoch, config)
    }

    /// Delete checkpoint files.
    pub fn delete(
        directory: impl AsRef<Path>,
        name: &str,
        epoch: usize,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let directory = directory.as_ref();

        let model_path = directory.join(format!("{}-{}.mpk", name, epoch));
        if model_path.exists() {
            std::fs::remove_file(&model_path)?;
        }

        let meta_path = directory.join(format!("{}-{}.json", name, epoch));
        if meta_path.exists() {
            std::fs::remove_file(&meta_path)?;
        }

        Ok(())
    }
}
