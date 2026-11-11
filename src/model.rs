//! Model abstraction and default configurations for the Eris RL training system
//!
//! This module provides a three-tier configuration API:
//!
//! ## TIER 1: Defaults (Immediate Usability)
//! Use `ErisDefaults::storage_tier_model()` for out-of-the-box working configurations.
//! For a fully configurable preset, use `ErisDefaults::research_model(...)`.
//!
//! ```rust,ignore
//! let config = ErisDefaults::storage_tier_model(state_dim, action_dim);
//! let device = burn::backend::wgpu::Wgpu::default();
//! let model = config.init::<Wgpu>(&device);
//! ```
//!
//! ## TIER 2: Builder Pattern (Clear Customization)
//! Use builder pattern for explicit configuration with validation.
//!
//! ```rust,ignore
//! // Get dimensions from environment
//! let env = MockEnv::new_with_dims(100, 50, 20);
//! let obs_dim = env.observation_space().dim();
//! let action_dim = env.action_space().n;
//!
//! let bandit_config = BanditConfig::builder()
//!     .input_dim(obs_dim)
//!     .hidden_layers(vec![64, 128])
//!     .feature_dim(20)
//!     .activation(Activation::Sigmoid)
//!     .build()?;
//!
//! let dqn_config = DQNConfig::builder()
//!     .input_dim(20)
//!     .hidden_layers(vec![128, 128])
//!     .action_dim(action_dim)
//!     .dueling(true)
//!     .build()?;
//! ```
//!
//! ## TIER 3: Model Trait (Extensibility)
//! Implement the `Model` trait for custom model architectures.
//!
//! # Architecture for Storage Tier Optimization
//!
//! The default architecture is optimized for multi-tier storage decision making:
//!
//! **Bandit Network: Linear(15→64→128→20) + Sigmoid**
//! - Input: State dimension (5 tier sizes + 10 blob features = 15)
//! - Output: Feature dimension (20D feature vector) + Importance score [0,1]
//! - Purpose: Compress state into meaningful features and compute importance
//!
//! **DQN Network: Linear(20→128→128→10) with Dueling Architecture**
//! - Input: Feature dimension from bandit (20D)
//! - Hidden: 128 units per layer
//! - Output: Q-values for actions (10 = 5 tiers × 2 operations)
//! - Dueling: Value(128→1) + Advantage(128→10)
//! - Purpose: Estimate action values for storage optimization
use serde::{Deserialize, Serialize};

/// Activation function variants for neural networks
///
/// Supports common activation functions used in deep learning:
/// - ReLU: Rectified Linear Unit (fast, effective)
/// - Sigmoid: Output in [0,1] range (for importance scores)
/// - Tanh: Output in [-1,1] range (zero-centered)
/// - LeakyReLU: ReLU variant with small slope for negative values
///
/// # Example
///
/// ```
/// use eris::model::Activation;
///
/// let relu = Activation::ReLU;
/// let sigmoid = Activation::Sigmoid;
/// let leaky_relu = Activation::LeakyReLU(0.01);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Default)]
pub enum Activation {
    #[default]
    ReLU,
    Sigmoid,
    Tanh,
    LeakyReLU(f32),
}

impl std::fmt::Display for Activation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Activation::ReLU => write!(f, "ReLU"),
            Activation::Sigmoid => write!(f, "Sigmoid"),
            Activation::Tanh => write!(f, "Tanh"),
            Activation::LeakyReLU(alpha) => write!(f, "LeakyReLU({})", alpha),
        }
    }
}

/// Default configurations for Eris RL models.
///
/// Provides pre-configured model architectures optimized for
/// specific use cases in storage tier optimization.
///
/// # Key Features
///
/// - **Storage Tier Model** (`storage_tier_model`): Optimized for multi-tier storage optimization
/// - **Research Model** (`research_model`): Fully configurable architecture for experimentation
/// - **Dynamic Dimensions**: Both presets support runtime dimensions
///
/// # Example
///
/// ```
/// use eris::model::ErisDefaults;
/// use eris::training::MockEnv;
/// use eris::env::Environment;
/// use eris::space::Space;
///
/// // Create environment with dynamic dimensions (MockEnv's inherent
/// // observation_space()/action_space() are the legacy usize accessors,
/// // so use the Environment trait methods)
/// let env = MockEnv::new_with_dims(100, 50, 20);
/// let state_dim = Environment::observation_space(&env).dim();
/// let action_dim = Environment::action_space(&env).n;
///
/// // Create default config with dynamic dimensions
/// let config = ErisDefaults::storage_tier_model(state_dim, action_dim);
/// ```
pub struct ErisDefaults;

impl ErisDefaults {
    // KISS/DRY review finding C1 (plan P03a, 2026-11-11): nine copy-paste presets consolidated behind combined_preset; public surface intentionally reduced to storage_tier_model + research_model (zero production callers of the other seven; ruling upheld 2026-11-11).
    /// Create a combined bandit-DQN model configuration for storage tier optimization.
    ///
    /// This is a "just works" configuration optimized for:
    /// - Multi-tier storage systems (5 tiers)
    /// - Read/write operation decisions (2 operations)
    /// - State representation with tier capacities and blob features
    ///
    /// # Architecture Details
    ///
    /// **Bandit Network:**
    /// - Input: Dynamic (configured via dimensions parameter)
    /// - Hidden: [64, 128] units with ReLU activation
    /// - Feature output: 20 dimensions
    /// - Importance score: Sigmoid activation for [0, 1] range
    ///
    /// **DQN Network:**
    /// - Input: 20 dimensions (feature output from bandit)
    /// - Hidden: [128, 128] units
    /// - Output: Dynamic (configured via dimensions parameter)
    /// - Dueling architecture for better value estimation
    ///
    /// # Arguments
    ///
    /// * `state_dim` - State dimensionality (input to bandit network)
    /// * `action_dim` - Number of actions (output from DQN network)
    ///
    /// # Returns
    ///
    /// Combined configuration ready for initialization
    ///
    /// # Example
    /// ```rust,ignore
    /// use eris::model::ErisDefaults;
    /// use eris::training::MockEnv;
    /// use burn::backend::wgpu::Wgpu;
    ///
    /// let env = MockEnv::new_with_dims(100, 50, 20);
    /// let state_dim = env.observation_space().dim();
    /// let action_dim = env.action_space().n;
    ///
    /// let config = ErisDefaults::storage_tier_model(state_dim, action_dim);
    /// let device = Wgpu::default();
    /// let model = config.init::<Wgpu>(&device);
    /// ```
    pub fn storage_tier_model(
        state_dim: usize,
        action_dim: usize,
    ) -> crate::config::CombinedBanditDQNConfig {
        Self::combined_preset(state_dim, action_dim, &[64, 128], 20, &[128, 128], true)
    }

    fn combined_preset(
        state_dim: usize,
        action_dim: usize,
        bandit_hidden: &[usize],
        feature_dim: usize,
        dqn_hidden: &[usize],
        dueling: bool,
    ) -> crate::config::CombinedBanditDQNConfig {
        use crate::config::{BanditConfig, CombinedBanditDQNConfig, DQNConfig};

        let bandit_config = BanditConfig::builder()
            .input_dim(state_dim)
            .hidden_layers(bandit_hidden.to_vec())
            .feature_dim(feature_dim)
            .activation(Activation::Sigmoid) // For importance score [0, 1]
            .build()
            .expect("Preset bandit config should be valid");

        let dqn_config = DQNConfig::builder()
            .input_dim(feature_dim)
            .hidden_layers(dqn_hidden.to_vec())
            .action_dim(action_dim)
            .dueling(dueling)
            .build()
            .expect("Preset DQN config should be valid");

        CombinedBanditDQNConfig::builder()
            .bandit(bandit_config)
            .dqn(dqn_config)
            .build()
            .expect("Preset combined config should be valid")
    }

    /// Create a research model with fully configurable architecture.
    ///
    /// Provides maximum flexibility for experimentation:
    /// - Custom hidden layer sizes
    /// - Adjustable feature dimensions
    /// - Research and hyperparameter tuning
    ///
    /// # Use Case
    ///
    /// Ideal for:
    /// - Academic research
    /// - Hyperparameter optimization
    /// - Architecture search
    /// - Custom storage systems
    ///
    /// # Architecture
    ///
    /// ```text
    /// Bandit: [state_dim] → bandit_layers → [feature_dim]
    /// DQN:    [feature_dim] → dqn_layers → [action_dim]
    /// ```
    ///
    /// # Arguments
    ///
    /// * `state_dim` - Input state dimensionality
    /// * `action_dim` - Number of output actions
    /// * `bandit_layers` - Hidden layer sizes for bandit network
    /// * `feature_dim` - Feature representation dimension
    /// * `dqn_layers` - Hidden layer sizes for DQN network
    ///
    /// # Returns
    ///
    /// Configurable research model
    ///
    /// # Example
    ///
    /// ```
    /// use eris::model::ErisDefaults;
    ///
    /// let config = ErisDefaults::research_model(
    ///     15,                      // state_dim
    ///     10,                      // action_dim
    ///     vec![64, 128, 64],       // bandit_layers
    ///     32,                      // feature_dim
    ///     vec![128, 128],          // dqn_layers
    /// );
    /// ```
    pub fn research_model(
        state_dim: usize,
        action_dim: usize,
        bandit_layers: Vec<usize>,
        feature_dim: usize,
        dqn_layers: Vec<usize>,
    ) -> crate::config::CombinedBanditDQNConfig {
        Self::combined_preset(
            state_dim,
            action_dim,
            &bandit_layers,
            feature_dim,
            &dqn_layers,
            true,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Test that the remaining preset configurations can be created successfully
    #[test]
    fn test_all_configurations_create_successfully() {
        let _ = ErisDefaults::storage_tier_model(15, 10);
        let _ = ErisDefaults::research_model(20, 12, vec![64, 128, 64], 32, vec![128, 256]);
    }

    /// Test storage_tier_model architecture
    #[test]
    fn test_storage_tier_model_architecture() {
        let config = ErisDefaults::storage_tier_model(15, 10);

        // Verify bandit network dimensions
        assert_eq!(config.bandit.input_dim, 15);
        assert_eq!(config.bandit.hidden_layers, vec![64, 128]);
        assert_eq!(config.bandit.feature_dim, 20);

        // Verify DQN network dimensions
        assert_eq!(config.dqn.input_dim, 20);
        assert_eq!(config.dqn.hidden_layers, vec![128, 128]);
        assert_eq!(config.dqn.action_dim, 10);
        assert!(config.dqn.dueling);
    }

    /// Test research_model with custom configuration
    #[test]
    fn test_research_model_custom_architecture() {
        let config = ErisDefaults::research_model(
            25,                  // state_dim
            8,                   // action_dim
            vec![64, 128, 64],   // bandit_layers
            28,                  // feature_dim
            vec![128, 256, 128], // dqn_layers
        );

        assert_eq!(config.bandit.input_dim, 25);
        assert_eq!(config.bandit.hidden_layers, vec![64, 128, 64]);
        assert_eq!(config.bandit.feature_dim, 28);

        assert_eq!(config.dqn.input_dim, 28);
        assert_eq!(config.dqn.hidden_layers, vec![128, 256, 128]);
        assert_eq!(config.dqn.action_dim, 8);
        assert!(config.dqn.dueling);
    }

    /// Test research_model with various layer configurations
    #[test]
    fn test_research_model_various_layers() {
        // Single layer
        let config1 = ErisDefaults::research_model(10, 5, vec![64], 16, vec![32]);
        assert_eq!(config1.bandit.hidden_layers, vec![64]);
        assert_eq!(config1.dqn.hidden_layers, vec![32]);

        // Multiple layers
        let config2 =
            ErisDefaults::research_model(10, 5, vec![64, 128, 256, 128], 32, vec![128, 256, 128]);
        assert_eq!(config2.bandit.hidden_layers.len(), 4);
        assert_eq!(config2.dqn.hidden_layers.len(), 3);
    }

    /// Test edge case: minimum dimensions
    #[test]
    fn test_minimum_dimensions() {
        // Should work with minimal valid dimensions
        let config = ErisDefaults::storage_tier_model(1, 1);
        assert_eq!(config.bandit.input_dim, 1);
        assert_eq!(config.dqn.action_dim, 1);
    }

    /// Test edge case: large dimensions
    #[test]
    fn test_large_dimensions() {
        // Should work with large dimensions
        let state_dim = 1000;
        let action_dim = 500;

        let config = ErisDefaults::storage_tier_model(state_dim, action_dim);
        assert_eq!(config.bandit.input_dim, state_dim);
        assert_eq!(config.dqn.action_dim, action_dim);
    }

    /// Test activation function defaults
    #[test]
    fn test_activation_function_defaults() {
        // Remaining presets use Sigmoid for bandit importance score
        let configs = [
            ErisDefaults::storage_tier_model(15, 10),
            ErisDefaults::research_model(15, 10, vec![64], 20, vec![64]),
        ];

        for config in &configs {
            assert!(matches!(config.bandit.activation, Activation::Sigmoid));
        }
    }

    /// Test dueling architecture is enabled on remaining presets
    #[test]
    fn test_dueling_architecture_usage() {
        let configs = [
            ErisDefaults::storage_tier_model(15, 10),
            ErisDefaults::research_model(15, 10, vec![64], 20, vec![64]),
        ];

        for config in &configs {
            assert!(config.dqn.dueling);
        }
    }

    /// Test that storage_tier_model matches its research_model equivalent
    #[test]
    fn test_storage_tier_model_matches_research_equivalent() {
        let preset = ErisDefaults::storage_tier_model(15, 10);
        let equivalent = ErisDefaults::research_model(15, 10, vec![64, 128], 20, vec![128, 128]);

        assert_eq!(preset.bandit.input_dim, equivalent.bandit.input_dim);
        assert_eq!(preset.bandit.hidden_layers, equivalent.bandit.hidden_layers);
        assert_eq!(preset.bandit.feature_dim, equivalent.bandit.feature_dim);
        assert!(matches!(preset.bandit.activation, Activation::Sigmoid));
        assert!(matches!(equivalent.bandit.activation, Activation::Sigmoid));
        assert_eq!(preset.bandit.bias, equivalent.bandit.bias);

        assert_eq!(preset.dqn.input_dim, equivalent.dqn.input_dim);
        assert_eq!(preset.dqn.hidden_layers, equivalent.dqn.hidden_layers);
        assert_eq!(preset.dqn.action_dim, equivalent.dqn.action_dim);
        assert_eq!(preset.dqn.dueling, equivalent.dqn.dueling);
        assert_eq!(preset.dqn.bias, equivalent.dqn.bias);
    }
}
