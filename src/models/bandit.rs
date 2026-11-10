use burn::{
    config::Config,
    module::Module,
    nn::{Linear, LinearConfig, Relu, Sigmoid},
    prelude::*,
};

use crate::training::checkpoint::{CheckpointMetadata, Checkpointable};

/// Contextual Bandit network for tier selection with real multi-layer support.
///
/// Takes state features and outputs:
/// 1. Enhanced features for the Q-network (feature_dim)
/// 2. Importance score for tier selection [0, 1]
///
/// The importance score is used to select which tier to use for a blob,
/// while the enhanced features are used by the Q-network to determine
/// the Q-values for actions.
#[derive(Module, Debug)]
pub struct ContextualBandit {
    // Feature extraction layers
    hidden_layers: Vec<Linear>,

    // Output heads
    feature_head: Linear, // hidden_layers[last] -> feature_dim
    score_head: Linear,   // hidden_layers[last] -> 1

    activation: Relu,
    sigmoid: Sigmoid,
}

#[derive(Config, Debug)]
pub struct ContextualBanditConfig {
    /// Input state dimension
    pub state_dim: usize,
    /// Hidden layer dimensions for the feature-extraction trunk
    pub hidden_layers: Vec<usize>,
    /// Output feature dimension
    pub feature_dim: usize,
    /// Whether to include bias in linear layers
    #[config(default = true)]
    pub bias: bool,
}

impl ContextualBanditConfig {
    /// Initialize the Contextual Bandit network
    ///
    /// # Arguments
    /// * `device` - Device to initialize the network on
    ///
    /// # Returns
    /// Initialized ContextualBandit with random weights
    #[allow(deprecated)]
    pub fn init(&self, device: &Device) -> ContextualBandit {
        log::warn!(
            "ContextualBanditConfig is deprecated. Use eris::config::BanditConfig with builder pattern"
        );

        assert!(
            !self.hidden_layers.is_empty(),
            "ContextualBanditConfig must have at least one hidden layer"
        );

        // Multi-layer feature extraction trunk.
        let mut prev_dim = self.state_dim;
        let mut hidden_layers = Vec::with_capacity(self.hidden_layers.len());
        for &hidden_dim in &self.hidden_layers {
            hidden_layers.push(
                LinearConfig::new(prev_dim, hidden_dim)
                    .with_bias(self.bias)
                    .init(device),
            );
            prev_dim = hidden_dim;
        }

        ContextualBandit {
            feature_head: LinearConfig::new(prev_dim, self.feature_dim)
                .with_bias(self.bias)
                .init(device),
            score_head: LinearConfig::new(prev_dim, 1)
                .with_bias(self.bias)
                .init(device),

            hidden_layers,
            activation: Relu::new(),
            sigmoid: Sigmoid::new(),
        }
    }
}

impl ContextualBandit {
    /// Forward pass for contextual bandit
    ///
    /// # Arguments
    /// * `x` - Input tensor of shape [batch_size, state_dim]
    ///
    /// # Returns
    /// * (features, importance_score) where:
    ///   - features: [batch_size, feature_dim] - Enhanced features for Q-network
    ///   - importance_score: [batch_size, 1] - Importance score in [0, 1]
    pub fn forward(&self, x: Tensor<2>) -> (Tensor<2>, Tensor<2>) {
        // Feature extraction
        let mut x = x;
        for layer in &self.hidden_layers {
            x = self.activation.forward(layer.forward(x));
        }

        // Feature output (for Q-network input)
        let features = self.feature_head.forward(x.clone());

        // Importance score output (for tier selector)
        let score = self.sigmoid.forward(self.score_head.forward(x));

        (features, score)
    }
}

impl Checkpointable for ContextualBandit {
    fn checkpoint_name(&self) -> &str {
        "contextual_bandit"
    }

    fn checkpoint_metadata(&self) -> CheckpointMetadata {
        // Read dimensions from the first and last linear layers. Burn's Linear
        // weight is [d_input, d_output] (burn-nn linear.rs) — so the first
        // layer's INPUT axis (state dim) is shape()[0], and the feature_head's
        // OUTPUT axis (feature dim) is shape()[1].
        let state_dim = self.hidden_layers[0].weight.shape()[0];
        let feature_dim = self.feature_head.weight.shape()[1];

        CheckpointMetadata::new_with_dims(
            "ContextualBandit".to_string(),
            0, // epoch - will be updated by training loop
            state_dim,
            1, // action_dim = 1 (importance score output)
            feature_dim,
        )
    }

    fn model(&self) -> &impl Module {
        self
    }
}
